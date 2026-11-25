"""Join newly downloaded vintages, run block ablations, prepare LLM tasks."""
from pathlib import Path
import sys,json,re,os
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import brier_score_loss,log_loss
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import run_m1_ordered as m
from fetch_current_session_sources import MAP
import audit_temporal_oof as temporal
from repair_crop_reports import retrieve,normalize
ROOT=m.ROOT;DATA=ROOT/'data/current_session';OUT=ROOT/os.environ.get('AGRI_CURRENT_OUT','model_results/current_session')
METHOD=os.environ.get('AGRI_THRESHOLD_METHOD','pooled_oof')

def report_features(ev):
    rows=[]
    for (item,doc),pages in ev.groupby(['item','document'],sort=True):
        text=normalize('\n'.join(pages.sort_values('page').text))
        row=dict(item=item,document=doc,available_date=pages.available_date.iloc[0],source=pages.url.iloc[0])
        row['report_bad_mentions']=sum(text.count(w) for w in ['부진','피해','악화','감소','병해','침수'])
        row['report_good_mentions']=sum(text.count(w) for w in ['양호','회복','증가','호조'])
        row['report_production_mentions']=text.count('생산량')
        row['report_condition_mentions']=text.count('작황')+text.count('생육')
        row['report_area_mentions']=text.count('재배면적')
        row['report_yield_mentions']=text.count('단수')
        # Grounded extraction: keep the exact supporting phrase, no inferred units.
        for key,word in [('production','생산량'),('area','재배면적'),('yield','단수'),('shipment','출하량')]:
            # Require a line/bullet field with an explicit colon. Free-form
            # prose can mention production but give a shipment percentage.
            pattern=r'(?:^|[\n•■\x1a])\s*(?:\d{1,2}\s*월\s*)?(?:예상|추정)?'+word+r'\s*[:：]\s*[^|•■\n]{0,90}?전년\s*대비\s*(\d+(?:\.\d+)?)\s*%\s*(증가|감소)'
            hit=re.search(pattern,text)
            row['report_'+key+'_yoy']=float(hit[1])*(1 if hit[2]=='증가' else -1) if hit else np.nan
            row[key+'_quote']=hit[0] if hit else ''
        rows.append(row)
    return pd.DataFrame(rows)

def region_features(item,obs,fc):
    names=MAP[item]
    a=obs[obs.region.isin(names)]
    cols=[c for c in a if c.endswith('_prev3') or c=='rain_prev3_sum']
    a=a.groupby('date')[cols].mean().add_prefix('origin_').reset_index().rename(columns={'date':'경매일자'})
    b=fc[fc.region.isin(names)]
    cols2=[c for c in b if c.startswith(('rain_forecast','temp_forecast'))]
    b=b.groupby('origin_date')[cols2].mean().reset_index().rename(columns={'origin_date':'경매일자'})
    return a,b,cols,cols2

def prob_model(data,cols,y):
    est=(LogisticRegression(C=.5,max_iter=3000,random_state=20261031) if len(np.unique(y))==2
         else DummyClassifier(strategy='prior'))
    p=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),est)
    p.fit(data[cols],y);return p

def positive(model,data,cols):
    score=model.predict_proba(data[cols]);classes=model.classes_
    return score[:,list(classes).index(1)] if 1 in classes else np.zeros(len(data))

def bayesian_scores(train,test,cols):
    # S1 is price-direction after 3 observations. It is observed only in training;
    # at inference pi is predicted from X(t), then both S1 branches are integrated.
    y=train.spike_label.astype(int).to_numpy();state=train.intermediate_state.astype(int).to_numpy()
    pi=positive(prob_model(train,cols,state),test,cols)
    a=positive(prob_model(train[state==0],cols,y[state==0]),test,cols)
    b=positive(prob_model(train[state==1],cols,y[state==1]),test,cols)
    return (1-pi)*a+pi*b

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    clean,n=m.prepare()
    obs=pd.read_csv(DATA/'weather/region_observed.csv',parse_dates=['date'])
    fc=pd.read_csv(DATA/'weather/region_forecasts.csv',parse_dates=['origin_date'])
    ev=pd.read_json(DATA/'krei/evidence_pages.jsonl',lines=True)
    ev['available_date']=pd.to_datetime(ev.available_date)
    rf=report_features(ev);rf['available_date']=pd.to_datetime(rf.available_date)
    rf.to_csv(DATA/'krei/crop_report_features.csv',index=False,encoding='utf-8-sig')
    annual=pd.read_csv(DATA/'production/annual_production.csv',parse_dates=['available_date'])
    records=[];allpred=[];tasks=[];coverage=[];joined=[]
    for item in m.old.ITEMS:
        f,groups=m.features(n[n['품목명']==item])
        f['intermediate_state']=(f['가격_원kg'].shift(-3)>f['가격_원kg']).astype(int)
        a,b,obcols,fccols=region_features(item,obs,fc)
        f=f.merge(a,on='경매일자',how='left').merge(b,on='경매일자',how='left')
        r=rf[rf.item==item].sort_values('available_date')
        report_cols=[c for c in r if c.startswith('report_')]
        f=pd.merge_asof(f.sort_values('경매일자'),r[['available_date','document',*report_cols]],left_on='경매일자',right_on='available_date',direction='backward')
        assert (f.available_date.dropna()<=f.loc[f.available_date.notna(),'경매일자']).all()
        stale=(f['경매일자']-f.available_date).dt.days>100
        f.loc[stale,report_cols]=np.nan
        f.loc[stale,['available_date','document']]=None
        # Annual levels are retained separately because their exact release
        # dates and current-page revision history are not verified.
        ag=annual[annual.item==item].sort_values('available_date')
        if not ag.empty:
            f=pd.merge_asof(f,ag[['available_date','year','area_thousand_ha','production_thousand_t']].rename(columns={'available_date':'annual_available_date'}),left_on='경매일자',right_on='annual_available_date',direction='backward')
        else:
            f['area_thousand_ha']=np.nan;f['production_thousand_t']=np.nan
        origcols=['origin_'+c for c in obcols]
        blocks={'baseline':groups['m1_full'],'origin_weather':groups['m1_full']+origcols,
            'past_forecasts':groups['m1_full']+fccols,'production_condition_reports':groups['m1_full']+report_cols,
            'combined':groups['m1_full']+origcols+fccols+report_cols,
            'annual_levels_lag2_assumption':groups['m1_full']+['area_thousand_ha','production_thousand_t']}
        coverage.append(dict(item=item,days=len(f),origin_weather_complete=int(f[origcols].notna().all(axis=1).sum()),
            forecast_complete=int(f[fccols].notna().all(axis=1).sum()),report_available=int(f.available_date.notna().sum()),
            annual_production_available=int(f.production_thousand_t.notna().sum())))
        joined.append(f.assign(item=item))
        models=m.nat.model_definitions()
        for block,cols in blocks.items():
            if block=='annual_levels_lag2_assumption' and ag.empty:continue
            for name in ['LogisticRegression','ExtraTrees']:
                print('NEW SOURCES',item,block,name,flush=True)
                row,p=temporal.experiment(f,cols,name,models[name],dict(item=item,feature_set=block),METHOD)
                records.append(row);allpred.append(p)
        tr,va,tv,te=m.split(f);cols=blocks['combined']
        # A separate empirical implementation of the paper's total-probability
        # decomposition. This is an agricultural adaptation, not an LLM-RL replica.
        if METHOD=='pooled_oof':
            vy,vs=temporal.pooled(f,cols,bayesian_scores,dict(item=item,feature_set='paper1_bayesian_state',model='ConditionalLogistic'))
        else:vy=va.spike_label.astype(int).to_numpy();vs=bayesian_scores(tr,va,cols)
        ts=bayesian_scores(tv,te,cols)
        th=m.old.choose_threshold(vy,vs)
        records.append(dict(item=item,feature_set='paper1_bayesian_state',model='ConditionalLogistic',threshold=th,
            threshold_method=METHOD,valid_n=len(vy),valid_positive=int(vy.sum()),
            threshold_identifiable=len(np.unique(vy))==2,**m.metrics(te.spike_label.astype(int).to_numpy(),ts,th)))
        bp=te[['경매일자','future_date','spike_label']].copy();bp['score']=ts;bp['predicted']=(ts>=th).astype(int)
        bp['item']=item;bp['feature_set']='paper1_bayesian_state';bp['model']='ConditionalLogistic';allpred.append(bp)
        # Same fixed weekly sample for all LLM and ML comparators. No selection
        # using outcomes. Validation and test numerical models fit separately.
        llm_splits=[('validation',tr,va,'validation'),('test',tv,te,'test')]
        if METHOD=='pooled_oof':
            # The fifth OOF quarter is the existing validation split. Add the
            # earlier four without selecting dates by observed event outcomes.
            llm_splits=[('validation',a,b,'oof_'+str(start.date())) for start,end,a,b in temporal.folds(f) if start<pd.Timestamp('2025-10-01')]+llm_splits
        for role,train,hold,prefix in llm_splits:
            model=m.fit(models['ExtraTrees'],'ExtraTrees',train,cols)
            scores=model.predict_proba(hold[cols])[:,1]
            for offset in range(0,len(hold),7):
                row=hold.iloc[offset];date=row['경매일자']
                evidence=retrieve(ev,item,date)
                hist=f[f['경매일자']<=date].tail(14)
                weather={c:(None if pd.isna(row[c]) else round(float(row[c]),3)) for c in origcols+fccols}
                tasks.append(dict(task_id=f'{prefix}_{m.old.ITEMS.index(item)}_{offset}',role=role,item=item,
                    date=str(date.date()),target_date=str(row.future_date.date()),actual=int(row.spike_label),
                    history_price=np.round(hist['가격_원kg'].to_numpy(),2).tolist(),history_volume=np.round(hist['거래물량_kg'].to_numpy(),0).tolist(),
                    numerical_probability=float(scores[offset]),weather=weather,
                    **evidence))
    pd.DataFrame(records).to_csv(OUT/'new_sources_metrics.csv',index=False,encoding='utf-8-sig')
    pd.concat(allpred,ignore_index=True).to_csv(OUT/'new_sources_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False,encoding='utf-8-sig')
    pd.concat(joined,ignore_index=True).to_csv(OUT/'national_joined.csv',index=False,encoding='utf-8-sig')
    if temporal.OOF:pd.concat(temporal.OOF,ignore_index=True).to_csv(OUT/'threshold_oof_predictions.csv',index=False,encoding='utf-8-sig')
    (OUT/'llm_tasks.json').write_text(json.dumps(tasks,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(records).groupby('feature_set')[['average_precision','recall','f1']].mean().round(4).to_string())
    print(pd.DataFrame(coverage).to_string(index=False));print('LLM tasks',len(tasks))

if __name__=='__main__':main()


