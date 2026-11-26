"""Matched, descriptive checks of M2 hypotheses. Original data/results are read-only."""
import os
os.environ['AGRI_RUN_OUT']='model_results/m2_eda_validation_20261126_v01'
import core as c
import json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT=c.OUT
SOURCE=c.ROOT/'model_results/rerun_20261125_v01'
MODELS=['LogisticRegression','HistGradientBoosting']

def main():
    frame=pd.read_csv(SOURCE/'national_ifs.csv',parse_dates=['경매일자','future_date'])
    groups=json.loads((SOURCE/'groups.json').read_text())
    assert all(groups[i]['m1_full']==groups[c.ITEMS[0]]['m1_full'] for i in c.ITEMS)
    g=groups[c.ITEMS[0]]
    calendar=[x for x in g['price_only'] if x.startswith(('dow_','year_','month_','quarter_')) or 'holiday' in x]
    price=[x for x in g['price_only'] if x not in calendar]
    anchor=g['price_only']+['seasonal_deviation']
    volume=[x for x in g['price_volume'] if x not in g['price_only']]
    levels=[x for x in volume if x.startswith(('volume_lag_','volume_mean_','volume_std_'))]
    assert (frame[levels].min()>=0).all()
    for x in levels:frame['log1p_'+x]=np.log1p(frame[x])
    bundles={
        'price_no_calendar':price,
        'price_weekday_holiday':price+[x for x in calendar if not x.startswith(('year_','month_','quarter_'))],
        'price_calendar':g['price_only'],
        'price_calendar_deviation':anchor,
        'plus_volume_raw':anchor+volume,
        'plus_volume_log':anchor+[('log1p_'+x if x in levels else x) for x in volume],
        'plus_volume_relative':anchor+[x for x in volume if x not in levels and x!='log_volume'],
        'plus_market_composition':g['m1_full'],
    }
    crop=[];interaction=[]
    for item in c.ITEMS:
        key='crop_'+item;frame[key]=(frame.item==item).astype(float);crop.append(key)
        for x in calendar+['seasonal_deviation']:
            name=key+'__'+x;frame[name]=frame[key]*frame[x];interaction.append(name)
    sourcehash={str(p.relative_to(c.ROOT)):c.sha(p) for p in [SOURCE/'national_ifs.csv',SOURCE/'groups.json']}
    protocol=dict(date_kst='2026-11-26',purpose='M2 EDA hypotheses, fixed basic models, no model search',
        models=MODELS,model_variant=0,seed=c.SEED,horizon_observations=7,spike_threshold=.2,
        folds=c.FOLDS,final_train_target_end='2025-12-31',test_origin_start='2026-01-01',
        thresholds='per crop pooled OOF F1; ties use highest score',
        structures=['separate','pooled_crop_indicator','pooled_crop_season_interactions (anchor only)'],
        bundles=bundles,calendar_features=calendar,log_transformed_volume_levels=levels,
        source_sha256=sourcehash,script_sha256=c.sha(Path(__file__)),
        notes=['All primary comparisons use exactly the same per-crop origins and labels.',
        'No weather/import/report features; no PCA/cluster coordinates or future labels in inputs.',
        'Calendar removal includes weekday, annual cycle, month, quarter and holidays; not annual season alone.',
        'Raw volume bundle already includes current log_volume; log alternative changes raw lag/mean/std only.',
        'Relative bundle retains market-count features and volume changes/ratio, drops absolute volume levels.',
        'Separate models have 4 parameter sets; pooled model has 1 and standard global balanced class weights.',
        'Same repeatedly inspected 2026 test: retrospective descriptive confirmation, not new holdout.',
        'No significance claim or test-based configuration selection.'])
    c.writejson(OUT/'protocol.json',protocol)
    rows=[];fitcount=0
    specs=[(s,b) for s in ['separate','pooled_crop_indicator'] for b in bundles]+[('pooled_crop_season_interactions','price_calendar_deviation')]
    for model in MODELS:
        for structure,bundle in specs:
            folder=OUT/'runs'/model/structure/bundle;folder.mkdir(parents=True,exist_ok=True)
            cols=bundles[bundle]+([] if structure=='separate' else crop)
            if structure=='pooled_crop_season_interactions':cols+=interaction
            completed=folder/'per_crop_metrics.csv'
            if completed.exists():rows+=pd.read_csv(completed).to_dict('records');continue
            oofs=[];tests=[];clock=time.time()
            populations=[frame[frame.item==i].copy() for i in c.ITEMS] if structure=='separate' else [frame]
            for population in populations:
                for start,a,b in c.slices(population):
                    assert a.future_date.max()<b['경매일자'].min()
                    with threadpool_limits(limits=2):scores=c.predict(a,b,cols,model)
                    fitcount+=1
                    p=b[['item','경매일자','future_date','spike_label']].copy();p['score']=scores;p['fold_start']=start;p['train_max_target']=a.future_date.max();oofs.append(p)
                a=population[population.spike_label.notna()&(population.future_date<='2025-12-31')]
                b=population[population.spike_label.notna()&(population['경매일자']>='2026-01-01')]
                assert a.future_date.max()<b['경매일자'].min()
                with threadpool_limits(limits=2):scores=c.predict(a,b,cols,model)
                fitcount+=1
                p=b[['item','경매일자','future_date','spike_label']].copy();p['score']=scores;tests.append(p)
            oof=pd.concat(oofs,ignore_index=True);test=pd.concat(tests,ignore_index=True)
            local=[]
            for item in c.ITEMS:
                a=oof[oof.item==item];b=test[test.item==item];th=c.threshold(a.spike_label,a.score)
                test.loc[b.index,'threshold']=th;test.loc[b.index,'predicted']=(b.score>=th).astype(int)
                local.append(dict(model=model,structure=structure,bundle=bundle,item=item,features=len(cols),threshold=th,
                    oof_ap=c.average_precision_score(a.spike_label.astype(int),a.score),oof_n=len(a),
                    **c.metrics(b.spike_label,b.score,th)))
            oof.to_csv(folder/'oof.csv',index=False);test.to_csv(folder/'test.csv',index=False)
            c.writejson(folder/'feature_columns.json',cols)
            pd.DataFrame(local).to_csv(completed,index=False)
            rows+=local
            pd.DataFrame(rows).to_csv(OUT/'per_crop_metrics.csv',index=False)
            print(model,structure,bundle,'AP',np.mean([x['average_precision'] for x in local]),'seconds',round(time.time()-clock,1),flush=True)
    d=pd.DataFrame(rows);d.to_csv(OUT/'per_crop_metrics.csv',index=False)
    macro=d.groupby(['model','structure','bundle'])[['oof_ap','average_precision','precision','recall','f1','accuracy']].mean().reset_index()
    macro.to_csv(OUT/'macro_metrics.csv',index=False)
    effects=[]
    comparisons=[('calendar','price_no_calendar','price_calendar'),('annual_season_calendar','price_weekday_holiday','price_calendar'),('past_season_deviation','price_calendar','price_calendar_deviation'),('add_volume','price_calendar_deviation','plus_volume_raw'),('log_volume','plus_volume_raw','plus_volume_log'),('remove_volume_levels','plus_volume_raw','plus_volume_relative'),('market_composition','plus_volume_raw','plus_market_composition')]
    for model in MODELS:
        for structure in ['separate','pooled_crop_indicator']:
            for question,left,right in comparisons:
                a=d[(d.model==model)&(d.structure==structure)&(d.bundle==left)].set_index('item')
                b=d[(d.model==model)&(d.structure==structure)&(d.bundle==right)].set_index('item')
                for item in c.ITEMS:effects.append(dict(question=question,model=model,structure=structure,item=item,left=left,right=right,delta_ap=b.loc[item,'average_precision']-a.loc[item,'average_precision'],delta_oof_ap=b.loc[item,'oof_ap']-a.loc[item,'oof_ap'],delta_f1=b.loc[item,'f1']-a.loc[item,'f1']))
        for bundle in bundles:
            for structure in ['pooled_crop_indicator']+(['pooled_crop_season_interactions'] if bundle=='price_calendar_deviation' else []):
                a=d[(d.model==model)&(d.structure=='separate')&(d.bundle==bundle)].set_index('item')
                b=d[(d.model==model)&(d.structure==structure)&(d.bundle==bundle)].set_index('item')
                for item in c.ITEMS:effects.append(dict(question='pooling',model=model,structure=structure,item=item,left='separate/'+bundle,right=structure+'/'+bundle,delta_ap=b.loc[item,'average_precision']-a.loc[item,'average_precision'],delta_oof_ap=b.loc[item,'oof_ap']-a.loc[item,'oof_ap'],delta_f1=b.loc[item,'f1']-a.loc[item,'f1']))
    e=pd.DataFrame(effects);e.to_csv(OUT/'paired_effects.csv',index=False)
    # Assert that all alternatives used identical origin/target pairs.
    signatures={};checks=[]
    for p in (OUT/'runs').glob('*/*/*/test.csv'):
        t=pd.read_csv(p).sort_values(['item','경매일자'])
        key=hashlib.sha256(t[['item','경매일자','future_date','spike_label']].to_csv(index=False).encode()).hexdigest()
        signatures[str(p.relative_to(OUT))]=key
    assert len(set(signatures.values()))==1
    assert all(c.sha(c.ROOT/p)==s for p,s in sourcehash.items())
    c.writejson(OUT/'verification.json',dict(status='passed',test_origin_label_signatures=signatures,
        identical_test_rows=True,unchanged_source_hashes=True,new_fit_count_this_invocation=fitcount,
        total_fit_count=sum((24 if s=='separate' else 6) for s,b in specs)*len(MODELS),
        model_structure_bundle_blocks=len(macro),per_crop_evaluations=len(d),expected_test_n_per_crop=148))
    print('COMPLETE',len(d),'evaluations;',fitcount,'fits',flush=True)

if __name__=='__main__':main()
