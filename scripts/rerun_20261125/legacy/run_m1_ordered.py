"""M1-first experiments, followed by explicitly separated supplementary checks.

Run with the existing Anaconda interpreter. Original inputs/results are retained.
"""
from pathlib import Path
import sys
import json
import hashlib
import platform
import importlib.metadata
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.base import clone
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score, accuracy_score
import run_market_weather_event_models as old
import run_prediction_models as nat

ROOT=Path(__file__).resolve().parents[3]
OUT = ROOT/'model_results/m1_ordered'
ITEM_EN = dict(zip(old.ITEMS, ['Cabbage','Radish','Onion','Green onion']))
sys.path.append(str(ROOT/'.venv-neuralprophet/Lib/site-packages'))
import holidays

def save(frame, name):
    frame.to_csv(OUT/(name+'.csv'), index=False, encoding='utf-8-sig')

def prepare():
    d = pd.read_csv(ROOT/'data/processed/target_items_daily_market.csv', parse_dates=['경매일자'])
    assert not d.duplicated(['경매일자','품목명','도매시장코드']).any()
    valid = (d['거래물량_kg'] > 0) & (d['거래금액_원'] > 0)
    save(d.loc[~valid], '01_excluded_rows')
    clean = d[valid].copy()
    clean['가격_원kg'] = clean['거래금액_원']/clean['거래물량_kg']
    clean = clean.sort_values(['품목명','도매시장코드','경매일자'])
    n = clean.groupby(['품목명','경매일자'], as_index=False).agg(
        交易量=('거래물량_kg','sum'), 交易額=('거래금액_원','sum'),
        参加市場=('도매시장코드','nunique'), equal_price=('가격_원kg','mean'),
        price_dispersion=('가격_원kg','std'))
    n = n.rename(columns={'交易量':'거래물량_kg','交易額':'거래금액_원','参加市場':'참여시장수'})
    n['가격_원kg'] = n['거래금액_원']/n['거래물량_kg']
    clean = clean.merge(n[['품목명','경매일자','거래물량_kg']], on=['품목명','경매일자'], suffixes=('','_national'))
    clean['market_share'] = clean['거래물량_kg']/clean['거래물량_kg_national']
    s = clean.groupby(['품목명','경매일자']).market_share.agg(
        max_market_share='max', volume_hhi=lambda x: (x*x).sum()).reset_index()
    n = n.merge(s, on=['품목명','경매일자']).sort_values(['품목명','경매일자'])
    n['price_dispersion'] = n.price_dispersion.fillna(0)
    cut = n[n['경매일자'] <= old.TRAIN_END].groupby('품목명')['거래물량_kg'].quantile(.05)
    n['low_volume'] = n['거래물량_kg'] < n['품목명'].map(cut)
    n['low_markets'] = n['참여시장수'] < 20
    quality=[]
    for item in old.ITEMS:
        raw=d[d['품목명']==item]; c=clean[clean['품목명']==item]
        quality.append(dict(item=item, before=len(raw), after=len(c), excluded=len(raw)-len(c),
                            missing_cells=int(raw.isna().sum().sum()), markets=c['도매시장코드'].nunique(),
                            national_observed_dates=c['경매일자'].nunique(), train_volume_p05=float(cut[item])))
    save(pd.DataFrame(quality),'01_cleaning_counts')
    save(n, '01_national_daily')
    return clean, n

def calendar(f):
    dates = f['경매일자']
    cal = holidays.country_holidays('KR', years=range(2023,2028))
    for offset, name in [(0,'holiday'),(-1,'day_after_holiday'),(1,'day_before_holiday')]:
        f[name] = (dates+pd.Timedelta(days=offset)).dt.date.map(lambda d:int(d in cal))
    for period, values in [('month',dates.dt.month),('quarter',dates.dt.quarter)]:
        for val in range(1,13 if period=='month' else 5):
            f[f'{period}_{val}']=(values==val).astype(int)
    return ['holiday','day_after_holiday','day_before_holiday']+[c for c in f if c.startswith(('month_','quarter_'))]

def features(group, horizon=7, spike=.2):
    # Existing national feature builder is reused; labels are explicitly rebuilt.
    f, base = nat.build_item_features(group)
    f['future_price'] = f['가격_원kg'].shift(-horizon)
    f['future_date'] = f['경매일자'].shift(-horizon)
    f['future_return'] = f.future_price/f['가격_원kg']-1
    f['spike_label'] = (f.future_return>=spike).astype('Int64')
    f.loc[f.future_price.isna(),'spike_label']=pd.NA
    f['future_low_markets'] = f.low_markets.shift(-horizon)
    f['future_low_volume'] = f.low_volume.shift(-horizon)
    # Same calendar month, earlier observations only. No full-period climatology.
    season = f.groupby(f['경매일자'].dt.month)['가격_원kg'].transform(lambda s:s.expanding().mean().shift(1))
    f['seasonal_deviation'] = f['가격_원kg']/season-1
    extra_calendar = calendar(f)
    # Explicit allowlist prevents metadata, quality flags and targets entering X.
    price = [c for c in base if c not in group.columns and c.startswith(('price_','log_price','dow_','year_'))]
    volume = [c for c in base if c not in group.columns and c.startswith(('volume_','log_volume','markets_'))]
    # Match the stated M1 windows: lags/returns 1,3,7,14 and rolling 3,7,14.
    # Legacy 2/21/28-observation features belong to later extension experiments.
    price = [c for c in price if c.rsplit('_',1)[-1] not in {'2','21','28'}]
    volume = [c for c in volume if c.rsplit('_',1)[-1] not in {'2','21','28'}]
    configs = {'price_only':price+extra_calendar,
        'price_volume':price+volume+extra_calendar,
        'm1_full':price+volume+extra_calendar+['seasonal_deviation','price_dispersion','max_market_share','volume_hhi']}
    assert not set(sum(configs.values(),[])) & {'future_date','future_price','future_return','spike_label'}
    assert all(len(cols)==len(set(cols)) for cols in configs.values())
    return f.replace([np.inf,-np.inf],np.nan), configs

def split(f):
    u=f.dropna(subset=['spike_label'])
    tr=u[(u['경매일자']<=old.TRAIN_END)&(u.future_date<=old.TRAIN_END)]
    va=u[(u['경매일자']>old.TRAIN_END)&(u.future_date<=old.VALID_END)]
    tv=u[(u['경매일자']<=old.VALID_END)&(u.future_date<=old.VALID_END)]
    te=u[u['경매일자']>=old.TEST_START]
    assert tr.future_date.max()<va['경매일자'].min()
    assert tv.future_date.max()<te['경매일자'].min()
    return tr,va,tv,te

def fit(estimator, name, data, cols, weights=None):
    y=data.spike_label.astype(int).to_numpy()
    if name=='HistGradientBoosting':
        weights=old.class_weights(y) if weights is None else weights*old.class_weights(y)
    kwargs={} if weights is None else {'model__sample_weight':np.asarray(weights)}
    m=clone(estimator); m.fit(data[cols],y,**kwargs)
    return m

def metrics(y,score,th):
    pred=(score>=th).astype(int)
    return dict(n=len(y), positives=int(y.sum()), average_precision=average_precision_score(y,score),
        precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),
        f1=f1_score(y,pred,zero_division=0),accuracy=accuracy_score(y,pred), alerts=int(pred.sum()),
        false_alerts=int(((pred==1)&(y==0)).sum()))

def experiment(f,cols,name,estimator, metadata, oof=False, origin_filter=None):
    tr,va,tv,te=split(f)
    if origin_filter:
        tr=tr[~tr[origin_filter]]; va=va[~va[origin_filter]]; tv=tv[~tv[origin_filter]]; te=te[~te[origin_filter]]
    model=fit(estimator,name,tr,cols)
    vy=va.spike_label.astype(int).to_numpy(); vs=model.predict_proba(va[cols])[:,1]
    if oof:
        ys=[]; ss=[]
        for start,end in [('2024-10-01','2024-12-31'),('2025-01-01','2025-03-31'),('2025-04-01','2025-06-30'),('2025-07-01','2025-09-30'),('2025-10-01','2025-12-31')]:
            t=f[(f['경매일자']<start)&(f.future_date<start)&f.spike_label.notna()]
            v=f[(f['경매일자']>=start)&(f.future_date<=end)&f.spike_label.notna()]
            assert t.future_date.max()<v['경매일자'].min()
            mm=fit(estimator,name,t,cols); ys.extend(v.spike_label.astype(int)); ss.extend(mm.predict_proba(v[cols])[:,1])
        vy,vs=np.array(ys),np.array(ss)
    identifiable=len(np.unique(vy))==2
    # Preserve single-quarter algorithm for the historical control, with a flag.
    th=old.choose_threshold(vy,vs)
    final=fit(estimator,name,tv,cols); score=final.predict_proba(te[cols])[:,1]
    y=te.spike_label.astype(int).to_numpy()
    row=dict(**metadata,model=name,threshold=th,valid_positive=int(vy.sum()),valid_n=len(vy),
             threshold_identifiable=identifiable,**metrics(y,score,th))
    p=te[['경매일자','future_date','spike_label']].copy(); p['score']=score; p['predicted']=(score>=th).astype(int)
    for k,v in metadata.items():p[k]=v
    p['model']=name
    return row,p

def eda(clean,n):
    spans=[]; quarter=[]; ac=[]; filters=[]
    for scope,data,keys in [('national',n,['품목명']),('market',clean,['품목명','도매시장코드'])]:
        for _,g in data.groupby(keys[0] if len(keys)==1 else keys):
            g=g.sort_values('경매일자'); h=(g['경매일자'].shift(-7)-g['경매일자']).dt.days.dropna()
            spans.append(dict(scope=scope,item=g['품목명'].iloc[0],market=0 if scope=='national' else g['도매시장코드'].iloc[0],
                samples=len(h),min_days=h.min(),median_days=h.median(),p95_days=h.quantile(.95),max_days=h.max(),over14_days=int((h>14).sum())))
    for item,g in n.groupby('품목명'):
        f,_=features(g)
        u=f.dropna(subset=['spike_label']).copy();u['quarter']=u['경매일자'].dt.to_period('Q').astype(str)
        for q,v in u.groupby('quarter'):
            y=v.spike_label.astype(int).to_numpy()
            completed=v[v.future_date<=pd.Period(q,freq='Q').end_time]
            quarter.append(dict(item=item,quarter=q,n=len(v),positive=int(y.sum()),rate=y.mean(),
                positive_runs=int(((y==1)&np.r_[True,y[:-1]==0]).sum()),
                completed_n=len(completed),completed_positive=int(completed.spike_label.sum()),
                completed_rate=completed.spike_label.mean()))
        train=f[f['경매일자']<=old.TRAIN_END]
        for lag in [1,3,7,14,28]:ac.append(dict(item=item,lag=lag,price_autocorrelation=train['가격_원kg'].autocorr(lag)))
        for flag in ['none','low_markets','low_volume']:
            v=u if flag=='none' else u[~u[flag]]
            filters.append(dict(item=item,filter=flag,n=len(v),positive=int(v.spike_label.sum()),rate=v.spike_label.mean()))
    save(pd.DataFrame(spans),'02_horizon_calendar_span');save(pd.DataFrame(quarter),'02_quarter_event_rates')
    save(pd.DataFrame(ac),'02_train_autocorrelation');save(pd.DataFrame(filters),'02_low_trading_sensitivity')
    season=n.copy();season['month']=season['경매일자'].dt.month
    save(season.groupby(['품목명','month']).agg(price_median=('가격_원kg','median'),volume_median=('거래물량_kg','median'),n=('month','size')).reset_index(),'02_monthly_seasonality')
    gap=n.copy();gap['equal_vs_weighted_pct']=gap.equal_price/gap['가격_원kg']-1
    save(gap[['품목명','경매일자','가격_원kg','equal_price','equal_vs_weighted_pct','참여시장수','max_market_share','volume_hhi','low_markets','low_volume']], '02_aggregation_gap')
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    q=pd.DataFrame(quarter)
    for ax,item in zip(axes.flat,old.ITEMS):
        t=q[q.item==item];ax.bar(t.quarter,t.completed_rate);ax.set_title(ITEM_EN[item]);ax.tick_params(axis='x',rotation=60)
        ax.set_ylabel('Positive forecast-origin fraction')
    fig.suptitle('Quarter-end available labels (+7 observed records / +20%; boundary purged)')
    fig.savefig(OUT/'02_quarter_event_rates.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for ax,item in zip(axes.flat,old.ITEMS):
        g=gap[gap['품목명']==item];ax.plot(g['경매일자'],g['가격_원kg'],label='Volume weighted')
        ax.plot(g['경매일자'],g.equal_price,alpha=.6,label='Equal market mean');ax.set_title(ITEM_EN[item]);ax.set_ylabel('KRW/kg');ax.legend(fontsize=7)
        locator=mdates.MonthLocator(interval=6)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    fig.suptitle('National price depends on market aggregation')
    fig.savefig(OUT/'02_aggregation_prices.png',dpi=170);plt.close(fig)

def reference_rules(n):
    rows=[]
    for item in old.ITEMS:
        f,_=features(n[n['품목명']==item]);_,_,_,te=split(f)
        y=te.spike_label.astype(int).to_numpy()
        for name,score,th in [('NoAlert',np.zeros(len(te)),.5),
                ('Recent7Return',te.price_return_7.fillna(0).to_numpy(),.2)]:
            rows.append(dict(item=item,model=name,threshold=th,**metrics(y,score,th)))
    save(pd.DataFrame(rows),'03_reference_rules')

def core(n):
    reference_rules(n)
    rows=[];pred=[];manifest={}
    for item in old.ITEMS:
        f,configs=features(n[n['품목명']==item]); manifest[item]=configs
        for config,cols in configs.items():
            for name,est in nat.model_definitions().items():
                print('M1 core',item,config,name,flush=True)
                r,p=experiment(f,cols,name,est,dict(item=item,feature_set=config,horizon=7,spike=.2))
                rows.append(r);pred.append(p)
        save(pd.DataFrame(rows),'03_core_metrics')
    save(pd.concat(pred,ignore_index=True),'03_core_predictions')
    (OUT/'03_feature_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')

def sensitivity(n):
    rows=[]
    models=nat.model_definitions()
    for h in [3,7,14]:
        for t in [.1,.15,.2]:
            print('M1 sensitivity',h,t,flush=True)
            for item in old.ITEMS:
                f,c=features(n[n['품목명']==item],h,t)
                for config in ['price_only','price_volume']:
                    for name in ['LogisticRegression','ExtraTrees']:
                        r,_=experiment(f,c[config],name,models[name],dict(item=item,feature_set=config,horizon=h,spike=t))
                        rows.append(r)
            save(pd.DataFrame(rows),'04_sensitivity_metrics')

def supplements(n):
    rows=[];models=nat.model_definitions()
    for item in old.ITEMS:
        f,c=features(n[n['품목명']==item]); cols=c['m1_full']
        for name in ['LogisticRegression','ExtraTrees']:
            for variant in ['control','pooled_oof','origin_market20','origin_volume_p05','max_within7','equal_market_price']:
                print('Supplement',item,name,variant,flush=True)
                v=f.copy()
                if variant=='max_within7':
                    future=pd.concat([v['가격_원kg'].shift(-k) for k in range(1,8)],axis=1)
                    v['spike_label']=(future.max(axis=1)/v['가격_원kg']-1>=.2).astype('Int64')
                    v.loc[future.isna().any(axis=1),'spike_label']=pd.NA
                if variant=='equal_market_price':
                    g=n[n['품목명']==item].copy();g['가격_원kg']=g.equal_price
                    v,c=features(g);cols=c['m1_full']
                filt={'origin_market20':'low_markets','origin_volume_p05':'low_volume'}.get(variant)
                r,_=experiment(v,cols,name,models[name],dict(item=item,variant=variant),oof=variant=='pooled_oof',origin_filter=filt)
                rows.append(r)
        save(pd.DataFrame(rows),'05_supplement_metrics')

def report():
    lines=['# M1 계획에 따른 순차 분석', '',
        '원본 M1 PDF의 4·5·8·9·12·13페이지와 대조한 실행 기록이다.',
        '예측 기준: 당일 거래 종료 후, 품목별 일자료의 다음 7번째 관측에서 +20%. 달력 7일과 다르다.',
        '전국가격은 금액 합계/물량 합계. 모델은 품목별로 학습한다.',
        '학습~2025-09, 검증2025Q4, 시험2026H1. 학습/검증 라벨 끝이 경계를 넘는 행은 purge한다.',
        '시험자료는 이전에 확인한 기간이므로 확인적 독립 시험으로 주장하지 않는다.', '',
        '## 실행 순서와 산출물', '',
        '1. 01: 비양수 행 제외, 중복/결측 확인, 전국 물량가중 가격·참여시장·점유율 생성.',
        '2. 02: 관측 7행의 실제 달력 간격, 분기별 사건 수, 월별 계절성, 시장 가중치 차이, 저거래일과 학습기간 자기상관 확인.',
        '3. 03: 가격만 → 거래량/참여시장 추가 → M1 전체 기본 피처 추가. 네 분류모델을 같은 시간분할로 비교.',
        '   03_reference_rules에는 무경보 기준선과 과거 7관측 수익률 경보를 저장한다.',
        '4. 04: 3/7/14 관측, 10/15/20% 전체 조합. 기존 민감도 실험과 같은 Logistic/ExtraTrees로 입력 묶음 비교.',
        '5. 05: OOF 임계값, 시장수/물량 필터, 기간 내 최고가격 타깃, 단순시장평균을 기본조건에서 각각 한 요소씩 비교.', '',
        '## 처리 원칙', '',
        '- 계절 편차는 동일 달의 이전 관측 평균으로 계산한다. 2.5년이므로 장기 평년값은 아니다.',
        '- M1 기본 피처는 1/3/7/14 시차·변화율과 3/7/14 이동평균·변동성이다. 기존 코드의 2/21/28관측 피처는 기본 실험에서 제외한다.',
        '- 공휴일은 python-holidays의 KR 달력. 공휴일 당일/직전/직후를 구분한다.',
        '- 저거래량 p05는 고정 학습기간에서 산출한다. 원점 필터만 적용하며 행을 삭제해 h를 재계산하지 않는다.',
        '- 필터 실험은 평가 표본이 달라진다. 성능 향상을 같은 과제의 개선으로 단정하지 않는다.',
        '- equal_market_price는 목표가격 자체가 바뀌는 집계 민감도이고, 거래량 가중 전국가격의 대체 성능으로 순위를 매기지 않는다.',
        '- 전체 기간 EDA는 기술적 요약이다. 시험기간 그림을 보고 최적 임계치나 모델을 선택하지 않는다.',
        '- 분기별 양성 행은 겹치는 예측 기준일이다. 독립적인 태풍/공급충격의 수가 아니다.',
        '- 단일 검증기간이 한 클래스이면 threshold_identifiable=False. 그 임계값의 F1을 정상적인 튜닝 결과로 해석하지 않는다.', '',
        '## 이번 차시 외생자료·arXiv 구현', '',
        '- 확보: 시장 소재지 직전 3일 강수·토양수분, KATI 월별 수입량·단가.',
        '- 이번 차시에 대표 산지 8곳의 기상·과거 예보, 68개 KREI 월보의 생산·작황, 네 품목의 연간 면적·생산량을 실제 수집·결합해 비교했다. 대파는 2022년 공식 단독 실적이다.',
        '- 두 arXiv 논문의 베이지안 사건 수식·시뮬레이션과 LLM 단독/검색/통계모델 결합 구조를 실제 구현·실행했다. 결과: ../current_session/CURRENT_SESSION_REPORT.md.',
        '- 지역 대표성, 예보 run/공개 시각, 월보 발행일·월말 대체 규칙, 연간 통계 2년 지연 가정을 구분한다. 미확인 부분을 원자료 완전 확보나 원 논문의 전체 재현으로 해석하지 않는다.',
        '- 시장 날씨를 산지 기상으로 대체해 완료 처리하지 않는다. 수입통계 월말+15일 가정은 실제 공표일 검증이 필요하다.',
        '- 기존 가뭄 표준화의 검증기간 참조 문제를 보정한 후속 실행은 06_market_external/report.md에 따로 기록한다.',
        '- arXiv 구현은 원문의 공개 수식과 아키텍처를 농산물에 적용한 독립 구현이다. 공개되지 않은 대규모 LLM 강화학습이나 모든 인용 방법을 재현했다고 주장하지 않는다.',
        '- PCA/t-SNE/UMAP은 기존 시장×품목 프로필 EDA의 보조 도구이며 예측 성능 근거로 사용하지 않는다.', '',
        '## 실행 명령', '', '`python scripts/run_m1_ordered.py`', '',
        '단계 선택: `--stages prepare core sensitivity supplements report`. 모든 출력은 model_results/m1_ordered에 분리 저장한다.', '']
    for filename,title,group in [('03_core_metrics','기본 피처 비교',['feature_set','model']),('04_sensitivity_metrics','민감도 비교',['horizon','spike','feature_set']),('05_supplement_metrics','보강 실험',['variant'])]:
        path=OUT/(filename+'.csv')
        if not path.exists():continue
        d=pd.read_csv(path);s=d.groupby(group)[['average_precision','precision','recall','f1','accuracy']].mean().reset_index()
        save(s,filename+'_summary')
        lines += ['', '## '+title, '', '| '+' | '.join(s.columns)+' |', '| '+' | '.join(['---']*len(s.columns))+' |']
        for _,r in s.iterrows():lines.append('| '+' | '.join(f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v) for v in r)+' |')
    lines += ['', '## EDA에서 얻은 결론', '',
        '- 전국가격의 +7관측은 달력일 중앙값 8일, 최대 11일. 시장별 자료에는 수개월 이상 벌어진 희소한 조합이 있다.',
        '- 분기별 사건 비율의 차이가 커서 단일 분기 검증만으로 모든 품목의 임계값을 추정하기 어렵다.',
        '- 02_quarter_event_rates.csv는 기준일이 속한 분기의 전체 라벨과 분기 말까지 정답을 확인할 수 있는 라벨을 구분한다.',
        '- 시장 평균가격과 전국 물량가중 가격은 서로 다른 통계량이다. 전국 목표에는 물량가중 가격을 사용한다.',
        '- 저거래일은 품질 점검 대상으로 표시하되, 단지 급등이라는 이유만으로 삭제하지 않는다.',
        '- 전 기간의 월별 중앙값은 기술적 계절성이다. 2.5년 자료로 장기 계절성을 확정하지 않는다.',
        '- 기본 피처를 늘렸다고 성능이 일관되게 좋아지지는 않았다. 같은 품목·모델의 paired 차이를 먼저 해석한다.', '']
    (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    p=argparse.ArgumentParser();p.add_argument('--stages',nargs='+',choices=['prepare','core','sensitivity','supplements','report'],default=['prepare','core','sensitivity','supplements','report'])
    args=p.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    clean,n=prepare()
    source=ROOT/'data/processed/target_items_daily_market.csv'
    manifest=dict(input=str(source),input_bytes=source.stat().st_size,input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        python=platform.python_version(),packages={p:importlib.metadata.version(p) for p in ['pandas','numpy','scikit-learn','matplotlib','holidays']},
        seed=nat.RANDOM_SEED,stages=args.stages)
    (OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    for stage in args.stages:
        print('STAGE',stage,flush=True)
        if stage=='prepare':eda(clean,n)
        elif stage=='core':core(n)
        elif stage=='sensitivity':sensitivity(n)
        elif stage=='supplements':supplements(n)
        elif stage=='report':report()
    report()

if __name__=='__main__':main()


