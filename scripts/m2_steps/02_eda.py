"""Step 02: descriptive diagnostics, before persisting preprocessing decisions."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from workflow_common import ROOT,stage_dir,write_csv,write_json,write_text,copy_artifact

ITEMS=['배추','무','양파','대파']
EN=dict(zip(ITEMS,['Cabbage','Radish','Onion','Green onion']))

def main(argv=None):
    out=stage_dir('02_eda')
    raw=pd.read_csv(ROOT/'data/processed/target_items_daily_market.csv',parse_dates=['경매일자'])
    valid=raw[(raw['거래물량_kg']>0)&(raw['거래금액_원']>0)].copy()
    valid['가격_원kg']=valid['거래금액_원']/valid['거래물량_kg']
    n=valid.groupby(['품목명','경매일자'],as_index=False).agg(
        volume=('거래물량_kg','sum'),amount=('거래금액_원','sum'),markets=('도매시장코드','nunique'),
        equal_market_price=('가격_원kg','mean'))
    n['price']=n.amount/n.volume;n=n.sort_values(['품목명','경매일자'])
    n['equal_minus_weighted_pct']=(n.equal_market_price/n.price-1)*100
    # This price-valid view is for diagnostics only. The original panel stays
    # unchanged; step03 decides and persists the formal cleaned dataset.
    write_csv(out/'national_daily_for_eda.csv',n)
    quality=pd.DataFrame([dict(raw_panel_rows=len(raw),price_valid_view_rows=len(valid),
        unavailable_for_price_plots=len(raw)-len(valid),raw_panel_modified=False)])
    write_csv(out/'eda_view_counts.csv',quality)
    summary=n.groupby('품목명').agg(observed_dates=('경매일자','nunique'),price_median=('price','median'),
        price_q25=('price',lambda s:s.quantile(.25)),price_q75=('price',lambda s:s.quantile(.75)),
        median_volume=('volume','median'),low_market_dates=('markets',lambda s:int((s<20).sum())),
        largest_equal_weight_gap_pct=('equal_minus_weighted_pct',lambda s:s.abs().max())).reset_index()
    write_csv(out/'price_volume_summary.csv',summary)
    events=[];quarters=[];spans=[];market_spans=[];correlations=[]
    for item,g in n.groupby('품목명'):
        g=g.sort_values('경매일자').copy()
        correlations.append(dict(item=item,price_volume_return_corr=g.price.pct_change(fill_method=None).corr(g.volume.pct_change(fill_method=None))))
        for horizon in [3,7,14]:
            future=g.price.shift(-horizon);future_date=g['경매일자'].shift(-horizon)
            days=(future_date-g['경매일자']).dt.days.dropna()
            spans.append(dict(item=item,horizon_observations=horizon,n=len(days),min_calendar_days=days.min(),
                median_calendar_days=days.median(),p95_calendar_days=days.quantile(.95),max_calendar_days=days.max()))
            for cutoff in [.10,.15,.20]:
                labelled=future.notna();y=future/g.price-1>=cutoff
                events.append(dict(item=item,horizon_observations=horizon,spike_threshold=cutoff,
                    labelled_n=int(labelled.sum()),positive=int((y&labelled).sum()),unlabelled_tail=int((~labelled).sum()),
                    event_rate=float(y[labelled].mean())))
                if horizon==7 and cutoff==.20:
                    q=g['경매일자'].dt.to_period('Q')
                    for period in q.unique():
                        belongs=q==period;complete=belongs&labelled&(future_date<=period.end_time)
                        quarters.append(dict(item=item,quarter=str(period),origin_n=int((belongs&labelled).sum()),
                            origin_positive=int((belongs&labelled&y).sum()),completed_n=int(complete.sum()),
                            completed_positive=int((complete&y).sum()),completed_event_rate=float(y[complete].mean()) if complete.any() else np.nan))
    for (item,code),g in valid.groupby(['품목명','도매시장코드']):
        g=g.sort_values('경매일자');days=(g['경매일자'].shift(-7)-g['경매일자']).dt.days.dropna()
        if len(days):market_spans.append(dict(item=item,market_code=code,labelled_n=len(days),
            median_calendar_days=days.median(),max_calendar_days=days.max(),over14_days=int(days.gt(14).sum())))
    event=pd.DataFrame(events);quarter=pd.DataFrame(quarters)
    write_csv(out/'event_rates_m1_grid.csv',event);write_csv(out/'quarter_event_availability.csv',quarter)
    write_csv(out/'national_horizon_calendar_gaps.csv',pd.DataFrame(spans))
    write_csv(out/'market_horizon_calendar_gaps.csv',pd.DataFrame(market_spans))
    write_csv(out/'price_volume_correlations.csv',pd.DataFrame(correlations))
    monthly=n.assign(month=n['경매일자'].dt.month).groupby(['품목명','month']).agg(
        price_median=('price','median'),volume_median=('volume','median'),n=('price','size')).reset_index()
    write_csv(out/'monthly_descriptive_summary.csv',monthly)
    shares=valid.merge(n[['품목명','경매일자','volume']],on=['품목명','경매일자'])
    shares['share']=shares['거래물량_kg']/shares.volume
    weight=shares.groupby(['품목명','경매일자']).agg(max_market_share=('share','max'),volume_hhi=('share',lambda s:(s*s).sum())).reset_index()
    write_csv(out/'market_volume_influence.csv',n.merge(weight,on=['품목명','경매일자']))
    fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    for ax,item in zip(axes.flat,ITEMS):
        g=n[n['품목명']==item]
        ax.plot(g['경매일자'],g.price,label='Volume-weighted',lw=1)
        ax.plot(g['경매일자'],g.equal_market_price,label='Equal market mean',lw=.8,alpha=.7)
        ax.set(title=EN[item],ylabel='KRW/kg (log scale)',yscale='log')
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3,maxticks=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.tick_params(axis='x',labelsize=8,rotation=15);ax.legend(fontsize=7)
    fig.suptitle('Market aggregation changes the national price series')
    fig.savefig(out/'national_aggregation_comparison.png',dpi=160);plt.close(fig)
    selected=event[(event.horizon_observations==7)&event.spike_threshold.eq(.20)].set_index('item').reindex(ITEMS)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');bars=ax.bar([EN[i] for i in ITEMS],selected.event_rate*100)
    for bar,r in zip(bars,selected.itertuples()):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.3,f'{r.positive}/{r.labelled_n}',ha='center',fontsize=9)
    ax.set(ylabel='Event rate (%)',title='Exact +7 observations / +20% event frequency');ax.set_ylim(0,max(selected.event_rate*100)*1.2)
    fig.savefig(out/'event_frequency_7obs20pct.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    q_order=sorted(quarter.quarter.unique());x=np.arange(len(q_order))
    for idx,item in enumerate(ITEMS):
        g=quarter[quarter.item==item].set_index('quarter').reindex(q_order)
        ax.bar(x+(idx-1.5)*.19,g.completed_positive,width=.19,label=EN[item])
    ax.set_xticks(x,q_order,rotation=25);ax.set(ylabel='Positive origin rows',title='Events with outcomes available by each quarter end');ax.legend(fontsize=8)
    ax.set_ylim(0,quarter.completed_positive.max()*1.25)
    fig.savefig(out/'quarter_completed_event_counts.png',dpi=160);plt.close(fig)
    dim=ROOT/'model_results/m2_dimension_reduction'
    files=['dimension_reduction_report.md','pca_variance.csv','pca_loadings.csv','cluster_selection.csv',
        'cluster_profiles.csv','pca_market_item.png','tsne_market_item.png','umap_market_item.png',
        'alternatives/alternative_cluster_scores.csv','alternatives/alternative_clustering_report.md']
    inventory=[copy_artifact(dim/f,out/'auxiliary_legacy_eda'/f) for f in files]
    write_json(out/'auxiliary_eda_inventory.json',dict(artifacts=inventory,
        status='Existing descriptive EDA, not rerun by this stage',
        caveat='Old whole-period market-item profiles contain spike-rate and sparse-market row-shift returns plus earlier weather standardization. They are descriptive historical artifacts, never modeling inputs or evidence of event forecasting performance. Interpret cluster sensitivity alternatives together.'))
    # Share measured findings alongside plots. Each statement points back to
    # the table from which its values were computed; no model conclusion is
    # inferred from the descriptive results.
    span7=pd.DataFrame(spans).query('horizon_observations == 7').set_index('item').reindex(ITEMS)
    q4=quarter[quarter.quarter.eq('2025Q4')].set_index('item').reindex(ITEMS)
    indexed_summary=summary.set_index('품목명').reindex(ITEMS)
    calendar_result='; '.join(f'{item}: 중앙값 {r.median_calendar_days:.0f}일, 최대 {r.max_calendar_days:.0f}일' for item,r in span7.iterrows())
    quarter_result='; '.join(f'{item}: {int(r.completed_positive)}/{int(r.completed_n)}행' for item,r in q4.iterrows())
    prevalence_result='; '.join(f'{item}: {int(r.positive)}/{int(r.labelled_n)}행 ({r.event_rate*100:.1f}%)' for item,r in selected.iterrows())
    low_market_result='; '.join(f'{item}: {int(r.low_market_dates)}/{int(r.observed_dates)}일' for item,r in indexed_summary.iterrows())
    gaps=[]
    for item in ITEMS:
        g=n[n['품목명']==item]
        largest=g.loc[g.equal_minus_weighted_pct.abs().idxmax()]
        gaps.append(f'{item}: 차이 절댓값 중앙값 {g.equal_minus_weighted_pct.abs().median():.1f}%, 최대 {abs(largest.equal_minus_weighted_pct):.1f}% ({largest["경매일자"].date()}, 참여 {int(largest.markets)}개 시장)')
    gap_result='; '.join(gaps)
    market_gap=pd.DataFrame(market_spans)
    market_result=f'시장×품목별 +7관측의 최대 달력 간격 {market_gap.max_calendar_days.max():.0f}일; 14일 초과인 기준일 {int(market_gap.over14_days.sum()):,}행'
    findings=[
        dict(question='다음 7번째 관측은 달력으로 며칠 뒤인가?',measured_result=calendar_result,
            implication='7관측과 7달력일을 구분해 문제를 정의한다.',evidence_file='national_horizon_calendar_gaps.csv'),
        dict(question='2025Q4 검증 분기 안에서 정답까지 확정되는 급등은 충분한가?',measured_result=quarter_result,
            implication='양파는 해당 분기 확정 양성이 0건이다. 단일 분기만으로 경보 임계값을 최적화할 수 있는지 점검하고 이후 OOF 결과와 연결한다.',evidence_file='quarter_event_availability.csv'),
        dict(question='물량가중 가격과 시장별 단순 평균은 얼마나 다른가?',measured_result=gap_result,
            implication='차이는 (단순평균/물량가중가격-1)의 절댓값이다. 전국 타깃에 물량가중 집계를 사용하고 차이가 큰 날의 시장 수·거래량을 함께 점검한다. 차이만으로 행을 삭제하지 않는다.',evidence_file='market_volume_influence.csv'),
        dict(question='+7관측·+20% 급등의 품목별 빈도는 어떠한가?',measured_result=prevalence_result,
            implication='품목별 정답 분포가 다르므로 품목별 결과와 사건 수를 함께 보고한다. 관측행 기반 사건 수는 독립적인 충격의 수와 다르다.',evidence_file='event_rates_m1_grid.csv'),
        dict(question='참여 시장이 20개 미만인 날은 얼마나 있는가?',measured_result=low_market_result,
            implication='현재 기준은 품질 점검용 표시다. 제외 효과는 별도 민감도에서 비교하며 이 EDA 단계에서 자동 삭제하지 않는다.',evidence_file='price_volume_summary.csv'),
        dict(question='시장별로 행을 일곱 개 이동해도 같은 기간을 예측하는가?',measured_result=market_result,
            implication='희소 시장에서는 관측행 간격이 길어진다. 시장별 비교는 전국의 공통 타깃 날짜에 맞추는 후속 설계와 연결한다.',evidence_file='market_horizon_calendar_gaps.csv'),
    ]
    write_csv(out/'findings.csv',pd.DataFrame(findings))
    lines=['# 02 EDA','',
        'M1 질문에 맞춰 데이터의 가격·물량·관측 간격·사건 빈도를 먼저 확인한다. 이 단계는 정제 규칙 확정이나 모델 학습을 수행하지 않는다.','',
        f'- 입력 {len(raw):,}행 중 가격 계산이 가능한 {len(valid):,}행을 임시 EDA 뷰로 사용했다. 제외 대상은 아직 원본에서 삭제하지 않았다.',
        '- 전국가격은 금액 합계/물량 합계다. 시장별 단순 평균과 나란히 비교한다.',
        '- 3·7·14개 이후 관측 × 10·15·20% 사건 수를 확인했다. 정답이 없는 마지막 구간은 0으로 채우지 않는다.',
        '- quarter_event_availability.csv는 기준일이 속한 분기의 전체 사건과 분기 말까지 정답을 확인할 수 있는 사건을 구분한다.',
        '- national/market_horizon_calendar_gaps.csv에서 +7관측과 +7달력일이 다른지, 희소 시장의 간격이 얼마나 긴지 확인한다.',
        '- 시장 거래량 비중·HHI·최대 점유율과 단순/가중 가격 차이는 시장별 가중치를 고려해야 하는 근거다.',
        '- 전체 기간 월별 요약은 기술적 계절성이다. 시험기간을 보고 모델의 임계값·피처를 고르는 용도로 사용하지 않는다.',
        '- PCA·군집화·t-SNE·UMAP은 auxiliary_legacy_eda의 기존 결과를 보조 EDA로 연결했다. 기존 프로필의 전기간 급등비율·희소 시장 행 시차·이전 날씨 표준화가 포함되어 있으므로 예측 입력이나 성능 근거로 승격하지 않는다.',
        '- 군집의 시장 규모 민감도를 보려면 원본 결과와 alternatives/alternative_clustering_report.md를 함께 본다. 군집 모양만으로 시장 유형을 확정하지 않는다.','',
        '## 실제로 확인한 결과','',
        f'- **+7관측의 달력 간격:** {calendar_result}.',
        f'- **2025Q4 안에 정답이 확정되는 급등/전체 행:** {quarter_result}. 양파의 검증 양성이 0건이다.',
        f'- **단순평균과 물량가중가격 차이:** {gap_result}. 큰 차이가 오류라는 뜻은 아니며 시장 수·거래량을 함께 확인해야 한다.',
        f'- **+7관측·+20% 급등 빈도:** {prevalence_result}.',
        f'- **참여시장 20개 미만인 날:** {low_market_result}. 현재는 표시만 한다.',
        f'- **희소 시장의 관측 간격:** {market_result}.',
        '- 질문·실측 결과·다음 단계에 주는 의미·근거 표는 findings.csv에 함께 정리했다.','',
        '## 03단계로 넘길 판단','',
        '비양수 물량·금액은 정제 단계에서 처리하고, 저거래일은 우선 표시한다. 전국가격은 물량가중으로 구성하고, 희소 시장 비교에는 공통 타깃 달력이 필요하다. 단일 분기에 사건이 없는 품목은 이후 OOF 임계값 검토가 필요하다.','']
    write_text(out/'README.md','\n'.join(lines));print(f'02 EDA -> {out}',flush=True)

if __name__=='__main__':main()
