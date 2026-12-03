"""Check prior-year alarm budgets and identify which cabbage episodes changed."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from cabbage_multiyear_paper_check import MODELS, DATE, KEYS, base
from window_anomaly_fixed_fpr import cutoff


def count_ranges(evaluated):
    """Keep whole positive episodes together at the date of their first positive origin."""
    intervals=[]
    for model in ['fno','lightgbm']:
        rng=np.random.default_rng(61)
        for period,rows in [('all',evaluated),('before_2026',evaluated[evaluated[DATE].dt.year.lt(2026)])]:
            observed=np.zeros(2)
            draws=np.zeros((9999,2))
            for _,g in rows.groupby(rows[DATE].dt.year):
                first=g[DATE].min()
                block=((g[DATE]-first).dt.days//14).to_numpy()
                units=np.zeros((block.max()+1,2))
                alerts=g[['alert_'+model+'_market','alert_'+model+'_weather']].astype(int)
                diff=alerts.iloc[:,1]-alerts.iloc[:,0]
                np.add.at(units[:,1],block,(diff*g.spike_label.eq(0)).to_numpy())
                for _,episode in g[g.spike_label.eq(1)].groupby('run_id'):
                    detected=alerts.loc[episode.index].max()
                    units[(episode[DATE].min()-first).days//14,0]+=detected.iloc[1]-detected.iloc[0]
                observed+=units.sum(axis=0)
                ix=rng.integers(len(units),size=(len(draws),len(units)))
                draws+=units[ix].sum(axis=1)
            for j,measure in enumerate(['detected_episodes','false_alerts']):
                low,high=np.quantile(draws[:,j],[.025,.975])
                intervals.append(dict(period=period,model=model,measure=measure,change=observed[j],low=low,high=high))
    return pd.DataFrame(intervals)


def run(out,gap):
    scores=pd.read_csv(out/'quarterly_scores.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    metrics,changes=[],[]
    for year in range(2022,2027):
        past=scores[scores[DATE].dt.year.eq(year-1)&scores.resolved_at.lt(pd.Timestamp(year,1,1))]
        negatives=past[past.spike_label.eq(0)]
        sample=scores[scores[DATE].dt.year.eq(year)].copy()
        for budget in [.05,.10,.15]:
            for model in MODELS:
                threshold,_=cutoff(negatives[model].to_numpy(),budget)
                sample['alert_'+model]=sample[model].ge(threshold)
                metrics.append(dict(year=year,budget=budget,**base.metric(sample,model,sample[model])))
            for model in ['fno','lightgbm']:
                hits=sample[sample.spike_label.eq(1)]
                event_ids=hits.run_id.unique()
                pair=pd.DataFrame(index=event_ids)
                for arm in ['market','weather']:
                    pair[arm]=hits[hits['alert_'+model+'_'+arm]].groupby('run_id')[DATE].min()
                changes.append(dict(year=year,budget=budget,model=model,n=len(pair),
                    gained=(pair.market.isna()&pair.weather.notna()).sum(),
                    lost=(pair.market.notna()&pair.weather.isna()).sum(),
                    earlier=pair.weather.lt(pair.market).sum(),later=pair.weather.gt(pair.market).sum(),
                    same=pair.weather.eq(pair.market).sum()))
    frame=pd.DataFrame(metrics)
    target=pd.read_csv(out/'annual_metrics.csv')
    ten=frame[frame.budget.eq(.10)].merge(target,on=['year','rule'],validate='one_to_one')
    for col in ['tp','fp','episodes']:
        assert (ten[col+'_x']==ten[col+'_y']).all()
    other=pd.read_csv(gap/'paired_predictions.csv',parse_dates=[DATE],float_precision='round_trip')
    a=other.merge(scores[KEYS+['simple_lr']],on=KEYS,validate='one_to_one')
    assert len(a)==len(other) and np.allclose(a.simple_lr,a.with_high,atol=1e-8,rtol=0)
    frame.to_csv(out/'threshold_sensitivity.csv',index=False)
    pd.DataFrame(changes).to_csv(out/'paired_episode_changes.csv',index=False)
    evaluated=pd.read_csv(out/'evaluation_predictions.csv',parse_dates=[DATE])
    count_ranges(evaluated).to_csv(out/'paired_count_ranges.csv',index=False)
    fig, axes=plt.subplots(1,2,figsize=(8.5,3.4),layout='constrained')
    for ax,col,title in zip(axes,['episodes','fp'],['Change in episodes detected','Change in false alerts']):
        for model,name,color,shift in [('fno','FNO','#1d5379',-.17),('lightgbm','LightGBM','#b56431',.17)]:
            pair=target.pivot(index='year',columns='rule',values=col)
            delta=pair[model+'_weather']-pair[model+'_market']
            ax.bar(delta.index+shift,delta,width=.32,color=color,label=name)
        ax.axhline(0,color='#444',linewidth=.8)
        ax.set_xticks(sorted(target.year.unique()))
        ax.set_title(title,fontsize=11)
        ax.spines[['right','top']].set_visible(False)
    axes[0].set_ylabel('Weather added minus market only')
    axes[1].legend(frameon=False)
    fig.savefig(out/'weather_change_by_year.pdf')
    fig.savefig(out/'weather_change_by_year.png',dpi=220)
    plt.close(fig)
    print(frame.groupby(['budget','rule'])[['tp','fp','episodes']].sum().to_string())
    print(target.groupby('rule').agg({'n':'sum','actual_days':'sum','actual_episodes':'sum','tp':'sum','fp':'sum','episodes':'sum','ap':'mean'}).to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('gap',type=Path)
    a=p.parse_args()
    run(a.out,a.gap)
