"""Render exact-day data checks and chronological PCA for exploratory diagnosis."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import audit_exact7_data_design as audit


ITEMS=['배추','무','양파','대파']
COLORS=['#4b528a','#157a73','#be6041','#38668e']
DATE=audit.DATE


def set_font():
    fonts=[Path('/mnt/c/Windows/Fonts/malgun.ttf'),Path('C:/Windows/Fonts/malgun.ttf')]
    for path in fonts:
        if path.is_file():
            font_manager.fontManager.addfont(path)
            plt.rcParams['font.family']=font_manager.FontProperties(fname=path).get_name()
            plt.rcParams['axes.unicode_minus']=False
            return True
    return False


def figure(out, korean):
    quarter=pd.read_csv(out/'labels_by_quarter.csv')
    month=pd.read_csv(out/'labels_by_month.csv')
    rates=pd.read_csv(out/'target_definition_sensitivity.csv')
    labels=ITEMS if korean else ['Cabbage','Radish','Onion','Green onion']
    fig,axes=plt.subplots(2,2,figsize=(14,9),height_ratios=[1.25,1],layout='constrained')
    gs=axes[0,0].get_gridspec()
    axes[0,0].remove()
    axes[0,1].remove()
    a=fig.add_subplot(gs[0,:])
    for item,label,color in zip(ITEMS,labels,COLORS,strict=True):
        q=quarter[quarter.item.eq(item)]
        dates=pd.PeriodIndex(q.quarter,freq='Q').to_timestamp()
        a.plot(dates,q.spike_rate,color=color,marker='o',markersize=3,label=label)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.grid(axis='y',alpha=.2)
    a.legend(ncol=4,loc='upper left',frameon=False)
    a.set_title('정확히 7달력일 뒤 20% 급등 비율 · 품목별 분기 추이' if korean else 'Exact 7-calendar-day spikes ≥20% across quarters')
    a.set_ylabel('정답 확정일 중 급등 비율' if korean else 'Event share')
    a=axes[1,0]
    z=month.pivot(index='item',columns='month',values='spike_rate').loc[ITEMS]
    image=a.imshow(z,aspect='auto',cmap='Blues',vmin=0,vmax=max(.30,float(z.max().max())))
    a.set_yticks(range(len(ITEMS)),labels)
    a.set_xticks(range(12),[str(i) for i in range(1,13)])
    a.set_xlabel('기준일 월' if korean else 'Origin month')
    a.set_title('월별 급등 비율' if korean else 'Seasonality by crop')
    fig.colorbar(image,ax=a,shrink=.80,format=PercentFormatter(1))
    for i in range(4):
        for j in range(12):
            value=z.iat[i,j]
            a.text(j,i,f'{value:.0%}',ha='center',va='center',fontsize=8,
                   color='white' if value>.21 else '#152c43')
    a=axes[1,1]
    defs=[('return7','7달력일' if korean else '7 calendar days','#157a73'),
          ('return7_observations','7거래 관측' if korean else '7 observations','#7188a8'),
          ('return_max_5_9','5–9일 중 최대' if korean else 'Max over 5–9 days','#d09357')]
    x=np.arange(4)
    for i,(key,label,color) in enumerate(defs):
        s=rates[rates.definition.eq(key)&rates.threshold.eq(.20)].set_index('item')
        a.bar(x+(i-1)*.23,s.loc[ITEMS,'rate'],width=.21,color=color,label=label)
    a.set_title('정답 정의에 따른 급등 비율 · 같은 날짜' if korean else 'Matched-origin event rates by target')
    a.set_xticks(x,labels)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.grid(axis='y',alpha=.2)
    a.set_axisbelow(True)
    a.legend(frameon=False,fontsize=9)
    dest=out/'exact7_eda_overview.png'
    fig.savefig(dest,dpi=160,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def pca(out,korean):
    raw=pd.read_csv(out/'exact7_audited_panel.csv',parse_dates=[DATE])
    blocks=[]
    features=['r1','r3','r7','r14','lagged_volatility','prior_level_deviation','volume_ratio','q1','volume_ratio24','high_gap']
    for _,g in raw.groupby('item'):
        g=g.sort_values(DATE)
        p=np.log(g[audit.PRICE])
        q=np.log(g[audit.VOLUME])
        blocks.append(g[audit.KEYS+[audit.TARGET]].assign(
            r1=p.diff(),r3=p.diff(3),r7=p.diff(7),r14=p.diff(14),
            lagged_volatility=p.diff().shift(1).rolling(28).std(),
            prior_level_deviation=p-p.shift(1).rolling(28).median(),
            volume_ratio=q-q.shift(1).rolling(7).median(),q1=q.diff(),
            volume_ratio24=q-q.shift(1).rolling(24).median(),
            high_gap=p-p.shift(1).rolling(14).max()))
    state=pd.concat(blocks,ignore_index=True).dropna(subset=features+[audit.TARGET])
    training=state[(state[DATE]+audit.D7).lt('2026-07-01')]
    later=state[state[DATE].ge('2026-07-01')].copy()
    scale=StandardScaler().fit(training[features])
    model=PCA(n_components=2,svd_solver='full').fit(scale.transform(training[features]))
    later[['pc1','pc2']]=model.transform(scale.transform(later[features]))
    later.to_csv(out/'pca_coordinates_2026h2.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained',sharex=True,sharey=True)
    labels=ITEMS if korean else ['Cabbage','Radish','Onion','Green onion']
    for item,title,ax in zip(ITEMS,labels,axes.flat,strict=True):
        group=later[later.item.eq(item)]
        for value,color,label in [(0,'#8592a2','비급등' if korean else 'No spike'),(1,'#af452b','급등' if korean else 'Spike')]:
            sub=group[group[audit.TARGET].eq(value)]
            ax.scatter(sub.pc1,sub.pc2,c=color,s=19 if value else 12,alpha=.58,label=f'{label} ({len(sub)})',linewidths=0)
        ax.set_title(title)
        ax.legend(frameon=False,loc='upper right')
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
    ratio=sum(model.explained_variance_ratio_)
    title=f'가격·거래량 10변수의 PCA · 두 축 설명분산 {ratio:.1%}' if korean else f'Price/volume PCA · two components explain {ratio:.1%}'
    fig.suptitle(title,fontsize=15)
    fig.savefig(out/'pca_price_volume_2026h2.png',dpi=160,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    pd.DataFrame(dict(component=['PC1','PC2'],variance=model.explained_variance_ratio_)).to_csv(
        out/'pca_explained_variance.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(model.components_.T, index=pd.Index(features, name='feature'), columns=['pc1','pc2']).to_csv(
        out/'pca_loadings.csv',encoding='utf-8-sig')
    print('PCA:',len(training),'pre-July rows;',len(later),'H2 rows;',f'{ratio:.4f} variance',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    korean=set_font()
    figure(args.out,korean)
    pca(args.out,korean)


if __name__=='__main__':
    main()

