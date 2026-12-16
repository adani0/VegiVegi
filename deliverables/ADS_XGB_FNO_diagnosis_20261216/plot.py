"""Render the episode diagnostic from date-level hits. Windows uses Malgun Gothic."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
from pathlib import Path
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator
from matplotlib.patches import Patch
from matplotlib import font_manager as fm
root=Path(__file__).resolve().parent
font=next((s for s in ['Malgun Gothic','Noto Sans CJK KR','NanumGothic','UnDotum'] if s in {a.name for a in fm.fontManager.ttflist}),None)
if not font:raise RuntimeError('A Korean font is required')
plt.rcParams.update({'font.family':font,'font.size':11,'axes.unicode_minus':False})
a=pd.read_csv(root/'spike_date_ranks.csv')
a=a.loc[(a.item=='대파')&a.run_id.isin([453,455])].sort_values('경매일자')
navy='#172F46'; dark='#096D78'; pale='#B5C5D7'; ink='#41566A'
fig,ax=plt.subplots(2,2,figsize=(11.9,6.45),gridspec_kw={'width_ratios':[6,7]})
fig.subplots_adjust(left=.127,right=.975,bottom=.152,top=.723,hspace=.28,wspace=.105)
fig.text(.036,.94,'과거 자료를 추가한 뒤, 대파 급등을 포착한 날짜가 달라졌다',fontsize=18,weight='bold',color=navy,va='center')
fig.text(.036,.868,'세로축은 그날의 급등을 맞힌 조합 수입니다. 8이면 가격 경유와 직접 예측의 네 입력 구성이 모두 맞힌 날입니다.',color=ink,fontsize=11.4)
fig.legend(handles=[Patch(color=pale,label='짧은 이력  2022년부터'),Patch(color=dark,label='긴 이력  2016년부터')],frameon=False,ncol=2,loc='upper right',bbox_to_anchor=(.986,.844),handlelength=1.1,columnspacing=1.6,fontsize=10.5)
for i,(m,cap) in enumerate([('xgboost','XGBoost'),('fno','FNO')]):
    for j,r in enumerate([453,455]):
        axis=ax[i,j]; d=a[(a.model==m)&(a.run_id==r)]
        ticks=np.arange(len(d))
        if i==0:
            axis.text(.0,1.10,['4월 25일~5월 1일   |   6개 기준일','5월 15일~22일   |   7개 기준일'][j],transform=axis.transAxes,weight='bold',color=navy,fontsize=12.5)
        for step,(var,color) in enumerate([('short_hits',pale),('long_hits',dark)]):
            vals=d[var].values
            b=axis.bar(ticks+(.19 if step else -.19),vals,width=.35,color=color,zorder=3)
            axis.bar_label(b,labels=[str(int(v)) if v>0 else '' for v in vals],fontsize=10,padding=1.4,color=dark if step else ink)
        axis.set_xlim(-.56,len(d)-.44);axis.set_ylim(0,9.45)
        axis.set_yticks([0,2,4,6,8]);axis.set_xticks(ticks)
        axis.set_xticklabels(pd.to_datetime(d['경매일자']).dt.strftime('%m/%d') if i else ['']*len(d),fontsize=10.5)
        if not j:
            axis.text(-.115,.52,cap,ha='right',va='center',color=navy,fontsize=13,weight='bold',transform=axis.transAxes)
        else:axis.set_yticklabels([])
        axis.spines[['top','left','right']].set_visible(False);axis.spines['bottom'].set_color('#B2BECA')
        axis.tick_params(axis='both',length=0,pad=5,colors=ink)
        axis.yaxis.grid(True,color='#DDE4E9',linewidth=.85,zorder=0);axis.set_axisbelow(True)
fig.text(.036,.047,'2026년 예측 기준일  ·  정확히 7달력일 뒤 20% 이상 상승한 날만 표시  ·  품목별 상위 29건 선택  ·  막대가 없으면 0개',color=ink,fontsize=10.2)
fig.savefig(root/'green_onion_hits.png',dpi=155,facecolor='white')
