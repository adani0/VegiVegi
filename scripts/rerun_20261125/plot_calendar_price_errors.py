"""Plot measured 2026 cabbage forecasts alongside the point forecast errors."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.font_manager as fonts
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

from calendar_price_error_analysis import DATE, OUT

font=Path('/mnt/c/Windows/Fonts/malgun.ttf')
fonts.fontManager.addfont(font)
fonts.fontManager.addfont(font.with_name('malgunbd.ttf'))
plt.rcParams.update({'font.family':fonts.FontProperties(fname=font).get_name(),
                     'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})

data=pd.read_csv(OUT/'배추_evaluation.csv.gz',parse_dates=[DATE,'target_date'])
data=data.loc[data[DATE].dt.year.eq(2026)]
measured=data.loc[data.target_price_source.eq('observed')]
nontrade=data.loc[data.target_price_source.eq('interpolated')]
note = pd.read_csv(OUT/'selected_models.csv').set_index('item').loc['배추','model_pair']
names={'STL_Ridge':'STL–Ridge','FNO':'FNO','LightGBM':'LightGBM','Ridge':'Ridge','Persistence':'가격 유지'}
pair=' + '.join(names[item] for item in note.split('+'))

fig, (ax,error)=plt.subplots(2,1,figsize=(11.2,6.8),sharex=True,gridspec_kw={'height_ratios':[2.1,1.0]})
fig.subplots_adjust(top=.815,bottom=.12,left=.11,right=.97,hspace=.21)
blue='#185a94'
dark='#202b34'
orange='#a95116'
for panel in (ax,error):
    panel.grid(axis='y',color='#dde6ee',linewidth=.75)
    panel.set_axisbelow(True)
    panel.spines[['left','bottom']].set_color('#97a5ae')
    panel.tick_params(colors=dark)
    panel.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:,.0f}'))
ax.plot(data.target_date,data.selected_pair,color=blue,linewidth=1.55,label=f'예측  ·  {pair}')
ax.scatter(measured.target_date,measured.actual_trade_price,s=12,color=dark,linewidth=0,label='실제 거래가격')
ax.scatter(nontrade.target_date,nontrade.target_price,s=31,marker='D',facecolors='none',edgecolors=orange,
           linewidths=1.0,label='휴장일 보간 기준값')
ax.set_ylabel('가격 (원/kg)')
handles,labels=ax.get_legend_handles_labels()
fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.103,.867),ncol=3,frameon=False,handlelength=1.9)
error.axhline(0,color='#52616f',linewidth=1)
error.vlines(measured.target_date,0,measured.selected_pair_error,
             colors=measured.selected_pair_error.map(lambda x:blue if x>=0 else orange),linewidth=1.05,alpha=.85)
error.set_ylabel('예측 - 실제 (원/kg)')
error.set_xlabel('목표일')
error.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
error.xaxis.set_major_formatter(mdates.DateFormatter('%m월'))
fig.text(.11,.95,'배추 도매가격의 7달력일 후 예측',fontsize=18,fontweight='bold',ha='left',color=dark)
fig.text(.11,.895,'2026년 평가  ·  오차는 목표일에 실제 거래가 있었던 날짜만 표시',fontsize=11,color='#516575')
fig.savefig(OUT/'cabbage_forecast_vs_actual_2026.png',dpi=190,facecolor='white')
