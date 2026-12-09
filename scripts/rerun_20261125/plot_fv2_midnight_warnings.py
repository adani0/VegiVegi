"""Plot matched and operational warnings for the main common-seed comparisons."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fonts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"model_results/fv2_midnight_report"
ARMS=(
    ("direct NeuralProphet initial seed","기존 NeuralProphet","Existing NeuralProphet"),
    ("selected_16_voter_guard","기존 적중일 보존 규칙","Rule preserving existing hit dates"),
    ("F1","품목별 모형 선택","Crop-specific model selection"),
    ("seed_first__higher__raw_mean","규제 3개 평균","Three-penalty mean"),
    ("ridge_02__initial__weight_last15","마지막 15회 가중치 평균","Last 15 weight snapshots averaged"),
)


def main():
    operating=pd.read_csv(OUT/"operating_comparison.csv")
    budget=pd.read_csv(OUT/"equal116_comparison.csv")
    budget=budget.loc[budget.item.eq("전체")]
    desired=[family for family in ("Malgun Gothic","Noto Sans CJK KR","NanumGothic")
             if family in {entry.name for entry in fonts.fontManager.ttflist}]
    korean=bool(desired)
    if korean:
        plt.rcParams["font.family"]=desired[0]
    plt.rcParams.update({"font.size":10.5,"axes.spines.top":False,"axes.spines.right":False})
    positions=np.arange(len(ARMS))[::-1]
    labels=[arm[1 if korean else 2] for arm in ARMS]
    fig,axes=plt.subplots(1,2,figsize=(11,5.25),sharey=True,layout="constrained",gridspec_kw={"width_ratios":[1.26,1.]})
    fig.suptitle("같은 2026년 시험 표본에서의 급등 경보" if korean else
                 "Spike alerts on the same 2026 observations",fontsize=16,weight="bold")
    for ap,table,title,limits in (
        (axes[0],operating,"2025년에 정한 경보 기준" if korean else "Cutoff fixed in 2025",(0,200)),
        (axes[1],budget,"품목별 29건씩, 총 116건" if korean else "Same number of alerts, 116",(0,125)),
    ):
        rows=table.drop_duplicates("candidate").set_index("candidate").loc[[arm[0] for arm in ARMS]]
        tp,fp=rows.tp.to_numpy(),rows.fp.to_numpy()
        display=np.ones(len(ARMS),dtype=bool)
        if ap is axes[1]:
            display[1]=False
            ap.text(5,positions[1],"운영 경보에만 적용" if korean else "Applied to operational alerts",va="center",color="#666666")
        ap.barh(positions[display],tp[display],height=.52,color="#174A73",label="적중" if korean else "True alerts")
        ap.barh(positions[display],fp[display],left=tp[display],height=.52,color="#BBBBBB",
                label="오경보" if korean else "False alerts")
        for y,a,b in zip(positions[display],tp[display],fp[display],strict=True):
            ap.text(a/2,y,str(a),color="white",fontweight="bold",ha="center",va="center")
            ap.text(a+b/2,y,str(b),color="#181818",fontweight="bold",ha="center",va="center")
        ap.set(yticks=positions,yticklabels=labels,ylim=(-.66,len(ARMS)-.34),xlim=limits,title=title)
        ap.set_xlabel("경보 건수" if korean else "Number of alerts")
        ap.tick_params(axis="y",length=0,pad=7)
        ap.grid(axis="x",color="#DEDEDE",linewidth=.6)
        ap.set_axisbelow(True)
    axes[1].legend(frameon=False,ncols=2,loc="upper center",bbox_to_anchor=(.5,-.19))
    fig.savefig(OUT/"primary_warning_comparison.png",dpi=190,facecolor="white")


if __name__=="__main__":
    main()
