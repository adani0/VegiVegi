import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

parser=argparse.ArgumentParser()
parser.add_argument("directory",type=Path)
out=parser.parse_args().directory
data=pd.read_csv(out/"metrics_overall.csv")
names={"mae":"Price MAE","rmse":"Price RMSE","ap":"AP","roc_auc":"ROC-AUC",
       "f1":"F1","recall":"Recall","precision":"Precision","accuracy":"Accuracy",
       "detected_episodes":"Detected episodes","fp":"False alerts"}
variants={"weather":"Weather","diff":"Price differences","both":"Weather + differences"}
periods={"short":"Short training period (2022 start)","long":"Long training period (2016 start)"}
records=[]
for period in periods:
    by=data.loc[data.period.eq(period)].set_index(["arm","model"])
    for arm in variants:
        for metric in names:
            delta=by.loc[arm,metric]-by.loc["base",metric]
            oriented=-delta if metric in {"mae","rmse","fp"} else delta
            records.append(dict(period=period,arm=arm,metric=metric,improved=int(oriented.gt(1e-10).sum()),
                                worsened=int(oriented.lt(-1e-10).sum()),unchanged=int(oriented.abs().le(1e-10).sum()),
                                mean_change=delta.mean()))
counts=pd.DataFrame(records)
assert (counts[["improved","worsened","unchanged"]].sum(axis=1)==7).all()
counts.to_csv(out/"input_addition_counts.csv",index=False,encoding="utf-8-sig")
fig=plt.figure(figsize=(12,9.6),layout="constrained")
fig.suptitle("Which input additions improved performance?",fontsize=19,fontweight="bold")
for subfig,(period,plabel) in zip(fig.subfigures(2,1),periods.items(),strict=True):
    subfig.suptitle(plabel,fontsize=13,fontweight="bold")
    axes=subfig.subplots(1,3,sharey=True)
    for i,(ax,(arm,title)) in enumerate(zip(axes,variants.items(),strict=True)):
        d=counts.loc[counts.period.eq(period)&counts.arm.eq(arm)].set_index("metric").loc[list(names)]
        y=np.arange(len(names))
        ax.barh(y,-d.worsened,color="#bd544c",height=.65)
        ax.barh(y,d.improved,color="#237c72",height=.65)
        ax.axvline(0,color="#3c4a55",lw=.8)
        for n,(better,worse) in enumerate(zip(d.improved,d.worsened,strict=True)):
            if better: ax.text(better-.18,n,str(better),ha="right",va="center",color="white",fontsize=9,fontweight="bold")
            if worse: ax.text(-worse+.18,n,str(worse),ha="left",va="center",color="white",fontsize=9,fontweight="bold")
        ax.set_title(title,fontsize=11,pad=7)
        ax.set_xlim(-7.2,7.2)
        ax.set_xticks([-6,-3,0,3,6],["6","3","0","3","6"])
        ax.set_yticks(y,list(names.values()))
        ax.tick_params(length=0,labelleft=(i==0))
        ax.spines[['top','right','left','bottom']].set_visible(False)
        ax.grid(axis="x",alpha=.13)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
fig.legend(handles=[Patch(color="#bd544c",label="Worsened"),Patch(color="#237c72",label="Improved")],
           loc="outside lower center",ncols=2,frameon=False,
           title="Models out of seven vs. price-only inputs within each period (ties omitted)")
for ext in ("png","pdf"):
    fig.savefig(out/f"input_addition_consistency.{ext}",dpi=180,bbox_inches="tight")
print(counts.to_string(index=False))

duration=[]
for metric in names:
    pair=data.pivot(index=["model","arm"],columns="period",values=metric)
    delta=pair.long-pair.short
    benefit=-delta if metric in {"mae","rmse","fp"} else delta
    duration.append((int(benefit.gt(1e-10).sum()),int(benefit.lt(-1e-10).sum())))
fig,ax=plt.subplots(figsize=(7.5,5.5),layout="constrained")
y=np.arange(len(names))
better,worse=np.array(duration).T
ax.barh(y,-worse,color="#bd544c",height=.65,label="Worsened")
ax.barh(y,better,color="#237c72",height=.65,label="Improved")
ax.axvline(0,color="#3c4a55",lw=.8)
for i,(nplus,nminus) in enumerate(duration):
    if nplus: ax.text(nplus-.45,i,str(nplus),ha="right",va="center",color="white",fontweight="bold")
    if nminus: ax.text(-nminus+.45,i,str(nminus),ha="left",va="center",color="white",fontweight="bold")
ax.set_title("Does longer training history help?",loc="left",fontsize=16,fontweight="bold")
ax.set_xlabel("28 matched model–input pairs, 2016 start vs. 2022 start (ties omitted)")
ax.set_yticks(y,list(names.values()))
ax.set_xticks([-24,-12,0,12,24],["24","12","0","12","24"])
ax.set_xlim(-28,28)
ax.invert_yaxis()
ax.spines[["top","right","left","bottom"]].set_visible(False)
ax.tick_params(length=0)
ax.grid(axis="x",alpha=.14)
ax.set_axisbelow(True)
fig.legend(loc="outside lower center",ncols=2,frameon=False)
for ext in ("png","pdf"):
    fig.savefig(out/f"period_extension_consistency.{ext}",dpi=180,bbox_inches="tight")
