import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

parser=argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
out=parser.parse_args().directory
models={"arima":"ARIMA","sarima":"SARIMA","xgboost":"XGBoost","neuralprophet":"NeuralProphet",
        "fno":"FNO","qwen":"Qwen","timesfm3":"TimesFM-3"}
columns={"mae":"MAE\n(KRW/kg)","rmse":"RMSE\n(KRW/kg)","ap":"AP","roc_auc":"ROC-AUC","f1":"F1",
         "recall":"Recall","precision":"Precision","accuracy":"Accuracy",
         "detected_episodes":"Detected\nepisodes","fp":"False\nalerts"}
metrics=pd.read_csv(out/"metrics_overall.csv")
paired=metrics.pivot(index=["model","arm"],columns="period",values=list(columns))
change=paired.xs("long",level="period",axis=1)-paired.xs("short",level="period",axis=1)
raw=change.reset_index().melt(id_vars=["model","arm"],var_name="metric",value_name="difference")
order=list(models)
keys=list(columns)
lower={"mae","rmse","fp"}
percent={"recall","precision","accuracy"}
counts=raw.assign(improved=np.where(raw.metric.isin(lower),raw.difference.lt(-1e-10),raw.difference.gt(1e-10)))
base=raw.loc[raw.arm.eq("base")].pivot(index="model",columns="metric",values="difference").loc[order,keys]
sign=np.sign(base.where(base.abs().gt(1e-10),0)).to_numpy()
sign[:, [key in lower for key in keys]] *= -1
wide=counts.groupby(["model","metric"]).improved.sum().unstack().loc[order,keys]
fig,axes=plt.subplots(2,1,figsize=(12,8.3),layout="constrained")
fig.suptitle("Does more training history improve the models consistently?",fontsize=19,fontweight="bold")
def axes_style(ax):
    ax.set_xticks(range(len(keys)),columns.values())
    ax.set_yticks(range(len(order)),models.values())
    ax.tick_params(length=0,pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-.5,len(keys)),minor=True)
    ax.set_yticks(np.arange(-.5,len(order)),minor=True)
    ax.grid(which="minor",color="white",linewidth=2)
    ax.tick_params(which="minor",bottom=False,left=False)
ax=axes[0]
colors=["#f7c6bb","#f1f0eb","#b6dfd1"]
ax.imshow(sign,cmap=ListedColormap(colors),norm=BoundaryNorm([-1.5,-.5,.5,1.5],3),aspect="auto")
axes_style(ax)
ax.set_title("A. Price-only inputs   |   2016 start minus 2022 start",loc="left",fontsize=13,pad=9,fontweight="bold")
for i,model in enumerate(order):
    for j,key in enumerate(keys):
        value=base.loc[model,key]
        label=(f"{value:+.0f}" if key in {"fp","detected_episodes"} else
               f"{value*100:+.1f} pp" if key in percent else
               f"{value:+.2f}" if key in {"mae","rmse"} else f"{value:+.4f}")
        ax.text(j,i,label if abs(value)>1e-10 else "0",ha="center",va="center",fontsize=9)
ax.legend(handles=[Patch(color=colors[2],label="Improved"),Patch(color=colors[0],label="Worsened"),
                   Patch(color=colors[1],label="Unchanged")],loc="upper center",
          bbox_to_anchor=(.5,-.16),ncols=3,frameon=False)
bx=axes[1]
cmap=ListedColormap(["#f7c6bb","#f9e0c5","#f4efdb","#d7ebe2","#84c6b0"])
bx.imshow(wide,cmap=cmap,norm=BoundaryNorm(np.arange(-.5,5),5),aspect="auto")
axes_style(bx)
bx.set_title("B. All four input sets   |   Number that improved with a 2016 start",loc="left",fontsize=13,pad=9,fontweight="bold")
for i,model in enumerate(order):
    for j,key in enumerate(keys):
        number=wide.loc[model,key]
        bx.text(j,i,f"{number}/4",ha="center",va="center",fontsize=9,fontweight="bold" if number in (0,4) else "normal")
for ext in ("png","pdf"):
    fig.savefig(out/f"training_history_consistency.{ext}",dpi=180,bbox_inches="tight")
