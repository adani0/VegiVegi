import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
directory = parser.parse_args().directory
data = pd.read_csv(directory / "base_period_metrics.csv")
data = data.loc[data.item.eq("전체")]
models = [
    ("arima","ARIMA","#222222","o","--"),
    ("sarima","SARIMA","#9b5122","s","--"),
    ("xgboost","XGBoost","#166d9a","^","-"),
    ("neuralprophet","NeuralProphet","#8a4b9d","D","-"),
    ("fno","FNO","#007a60","v","-"),
    ("qwen","Qwen","#b73045","P","-"),
    ("timesfm3","TimesFM-3","#796419","X","-"),
]
metrics = [
    ("mae","MAE (KRW/kg)","lower",False),("rmse","RMSE (KRW/kg)","lower",False),
    ("ap","Average precision","higher",False),("roc_auc","ROC-AUC","higher",False),
    ("f1","F1","higher",False),("recall","Recall","higher",True),
    ("precision","Precision","higher",True),("accuracy","Accuracy","higher",True),
    ("detected_episodes","Detected episodes (out of 54)","higher",False),
    ("fp","False alerts","lower",False),
]
fig,axes=plt.subplots(2,5,figsize=(16,7.5),layout="constrained")
fig.suptitle("Effect of a longer training period with the same price-only inputs", fontsize=18, fontweight="bold")
for ax,(key,title,direction,percent) in zip(axes.flat,metrics,strict=True):
    for model,name,color,marker,style in models:
        values=data.loc[data.model.eq(model)].set_index("period").loc[["short","long"],key]
        ax.plot([0,1],values,label=name,color=color,marker=marker,ls=style,lw=2,ms=6)
    ax.set_title(title + ("  ↓" if direction == "lower" else "  ↑"),loc="left",fontsize=10.5,fontweight="bold")
    ax.set_xlim(-.15,1.15)
    ax.set_xticks([0,1],["2022 start","2016 start"])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=key in {"detected_episodes","fp"}))
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.grid(axis="y",alpha=.23)
    ax.spines[["top","right"]].set_visible(False)
handles,labels=axes.flat[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="outside lower center",ncols=7,frameon=False,
           title="Same 2026 test set (1,099 rows); thresholds fixed using 2025 data")
for ext in ("png","pdf"):
    fig.savefig(directory / f"base_period_models_overlay.{ext}",dpi=180,bbox_inches="tight")
