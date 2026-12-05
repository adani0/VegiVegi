"""Publication figures for the paired input and history ablations."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
out = parser.parse_args().directory
data = pd.read_csv(out / "effect_direction_counts.csv")
routes = {
    "price": ("Price-then-spike", "#12658a", "o", -.16),
    "direct": ("Direct spike", "#ad4d25", "D", .16),
}
labels = {"mae": "Price MAE", "ap": "Average precision", "f1": "F1",
          "detected_episodes": "Detected episodes", "fp": "False alerts"}
periods = {"short": "Short history · 2022 start", "long": "Long history · 2016 start"}
arms = {"weather": "Weather", "diff": "Price differences", "both": "Weather + differences"}


def decorate(axis, fields, maximum, ticks, labelleft=True):
    axis.set_xlim(-.45, maximum + .95)
    axis.set_ylim(len(fields) - .5, -.5)
    axis.set_yticks(range(len(fields)), [labels[f] for f in fields])
    axis.set_xticks(ticks)
    axis.tick_params(axis="both", length=0, pad=5, labelleft=labelleft)
    axis.grid(axis="x", color="#e9edf0", linewidth=.8)
    axis.axvline(maximum / 2, ls="--", color="#858c91", lw=1)
    for spine in axis.spines.values():
        spine.set_visible(False)


def pair(axis, index, group, maximum, annotate):
    for method, (_, color, marker, offset) in routes.items():
        row = group.loc[group.method.eq(method)]
        if row.empty:
            continue
        n = int(row.improved.iloc[0])
        assert 0 <= n <= maximum and len(row) == 1
        y = index + (offset if len(group) > 1 else 0)
        axis.scatter(n, y, color=color, marker=marker, s=41, zorder=3)
        if annotate:
            axis.annotate(str(n), (n, y), xytext=(7,0), textcoords="offset points",
                          va="center", color=color, fontsize=8.5, fontweight="bold")


def legend(fig, title):
    items = [Line2D([],[], color=color, marker=marker, linestyle="None", label=name)
             for name,color,marker,_ in routes.values()]
    items.append(Line2D([],[], color="#858c91", linestyle="--", label="Half of comparisons"))
    fig.legend(handles=items, loc="outside lower center", ncols=3, title=title, frameon=False)


def save(fig, name):
    for ext in ("png","pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    common = list(labels)[1:]
    # MAE is defined only for the price forecast. Count its matched period contrasts separately.
    overall = pd.read_csv(out / "matched_metrics_overall.csv")
    longer = overall.loc[overall.period.eq("long")]
    assert len(longer) == 28
    prefix = data.loc[data.contrast.eq("long_vs_short")]
    period_counts = prefix.groupby(["metric","method"],as_index=False).improved.sum()
    period_counts = pd.concat([period_counts,pd.DataFrame([{
        "metric":"mae","method":"price","improved":int((longer.set_index(["model","arm"]).mae-overall.loc[overall.period.eq("short")].set_index(["model","arm"]).mae).lt(-1e-10).sum())
    }])],ignore_index=True)
    fields = list(labels)
    fig, ax = plt.subplots(figsize=(8.7,4.65),layout="constrained")
    fig.suptitle("Longer training history: improvement across model–input pairs",
                 fontsize=14,fontweight="bold")
    decorate(ax,fields,28,[0,7,14,21,28])
    for i,f in enumerate(fields):
        pair(ax,i,period_counts.loc[period_counts.metric.eq(f)],28,True)
    legend(fig,"Number improved out of 28 · 2016 vs. 2022 start with identical inputs")
    save(fig,"route_period_improvement")

    fig = plt.figure(figsize=(11.4,7.6),layout="constrained")
    fig.suptitle("Adding weather and price differences: improvement across models",
                 fontsize=15,fontweight="bold")
    source = data.loc[data.contrast.ne("long_vs_short")]
    price_mae = overall.pivot(index=["model","period"],columns="arm",values="mae")
    for group,(period,name) in zip(fig.subfigures(2,1),periods.items(),strict=True):
        group.suptitle(name,fontsize=12,fontweight="bold")
        for j,(ax,(arm,title)) in enumerate(zip(group.subplots(1,3,sharey=True),arms.items(),strict=True)):
            subset = source.loc[source.period.eq(period)&source.arm.eq(arm)].copy()
            values = price_mae.xs(period,level="period")
            maecount = int((values[arm]-values["base"]).lt(-1e-10).sum())
            subset=pd.concat([subset,pd.DataFrame([{"metric":"mae","method":"price","improved":maecount}])])
            ax.set_title(title,fontsize=10)
            decorate(ax,fields,7,range(8),j==0)
            for i,f in enumerate(fields):
                pair(ax,i,subset.loc[subset.metric.eq(f)],7,True)
    legend(fig,"Number improved out of 7 · compared with price-only inputs within the same period")
    save(fig,"route_input_improvement")
    print(period_counts.loc[period_counts.metric.isin(fields)].to_string(index=False))


if __name__ == "__main__":
    main()
