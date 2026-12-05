"""Check every factorial cell and render the common-sample ablation curves."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate_exact7_factorial import ARMS, DATE, KEYS, MODELS, OUT, STARTS


def paired_intervals():
    """Resample shared nonoverlapping 28-day blocks, keeping same-day crops together."""
    forecasts = {}
    reference = None
    for model in MODELS:
        for period in STARTS:
            for arm in ARMS:
                frame = pd.read_csv(OUT/model/period/arm/"predictions.csv", parse_dates=[DATE,"resolved_at"])
                frame = frame.sort_values(KEYS, ignore_index=True)
                sample = frame[[*KEYS,"origin_price","actual_price","spike_label"]]
                if reference is None:
                    reference = sample
                else:
                    pd.testing.assert_frame_equal(sample, reference, check_exact=False, atol=1e-8, rtol=0)
                forecasts[(model,period,arm)] = frame.forecast.to_numpy()
    block = ((reference[DATE] - reference[DATE].min()).dt.days // 28).to_numpy()
    rng = np.random.default_rng(20261205)
    size = int(block.max()) + 1
    block_weights = rng.multinomial(size, np.full(size, 1/size), size=2000)
    weights = block_weights[:, block].astype(float)
    positive = reference.spike_label.to_numpy()
    pos_counts = weights @ positive
    valid = pos_counts > 0
    weights, pos_counts = weights[valid], pos_counts[valid]
    stats = {}
    for key, estimate in forecasts.items():
        abs_error = np.abs(estimate - reference.actual_price.to_numpy())
        mae = (weights @ abs_error) / weights.sum(axis=1)
        rank_score = estimate / reference.origin_price.to_numpy() - 1
        order = np.argsort(-rank_score, kind="stable")
        end_groups = np.flatnonzero(np.r_[rank_score[order][1:] != rank_score[order][:-1], True])
        chosen = weights[:,order]
        tp = (chosen * positive[order]).cumsum(axis=1)[:,end_groups]
        n = chosen.cumsum(axis=1)[:,end_groups]
        precision = np.divide(tp,n,out=np.zeros_like(tp),where=n>0)
        ap = (precision * np.diff(tp,prepend=0,axis=1)).sum(axis=1) / pos_counts
        stats[key] = {"mae":mae,"ap":ap}
    output = []
    for model in MODELS:
        pairs = [((model,"long",arm),(model,"short",arm),"long_minus_short",arm) for arm in ARMS]
        pairs += [((model,period,arm),(model,period,"base"),f"{period}_minus_base",arm)
                  for period in STARTS for arm in ARMS if arm != "base"]
        if model != "arima":
            pairs += [((model,period,arm),("arima",period,arm),f"{period}_minus_arima",arm)
                      for period in STARTS for arm in ARMS]
        for candidate,base,comparison,arm in pairs:
            for metric in ("mae","ap"):
                lower,upper = np.quantile(stats[candidate][metric]-stats[base][metric],[.025,.975])
                output.append((model,comparison,arm,metric,lower,upper))
    pd.DataFrame(output,columns=["model","contrast","arm","metric","lower_95","upper_95"]).to_csv(
        OUT/"paired_28day_intervals.csv",index=False,encoding="utf-8-sig")

def main():
    tables=[]
    for model in MODELS:
        for period in STARTS:
            for arm in ARMS:
                folder=OUT/model/period/arm
                path=folder/"metrics.csv"
                if not path.exists():
                    raise FileNotFoundError(path)
                m=pd.read_csv(path)
                assert len(m)==5
                overall=m.loc[m.item.eq("전체")].iloc[0]
                assert (overall.n,overall.actual_spikes,overall.episodes)==(1099,126,54)
                cuts=pd.read_csv(folder/"thresholds.csv")
                assert len(cuts)==4 and cuts.last_validation_label.str.startswith("2025").all()
                assert cuts.validation_false_positive_rate.le(.1).all()
                tables.append(m)
    data=pd.concat(tables,ignore_index=True)
    assert len(data)==280 and not data.duplicated(["model","period","arm","item"]).any()
    data.to_csv(OUT/"metrics_all.csv",index=False,encoding="utf-8-sig")
    all_rows=data.loc[data.item.eq("전체")].copy()
    all_rows.to_csv(OUT/"metrics_overall.csv",index=False,encoding="utf-8-sig")
    names={"arima":"ARIMA","sarima":"SARIMA","xgboost":"XGBoost","neuralprophet":"NeuralProphet",
           "fno":"FNO","qwen":"Qwen","timesfm3":"TimesFM-3 + fitted output layer"}
    order=list(ARMS)
    for field,label in [("mae","Price MAE (KRW/kg)"),("ap","Average precision")]:
        fig, axes=plt.subplots(2,4,figsize=(14,7.4),sharey=True,layout="constrained")
        ymin,ymax=all_rows[field].min(),all_rows[field].max()
        margin=(ymax-ymin)*.1
        for axis,model in zip(axes.flat,MODELS):
            for period,color,mark,title in [("short","#a65420","s","2022 start"),("long","#146b8b","o","2016 start")]:
                data_model=all_rows.loc[all_rows.model.eq(model)&all_rows.period.eq(period)].set_index("arm").loc[order]
                axis.plot(range(4),data_model[field],color=color,marker=mark,label=title,lw=2)
            axis.set_title(names[model],loc="left",fontsize=10)
            axis.set_xticks(range(4),["Base","Weather","Diff.","Both"])
            axis.set_ylim(ymin-margin,ymax+margin)
            axis.grid(axis="y",alpha=.23)
            axis.spines[["top","right"]].set_visible(False)
        for axis in axes[:,0]:
            axis.set_ylabel(label)
        axes.flat[-1].axis("off")
        handles,labels=axes.flat[0].get_legend_handles_labels()
        axes.flat[-1].legend(handles,labels,loc="center",frameon=False)
        fig.suptitle(f"{label} by training period and inputs | Fixed 2026 test sample",fontsize=15)
        fig.savefig(OUT/f"{field}_change.png",dpi=180)
        fig.savefig(OUT/f"{field}_change.pdf")
        plt.close(fig)
    rows=[]
    for model in MODELS:
        grid=all_rows.loc[all_rows.model.eq(model)].set_index(["period","arm"])
        for arm in order:
            for field in ("mae","ap","detected_episodes","fp"):
                rows.append((model,"long_minus_short",arm,field,grid.loc[("long",arm),field]-grid.loc[("short",arm),field]))
        for period in STARTS:
            for arm in order[1:]:
                for field in ("mae","ap","detected_episodes","fp"):
                    rows.append((model,f"{period}_minus_base",arm,field,grid.loc[(period,arm),field]-grid.loc[(period,"base"),field]))
    pd.DataFrame(rows,columns=["model","contrast","arm","metric","difference"]).to_csv(
        OUT/"changes.csv",index=False,encoding="utf-8-sig")
    factorial = []
    for model in MODELS:
        grid = all_rows.loc[all_rows.model.eq(model)].set_index(["period","arm"])
        for period in STARTS:
            for metric in ("mae","ap","detected_episodes","fp"):
                basic, weather, diff, both = (grid.loc[(period,arm),metric] for arm in ARMS)
                factorial.append((model,period,metric,weather-basic,diff-basic,both-weather,both-diff,
                                  both-weather-diff+basic))
    pd.DataFrame(factorial, columns=["model","period","metric","weather_without_diff","diff_without_weather",
                                    "diff_with_weather","weather_with_diff","interaction"]).to_csv(
        OUT/"factorial_effects.csv",index=False,encoding="utf-8-sig")
    paired_intervals()
    print(all_rows[["model","period","arm","mae","ap","detected_episodes","fp"]].to_string(index=False))


if __name__=="__main__":
    main()
