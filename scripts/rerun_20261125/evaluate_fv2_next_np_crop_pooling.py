"""Compare shared and crop-specific seasonal effects on the frozen exact-seven-day task."""

import json
import warnings
from itertools import product

from neuralprophet import NeuralProphet, set_log_level, set_random_seed
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch

from build_exact7_price_diff_panel import DIFF_COLUMNS, PRICE, load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_fv2_neuralprophet_fit_protocol import DATE, KEYS, LABELS, ROOT, model_rows
from evaluate_fv2_neuralprophet_retrain import BASE, PRICE_FIELDS
from evaluate_price_diffs_neuralprophet import BATCH_SIZE, LEARNING_RATE
import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_logit_path_mixture import SOURCE, annual as bce_annual
from evaluate_fv2_next_np_tail_objectives import validate


OUT = ROOT / "model_results/fv2_next_np_crop_pooling_v02"
PRIOR = "penalty_000_seed_first"
SCOPE = ("raw", "shape", "shape_peer")
SEASON = ("global", "local", "year_local_week_global")
SEED = 20261204
CONTROL = "separate_crops"
ITEMS = ("대파","무","배추","양파")
CODES = ("greenonion","radish","cabbage","onion")
ID_FIELDS = [f"product_{code}" for code in CODES]


def make_panel(panel, frame):
    result = frame.copy()
    for item, field in zip(ITEMS, ID_FIELDS, strict=True):
        result[field] = result.item.eq(item).astype(float)
    price = result[PRICE_FIELDS].to_numpy()
    own_trend = price[:, -1] - np.median(price, axis=1)
    diff_fields = []
    for lag in (1,3,5,7):
        key = f"logdiff_{lag}"
        result[key] = price[:, -1] - price[:, -1-lag]
        diff_fields.append(key)
    path_fields = [f"shape_{field}" for field in PRICE_FIELDS[:-1]]
    result[path_fields] = price[:, :-1] - price[:, -1, None]
    result["relative_price_level"] = own_trend
    result["recent_price_range"] = (price.max(axis=1)-price.min(axis=1)).clip(.001)
    result["target_over_recent_peak"] = np.log(1.2) + price[:, -1] - price.max(axis=1)
    own = path_fields + diff_fields + ["relative_price_level", "recent_price_range", "target_over_recent_peak"]
    cross = []
    by_day = result[[DATE]].copy().sort_values(DATE, kind="stable")
    for item, code in zip(ITEMS,CODES,strict=True):
        raw = panel.loc[panel.item.eq(item),[DATE,PRICE]].sort_values(DATE)
        logp = np.log(raw[PRICE])
        cols = [f"peer_{code}_{lag}" for lag in (1,3,7)]
        for lag, name in zip((1,3,7),cols,strict=True):
            raw[name] = logp.diff(lag)
        raw = raw.rename(columns={DATE:"peer_date"})
        aligned = pd.merge_asof(by_day, raw[["peer_date", *cols]], left_on=DATE, right_on="peer_date",
                                allow_exact_matches=False, tolerance=pd.Timedelta(days=14))
        aligned.index = by_day.index
        assert aligned.peer_date.dropna().lt(aligned.loc[aligned.peer_date.notna(),DATE]).all()
        result[cols] = aligned[cols].fillna(0.)
        cross.extend(cols)
    weather = [field for field in BASE if field not in PRICE_FIELDS+DIFF_COLUMNS]
    fields = {"raw":BASE + ID_FIELDS, "shape":own+weather+ID_FIELDS, "shape_peer":own+weather+ID_FIELDS+cross}
    return result, fields


def predict(known, rows, start, mode, control, fields):
    held = rows.sort_values(KEYS, ignore_index=True)
    if mode == CONTROL:
        return held[LABELS].merge(control[KEYS+[PRIOR]].rename(columns={PRIOR:"score"}),on=KEYS,
                                  how="left",validate="one_to_one")
    scope, season = mode.split("__")
    features = fields[scope]
    path = OUT / "scores" / mode / f"{start:%Y%m%d}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        saved = pd.read_csv(path,parse_dates=KEYS[1:],float_precision="round_trip")
        pd.testing.assert_frame_equal(saved[LABELS],held[LABELS],check_exact=False,rtol=1e-12,atol=1e-12)
        return saved
    train = known.loc[known.resolved_at.lt(start)].copy()
    assert train.resolved_at.max() < start <= held[DATE].min()
    # Global normalization keeps identity indicators meaningful across series.
    set_random_seed(SEED)
    model = NeuralProphet(
        growth="off", yearly_seasonality=6, weekly_seasonality=3, daily_seasonality=False,
        season_global_local=season if season != "year_local_week_global" else "global",
        yearly_seasonality_glocal_mode="local" if season != "global" else "global",
        weekly_seasonality_glocal_mode="local" if season == "local" else "global",
        future_regressors_model="shared_neural_nets",
        future_regressors_d_hidden=16, future_regressors_num_hidden_layers=2, n_lags=0,
        n_forecasts=1, normalize="off", global_normalization=True, loss_func=torch.nn.BCEWithLogitsLoss,
        newer_samples_weight=1.0, learning_rate=LEARNING_RATE, epochs=30, batch_size=BATCH_SIZE,
        collect_metrics=False, impute_missing=False, accelerator="cpu",
        trainer_config={"enable_model_summary":False,"enable_progress_bar":False,"logger":False},
    )
    seasonality = model.config_seasonality.periods
    assert seasonality["yearly"].global_local == ("global" if season == "global" else "local")
    assert seasonality["weekly"].global_local == ("local" if season == "local" else "global")
    for field in features:
        model.add_future_regressor(field, normalize="off" if field in ID_FIELDS else "standardize")
    fit_data=train[["item",DATE,"spike_label",*features]].rename(columns={"item":"ID",DATE:"ds","spike_label":"y"})
    fit_data["y"] = fit_data.y.astype(float)
    target=held[["item",DATE,*features]].rename(columns={"item":"ID",DATE:"ds"}).assign(y=0.)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"neuralprophet\.")
        warnings.filterwarnings("ignore", message=r"You called .* but have no logger configured\.")
        warnings.filterwarnings("ignore", message=r"Trying to infer the .* from an ambiguous collection\.")
        model.fit(fit_data, freq="D", minimal=True, progress=None, checkpointing=False, num_workers=0)
        output=model.predict(target,decompose=False,auto_extend=False).set_index(["ID","ds"])
    assert len(output)==len(target) and output.index.is_unique
    z=output.yhat1.reindex(pd.MultiIndex.from_frame(target[["ID","ds"]])).to_numpy(float)
    assert np.isfinite(z).all()
    result=held[LABELS].assign(score=expit(z))
    result.to_csv(path,index=False,encoding="utf-8-sig")
    print(f"{mode} {start:%Y-%m-%d}",flush=True)
    return result


@threadpool_limits.wrap(limits=2)
def main():
    torch.set_num_threads(2)
    set_log_level("ERROR")
    OUT.mkdir(exist_ok=True)
    common.OUT = OUT
    panel, manifest = load_diff_panel()
    known, query = model_rows(panel,cohorts())
    known, fields = make_panel(panel,known)
    query, _ = make_panel(panel,query)
    valid = query.loc[query.split.eq("validation")]
    assert (len(valid),int(valid.spike_label.sum())) == (1191,133)
    previous = bce_annual()
    rolling = pd.read_csv(SOURCE/"validation_rolling_scores.csv",parse_dates=KEYS[1:])
    protocol = dict(
        panel_sha256=manifest["sha256"], seed=SEED, scopes=fields, seasonal_modes=SEASON,
        test="same fixed fv2 four crops and observed +7 days, +20 percent",
        peer="latest return from strictly earlier observed trade; maximum 14 calendar days lag; missing 0",
        fit="common four-crop MLP with crop indicators and global normalization, 30 epochs as per-crop control",
        validation="Q2–Q4 2025 expanding fitting; max AP and max F1 at no additional FP vs local control",
        reference="https://arxiv.org/abs/2008.00444",
    )
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    annual, board = {}, []
    for name in (CONTROL, *["__".join(p) for p in product(SCOPE,SEASON)]):
        annual[name]=predict(known,valid,common.FOLDS[0],name,previous,fields)
        qpart=[predict(known,valid.loc[valid[DATE].ge(a)&valid[DATE].lt(b)],a,name,rolling,fields)
               for a,b in zip(common.FOLDS[1:-1],common.FOLDS[2:],strict=True)]
        board.append(dict(model=name,**validate(annual[name],qpart,"score")))
        pd.DataFrame(board).to_csv(OUT/"screen_2025.csv",index=False)
    rec=pd.DataFrame(board)
    prior=rec.loc[rec.model.eq(CONTROL)].iloc[0]
    operating=rec.loc[rec.fp.le(prior.fp)].sort_values(["mean_f1","fp","model"],ascending=[False,True,True])
    ranking=rec.sort_values(["mean_ap","model"],ascending=[False,True])
    chosen={CONTROL:["control"]}
    for reason, name in [("operating",operating.model.iloc[0]),("AP",ranking.model.iloc[0])]:
        chosen.setdefault(name,[]).append(reason)
    (OUT/"selection_2025.json").write_text(json.dumps(chosen,indent=2),encoding="utf-8")
    test=query.loc[query.split.eq("test")]
    base_test=pd.read_csv(SOURCE/"test_scores.csv",parse_dates=KEYS[1:])
    assert (len(test),int(test.spike_label.sum())) == (1099,126)
    table,cut=[],{}
    for name in chosen:
        holdout=predict(known,test,common.FOLDS[-1],name,base_test,fields)
        report,cut[name]=common.evaluate(name,annual[name],holdout)
        table.extend(report)
    pd.DataFrame(table).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(cut,ensure_ascii=False,indent=2),encoding="utf-8")
    print(chosen,flush=True)


if __name__=="__main__":
    main()
