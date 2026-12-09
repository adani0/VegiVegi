"""Check whether fixed-market basket changes carry over to matched NeuralProphet fits."""

import hashlib
import json

from neuralprophet import set_log_level
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from build_exact7_price_diff_panel import DIFF_COLUMNS, load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_fv2_neuralprophet_fit_protocol import DATE, KEYS, LABELS, ROOT, model_rows
from evaluate_fv2_neuralprophet_retrain import BASE, PRICE_FIELDS
import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_logit_path_mixture import SOURCE, annual as bce_annual
from evaluate_fv2_next_np_tail_objectives import fit, validate


MARKET = ROOT / "model_results/fv2_next_fixed_basket_features/causal_basket_features.csv.gz"
OUT = ROOT / "model_results/fv2_next_np_fixed_basket"
CONTROL = "base"
COVERAGE = [f"coverage_{value}28" for value in ("level", "count")]
COVERAGE.extend(["weight_hhi28", "signed_share"])
FIXED = [f"fixed_match28_{lag}" for lag in (1, 3, 7)] + ["fixed_gap28"]
MEDIAN = [f"median_match28_{lag}" for lag in (1, 3, 7)] + ["median_gap28"]
TRIM = [f"trim_match28_{lag}" for lag in (1, 3, 7)] + ["trim_gap28"]
BASKET = [f"basket_lag{lag}" for lag in reversed(range(len(PRICE_FIELDS)))]
BASKET_DIFFS = [f"basket_diff{lag}" for lag in (1, 3, 5, 7)]
ARMS = {
    CONTROL: BASE,
    "composition_controls": BASE + COVERAGE,
    "same_market_weighted": BASE + COVERAGE + FIXED,
    "same_market_median": BASE + COVERAGE + MEDIAN,
    "same_market_trim": BASE + COVERAGE + TRIM,
    "slower_weights": BASE + COVERAGE + [f"fixed_match90_{lag}" for lag in (1,3,7)] + ["fixed_gap90"],
    "replace_price_path": [field for field in BASE if field not in PRICE_FIELDS + DIFF_COLUMNS] + BASKET + BASKET_DIFFS,
    "retain_price_add_gap": BASE + [FIXED[-1], MEDIAN[-1], TRIM[-1]],
}
SEED = 20261204
RAW = "penalty_000_seed_first"


def predict(known, held, start, arm, control):
    query = held.sort_values(KEYS, ignore_index=True)
    if arm == CONTROL:
        return query[LABELS].merge(control[KEYS+[RAW]].rename(columns={RAW: "score"}), on=KEYS,
                                   how="left", validate="one_to_one")
    dest = OUT / "scores" / arm / f"{start:%Y%m%d}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        result = pd.read_csv(dest, parse_dates=KEYS[1:], float_precision="round_trip")
        pd.testing.assert_frame_equal(result[LABELS], query[LABELS])
        return result
    parts = []
    for item, target in query.groupby("item", sort=True):
        training = known.loc[known.item.eq(item) & known.resolved_at.lt(start)].copy()
        target = target.copy()
        assert training.resolved_at.max() < start <= target[DATE].min()
        fields = ARMS[arm]
        values = training[fields].median().fillna(0.)
        training[fields] = training[fields].fillna(values)
        target[fields] = target[fields].fillna(values)
        fields = [field for field in fields if training[field].nunique() > 1]
        assert np.isfinite(target[fields]).all().all()
        z = fit(training, target, SEED, "bce", fields=fields)
        score = torch.sigmoid(torch.tensor(z,dtype=torch.float64)).numpy()
        parts.append(target[LABELS].assign(score=score))
    scored = pd.concat(parts, ignore_index=True).sort_values(KEYS, ignore_index=True)
    scored.to_csv(dest, index=False, encoding="utf-8-sig")
    print(f"{start:%Y-%m-%d} {arm}", flush=True)
    return scored


@threadpool_limits.wrap(limits=2)
def main():
    torch.set_num_threads(2)
    set_log_level("ERROR")
    OUT.mkdir(exist_ok=True)
    common.OUT = OUT
    panel, manifest = load_diff_panel()
    settings = dict(
        panel_sha256=manifest["sha256"], market_features_sha256=hashlib.sha256(MARKET.read_bytes()).hexdigest(),
        target="fixed observed +7 calendar days and at least +20 percent",
        weights="from prior 28 or 90 market observation dates, fixed across both sides of price change",
        model="original direct NeuralProphet with the same seed, architecture and 30 epochs with matched rows",
        inputs=ARMS, missing="fill with training-only crop median, then 0 if all missing; omit train-constant regressors",
        selection="max expanding Q2–Q4 2025 AP and max F1 without more false positives than the original direct model",
    )
    (OUT / "protocol.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    fields = list(dict.fromkeys(field for arm in ARMS.values() for field in arm if field not in BASE))
    market = pd.read_csv(MARKET, usecols=KEYS[:2]+fields, parse_dates=[DATE], float_precision="round_trip")
    known, query = model_rows(panel, cohorts())
    known = known.merge(market, on=KEYS[:2], how="left", validate="one_to_one")
    query = query.merge(market, on=KEYS[:2], how="left", validate="one_to_one")
    v = query.loc[query.split.eq("validation")]
    assert (len(v),int(v.spike_label.sum()))==(1191,133)
    old = bce_annual()
    rolling = pd.read_csv(SOURCE / "validation_rolling_scores.csv",parse_dates=KEYS[1:])
    annual, board = {}, []
    for arm in ARMS:
        annual[arm] = predict(known, v, common.FOLDS[0], arm, old)
        quarters = [
            predict(known, v.loc[v[DATE].ge(start)&v[DATE].lt(stop)], start, arm, rolling)
            for start, stop in zip(common.FOLDS[1:-1], common.FOLDS[2:], strict=True)
        ]
        board.append(dict(arm=arm,**validate(annual[arm],quarters,"score")))
        pd.DataFrame(board).to_csv(OUT/"screen_2025.csv", index=False)
    results=pd.DataFrame(board)
    reference=results.loc[results.arm.eq(CONTROL)].iloc[0]
    order=results.sort_values(["mean_ap","arm"],ascending=[False,True])
    eligible=results.loc[results.fp.le(reference.fp)].sort_values(["mean_f1","fp","arm"],ascending=[False,True,True])
    chosen={CONTROL:"control"}
    for winner, why in [(order.arm.iloc[0],"AP"),(eligible.arm.iloc[0],"operating")]:
        chosen[winner]=chosen.get(winner,"")+"|"+why
    (OUT/"selection_2025.json").write_text(json.dumps(chosen,indent=2),encoding="utf-8")
    holdout=query.loc[query.split.eq("test")]
    prior=pd.read_csv(SOURCE/"test_scores.csv",parse_dates=KEYS[1:])
    assert (len(holdout),int(holdout.spike_label.sum()))==(1099,126)
    metrics,cuts=[],{}
    for arm in chosen:
        final=predict(known,holdout,common.FOLDS[-1],arm,prior)
        rows,cuts[arm]=common.evaluate(arm,annual[arm],final)
        metrics.extend(rows)
    pd.DataFrame(metrics).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(cuts,ensure_ascii=False,indent=2),encoding="utf-8")
    print(chosen,flush=True)


if __name__=="__main__":
    main()
