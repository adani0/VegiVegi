"""Compare a locked logit-penalty grid using matched NeuralProphet fits."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import warnings

from neuralprophet import NeuralProphet, set_log_level, set_random_seed
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_exact7_matched_alert_budget import top_budget
from evaluate_fv2_neuralprophet_fit_protocol import (
    DATE, HISTORICAL_LOCK, KEYS, LABELS, ROOT, TEST_START, VALIDATION_STARTS, model_rows,
)
from evaluate_fv2_neuralprophet_retrain import BASE
from evaluate_price_diffs_neuralprophet import BATCH_SIZE, LEARNING_RATE
from summarize_direct_spike_2026 import metrics, select_alerts
from summarize_exact7_route_ablation import boot_scores, bootstrap_weights


OUT = ROOT / "model_results/fv2_next_np_logit_path"
PREVIOUS = ROOT / "model_results/fv2_next_np_fit_protocol"
DOSES_MILLI = (0, 1, 3, 5, 10, 20, 40)
SEEDS = (20261204, 20261205)
MODES = ("mean_two", "seed_first", "seed_second")
SELECTED_MODES = MODES[:2]


def column(dose, mode):
    return f"penalty_{dose:03d}_{mode}"


def fit_probabilities(train, query, dose, seed):
    def penalized_bce(logits, actual):
        base = binary_cross_entropy_with_logits(logits, actual, reduction="none")
        return base + (dose / 1000) * logits.square()

    set_random_seed(seed)
    model = NeuralProphet(
        growth="off", yearly_seasonality=6, weekly_seasonality=3, daily_seasonality=False,
        future_regressors_model="shared_neural_nets", future_regressors_d_hidden=16,
        future_regressors_num_hidden_layers=2, n_lags=0, n_forecasts=1, normalize="off",
        loss_func=penalized_bce if dose else torch.nn.BCEWithLogitsLoss,
        newer_samples_weight=1.0, learning_rate=LEARNING_RATE, epochs=30, batch_size=BATCH_SIZE,
        collect_metrics=False, impute_missing=False, accelerator="cpu",
        trainer_config={"enable_model_summary": False, "enable_progress_bar": False, "logger": False},
    )
    for field in BASE:
        model.add_future_regressor(field, normalize="standardize")
    assert model.max_lags == 0 and model.config_normalization.normalize == "off"
    fit = train[[DATE, "spike_label", *BASE]].rename(columns={DATE: "ds", "spike_label": "y"})
    fit["y"] = fit.y.astype(float)
    forecast_inputs = query[[DATE, *BASE]].rename(columns={DATE: "ds"}).assign(y=0.0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"neuralprophet\.")
        warnings.filterwarnings("ignore", message=r"You called .* but have no logger configured\.")
        warnings.filterwarnings("ignore", message=r"Trying to infer the .* from an ambiguous collection\.")
        warnings.filterwarnings("ignore", message=r"Attribute 'config_train' removed from hparams because it cannot be pickled\.")
        model.fit(fit, freq="D", minimal=True, progress=None, checkpointing=False, num_workers=0)
        predicted = model.predict(forecast_inputs, decompose=False, auto_extend=False).set_index("ds")
    assert len(predicted) == len(query) and predicted.index.is_unique
    logits = predicted.yhat1.reindex(forecast_inputs.ds).to_numpy(dtype=np.float64)
    assert np.isfinite(logits).all()
    return expit(logits)


def read_previous(folder, query, cutoff):
    source = PREVIOUS / folder / f"{cutoff:%Y-%m-%d}_scores.csv"
    legacy = pd.read_csv(source, parse_dates=KEYS[1:], float_precision="round_trip")
    assert not legacy.duplicated(KEYS).any()
    by_key = legacy.set_index(KEYS)
    reference = by_key.loc[pd.MultiIndex.from_frame(query[KEYS])].reset_index()
    pd.testing.assert_frame_equal(reference[LABELS], query[LABELS].reset_index(drop=True))
    return reference


def score_fold(known, query, cutoff, doses, folder, previous_folder):
    query = query.sort_values(KEYS, ignore_index=True)
    cache = folder / f"{cutoff:%Y-%m-%d}"
    cache.mkdir(parents=True, exist_ok=True)
    train = known.loc[known.resolved_at.lt(cutoff)]
    old = read_previous(previous_folder, query, cutoff)
    parts = []
    fit_n = 0
    for crop, held in query.groupby("item", sort=True):
        learning = train.loc[train.item.eq(crop)]
        assert learning.resolved_at.max() < cutoff <= held[DATE].min()
        for dose in doses:
            path = cache / f"{crop}_{dose:03d}.csv"
            scores = [column(dose, mode) for mode in MODES]
            if path.exists():
                saved = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
                pd.testing.assert_frame_equal(saved[KEYS], held[KEYS].reset_index(drop=True))
                estimates = saved[scores].to_numpy()
            else:
                reference = "bce30" if dose == 0 else "ridge_logit30" if dose == 10 else None
                if reference is None:
                    first = fit_probabilities(learning, held, dose, SEEDS[0])
                    fit_n += 1
                else:
                    first = old.loc[held.index, reference].to_numpy()
                second = fit_probabilities(learning, held, dose, SEEDS[1])
                fit_n += 1
                estimates = np.column_stack([(first + second) / 2, first, second])
                stored = held[KEYS].copy()
                stored[scores] = estimates
                pending = path.with_suffix(".part")
                stored.to_csv(pending, index=False, encoding="utf-8-sig")
                pending.replace(path)
            assert np.isfinite(estimates).all()
            held = held.assign(**dict(zip(scores, estimates.T, strict=True)))
        parts.append(held[LABELS + [column(dose, mode) for dose in doses for mode in MODES]])
        print(f"{cutoff:%Y-%m-%d} {crop} trained={len(learning)} scored={len(held)} new_fits={fit_n}", flush=True)
    return pd.concat(parts, ignore_index=True).sort_values(KEYS, ignore_index=True)


def alerts(validation, test, value, cut_value, result, label):
    valid = validation.assign(bridge_value=validation[cut_value])
    current = test.assign(bridge_value=test[value])
    cuts = select_alerts(valid, current, "neuralprophet", label, "bridge_value", result)
    test[result] = current[result]
    return cuts


def nested_selection(known, query, annual, folder):
    frames, cuts = [], []
    for start in VALIDATION_STARTS[1:]:
        stop = start + pd.offsets.QuarterBegin(startingMonth=1)
        quarter = query.loc[query[DATE].ge(start) & query[DATE].lt(stop)]
        frame = score_fold(known, quarter, start, DOSES_MILLI, folder, "score_folds")
        before = annual.loc[annual.resolved_at.lt(start)]
        for mode in MODES:
            for dose in DOSES_MILLI:
                col = column(dose, mode)
                result = alerts(before, frame, col, col, f"own_{col}", col)
                cuts.extend(dict(fit_cutoff=start, penalty=dose / 1000, seed_mode=mode, **cut) for cut in result)
        frames.append(frame.assign(fit_cutoff=start))
    observed = pd.concat(frames, ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert (len(observed), int(observed.spike_label.sum())) == (899, 124)
    options = []
    for mode in MODES:
        for dose in DOSES_MILLI:
            col = column(dose, mode)
            on = observed[f"own_{col}"].to_numpy(dtype=bool)
            result = metrics(observed, observed[col].to_numpy(), on)
            options.append(dict(mode=mode, milli=dose, penalty=dose / 1000, **result))
    table = pd.DataFrame(options)
    table["admissible"] = False
    choices = {}
    for mode in MODES:
        base = table.loc[table["mode"].eq(mode) & table.milli.eq(0), "fp"].item()
        eligible = table["mode"].eq(mode) & table.fp.le(base)
        table.loc[table["mode"].eq(mode), "admissible"] = table.loc[table["mode"].eq(mode), "fp"].le(base)
        if mode in SELECTED_MODES:
            rank = table.loc[eligible].sort_values(["f1", "fp", "milli"], ascending=[False, True, True])
            choices[mode] = int(rank.milli.iloc[0])
    table["selected"] = [choices.get(mode) == dose for mode, dose in zip(table["mode"], table.milli, strict=True)]
    return observed, table, choices, cuts


def compare(annual, scored, doses, choices, equal_bootstrap):
    table, draws, cutoff_rows = [], {}, []
    episodes = {}
    y = scored.spike_label.to_numpy(dtype=bool)
    quota = annual.groupby("item").size() // 10
    groups = scored.groupby("item", sort=True).indices
    weights = bootstrap_weights(scored) if equal_bootstrap else None
    positives_draws = weights @ y if equal_bootstrap else None
    fixed_n = int(quota.sum())
    for mode in MODES:
        for dose in doses:
            col = column(dose, mode)
            flag = {}
            for policy, cut_value in (("own_annual_cutoff", col), ("numeric_original_cutoff", column(0, mode))):
                tag = f"{policy}_{col}"
                active = alerts(annual, scored, col, cut_value, tag, col)
                cutoff_rows.extend(dict(policy=policy, penalty=dose / 1000, seed_mode=mode, **row) for row in active)
                flag[policy] = scored[tag].to_numpy(dtype=bool)
            equal = np.zeros(len(scored), dtype=bool)
            bootstrap_hits = np.zeros(len(weights)) if equal_bootstrap else None
            for item, indices in groups.items():
                count = quota[item]
                if equal_bootstrap:
                    sample = scored[[DATE, "spike_label", col]].rename(columns={col: "score"})
                    best, hits, _ = top_budget(sample, indices, [count], weights)[count]
                    bootstrap_hits += hits
                else:
                    best = scored.iloc[indices].sort_values([col, DATE], ascending=[False, True]).head(count).index
                equal[best] = True
            assert int(equal.sum()) == fixed_n
            flag["equal_budget"] = equal
            scored[f"equal_budget_{col}"] = equal
            if equal_bootstrap:
                scores = boot_scores(y, scored[col].to_numpy(), flag["own_annual_cutoff"], weights)
                draws[mode, dose] = {
                    "ap": scores["ap"], "own_annual_f1": scores["f1"],
                    "equal_budget_f1": 2 * bootstrap_hits / (positives_draws + fixed_n),
                }
            for policy, vector in flag.items():
                selected = scored.loc[y & vector].groupby(["item", "run_id"])[DATE].min()
                episodes[mode, dose, policy] = selected
                for item, group in [("전체", scored), *scored.groupby("item", sort=True)]:
                    ix = group.index.to_numpy()
                    result = metrics(group, group[col].to_numpy(), vector[ix])
                    table.append(dict(mode=mode, milli=dose, penalty=dose / 1000, policy=policy,
                                      item=item, selected=choices.get(mode) == dose, **result))
    pairs = []
    for (mode, dose, policy), current in episodes.items():
        if not dose:
            continue
        before = episodes[mode, 0, policy]
        common = before.index.intersection(current.index)
        pairs.append(dict(mode=mode, penalty=dose / 1000, policy=policy, retained=len(common),
                          newly_detected=len(current.index.difference(before.index)),
                          lost=len(before.index.difference(current.index)),
                          first_earlier=int((current.loc[common] < before.loc[common]).sum()),
                          first_later=int((current.loc[common] > before.loc[common]).sum())))
    intervals = []
    for (mode, dose), estimates in draws.items():
        if not dose:
            continue
        for metric, sample in estimates.items():
            lo, hi = np.nanquantile(sample - draws[mode, 0][metric], [0.025, 0.975])
            intervals.append(dict(mode=mode, penalty=dose / 1000, metric=metric, lower_95=lo, upper_95=hi))
    return pd.DataFrame(table), pd.DataFrame(pairs), pd.DataFrame(intervals), pd.DataFrame(cutoff_rows)


def run_history(panel, choices, out):
    doses = sorted(set(choices.values()) | {0, 10})
    history = pd.read_csv(HISTORICAL_LOCK, parse_dates=KEYS[1:], usecols=LABELS[:-1],
                          float_precision="round_trip")
    history = history.loc[history[DATE].dt.year.between(2022, 2024)
                          & history.resolved_at.dt.year.eq(history[DATE].dt.year)]
    history = history.assign(split="past_forward").sort_values(KEYS, ignore_index=True)
    known, features = model_rows(panel, history)
    prior, all_metrics = None, []
    for year in (2022, 2023, 2024):
        current = features.loc[features[DATE].dt.year.eq(year)]
        scores = score_fold(known, current, pd.Timestamp(year=year, month=1, day=1), doses,
                            out / "history_score_folds", "historical_forward")
        if prior is not None:
            summary, episodes, _, _ = compare(prior, scores, doses, choices, equal_bootstrap=False)
            all_metrics.append(summary.assign(year=year))
            episodes.to_csv(out / f"historical_episodes_{year}.csv", index=False, encoding="utf-8-sig")
        prior = scores
    table = pd.concat(all_metrics, ignore_index=True)
    table.to_csv(out / "historical_forward_metrics.csv", index=False, encoding="utf-8-sig")
    fields = ["year", "mode", "penalty", "policy", "ap", "f1", "alerts", "tp", "fp", "detected_episodes"]
    print(table.loc[table.item.eq("전체") & table["mode"].isin(SELECTED_MODES)
                    & table.policy.ne("numeric_original_cutoff"), fields].round(5).to_string(index=False), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--historical", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    set_log_level("ERROR")
    panel, manifest = load_diff_panel()
    settings = {
        "panel_sha256": manifest["sha256"], "penalties": [dose / 1000 for dose in DOSES_MILLI],
        "seeds": list(SEEDS), "features": BASE,
        "training": "existing BCE model and 30 epochs, add lambda times squared logits; two same seeds per condition",
        "selection": "independently for mean two and original seed; best F1 with FP no greater than own lambda-zero "
                     "baseline over rolling Q2–Q4 2025; ties fewer FP, then smaller lambda",
        "cutoffs": "old model's annual 2025 predictions; only need resolved earlier observations in validation",
        "test_rules": "each candidate own 2025 cap, same numeric unpenalized cap, and 29 alerts per crop",
        "prior_evidence": "lambda .01 motivated by an earlier sensitivity on this already-seen 2026 period; "
                          "new settings and choices are fixed with the 2025 rules only",
        "historic": "2023 and 2024 forward replays using only previous-year thresholds for fixed finalists",
    }
    lock = args.out / "protocol_before_training.json"
    if lock.exists():
        frozen = json.loads(lock.read_text(encoding="utf-8"))
        assert settings == frozen["settings"]
    else:
        lock.write_text(json.dumps(dict(locked_at_utc=datetime.now(timezone.utc).isoformat(), settings=settings),
                                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    known, forecast = model_rows(panel, cohorts())
    validation = forecast.loc[forecast.split.eq("validation")]
    folder = args.out / "score_folds"
    annual = score_fold(known, validation, VALIDATION_STARTS[0], DOSES_MILLI, folder, "score_folds")
    assert (len(annual), int(annual.spike_label.sum())) == (1191, 133)
    nested, scores, choices, cutoffs = nested_selection(known, validation, annual, folder)
    scores.to_csv(args.out / "validation_selection.csv", index=False, encoding="utf-8-sig")
    nested.to_csv(args.out / "validation_rolling_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cutoffs).to_csv(args.out / "validation_fold_thresholds.csv", index=False, encoding="utf-8-sig")
    (args.out / "selection_before_test.json").write_text(json.dumps(
        {mode: dose / 1000 for mode, dose in choices.items()}, indent=2) + "\n", encoding="utf-8")
    print(scores[["mode", "penalty", "ap", "f1", "tp", "fp", "admissible", "selected"]].round(5).to_string(index=False), flush=True)
    scored = score_fold(known, forecast.loc[forecast.split.eq("test")], TEST_START, DOSES_MILLI, folder, "score_folds")
    assert (len(scored), int(scored.spike_label.sum())) == (1099, 126)
    summary, episodes, intervals, thresholds = compare(annual, scored, DOSES_MILLI, choices, equal_bootstrap=True)
    summary.to_csv(args.out / "test_metrics.csv", index=False, encoding="utf-8-sig")
    scored.to_csv(args.out / "test_scores.csv", index=False, encoding="utf-8-sig")
    episodes.to_csv(args.out / "paired_episode_summary.csv", index=False, encoding="utf-8-sig")
    intervals.to_csv(args.out / "paired_28day_intervals.csv", index=False, encoding="utf-8-sig")
    thresholds.to_csv(args.out / "thresholds.csv", index=False, encoding="utf-8-sig")
    fields = ["mode", "penalty", "policy", "selected", "ap", "f1", "alerts", "tp", "fp", "detected_episodes"]
    print(summary.loc[summary.item.eq("전체") & summary["mode"].isin(SELECTED_MODES)
                      & summary.policy.ne("numeric_original_cutoff"), fields].round(5).to_string(index=False), flush=True)
    if args.historical:
        run_history(panel, choices, args.out)


if __name__ == "__main__":
    main()
