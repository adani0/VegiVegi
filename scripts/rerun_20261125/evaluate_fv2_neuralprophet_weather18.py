"""Retrain direct NeuralProphet with the ASOS weather reconstruction and fixed labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import evaluate_direct_spike_neuralprophet as np_classifier
from build_exact7_price_diff_panel import DIFF_COLUMNS, load_diff_panel
from evaluate_common_exact7_weather import WEATHER
from evaluate_exact7_distribution import cohorts
from evaluate_exact7_factorial import DATE, KEYS, ROOT, prepare
from evaluate_exact7_factorial_direct import OUT as ORIGINAL
from evaluate_exact7_matched_alert_budget import top_budget
from evaluate_fv2_neuralprophet_retrain import (
    BASE, LABELS, PRICE_FIELDS, SEED, SEEDS, TEST_START, VALIDATION_STARTS,
)
from summarize_direct_spike_2026 import metrics, select_alerts
from summarize_exact7_route_ablation import boot_scores, bootstrap_weights


OUT = ROOT / "model_results/fv2_next_np_weather18"
SOURCE = ROOT / "model_results/fv2_next_weather_preprocess/weather_features.csv.gz"
RETRAIN = ROOT / "model_results/fv2_next_np_retrain"
OLD_SEEDS = ROOT / "model_results/four_crop_exact7_neuralprophet_seeds_v01"
ARMS = ("base2", "raw18", "anomaly18")
SEED_MODES = ("s1", "s3")
VARIANTS = [f"{arm}_{mode}" for arm in ARMS for mode in SEED_MODES]


def prepare_weather(panel, lock, weather):
    stationary = [f"weighted_z_{name}" for name in weather]
    extras = [name for name in weather if name not in WEATHER]
    fields = {
        "raw18": BASE + extras,
        "anomaly18": PRICE_FIELDS + [f"weighted_z_{name}" for name in WEATHER] + DIFF_COLUMNS
                     + [f"weighted_z_{name}" for name in extras],
    }
    rebuilt = pd.read_csv(SOURCE, usecols=["item", DATE, *weather, *stationary], parse_dates=[DATE])
    assert len(rebuilt) == len(panel) == 13598
    left = panel.drop(columns=weather).merge(rebuilt, on=["item", DATE], validate="one_to_one")
    validated = left.set_index(["item", DATE])[weather]
    previous = panel.set_index(["item", DATE])[weather].loc[validated.index]
    np.testing.assert_allclose(validated.to_numpy(), previous.to_numpy(), atol=5e-10, rtol=0)
    data, windows, _ = prepare(left, lock, WEATHER + DIFF_COLUMNS)
    price = pd.DataFrame(windows[data.idx.to_numpy(), :, 0], columns=PRICE_FIELDS, index=data.index)
    data = data.join(price)
    predictors = list(dict.fromkeys(sum(fields.values(), [])))
    for name in weather + stationary + DIFF_COLUMNS:
        data[name] = data[name].astype(np.float32)
    known = data.loc[data.history_start.notna() & data.target_price.notna()].copy()
    known["spike_label"] = known.target_price.ge(1.2 * known.origin_price).astype(float)
    assert np.isfinite(known[predictors].to_numpy()).all()
    query = lock.merge(data[KEYS + predictors], on=KEYS, validate="one_to_one")
    pd.testing.assert_frame_equal(query[LABELS], lock[LABELS])
    return known, query, fields


def saved_incumbent(query, start):
    if start == VALIDATION_STARTS[0]:
        scores = []
        for seed in SEEDS:
            folder = ORIGINAL if seed == SEED else OLD_SEEDS / str(seed) / "direct"
            baseline = pd.read_csv(folder / "neuralprophet/long/both/validation_raw.csv",
                                   parse_dates=KEYS[1:]).sort_values(KEYS, ignore_index=True)
            pd.testing.assert_frame_equal(baseline[KEYS], query[KEYS].reset_index(drop=True))
            scores.append(baseline.score.to_numpy())
        return query[LABELS].assign(base2_s1=scores[0], base2_s3=np.mean(scores, axis=0))
    path = RETRAIN / "frozen_score_folds" / f"{start:%Y-%m-%d}.csv"
    baseline = pd.read_csv(path, parse_dates=KEYS[1:]).sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(baseline[KEYS], query[KEYS].reset_index(drop=True))
    return query[LABELS].assign(base2_s1=baseline.incumbent.to_numpy(),
                                base2_s3=baseline.incumbent_3_seeds.to_numpy())


def score_fold(train, query, fields, start, folder):
    saved_path = folder / f"{start:%Y-%m-%d}.csv"
    query = query.sort_values(KEYS, ignore_index=True)
    baseline = saved_incumbent(query, start)
    known = train.loc[train.resolved_at.lt(start)]
    audit = []
    for item, crop_train in known.groupby("item", sort=True):
        audit.append(dict(start=start, item=item, train_n=len(crop_train),
                          last_target=crop_train.resolved_at.max()))
    if saved_path.exists():
        saved = pd.read_csv(saved_path, parse_dates=KEYS[1:], float_precision="round_trip")
        pd.testing.assert_frame_equal(saved[KEYS], baseline[KEYS])
        return saved, audit
    parts = []
    for item, rows in query.groupby("item", sort=True):
        history = known.loc[known.item.eq(item)]
        assert history.resolved_at.max() < start <= rows[DATE].min()
        result = baseline.loc[rows.index].copy()
        for label, features in fields.items():
            seeds = []
            for seed in SEEDS:
                np_classifier.SEED = seed
                seeds.append(np_classifier.predict_spikes(history, rows, features))
            result[f"{label}_s1"] = seeds[0]
            result[f"{label}_s3"] = np.mean(seeds, axis=0)
        parts.append(result)
        print(f"{start:%Y-%m-%d} {item}: fits=6, train={len(history)}, score={len(rows)}", flush=True)
    scored = pd.concat(parts, ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert np.isfinite(scored[VARIANTS].to_numpy()).all()
    scored.to_csv(saved_path, index=False, encoding="utf-8-sig")
    return scored, audit


def validation_selection(nested):
    rows = []
    for variant in VARIANTS:
        hits, count = 0, 0
        for _, crop in nested.groupby(["fit_cutoff", "item"], sort=True):
            top = crop.sort_values([variant, DATE], ascending=[False, True]).head(len(crop) // 10)
            hits += int(top.spike_label.sum())
            count += len(top)
        rows.append(dict(variant=variant, matched_hits=hits, matched_alerts=count,
                         pooled_ap=average_precision_score(nested.spike_label, nested[variant])))
    table = pd.DataFrame(rows).sort_values(["matched_hits", "pooled_ap", "variant"],
                                          ascending=[False, False, True], ignore_index=True)
    table["selected"] = table.index == 0
    return table


def compare(test, annual, nested, chosen, out):
    threshold_records, results, selections = [], [], {}
    intervals, episodes = [], []
    weights = bootstrap_weights(test)
    labels = test.spike_label.to_numpy(dtype=bool)
    assert (len(test), int(labels.sum())) == (1099, 126)
    positive_draws = weights @ labels
    both = {"year_2025_frozen_cutoff": annual, "four_quarter_oof_cutoff": nested}
    groups = test.groupby("item", sort=True).indices
    quota = annual.groupby("item").size() // 10
    for variant in VARIANTS:
        hit_draws = np.zeros(len(weights))
        for name, valid in both.items():
            threshold_records.extend(dict(policy=name, **row) for row in
                                     select_alerts(valid, test, "neuralprophet", variant, variant, f"{name}_{variant}"))
        retrospective = np.zeros(len(test), dtype=bool)
        frame = test[[DATE, "spike_label", variant]].rename(columns={variant: "score"})
        for crop, positions in groups.items():
            ranked, hits, _ = top_budget(frame, positions, [quota[crop]], weights)[quota[crop]]
            retrospective[ranked] = True
            hit_draws += hits
        assert retrospective.sum() == 116
        test[f"equal116_{variant}"] = retrospective
        draws, hit_sets = {}, {}
        for name in (*both, "equal116"):
            rule = f"{name}_{variant}"
            for item, subset in [("전체", test), *test.groupby("item", sort=True)]:
                result = metrics(subset, subset[variant].to_numpy(), subset[rule].to_numpy(dtype=bool))
                results.append(dict(variant=variant, item=item, policy=name, selected=variant == chosen, **result))
            event = test.loc[labels & test[rule], ["item", "run_id", DATE]]
            hit_sets[name] = event.groupby(["item", "run_id"])[DATE].min()
            draws[name] = (boot_scores(labels, test[variant].to_numpy(), test[rule].to_numpy(dtype=bool), weights)
                           if name != "equal116" else {"f1": 2 * hit_draws / (positive_draws + 116)})
        selections[variant] = draws, hit_sets
        if variant.startswith("base2"):
            continue
        base = f"base2_{variant.split('_')[-1]}"
        prior_draws, prior_episodes = selections[base]
        for name, measures in draws.items():
            old, new = prior_episodes[name], hit_sets[name]
            common = old.index.intersection(new.index)
            episodes.append(dict(variant=variant, baseline=base, policy=name, retained=len(common),
                                 new=len(new.index.difference(old.index)), lost=len(old.index.difference(new.index)),
                                 first_earlier=int((new.loc[common] < old.loc[common]).sum()),
                                 first_later=int((new.loc[common] > old.loc[common]).sum())))
            for metric, values in measures.items():
                low, high = np.nanquantile(values - prior_draws[name][metric], [0.025, 0.975])
                intervals.append(dict(variant=variant, baseline=base, policy=name, metric=metric,
                                      lower_95=low, upper_95=high))
    original = pd.read_csv(ORIGINAL / "neuralprophet/long/both/predictions.csv",
                           parse_dates=KEYS[1:]).sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(original[KEYS], test[KEYS])
    np.testing.assert_allclose(original.score, test.base2_s1, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(original.alert, test.year_2025_frozen_cutoff_base2_s1)
    table = pd.DataFrame(results)
    table.to_csv(out / "test_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(episodes).to_csv(out / "paired_episode_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(intervals).to_csv(out / "paired_28day_intervals.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(threshold_records).to_csv(out / "thresholds.csv", index=False, encoding="utf-8-sig")
    test.to_csv(out / "test_scores.csv", index=False, encoding="utf-8-sig")
    cols = ["variant", "policy", "selected", "ap", "f1", "alerts", "tp", "fp", "detected_episodes"]
    print(table.loc[table.item.eq("전체"), cols].round(5).to_string(index=False), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    folder = args.out / "score_folds"
    folder.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    np_classifier.set_log_level("ERROR")
    panel, manifest = load_diff_panel()
    lock = cohorts()
    known, query, fields = prepare_weather(panel, lock, manifest["weather_columns"])
    validation = query.loc[query.split.eq("validation")]
    annual, audit = score_fold(known, validation, fields, VALIDATION_STARTS[0], folder)
    pieces = []
    for start in VALIDATION_STARTS:
        stop = start + pd.offsets.QuarterBegin(startingMonth=1)
        quarter = validation.loc[validation[DATE].ge(start) & validation[DATE].lt(stop)]
        if start == VALIDATION_STARTS[0]:
            result = annual.loc[annual[DATE].lt(stop)]
        else:
            result, log = score_fold(known, quarter, fields, start, folder)
            audit.extend(log)
        pieces.append(result.assign(fit_cutoff=start))
    nested = pd.concat(pieces, ignore_index=True).sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(nested[KEYS], annual[KEYS])
    assert len(annual) == 1191 and int(annual.spike_label.sum()) == 133
    selection = validation_selection(nested)
    chosen = selection.variant.iloc[0]
    selection.to_csv(args.out / "validation_selection.csv", index=False, encoding="utf-8-sig")
    annual.to_csv(args.out / "validation_scores_annual.csv", index=False, encoding="utf-8-sig")
    nested.to_csv(args.out / "validation_scores_nested.csv", index=False, encoding="utf-8-sig")
    (args.out / "protocol_before_test.json").write_text(json.dumps({
        "price_sha256": manifest["sha256"], "weather_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "price_diff_and_cohort": "unchanged fv2 fixed panel with 28 trade observations",
        "target": "exactly seven calendar days ahead at least 20% above issue price",
        "learners": "same direct NeuralProphet weekly/yearly architecture and BCE; fixed one seed or three-seed mean",
        "seeds": SEEDS, "unchanged_2_weather_inputs": WEATHER, "new_feature_sets": fields,
        "weather": "pre-audited ASOS shipment-weighted raw or station seasonal anomaly; all values through t-3",
        "selection": "2025 four expanding quarter leaderboard, sum of per-crop quarter top-decile hits; ties by pooled AP",
        "selected": chosen, "fit_boundary": "target outcome resolved strictly before each forecast split",
        "yearly_threshold": "2025 scores from fit ending 2024-12-31, threshold at most 10% FPR per crop",
        "nested_threshold": "same per-crop threshold calculated on four expanding 2025 quarters",
        "test": "frozen 2026; all candidates defined before test; retrospective matching 29 alerts per crop",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(selection.to_string(index=False), flush=True)
    test, log = score_fold(known, query.loc[query.split.eq("test")], fields, TEST_START, folder)
    pd.DataFrame(audit + log).to_csv(args.out / "fit_audit.csv", index=False, encoding="utf-8-sig")
    compare(test, annual, nested, chosen, args.out)


if __name__ == "__main__":
    main()
