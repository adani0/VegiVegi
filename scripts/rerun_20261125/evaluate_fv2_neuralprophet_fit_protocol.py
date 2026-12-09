"""Test NeuralProphet training and a historical bridge for fixed-cutoff transfer."""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from neuralprophet import NeuralProphet, set_log_level, set_random_seed
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from build_exact7_price_diff_panel import DIFF_COLUMNS, load_diff_panel
from evaluate_common_exact7_weather import WEATHER
from evaluate_exact7_distribution import cohorts
from evaluate_exact7_factorial import DATE, KEYS, ROOT, prepare
from evaluate_exact7_factorial_direct import OUT as PRIOR
from evaluate_exact7_matched_alert_budget import top_budget
from evaluate_fv2_neuralprophet_retrain import BASE, LABELS, PRICE_FIELDS, TEST_START, VALIDATION_STARTS
from evaluate_price_diffs_neuralprophet import BATCH_SIZE, LEARNING_RATE, SEED
from summarize_direct_spike_2026 import metrics, select_alerts
from summarize_exact7_route_ablation import boot_scores, bootstrap_weights


OUT = ROOT / "model_results/fv2_next_np_fit_protocol"
HISTORICAL_LOCK = ROOT / "model_results/four_crop_exact7_frozen_paper_v01/rolling_predictions.csv"
BASELINE = "bce30"
LOGIT_RIDGE = 0.01
BRIDGES = ("center_bridge", "center_scale_bridge")


def brier_loss(logits, actual):
    return (torch.sigmoid(logits) - actual).square()


def logit_ridge_loss(logits, actual):
    return binary_cross_entropy_with_logits(logits, actual, reduction="none") + LOGIT_RIDGE * logits.square()


FITS = {
    BASELINE: (30, torch.nn.BCEWithLogitsLoss),
    "bce14": (14, torch.nn.BCEWithLogitsLoss),
    "bce45": (45, torch.nn.BCEWithLogitsLoss),
    "brier30": (30, brier_loss),
    "ridge_logit30": (30, logit_ridge_loss),
}
VARIANTS = (*FITS, *BRIDGES)


def model_scores(train, query, method):
    epochs, loss = FITS[method]
    set_random_seed(SEED)
    model = NeuralProphet(
        growth="off", yearly_seasonality=6, weekly_seasonality=3, daily_seasonality=False,
        future_regressors_model="shared_neural_nets", future_regressors_d_hidden=16,
        future_regressors_num_hidden_layers=2, n_lags=0, n_forecasts=1, normalize="off",
        loss_func=loss, newer_samples_weight=1.0, learning_rate=LEARNING_RATE, epochs=epochs,
        batch_size=BATCH_SIZE, collect_metrics=False, impute_missing=False, accelerator="cpu",
        trainer_config={"enable_model_summary": False, "enable_progress_bar": False, "logger": False},
    )
    assert model.max_lags == 0 and model.config_normalization.normalize == "off"
    for field in BASE:
        model.add_future_regressor(field, normalize="standardize")
    fit = train[[DATE, "spike_label", *BASE]].rename(columns={DATE: "ds", "spike_label": "y"})
    fit["y"] = fit.y.astype(float)
    forecast_inputs = query[[DATE, *BASE]].rename(columns={DATE: "ds"}).assign(y=0.0)
    assert forecast_inputs.ds.is_unique
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"neuralprophet\.")
        warnings.filterwarnings("ignore", message=r"You called .* but have no logger configured\.")
        warnings.filterwarnings("ignore", message=r"Trying to infer the .* from an ambiguous collection\.")
        model.fit(fit, freq="D", minimal=True, progress=None, checkpointing=False, num_workers=0)
        predicted = model.predict(forecast_inputs, decompose=False, auto_extend=False).set_index("ds")
        probe = model.predict(forecast_inputs.assign(y=1.0), decompose=False, auto_extend=False).set_index("ds")
    assert predicted.index.is_unique and len(predicted) == len(query)
    pd.testing.assert_index_equal(predicted.index, probe.index)
    np.testing.assert_allclose(predicted.yhat1, probe.yhat1, atol=1e-7, rtol=0)
    logits = predicted.yhat1.reindex(forecast_inputs.ds).to_numpy(dtype=np.float64)
    assert np.isfinite(logits).all()
    return logits


def model_rows(panel, lock):
    data, windows, _ = prepare(panel, lock, WEATHER + DIFF_COLUMNS)
    ids = data.idx.to_numpy()
    data = data.join(pd.DataFrame(windows[ids, :, 0], columns=PRICE_FIELDS, index=data.index))
    data[WEATHER + DIFF_COLUMNS] = windows[ids, -1, 1:]
    known = data.loc[data.history_start.notna() & data.target_price.notna()].copy()
    known["spike_label"] = known.target_price.ge(1.2 * known.origin_price).astype(float)
    query = lock.merge(data[KEYS + BASE], on=KEYS, validate="one_to_one")
    pd.testing.assert_frame_equal(query[LABELS], lock[LABELS])
    assert np.isfinite(known[BASE].to_numpy()).all()
    assert np.isfinite(query[BASE].to_numpy()).all()
    return known, query


def transport(old_anchor, refit_anchor, logits, methods):
    old = logit(np.clip(old_anchor, 1e-9, 1 - 1e-9))
    old_center, new_center = np.median(old), np.median(refit_anchor)
    old_hinge = np.quantile(old, [0.25, 0.75])
    new_hinge = np.quantile(refit_anchor, [0.25, 0.75])
    scale = float(np.clip((old_hinge[1] - old_hinge[0]) / max(new_hinge[1] - new_hinge[0], 0.05), 0.5, 2.0))
    result = {}
    if "center_bridge" in methods:
        result["center_bridge"] = expit(old_center + logits - new_center)
    if "center_scale_bridge" in methods:
        result["center_scale_bridge"] = expit(old_center + scale * (logits - new_center))
    return result, dict(old_median=old_center, refit_median=new_center, iqr_scale=scale)


def predict(known, query, cutoff, methods, prior_scores=None, prior_features=None):
    eligible = known.loc[known.resolved_at.lt(cutoff)]
    parts, report = [], []
    for item, rows in query.groupby("item", sort=True):
        train = eligible.loc[eligible.item.eq(item)]
        assert train.resolved_at.max() < cutoff <= rows[DATE].min()
        fits = [method for method in methods if method in FITS]
        scores = {}
        bridge = bool(set(methods).intersection(BRIDGES)) and prior_scores is not None
        reference = pd.DataFrame()
        if bridge:
            old = prior_scores.loc[prior_scores.item.eq(item) & prior_scores.resolved_at.lt(cutoff)]
            reference = old[KEYS + [BASELINE]].merge(prior_features[KEYS + BASE], on=KEYS, validate="one_to_one")
            assert len(reference) == len(old) and len(reference) >= 50
        for method in fits:
            inference = pd.concat([rows, reference], ignore_index=True) if method == BASELINE and bridge else rows
            logits = model_scores(train, inference, method)
            scores[method] = expit(logits[:len(rows)])
            if method == BASELINE and bridge:
                remapped, diagnostic = transport(reference[BASELINE].to_numpy(), logits[len(rows):],
                                                logits[:len(rows)], methods)
                scores.update(remapped)
                report.append(dict(item=item, fit_cutoff=cutoff, anchor_n=len(reference),
                                   anchor_last_resolved=reference.resolved_at.max(), **diagnostic))
        parts.append(rows[LABELS].assign(**scores))
        print(f"{cutoff:%Y-%m-%d} {item}: fits={len(fits)}, train={len(train)}, score={len(rows)}", flush=True)
    result = pd.concat(parts, ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert np.isfinite(result[list(methods)].to_numpy()).all()
    return result, report


def read_or_fit(folder, known, query, cutoff, methods, old=None, anchors=None):
    score_path, audit_path = (folder / f"{cutoff:%Y-%m-%d}_{suffix}.csv" for suffix in ("scores", "bridge"))
    if score_path.exists() and audit_path.exists():
        scores = pd.read_csv(score_path, parse_dates=KEYS[1:], float_precision="round_trip")
        pd.testing.assert_frame_equal(scores[LABELS], query[LABELS].sort_values(KEYS, ignore_index=True))
        audit = pd.read_csv(audit_path).to_dict("records")
        return scores, audit
    scores, audit = predict(known, query, cutoff, methods, old, anchors)
    pd.testing.assert_frame_equal(scores[LABELS], query[LABELS].sort_values(KEYS, ignore_index=True))
    pd.DataFrame(audit, columns=["item", "fit_cutoff", "anchor_n", "anchor_last_resolved",
                                "old_median", "refit_median", "iqr_scale"]).to_csv(audit_path, index=False)
    scores.to_csv(score_path, index=False, encoding="utf-8-sig")
    return scores, audit


def alert_flags(annual, current, methods):
    cutoffs = []
    for variant in methods:
        # A bridge score is expressed on the scale of the previous frozen BCE model.
        name = BASELINE if variant in BRIDGES else variant
        temporary = current.copy()
        temporary["transport_score"] = temporary[variant]
        validation = annual.assign(transport_score=annual[name])
        output = f"alert_{variant}"
        cutoffs.extend(
            select_alerts(validation, temporary, "neuralprophet", variant, "transport_score", output)
        )
        current[output] = temporary[output]
    return current, cutoffs


def select_validation(known, query, annual, folder):
    parts, bridge_audit, threshold_audit = [], [], []
    for cutoff in VALIDATION_STARTS[1:]:
        stop = cutoff + pd.offsets.QuarterBegin(startingMonth=1)
        quarter = query.loc[query[DATE].ge(cutoff) & query[DATE].lt(stop)]
        past = annual.loc[annual.resolved_at.lt(cutoff)]
        current, audit = read_or_fit(folder, known, quarter, cutoff, VARIANTS, annual, query)
        current, thresholds = alert_flags(past, current, VARIANTS)
        bridge_audit.extend(audit)
        threshold_audit.extend(dict(fit_cutoff=cutoff, **row) for row in thresholds)
        parts.append(current.assign(fit_cutoff=cutoff))
    scores = pd.concat(parts, ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert len(scores) == 899 and int(scores.spike_label.sum()) == 124
    table = pd.DataFrame([dict(variant=method, **metrics(scores, scores[method].to_numpy(),
                                                       scores[f"alert_{method}"].to_numpy(dtype=bool)))
                          for method in VARIANTS])
    reference = table.loc[table.variant.eq(BASELINE)].iloc[0]
    admissible = table.fp.le(reference.fp) & table.f1.ge(reference.f1)
    table["eligible"] = admissible
    order = table.loc[admissible].sort_values(["f1", "fp", "variant"], ascending=[False, True, True])
    winner = order.variant.iloc[0]
    table["selected"] = table.variant.eq(winner)
    return scores, table, winner, bridge_audit, threshold_audit


def summarize(test, annual, variants, selected, out):
    updated, cutoffs = alert_flags(annual, test, variants)
    pd.DataFrame(cutoffs).to_csv(out / "thresholds.csv", index=False, encoding="utf-8-sig")
    weights = bootstrap_weights(updated)
    y = updated.spike_label.to_numpy(dtype=bool)
    positives = weights @ y
    groups = updated.groupby("item", sort=True).indices
    quota = annual.groupby("item").size() // 10
    rows, draws, first_hits = [], {}, {}
    for method in variants:
        score = updated[method].to_numpy()
        flags = updated[f"alert_{method}"].to_numpy(dtype=bool)
        spent = np.zeros(len(updated), dtype=bool)
        count = np.zeros(len(weights))
        ranking = updated[[DATE, "spike_label", method]].rename(columns={method: "score"})
        for crop, indexes in groups.items():
            limit = quota[crop]
            picks, hits, _ = top_budget(ranking, indexes, [limit], weights)[limit]
            spent[picks] = True
            count += hits
        updated[f"equal_budget_{method}"] = spent
        draws[method] = boot_scores(y, score, flags, weights)
        draws[method]["equal_budget_f1"] = 2 * count / (positives + sum(quota))
        first_hits[method] = {}
        for label, selection in (("2025_cutoff", flags), ("equal_budget", spent)):
            hits = updated.loc[y & selection].groupby(["item", "run_id"])[DATE].min()
            first_hits[method][label] = hits
        for item, frame in [("전체", updated), *updated.groupby("item", sort=True)]:
            ix = frame.index.to_numpy()
            for label, selection in (("2025_cutoff", flags), ("equal_budget", spent)):
                rows.append(dict(variant=method, item=item, policy=label, selected=method == selected,
                                 **metrics(frame, score[ix], selection[ix])))
    intervals = []
    episodes = []
    for method, estimates in draws.items():
        if method == BASELINE:
            continue
        for metric, values in estimates.items():
            low, high = np.nanquantile(values - draws[BASELINE][metric], [0.025, 0.975])
            intervals.append(dict(variant=method, metric=metric, lower_95=low, upper_95=high))
        for label, hits in first_hits[method].items():
            baseline = first_hits[BASELINE][label]
            common = baseline.index.intersection(hits.index)
            episodes.append(dict(
                variant=method, policy=label, retained=len(common), new=len(hits.index.difference(baseline.index)),
                lost=len(baseline.index.difference(hits.index)), first_earlier=int((hits.loc[common] < baseline.loc[common]).sum()),
                first_later=int((hits.loc[common] > baseline.loc[common]).sum()),
            ))
    updated.to_csv(out / "test_scores.csv", index=False, encoding="utf-8-sig")
    table = pd.DataFrame(rows)
    table.to_csv(out / "test_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(intervals).to_csv(out / "paired_28day_intervals.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(episodes).to_csv(out / "paired_episode_summary.csv", index=False, encoding="utf-8-sig")
    return table


def historical_stability(panel, selected, out):
    """Replay the fixed candidates forward over the two years preceding validation."""
    locked = pd.read_csv(HISTORICAL_LOCK, parse_dates=KEYS[1:], usecols=LABELS[:-1],
                         float_precision="round_trip")
    locked = locked.loc[locked[DATE].dt.year.between(2022, 2024)
                        & locked.resolved_at.dt.year.eq(locked[DATE].dt.year)]
    locked = locked.assign(split="past_forward").sort_values(KEYS, ignore_index=True)
    known, features = model_rows(panel, locked)
    folder = out / "historical_forward"
    folder.mkdir(exist_ok=True)
    previous = None
    scores, bridges, tables = [], [], []
    for year in (2022, 2023, 2024):
        start = pd.Timestamp(year=year, month=1, day=1)
        query = features.loc[features[DATE].dt.year.eq(year)]
        if previous is None:
            current, _ = read_or_fit(folder, known, query, start, tuple(FITS))
        else:
            current, audit = read_or_fit(folder, known, query, start, VARIANTS, previous, past_features)
            bridges.extend(audit)
            current, _ = alert_flags(previous, current, VARIANTS)
            quotas = previous.groupby("item").size() // 10
            for method in VARIANTS:
                top = np.zeros(len(current), dtype=bool)
                for crop, frame in current.groupby("item", sort=True):
                    chosen = frame.sort_values([method, DATE], ascending=[False, True]).head(quotas[crop])
                    top[chosen.index] = True
                assert int(top.sum()) == int(quotas.sum())
                flags = current[f"alert_{method}"].to_numpy(dtype=bool)
                for name, indicator in (("previous_year_cutoff", flags), ("equal_budget", top)):
                    tables.append(dict(year=year, variant=method, policy=name, selected=method == selected,
                                       **metrics(current, current[method].to_numpy(), indicator)))
            scores.append(current.assign(year=year))
        previous, past_features = current, query
    pd.concat(scores, ignore_index=True).to_csv(folder / "scored_2023_2024.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(bridges).to_csv(folder / "bridge_audit.csv", index=False, encoding="utf-8-sig")
    history = pd.DataFrame(tables)
    history.to_csv(out / "historical_forward_metrics.csv", index=False, encoding="utf-8-sig")
    fields = ["year", "variant", "policy", "ap", "f1", "tp", "fp", "detected_episodes"]
    print(history.loc[history.variant.isin([BASELINE, selected]), fields].round(5).to_string(index=False), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--historical", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    folder = args.out / "score_folds"
    folder.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    set_log_level("ERROR")
    panel, manifest = load_diff_panel()
    known, query = model_rows(panel, cohorts())
    validation = query.loc[query.split.eq("validation")]
    annual, _ = read_or_fit(folder, known, validation, VALIDATION_STARTS[0], tuple(FITS))
    assert len(annual) == 1191 and annual.resolved_at.lt(TEST_START).all()
    nested, chosen_table, winner, audits, thresholds = select_validation(known, validation, annual, folder)
    chosen_table.to_csv(args.out / "validation_selection.csv", index=False, encoding="utf-8-sig")
    nested.to_csv(args.out / "validation_rolling_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(thresholds).to_csv(args.out / "validation_fold_thresholds.csv", index=False, encoding="utf-8-sig")
    (args.out / "protocol_before_test.json").write_text(json.dumps({
        "source_sha256": manifest["sha256"], "features": BASE, "seed": SEED,
        "loss_epoch_settings": {name: {"loss": loss.__name__, "epochs": epoch} for name, (epoch, loss) in FITS.items()},
        "logit_ridge": LOGIT_RIDGE, "bridge": "prior inputs only; old and refit medians, optionally IQR scale clipped to [0.5,2]",
        "bridge_anchor_note": "same historical rows scored with both fits; some anchor outcomes entered refit",
        "selection": "Q2–Q4 2025 rolling F1, candidates cannot exceed incumbent FP; tie fewer FP",
        "selected": winner, "cutoff": "at most 10% FPR of full 2025 earlier-fit scores, separately by crop and method",
        "target": "at least 20% growth exactly seven calendar days out", "test_outcomes_used_for_selection": False,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(chosen_table[["variant", "ap", "f1", "tp", "fp", "selected"]].round(5).to_string(index=False), flush=True)
    test, bridge = read_or_fit(folder, known, query.loc[query.split.eq("test")], TEST_START, VARIANTS, annual, validation)
    pd.DataFrame(audits + bridge).to_csv(args.out / "bridge_audit.csv", index=False, encoding="utf-8-sig")
    assert (len(test), int(test.spike_label.sum())) == (1099, 126)
    result = summarize(test, annual, VARIANTS, winner, args.out)
    frozen = pd.read_csv(PRIOR / "neuralprophet/long/both/predictions.csv",
                         parse_dates=KEYS[1:]).sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(test[KEYS], frozen[KEYS])
    np.testing.assert_allclose(test[BASELINE], frozen.score, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(test[f"alert_{BASELINE}"], frozen.alert)
    print(result.loc[result.item.eq("전체"), ["variant", "policy", "selected", "ap", "f1", "tp", "fp",
                                               "detected_episodes"]].round(5).to_string(index=False), flush=True)
    if args.historical:
        historical_stability(panel, winner, args.out)


if __name__ == "__main__":
    main()
