"""Replay causal rolling non-spike cutoffs on immutable fv2 score files."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_exact7_matched_alert_budget import (
    ARMS, DATE, INPUTS, KEYS, MODELS, PERIODS, ROOT, TARGETS, metrics, read_frame,
)

OUT = ROOT / "model_results/fv2_next_dynamic_cutoff"
FOLD_STARTS = pd.to_datetime(["2025-04-01", "2025-07-01", "2025-10-01", "2026-01-01"])
MIN_NEGATIVES = 20
BASE = "fv2_fixed_cutoff"
CONFIGS = tuple(product(INPUTS, MODELS, PERIODS, ARMS))


@dataclass(frozen=True)
class Policy:
    mode: str
    window: int
    quantile: int

    @property
    def name(self):
        return f"{self.mode}_{self.window}_q{self.quantile}"


POLICIES = tuple(
    Policy(*values) for values in product(("reset", "bridge"), (30, 60, 120), (85, 90, 95))
)


def emit_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def location(config):
    route, model, period, arm = config
    return INPUTS[route] / model / period / arm


def scope(config):
    return dict(zip(("route", "model", "history", "input"), config, strict=True))


def record_hash(path, audit):
    audit.append({
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    })


def price_or_direct_frame(path, config, reference, audit):
    record_hash(path, audit)
    frame = read_frame(path)
    if config[0] == "price" and "score" not in frame:
        frame["score"] = frame.forecast / frame.origin_price - 1
    exact_label = frame.actual_price.ge(1.2 * frame.origin_price)
    if not frame.spike_label.eq(exact_label).all() or not np.isfinite(frame.score).all():
        raise ValueError(f"Unexpected labels or scores: {path}")
    if reference is not None:
        pd.testing.assert_frame_equal(frame[KEYS + TARGETS], reference, check_exact=False,
                                      rtol=0, atol=1e-8)
    return frame


def check_training_cutoffs(path, config, audit):
    record_hash(path, audit)
    training = pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))["training"])
    declared = {
        "validation_training_target_before": "2025-01-01",
        "test_training_target_before": "2026-01-01",
    }
    if training.empty and config[0] == "direct" and config[1] in {"fno", "xgboost"}:
        # The producer resumes cached raw forecasts without reconstructing fit audits.
        # Preserve the missing evidence and keep the recorded forecasting rule distinct.
        return {**scope(config), **declared, "training_date_evidence": "producer_rule_only",
                "validation_latest_training_target": None, "test_latest_training_target": None}
    if set(training.split) != {"validation", "test"}:
        raise ValueError(f"Both score vintages must be recorded: {path}")
    expected_latest = pd.to_datetime(training.split.map(
        {"validation": "2024-12-31", "test": "2025-12-31"}
    ))
    targets = pd.to_datetime(training.last_target)
    if targets.isna().any() or (targets > expected_latest).any():
        raise ValueError(f"Invalid latest training target: {path}")
    return {**scope(config), **declared, "training_date_evidence": "archived_fit_metadata", **{
        f"{split}_latest_training_target": str(targets[training.split.eq(split)].max().date())
        for split in ("validation", "test")
    }}


def order_stat_cutoff(negative_scores, quantile):
    # Match the archived FV2 convention: strictly above the first rejected score.
    allowed = len(negative_scores) * (100 - quantile) // 100
    if not len(negative_scores):
        raise ValueError("No past negative scores are available.")
    ascending_index = len(negative_scores) - allowed - 1
    blocked_score = np.partition(negative_scores, ascending_index)[ascending_index]
    return np.nextafter(blocked_score, np.inf)


def validate_archived_cutoffs(history, thresholds):
    if not thresholds.last_validation_label.str.startswith("2025-").all():
        raise ValueError("Archived cutoff training used observations beyond 2025.")
    for crop, rows in history.groupby("item", sort=False):
        negative = rows.loc[rows.spike_label.eq(0), "score"].to_numpy()
        archive = thresholds.loc[crop]
        # Verify the archived threshold replays the original validation cap. Some
        # CSV writers can round a threshold at a one-ulp boundary.
        false_alarms = np.count_nonzero(negative >= archive.threshold)
        if false_alarms != archive.validation_false_alarms or false_alarms > len(negative) // 10:
            raise ValueError(f"Archived 2025 cutoff could not be reproduced for {crop}.")


def decisions(history, target, policies, archived_thresholds=None):
    """Issue decisions using only historical non-spikes with target date < issue date."""
    outputs = {policy.name: np.empty(len(target), dtype=float) for policy in policies}
    outputs[BASE] = np.empty(len(target), dtype=float)
    audits = {}
    for policy in policies:
        audits[policy.name] = {
            "negatives": np.zeros(len(target), dtype=int),
            "older_pool_negatives": np.zeros(len(target), dtype=int),
            "latest_resolution": np.full(len(target), np.datetime64("NaT"), dtype="datetime64[D]"),
            "fallback": np.ones(len(target), dtype=bool),
        }
    first_issue = target[DATE].min()
    for crop, target_positions in target.groupby("item", sort=False).indices.items():
        rows = target.iloc[target_positions]
        old = history.loc[history.item.eq(crop) & history.spike_label.eq(0)]
        old_resolution = old.resolved_at.to_numpy(dtype="datetime64[D]")
        old_scores = old.score.to_numpy()
        if (old.resolved_at >= first_issue).any():
            raise ValueError("Past negative pool contains unresolved labels at block start.")
        static = (
            float(archived_thresholds.loc[crop, "threshold"])
            if archived_thresholds is not None else order_stat_cutoff(old_scores, 90)
        )
        outputs[BASE][target_positions] = static
        new = rows.loc[rows.spike_label.eq(0)]
        new_resolution = new.resolved_at.to_numpy(dtype="datetime64[D]")
        new_scores = new.score.to_numpy()
        issues = rows[DATE].to_numpy(dtype="datetime64[D]")
        # searchsorted(side="left") excludes labels due on the issue date.
        usable_lengths = np.searchsorted(new_resolution, issues, side="left")
        pool_scores = np.concatenate((old_scores, new_scores))
        pool_resolution = np.concatenate((old_resolution, new_resolution))
        for policy in policies:
            audit = audits[policy.name]
            for pos, issue, new_count in zip(target_positions, issues, usable_lengths, strict=True):
                pool_end = len(old_scores) + new_count
                earliest = len(old_scores) if policy.mode == "reset" else 0
                pool_start = max(earliest, pool_end - policy.window)
                available_count = pool_end - pool_start
                if available_count >= MIN_NEGATIVES:
                    latest = pool_resolution[pool_end - 1]
                    if latest >= issue:
                        raise ValueError("A not-yet-resolved label entered the cutoff.")
                    outputs[policy.name][pos] = order_stat_cutoff(
                        pool_scores[pool_start:pool_end], policy.quantile
                    )
                    audit["negatives"][pos] = available_count
                    audit["older_pool_negatives"][pos] = max(0, len(old_scores) - pool_start)
                    audit["latest_resolution"][pos] = latest
                    audit["fallback"][pos] = False
                else:
                    outputs[policy.name][pos] = static
                    audit["negatives"][pos] = len(old_scores)
                    audit["older_pool_negatives"][pos] = len(old_scores)
                    audit["latest_resolution"][pos] = old_resolution[-1]
    return outputs, audits


def average_precision(frame):
    ordered = frame.sort_values("score", ascending=False)
    if not ordered.spike_label.any():
        return np.nan
    positives = ordered.spike_label.to_numpy()
    scores = ordered.score.to_numpy()
    ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
    true_positives = positives.cumsum()[ends]
    return np.dot(np.diff(true_positives, prepend=0) / true_positives[-1], true_positives / (ends + 1))


def rank_ap(frame):
    return {
        "pooled_ap": average_precision(frame),
        "macro_crop_ap": float(np.nanmean([average_precision(group) for _, group in frame.groupby("item")])),
    }


def metric_row(frame, alert, keys, ap):
    rows = frame.reset_index(drop=True)
    hit = np.flatnonzero(alert)
    return {
        **keys, "n": len(rows), "spikes": int(rows.spike_label.sum()),
        "episodes": rows.loc[rows.spike_label.eq(1), ["item", "run_id"]].drop_duplicates().shape[0],
        **ap, **metrics(rows, hit, len(rows), int(rows.spike_label.sum())),
    }


def validation_phase(out):
    reference = None
    archive = {}
    score_hashes = []
    record_hash(Path(__file__).with_name("evaluate_exact7_factorial.py"), score_hashes)
    record_hash(Path(__file__).with_name("evaluate_exact7_factorial_direct.py"), score_hashes)
    vintage_rows = []
    validation_rows = []
    for config in CONFIGS:
        folder = location(config)
        history = price_or_direct_frame(folder / "validation_raw.csv", config, reference, score_hashes)
        if reference is None:
            reference = history[KEYS + TARGETS]
            assert (len(history), int(history.spike_label.sum())) == (1191, 133)
            assert history[DATE].dt.year.eq(2025).all() and history.resolved_at.dt.year.eq(2025).all()
        threshold_path = folder / "thresholds.csv"
        record_hash(threshold_path, score_hashes)
        thresholds = pd.read_csv(threshold_path, float_precision="round_trip").set_index("item")
        validate_archived_cutoffs(history, thresholds)
        vintage_rows.append(check_training_cutoffs(folder / "protocol.json", config, score_hashes))
        archive[config] = history, thresholds
        for since, until in zip(FOLD_STARTS[:-1], FOLD_STARTS[1:], strict=True):
            prefix = history.loc[history.resolved_at.lt(since)]
            target = history.loc[history[DATE].ge(since) & history[DATE].lt(until)].reset_index(drop=True)
            policy_cutoffs, _ = decisions(prefix, target, POLICIES)
            values = target.score.to_numpy()
            ap = rank_ap(target)
            for name, cutoff in policy_cutoffs.items():
                keys = {**scope(config), "fold": str(since.date()), "policy": name}
                validation_rows.append(metric_row(target, values >= cutoff, keys, ap))

    validation = pd.DataFrame(validation_rows)
    summary = (validation.groupby("policy", as_index=False)
               .agg(mean_f1=("f1", "mean"), alerts=("alerts", "sum"), fp=("fp", "sum"),
                    tp=("tp", "sum"), detected_episodes=("detected_episodes", "sum")))
    fixed_fp = int(summary.loc[summary.policy.eq(BASE), "fp"].item())
    summary["eligible_fp_budget"] = summary.fp.le(fixed_fp)
    summary = summary.sort_values(
        ["eligible_fp_budget", "mean_f1", "detected_episodes", "fp", "policy"],
        ascending=[False, False, False, True, True], ignore_index=True,
    )
    chosen_name = summary.loc[~summary.policy.eq(BASE), "policy"].iloc[0]
    selected = next(policy for policy in POLICIES if policy.name == chosen_name)
    summary["selected_dynamic"] = summary.policy.eq(selected.name)
    validation.to_csv(out / "validation_fold_metrics.csv", index=False)
    summary.to_csv(out / "validation_policy_comparison.csv", index=False)
    pd.DataFrame(vintage_rows).to_csv(out / "training_vintage_audit.csv", index=False)
    emit_json(out / "protocol_before_test.json", {
        "target": "same-item price ratio >=1.20 at exactly issue date +7 calendar days",
        "fixed_baseline": "archived FV2 cutoff fit to 2025 non-spike scores, per crop and score stream",
        "validation": "2025 Q2-Q4 expanding chronological replay, 2025 Q1 warmup; no 2026 test scores opened",
        "mode_reset": "Use only current block/vintage resolved non-spike scores. Fallback fixed before minimum.",
        "mode_bridge": "Use latest resolved non-spike scores, including preceding validation block/vintage if needed.",
        "first_vintage": "models fitted through final resolved outcome in 2024",
        "second_vintage": "models refitted through final resolved outcome in 2025",
        "strict_outcome_availability": "resolved_at < issue date, including warmup and fallbacks",
        "window_unit": "number of most recent resolved negative rows per crop, up to window size",
        "candidates": [vars(policy) for policy in POLICIES],
        "minimum_rolling_negative_rows": MIN_NEGATIVES,
        "selection": "one policy shared by all 112 streams; choose best mean F1 among dynamic candidates with total fold FP no higher than fixed when any eligible, then more detected episodes, fewer FP, lexical policy name",
        "weighting": "equal weight per score stream and validation quarter",
        "selected_dynamic": vars(selected),
        "validation_sources": score_hashes,
    })
    return archive, selected


def test_phase(out, archive, selected):
    reference = None
    observed = []
    date_audit = []
    original_score_hashes = []
    policy_rows = []
    drift = []
    for config, (history, thresholds) in archive.items():
        target = price_or_direct_frame(location(config) / "predictions.csv", config, reference,
                                       original_score_hashes)
        if reference is None:
            reference = target[KEYS + TARGETS]
            assert (len(target), int(target.spike_label.sum())) == (1099, 126)
            assert target[DATE].dt.year.eq(2026).all()
        cutoffs, audits = decisions(history, target, (selected,), thresholds)
        ap = rank_ap(target)
        dynamic = audits[selected.name]
        if not np.all(dynamic["latest_resolution"] < target[DATE].to_numpy(dtype="datetime64[D]")):
            raise ValueError("An availability violation was found in the selected policy audit.")
        baseline_alert = target.score.to_numpy() >= cutoffs[BASE]
        adaptive_alert = target.score.to_numpy() >= cutoffs[selected.name]
        np.testing.assert_array_equal(baseline_alert, target.alert)
        observed.append({
            **scope(config),
            "fallback_rows": int(dynamic["fallback"].sum()),
            "rolling_rows_with_previous_vintage": int(
                ((dynamic["older_pool_negatives"] > 0) & ~dynamic["fallback"]).sum()
            ),
            "first_rolling_date": target.loc[~dynamic["fallback"], DATE].min(),
            "min_days_since_latest_resolution": int(
                ((target[DATE].to_numpy(dtype="datetime64[D]") - dynamic["latest_resolution"])
                 / np.timedelta64(1, "D")).min()
            ),
            "archived_cutoff_replayed_exactly": True,
        })
        rows = target[KEYS + ["score", "spike_label", "run_id"]].copy()
        for key, value in scope(config).items():
            rows[key] = value
        rows["fixed_alert"] = baseline_alert
        rows["dynamic_alert"] = adaptive_alert
        rows["fixed_cutoff"] = cutoffs[BASE]
        rows["dynamic_cutoff"] = cutoffs[selected.name]
        for key, values in dynamic.items():
            rows[key] = values
        date_audit.append(rows)
        for crop, newer in target.groupby("item", sort=False):
            older = history.loc[history.item.eq(crop)]
            initial = newer.iloc[:28]
            drift.append({
                **scope(config), "item": crop,
                "old_first_issue": older[DATE].min(), "old_last_issue": older[DATE].max(),
                "new_first_issue": newer[DATE].min(), "new_last_issue": newer[DATE].max(),
                "old_median_score": older.score.median(),
                "new_first_28_median_score": initial.score.median(),
                "new_median_score": newer.score.median(),
                "old_fixed_cutoff": thresholds.loc[crop, "threshold"],
            })
        for crop, positions in [(None, np.arange(len(target))), *target.groupby("item").indices.items()]:
            frame = target.iloc[positions]
            ap_scores = ap if crop is None else {"pooled_ap": average_precision(frame), "macro_crop_ap": np.nan}
            keys = {**scope(config), "item": crop if crop is not None else "전체"}
            for name, alert in ((BASE, baseline_alert), (selected.name, adaptive_alert)):
                policy_rows.append(metric_row(frame, alert[positions], {**keys, "policy": name}, ap_scores))

    scores = pd.DataFrame(policy_rows)
    scores.to_csv(out / "test_metrics.csv", index=False)
    pd.DataFrame(observed).to_csv(out / "test_availability_summary.csv", index=False)
    pd.DataFrame(drift).to_csv(out / "score_vintage_drift.csv", index=False)
    pd.concat(date_audit, ignore_index=True).to_csv(out / "test_issue_date_audit.csv", index=False)
    emit_json(out / "test_sources.json", original_score_hashes)
    fields = ["pooled_ap", "macro_crop_ap", "f1", "alerts", "tp", "fp", "detected_episodes", "fpr"]
    ids = ["route", "model", "history", "input", "item"]
    wide = scores.pivot(index=ids, columns="policy", values=fields)
    paired = pd.DataFrame(index=wide.index)
    for field in fields:
        paired[f"{field}_fixed"] = wide[field, BASE]
        paired[f"{field}_dynamic"] = wide[field, selected.name]
        paired[f"{field}_delta"] = paired[f"{field}_dynamic"] - paired[f"{field}_fixed"]
    paired.reset_index().to_csv(out / "matched_test_comparison.csv", index=False)
    full = paired.xs("전체", level="item").reset_index()
    corpora = [("all", full), *full.groupby("route")]
    summary_rows = []
    for name, frame in corpora:
        means = {key: float(frame[key].mean()) for key in frame.select_dtypes(include="number")}
        summary_rows.append({
            "route": name, "settings": len(frame), **means,
            "fewer_fp_settings": int(frame.fp_delta.lt(0).sum()),
            "more_f1_settings": int(frame.f1_delta.gt(0).sum()),
            "fewer_fp_no_episode_or_hit_loss_settings": int(
                (frame.fp_delta.lt(0) & frame.detected_episodes_delta.ge(0) & frame.tp_delta.ge(0)).sum()
            ),
        })
    result = pd.DataFrame(summary_rows)
    result.to_csv(out / "test_summary.csv", index=False)
    print(f"Dynamic policy selected on 2025: {selected.name}")
    print(result[["route", "settings", "f1_fixed", "f1_dynamic", "fp_fixed", "fp_dynamic",
                  "detected_episodes_fixed", "detected_episodes_dynamic",
                  "fewer_fp_no_episode_or_hit_loss_settings"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    archive, selected = validation_phase(args.out)
    test_phase(args.out, archive, selected)


if __name__ == "__main__":
    main()

