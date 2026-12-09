"""Replicate the two frozen lambda mixtures across new paired initialization seeds."""

from datetime import datetime, timezone
import faulthandler
import hashlib
import json
import time

from neuralprophet import set_log_level
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_fv2_logit_historical_mixtures import MIXTURES
from evaluate_fv2_next_logit_path_mixture import probabilities
from evaluate_fv2_neuralprophet_logit_path import DATE, DOSES_MILLI, KEYS, LABELS, ROOT, column, fit_probabilities, model_rows
from summarize_direct_spike_2026 import metrics, select_alerts


OUT = ROOT / "model_results/fv2_next_np_seed_replication"
SEEDS = tuple(range(27100, 27140))
BASE = "incumbent_seed04"
STOP_NEW_WORK = datetime.fromisoformat("2026-12-09T23:50:00+09:00")
END_AT = datetime.fromisoformat("2026-12-10T00:00:00+09:00")
SPLITS = {"validation": pd.Timestamp("2025-01-01"), "test": pd.Timestamp("2026-01-01")}
NAMES = {
    "incumbent_seed04": "no_penalty",
    "inverse_odds_mean_seed04": "inverse_odds_all",
    "raw_high_three_mean_seed04": "raw_mean_01_02_04",
}
BASE_LABEL = NAMES[BASE]
FIELDS = [column(dose, "seed_first") for dose in DOSES_MILLI]


def write_csv(frame, path):
    waiting = path.with_name(path.name + ".pending")
    frame.to_csv(waiting, index=False, encoding="utf-8-sig")
    waiting.replace(path)


def frozen_settings(manifest):
    settings = {
        "panel_sha256": manifest["sha256"],
        "seeds": list(SEEDS),
        "lambdas": [x / 1000 for x in DOSES_MILLI],
        "mixtures": {NAMES[name]: list(setting) for name, setting in MIXTURES.items()},
        "annual_validation": "same frozen 2025 predictions; each seed and score gets its own FPR<=10% cutoff by crop",
        "holdout": "same 1,099 dates in 2026; fresh paired stochastic model fits on previously studied dates",
        "matched_budget": "29 alerts per crop, retrospectively ranked on the fixed test dates",
        "choose_no_seed": "summarize every completed paired seed; no fitting or seed decision from test outcomes",
        "stop_new_pairs_kst": STOP_NEW_WORK.isoformat(), "deadline_kst": END_AT.isoformat(), "cpu_threads": 2,
    }
    path = OUT / "protocol_before_training.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))["settings"] == settings
    else:
        path.write_text(json.dumps(dict(locked_at_utc=datetime.now(timezone.utc).isoformat(), settings=settings),
                                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def score_seed_split(known, source, split, seed, folder):
    cutoff = SPLITS[split]
    eligible = known.loc[known.resolved_at.lt(cutoff)]
    group = source.loc[source.split.eq(split)]
    pieces = []
    cache = folder / f"{split}_crops"
    cache.mkdir(parents=True, exist_ok=True)
    for crop, sample in group.groupby("item", sort=True):
        deadline_guard()
        prior = eligible.loc[eligible.item.eq(crop)]
        assert prior.resolved_at.max() < cutoff <= sample[DATE].min()
        path = cache / f"{crop}.csv"
        if path.exists():
            saved = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
            pd.testing.assert_frame_equal(saved[LABELS], sample[LABELS].reset_index(drop=True))
            assert np.isfinite(saved[FIELDS].to_numpy()).all()
            pieces.append(saved)
            continue
        inferred = sample[LABELS].reset_index(drop=True)
        for dose, field in zip(DOSES_MILLI, FIELDS, strict=True):
            deadline_guard()
            faulthandler.dump_traceback_later(180)
            try:
                inferred[field] = fit_probabilities(prior, sample, dose, seed)
            finally:
                faulthandler.cancel_dump_traceback_later()
        assert np.isfinite(inferred[FIELDS].to_numpy()).all()
        write_csv(inferred, path)
        print(f"seed {seed} {split} {crop}: {len(DOSES_MILLI)} lambdas scored, n={len(sample)}", flush=True)
        pieces.append(inferred)
    combined = pd.concat(pieces, ignore_index=True).sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(combined[LABELS], group[LABELS].sort_values(KEYS, ignore_index=True))
    return combined


def deadline_guard():
    if datetime.now(timezone.utc) >= END_AT:
        raise TimeoutError("Reached the fixed KST deadline; saved completed crop and seed files remain reusable.")


def episode_ids(frame, flags):
    return frame.loc[frame.spike_label.eq(1) & flags].groupby(["item", "run_id"])[DATE].min()


def compare_seed(seed, calibration, test):
    results, cutoffs, pairs = [], [], []
    baseline = {}
    budgets = calibration.groupby("item").size() // 10
    assert len(calibration) == 1191 and calibration.resolved_at.max() < test[DATE].min()
    assert len(test) == 1099 and int(test.spike_label.sum()) == 126
    for configuration, options in MIXTURES.items():
        method = NAMES[configuration]
        calibration[method] = probabilities(calibration, *options)
        test[method] = probabilities(test, *options)
        cutoffs.extend(dict(seed=seed, **row) for row in
                       select_alerts(calibration, test, "neuralprophet", method, method, f"cut_{method}"))
        equal = np.zeros(len(test), dtype=bool)
        for crop, rows in test.groupby("item", sort=True):
            selected = rows.sort_values([method, DATE], ascending=[False, True]).head(budgets[crop])
            equal[selected.index] = True
        assert equal.sum() == 116
        test[f"equal_{method}"] = equal
        for rule, alarm in (("annual_2025_cutoff", test[f"cut_{method}"].to_numpy(dtype=bool)), ("equal116", equal)):
            result = metrics(test, test[method].to_numpy(), alarm)
            assert result["episodes"] == 54
            results.append(dict(seed=seed, model=method, rule=rule, **result))
            dated = episode_ids(test, alarm)
            if method == BASE_LABEL:
                baseline[rule] = dated
            else:
                prior = baseline[rule]
                common = prior.index.intersection(dated.index)
                pairs.append(dict(seed=seed, model=method, rule=rule, retained=len(common),
                                  new=len(dated.index.difference(prior.index)),
                                  lost=len(prior.index.difference(dated.index)),
                                  earlier=int((dated.loc[common] < prior.loc[common]).sum()),
                                  later=int((dated.loc[common] > prior.loc[common]).sum())))
    return pd.DataFrame(results), pd.DataFrame(cutoffs), pd.DataFrame(pairs)


def save_seed(seed, known, source, directory):
    started = time.perf_counter()
    print(f"seed {seed}: start {datetime.now(timezone.utc).isoformat()}", flush=True)
    scores = {split: score_seed_split(known, source, split, seed, directory) for split in SPLITS}
    stats, thresholds, episodes = compare_seed(seed, scores["validation"], scores["test"])
    for name, score in scores.items():
        write_csv(score, directory / f"{name}_scores.csv")
    write_csv(stats, directory / "metrics.csv")
    write_csv(thresholds, directory / "thresholds.csv")
    write_csv(episodes, directory / "episode_changes.csv")
    seconds = time.perf_counter() - started
    note = dict(seed=seed, finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=seconds,
                score_sha256={split: hashlib.sha256((directory / f"{split}_scores.csv").read_bytes()).hexdigest()
                              for split in SPLITS})
    (directory / "completed.json").write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
    print(f"seed {seed}: complete in {seconds:.1f} seconds", flush=True)


def summarize():
    complete = [OUT / f"seed_{seed}" for seed in SEEDS if (OUT / f"seed_{seed}/completed.json").is_file()]
    if not complete:
        return
    scores = pd.concat([pd.read_csv(path / "metrics.csv") for path in complete], ignore_index=True)
    episodes = pd.concat([pd.read_csv(path / "episode_changes.csv") for path in complete], ignore_index=True)
    stats = ["ap", "f1", "tp", "fp", "detected_episodes"]
    before = scores.loc[scores.model.eq(BASE_LABEL), ["seed", "rule", *stats]]
    after = scores.loc[scores.model.ne(BASE_LABEL), ["seed", "rule", "model", *stats]]
    paired = after.merge(before, on=["seed", "rule"], suffixes=("_mixture", "_baseline"), validate="many_to_one")
    paired = paired.merge(episodes, on=["seed", "rule", "model"], validate="one_to_one")
    for field in stats:
        paired[f"delta_{field}"] = paired[f"{field}_mixture"] - paired[f"{field}_baseline"]
    rows = []
    for (model, rule), group in paired.groupby(["model", "rule"], sort=True):
        epsilon = 1e-12
        higher_f1 = group.delta_f1.gt(epsilon)
        fewer_fp = group.delta_fp.lt(0)
        no_extra_fp = group.delta_fp.le(0)
        new_row = dict(model=model, rule=rule, completed_seeds=len(group),
                       f1_improved=int(higher_f1.sum()), ap_improved=int(group.delta_ap.gt(epsilon).sum()),
                       tp_improved=int(group.delta_tp.gt(0).sum()), fp_reduced=int(fewer_fp.sum()),
                       same_or_more_episodes=int(group.delta_detected_episodes.ge(0).sum()),
                       all_original_episodes_retained=int(group.lost.eq(0).sum()),
                       f1_up_no_extra_fp=int((higher_f1 & no_extra_fp).sum()),
                       f1_up_fewer_fp=int((higher_f1 & fewer_fp).sum()),
                       f1_up_fewer_fp_no_episode_count_loss=int(
                           (higher_f1 & fewer_fp & group.delta_detected_episodes.ge(0)).sum()),
                       f1_up_fewer_fp_all_original_episodes_retained=int(
                           (higher_f1 & fewer_fp & group.lost.eq(0)).sum()))
        for measure in stats:
            delta = group[f"delta_{measure}"]
            new_row[f"{measure}_mean_delta"] = delta.mean()
            new_row[f"{measure}_median_delta"] = delta.median()
            new_row[f"{measure}_q25_delta"] = delta.quantile(0.25)
            new_row[f"{measure}_q75_delta"] = delta.quantile(0.75)
            new_row[f"{measure}_min_delta"] = delta.min()
            new_row[f"{measure}_max_delta"] = delta.max()
        rows.append(new_row)
    result = pd.DataFrame(rows)
    write_csv(scores, OUT / "complete_seed_metrics.csv")
    write_csv(paired, OUT / "paired_seed_results.csv")
    write_csv(result, OUT / "stability_summary.csv")
    display = ["model", "rule", "completed_seeds", "f1_up_fewer_fp", "f1_median_delta", "fp_median_delta"]
    print(result[display].round(5).to_string(index=False), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    torch.set_num_threads(2)
    set_log_level("ERROR")
    OUT.mkdir(parents=True, exist_ok=True)
    panel, manifest = load_diff_panel()
    frozen_settings(manifest)
    known, source = model_rows(panel, cohorts())
    summarize()
    for seed in SEEDS:
        folder = OUT / f"seed_{seed}"
        if (folder / "completed.json").exists():
            continue
        if datetime.now(timezone.utc) >= STOP_NEW_WORK:
            print("Reached 23:50 KST, leaving remaining pairs unstarted.", flush=True)
            break
        folder.mkdir(exist_ok=True)
        try:
            save_seed(seed, known, source, folder)
        except TimeoutError as stopped:
            print(str(stopped), flush=True)
            break
        summarize()
    print(f"completed {sum((OUT / f'seed_{seed}/completed.json').exists() for seed in SEEDS)}/{len(SEEDS)} seeds", flush=True)


if __name__ == "__main__":
    main()
