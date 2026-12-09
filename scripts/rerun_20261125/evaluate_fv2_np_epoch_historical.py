"""Replay one frozen NeuralProphet weight-average recipe in 2018–2024."""

from datetime import datetime, timezone
import faulthandler
import hashlib
import json

from neuralprophet import set_log_level
import numpy as np
import pandas as pd
from pytorch_lightning import callbacks as pl_callbacks
from threadpoolctl import threadpool_limits
import torch

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_exact7_matched_alert_budget import top_budget
from evaluate_fv2_logit_historical_mixtures import HISTORY_FILE
from evaluate_fv2_neuralprophet_logit_path import DATE, KEYS, LABELS, ROOT, column, fit_probabilities, model_rows
from evaluate_fv2_np_early_annual_mixtures import OUT as EARLY
from replicate_fv2_next_np_epoch_average import train
from summarize_direct_spike_2026 import metrics, select_alerts
from summarize_fv2_logit_policy_stability import weights_within_year


OUT = ROOT / "model_results/fv2_next_np_epoch_history"
SEEDS = (20261204, 18301)
YEARS = tuple(range(2017, 2025))
FIRST_TEST_YEAR = 2018
METHODS = ("unpenalized", "ridge_02_last", "ridge_02_weight_last15")
STOP = datetime.fromisoformat("2026-12-09T23:50:00+09:00")
DEADLINE = datetime.fromisoformat("2026-12-10T00:00:00+09:00")


def load_history():
    old = pd.read_csv(EARLY / "early_pair_scores.csv.gz",
                      parse_dates=KEYS[1:], usecols=LABELS + ["seed", column(0, "seed_first")],
                      float_precision="round_trip")
    recent = pd.read_csv(HISTORY_FILE, parse_dates=KEYS[1:], usecols=LABELS + [column(0, "seed_first")],
                         float_precision="round_trip")
    recent = recent.loc[recent[DATE].dt.year.ge(2022)].assign(seed=SEEDS[0])
    controls = pd.concat([old, recent], ignore_index=True).rename(columns={column(0, "seed_first"): "unpenalized"})
    assert not controls.duplicated(["seed", *KEYS]).any()
    locked = controls.loc[controls.seed.eq(SEEDS[0]), LABELS].sort_values(KEYS, ignore_index=True)
    assert locked[DATE].dt.year.unique().tolist() == list(YEARS)
    assert locked.resolved_at.dt.year.eq(locked[DATE].dt.year).all()
    return controls, locked


def commitment(manifest):
    recipe = ROOT / "scripts/rerun_20261125/replicate_fv2_next_np_epoch_average.py"
    settings = dict(
        dataset_sha256=manifest["sha256"], root_recipe_sha256=hashlib.sha256(recipe.read_bytes()).hexdigest(),
        recipe="ridge_02__initial__weight_last15: average weights at epochs 16–30 in the same fitted run",
        seeds=list(SEEDS), first_calibration=YEARS[0], tests=list(YEARS[1:]),
        identities="exact prior early/policy cohorts, no change to scoring rows or target",
        split="each annual model sees only outcomes resolved before that year",
        decisions="compare frozen last epoch, averaged weights, and unpenalized; no historical selection",
        thresholds="separate cutoff per method and crop from preceding year's scores, calibration nonspike FPR<=10%",
        equal_budget="exactly 29 per crop in each test year, retrospective ranking",
        start_limit_kst=STOP.isoformat(), hard_deadline_kst=DEADLINE.isoformat(),
    )
    path = OUT / "protocol_before_training.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))["settings"] == settings
    else:
        path.write_text(json.dumps(dict(locked_utc=datetime.now(timezone.utc).isoformat(), settings=settings),
                                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def forecast(known, query, controls):
    scored = []
    for seed in SEEDS:
        for year in YEARS:
            if datetime.now(timezone.utc) >= STOP:
                return pd.concat(scored, ignore_index=True)
            begin = pd.Timestamp(year=year, month=1, day=1)
            eligible = known.loc[known.resolved_at.lt(begin)]
            held = query.loc[query[DATE].dt.year.eq(year)]
            prior = controls.loc[controls.seed.eq(seed) & controls[DATE].dt.year.eq(year), KEYS + ["unpenalized"]]
            folder = OUT / "score_cache" / str(seed) / str(year)
            folder.mkdir(parents=True, exist_ok=True)
            pieces = []
            for crop, sample in held.groupby("item", sort=True):
                if datetime.now(timezone.utc) >= DEADLINE:
                    return pd.concat(scored, ignore_index=True)
                path = folder / f"{crop}.csv"
                if path.exists():
                    saved = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
                    pd.testing.assert_frame_equal(saved[LABELS], sample[LABELS].reset_index(drop=True))
                    pieces.append(saved)
                    continue
                fitted = eligible.loc[eligible.item.eq(crop)]
                assert fitted.resolved_at.max() < begin <= sample[DATE].min()
                data = sample[LABELS].merge(prior, on=KEYS, how="left", validate="one_to_one")
                if data.unpenalized.isna().all():
                    data["unpenalized"] = fit_probabilities(fitted, sample, 0, seed)
                    origin = "refit"
                else:
                    assert data.unpenalized.notna().all()
                    origin = "archived"
                faulthandler.dump_traceback_later(180)
                try:
                    last, mean = train(fitted, sample, seed)
                finally:
                    faulthandler.cancel_dump_traceback_later()
                data = data.assign(ridge_02_last=last, ridge_02_weight_last15=mean, control_source=origin)
                assert np.isfinite(data[list(METHODS)].to_numpy()).all()
                pending = path.with_suffix(".part")
                data.to_csv(pending, index=False, encoding="utf-8-sig")
                pending.replace(path)
                pieces.append(data)
                print(f"seed {seed}, {year}, {crop}: fit n={len(fitted)}, scored n={len(sample)}, "
                      f"base {origin}; same 30-epoch path captured", flush=True)
            scored.append(pd.concat(pieces, ignore_index=True).assign(seed=seed))
    return pd.concat(scored, ignore_index=True)


def compare(scores):
    rows, thresholds, episodes, pooled_draws = [], [], [], {}
    for seed, options in scores.groupby("seed", sort=True):
        accumulation = {name: {"positives": [], "tp": [], "fp": [], "equal_tp": []} for name in METHODS}
        for year in range(FIRST_TEST_YEAR, YEARS[-1] + 1):
            prior = options.loc[options[DATE].dt.year.eq(year - 1)].reset_index(drop=True)
            current = options.loc[options[DATE].dt.year.eq(year)].reset_index(drop=True)
            if prior.empty or current.empty:
                continue
            assert prior.resolved_at.max() < current[DATE].min()
            weights = weights_within_year(current, year)
            y = current.spike_label.to_numpy(dtype=bool)
            hits = {}
            for name in METHODS:
                fit = select_alerts(prior, current, "neuralprophet", name, name, "alert")
                thresholds.extend(dict(seed=seed, test_year=year, **row) for row in fit)
                match = np.zeros(len(current), dtype=bool)
                draws = np.zeros(len(weights))
                ranking = current[[DATE, "spike_label", name]].rename(columns={name: "score"})
                for positions in current.groupby("item", sort=True).indices.values():
                    selected, boot, _ = top_budget(ranking, positions, [29], weights)[29]
                    match[selected] = True
                    draws += boot
                assert match.sum() == 116
                alarms = current.alert.to_numpy(dtype=bool)
                paths = accumulation[name]
                for field, value in (("positives", weights @ y), ("tp", weights @ (y & alarms)),
                                     ("fp", weights @ (~y & alarms)), ("equal_tp", draws)):
                    paths[field].append(value)
                for policy, enabled in (("previous_annual_cutoff", alarms), ("equal116", match)):
                    measured = metrics(current, current[name].to_numpy(), enabled)
                    rows.append(dict(seed=seed, year=year, method=name, policy=policy, **measured))
                    hits[name, policy] = current.loc[y & enabled].groupby(["item", "run_id"])[DATE].min()
            for name in METHODS[:2]:
                for policy in ("previous_annual_cutoff", "equal116"):
                    before, after = hits[name, policy], hits["ridge_02_weight_last15", policy]
                    same = before.index.intersection(after.index)
                    episodes.append(dict(seed=seed, year=year, baseline=name, policy=policy, retained=len(same),
                                         new=len(after.index.difference(before.index)),
                                         lost=len(before.index.difference(after.index)),
                                         earlier=int((after.loc[same] < before.loc[same]).sum()),
                                         later=int((after.loc[same] > before.loc[same]).sum())))
        pooled_draws[seed] = accumulation
    return pd.DataFrame(rows), pd.DataFrame(thresholds), pd.DataFrame(episodes), pooled_draws


def report_pooled(table, draw_book):
    all_records = []
    for (seed, name, rule), sample in table.groupby(["seed", "method", "policy"], sort=True):
        tp, fp, fn = [int(sample[field].sum()) for field in ("tp", "fp", "fn")]
        all_records.append(dict(seed=seed, method=name, policy=rule, years=len(sample),
                                tp=tp, fp=fp, fn=fn, detected_episodes=int(sample.detected_episodes.sum()),
                                f1=2 * tp / (2 * tp + fp + fn)))
    confidence = []
    for seed, totals in draw_book.items():
        point = {}
        for name, series in totals.items():
            n, tp, fp, equal_tp = (sum(series[metric]) for metric in ("positives", "tp", "fp", "equal_tp"))
            point[name] = dict(annual_f1=2 * tp / (n + tp + fp), annual_tp=tp, annual_fp=fp,
                               equal116_tp=equal_tp, equal116_f1=2 * equal_tp / (n + 116 * len(series["positives"])))
        last = point[METHODS[-1]]
        for base in METHODS[:2]:
            for metric, values in last.items():
                low, high = np.nanquantile(values - point[base][metric], [0.025, 0.975])
                confidence.append(dict(seed=seed, baseline=base, metric=metric, lower_95=low, upper_95=high))
    return pd.DataFrame(all_records), pd.DataFrame(confidence)


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    set_log_level("ERROR")
    if not hasattr(pl_callbacks, "ProgressBarBase"):
        pl_callbacks.ProgressBarBase = pl_callbacks.ProgressBar
    panel, manifest = load_diff_panel()
    commitment(manifest)
    controls, locked = load_history()
    known, query = model_rows(panel, locked)
    predictions = forecast(known, query, controls)
    predictions.to_csv(OUT / "historical_predictions.csv.gz", index=False, encoding="utf-8-sig")
    result, thresholds, overlap, draws = compare(predictions)
    pooled, intervals = report_pooled(result, draws)
    result.to_csv(OUT / "annual_metrics.csv", index=False, encoding="utf-8-sig")
    thresholds.to_csv(OUT / "thresholds.csv", index=False, encoding="utf-8-sig")
    overlap.to_csv(OUT / "episode_overlap.csv", index=False, encoding="utf-8-sig")
    pooled.to_csv(OUT / "pooled_metrics.csv", index=False, encoding="utf-8-sig")
    intervals.to_csv(OUT / "pooled_intervals.csv", index=False, encoding="utf-8-sig")
    print(pooled.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
