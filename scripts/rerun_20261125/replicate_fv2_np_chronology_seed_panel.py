"""Replicate fixed NeuralProphet recipes jointly across time and initializations."""

import argparse
from datetime import datetime, timezone
import faulthandler
import hashlib
import json
import time

from neuralprophet import set_log_level
import numpy as np
import pandas as pd
from pytorch_lightning import callbacks as pl_callbacks
from threadpoolctl import threadpool_limits
import torch

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_fv2_neuralprophet_logit_path import DATE, KEYS, LABELS, ROOT, fit_probabilities, model_rows
import evaluate_fv2_next_distribution_rank as evaluation
from evaluate_fv2_next_np_crop_assignment import OUT as ASSIGNMENTS
from evaluate_fv2_np_assignment_history import compare_episodes
from evaluate_fv2_np_epoch_historical import load_history
from replicate_fv2_next_np_epoch_average import OUT as EPOCH_ARCHIVE, SOURCE as PATH_ARCHIVE, train


OUT = ROOT / "model_results/fv2_overnight_np_chronology_seed_panel"
GUARD_ARCHIVE = ROOT / "model_results/fv2_next_np_guard_history"
MAP_LOCK = ASSIGNMENTS / "selection_2025.json"
STOP = datetime.fromisoformat("2026-12-10T08:45:00+09:00")
STAGES = (tuple(range(27100, 27116)), tuple(range(27116, 27140)), tuple(range(27200, 27240)))
SEEDS = tuple(seed for group in STAGES for seed in group)
YEARS_TO_SCORE = tuple(range(2017, 2027))
HISTORICAL = tuple(range(2018, 2025))
ASSESS = (*HISTORICAL, 2026)
IDENTITY = KEYS + ["spike_label", "run_id"]
DOSES = (0, 10, 20, 40)
FIELDS = ("baseline", "ridge_last", "ridge_average15", "mean3")
SCORE_FIELDS = [f"lambda_{dose:03d}" for dose in DOSES] + ["ridge_average15"]
SYMBOLS = (("map_F1", "F1"), ("map_AP", "AP"))
POLICIES = ("previous_annual_cutoff", "equal116")


class StopFitting(Exception):
    pass


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_scores(path):
    return pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")


def atomic_json(data, path):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def atomic_table(frame, path):
    pending = path.with_suffix(".part")
    frame.to_csv(pending, index=False, encoding="utf-8-sig",
                 compression={"method": "gzip", "mtime": 1} if path.suffix == ".gz" else None)
    pending.replace(path)


def map_recipes():
    original = json.loads(MAP_LOCK.read_text(encoding="utf-8"))
    assert original["F1"] == original["preserve_all_alert_dates"]
    crops = tuple(original["baseline"])
    recipes = {name: dict.fromkeys(crops, name) for name in FIELDS}
    for key, source in SYMBOLS:
        recipes[key] = {}
        for crop, weights in original[source].items():
            supported = [name for name, value in weights.items() if value == 1]
            assert len(supported) == 1 and supported[0] in FIELDS and sum(weights.values()) == 1
            recipes[key][crop] = supported[0]
    return recipes


def lock_protocol(out, panel_hash, recipes):
    settings = dict(
        dataset_sha256=panel_hash, map_sha256=digest(MAP_LOCK), replicas=[list(s) for s in STAGES],
        recipes=recipes, outcome="Actual price exactly seven calendar days forward >=1.2× issue price",
        test_years=list(ASSESS), fits="At each Jan 1 cutoff, training outcomes strictly resolved before it",
        annual_cutoff="Prior year's resolved nonspike empirical 10% upper-tail boundary by model and crop",
        budget="Retrospective 29 alerts per crop and year; descending score, then earliest date",
        first_dates="Same crop/episode membership and exact first correctly alerted issue date",
        first_stage="Reuse signed recent and cached older fits, retrain older lambda 0.02 to record epoch average",
        second_stage="Train remaining historical fits from fixed seeds 27116–27139 and reuse signed recent",
        third_stage="Independent, predetermined seeds 27200–27239; fit all necessary vintages",
        reporting="Historical dates, original-seed panel, and fresh panel tabulated separately; no outcome selection",
        no_new_fits_after=STOP.isoformat(),
    )
    path = out / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))["settings"] == settings
    else:
        atomic_json(dict(locked_utc=datetime.now(timezone.utc).isoformat(), settings=settings), path)


def fixed_query():
    _, history = load_history()
    locked = pd.concat([history, cohorts()[LABELS]], ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert not locked.duplicated(KEYS).any()
    assert (locked.resolved_at - locked[DATE]).eq(pd.Timedelta(days=7)).all()
    assert locked.spike_label.eq(locked.actual_price.ge(1.2 * locked.origin_price)).all()
    assert locked[DATE].dt.year.eq(locked.resolved_at.dt.year).all()
    fixed = locked.groupby(locked[DATE].dt.year).spike_label.agg(["size", "sum"])
    assert fixed.loc[2025].tolist() == [1191, 133]
    assert fixed.loc[2026].tolist() == [1099, 126]
    assert fixed.index.tolist() == list(YEARS_TO_SCORE)
    return locked


def same_rows(saved, query):
    pd.testing.assert_frame_equal(saved[IDENTITY].reset_index(drop=True),
                                  query[IDENTITY].reset_index(drop=True), check_dtype=False)


def historical_path(query, year, seed, crop):
    raw = GUARD_ARCHIVE / "score_cache" / str(year) / str(seed) / f"{crop}.csv"
    base = GUARD_ARCHIVE / "strict_replay" / "score_cache" / str(year) / str(seed) / f"{crop}.csv"
    reg, zero = read_scores(raw), read_scores(base)
    same_rows(reg, query)
    same_rows(zero, query)
    scores = {"lambda_000": zero.lambda_000.to_numpy()}
    scores.update({f"lambda_{dose:03d}": reg[f"lambda_{dose:03d}"].to_numpy() for dose in DOSES[1:]})
    np.testing.assert_allclose(reg[f"voter_{seed}"], reg[[f"lambda_{d:03d}" for d in DOSES[1:]]].mean(axis=1),
                               rtol=0, atol=1e-15)
    return scores


def recent_path(seed, year, held):
    split = "validation" if year == 2025 else "test"
    original = PATH_ARCHIVE / f"seed_{seed}" / f"{split}_scores.csv"
    signed = json.loads((original.parent / "completed.json").read_text(encoding="utf-8"))
    assert signed["score_sha256"][split] == digest(original)
    primary = read_scores(original).sort_values(KEYS, ignore_index=True)
    scored = []
    for crop, crop_rows in held.groupby("item", sort=True):
        path = EPOCH_ARCHIVE / f"seed_{seed}" / f"{split}_{crop}.csv"
        epoch = read_scores(path)
        same_rows(epoch, crop_rows)
        raw = primary.loc[primary.item.eq(crop)].reset_index(drop=True)
        same_rows(raw, crop_rows)
        checked = {"lambda_000": raw.no_penalty.to_numpy(), "ridge_average15": epoch.last15.to_numpy()}
        checked.update({f"lambda_{dose:03d}": raw[f"penalty_{dose:03d}_seed_first"].to_numpy()
                        for dose in DOSES[1:]})
        np.testing.assert_array_equal(epoch.no_penalty, checked["lambda_000"])
        np.testing.assert_array_equal(epoch.penalty_020_seed_first, checked["lambda_020"])
        np.testing.assert_allclose(raw.raw_mean_01_02_04,
                                   raw[[f"penalty_{d:03d}_seed_first" for d in DOSES[1:]]].mean(axis=1),
                                   rtol=0, atol=1e-15)
        scored.append(crop_rows[LABELS].assign(**checked))
    return pd.concat(scored, ignore_index=True).sort_values(KEYS, ignore_index=True)


def guarded_fit(function, *args):
    if datetime.now(timezone.utc) >= STOP:
        raise StopFitting
    faulthandler.dump_traceback_later(180)
    try:
        return function(*args)
    finally:
        faulthandler.cancel_dump_traceback_later()


def source_for(seed, year):
    if year >= 2025 and seed in (*STAGES[0], *STAGES[1]):
        return "recent_archive"
    if year <= 2024 and seed in STAGES[0]:
        return "historical_archive"
    return "refit"


def score_year(directory, known, sample, year, seed):
    cutoff = pd.Timestamp(year=year, month=1, day=1)
    source = source_for(seed, year)
    target = directory / f"scores_{year}.csv.gz"
    if target.exists():
        cached = read_scores(target)
        same_rows(cached, sample)
        return cached, 0
    if source == "recent_archive":
        frame = recent_path(seed, year, sample)
        atomic_table(frame, target)
        return frame, 0

    before = known.loc[known.resolved_at.lt(cutoff)]
    pieces = []
    fit_count = 0
    workspace = directory / "crop_cache" / str(year)
    workspace.mkdir(parents=True, exist_ok=True)
    for crop, query in sample.groupby("item", sort=True):
        path = workspace / f"{crop}.csv.gz"
        if path.exists():
            frame = read_scores(path)
            same_rows(frame, query)
        else:
            train_rows = before.loc[before.item.eq(crop)]
            assert train_rows.resolved_at.max() < cutoff <= query[DATE].min()
            known_scores = (historical_path(query, year, seed, crop)
                            if source == "historical_archive" else {})
            if not known_scores:
                for dose in (0, 10, 40):
                    known_scores[f"lambda_{dose:03d}"] = guarded_fit(fit_probabilities, train_rows, query, dose, seed)
                    fit_count += 1
            last, average = guarded_fit(train, train_rows, query, seed)
            fit_count += 1
            if "lambda_020" in known_scores:
                np.testing.assert_allclose(last, known_scores["lambda_020"], rtol=1e-7, atol=1e-7)
            else:
                known_scores["lambda_020"] = last
            known_scores["ridge_average15"] = average
            frame = query[LABELS].assign(**known_scores)
            assert np.isfinite(frame[SCORE_FIELDS].to_numpy()).all()
            atomic_table(frame, path)
        pieces.append(frame)
    frame = pd.concat(pieces, ignore_index=True).sort_values(KEYS, ignore_index=True)
    same_rows(frame, sample)
    atomic_table(frame, target)
    return frame, fit_count


def score_fields(panel):
    return panel.assign(
        baseline=panel.lambda_000, ridge_last=panel.lambda_020,
        mean3=panel[["lambda_010", "lambda_020", "lambda_040"]].mean(axis=1),
    )


def score_recipe(p, recipe):
    out = np.empty(len(p), dtype=np.float64)
    for crop, rows in p.groupby("item", sort=True).indices.items():
        out[rows] = p[recipe[crop]].to_numpy()[rows]
    return p[IDENTITY].assign(score=out)


def seed_note(seed):
    return "original_40" if seed < STAGES[2][0] else "independent_40"


def chosen_flags(prior, current):
    flags = current.score.gt(current.item.map(evaluation.cuts(prior))).to_numpy()
    budget = evaluation.budget(current, 29)
    assert budget.sum() == 116
    return dict(zip(POLICIES, (flags, budget), strict=True))


def first_hits(current, positive_alarm):
    return current.loc[positive_alarm].groupby(["item", "run_id"])[DATE].min()


def compare_year(seed, year, prior, now, recipes):
    assert prior.resolved_at.max() < now[DATE].min()
    assert len(prior) and len(now)
    y = now.spike_label.to_numpy(dtype=bool)
    outcome, values = [], {}
    for name, recipe in recipes.items():
        p, x = score_recipe(prior, recipe), score_recipe(now, recipe)
        for policy, alarm in chosen_flags(p, x).items():
            stats = evaluation.summarize(x, alarm)
            hits = y & alarm
            record = dict(seed=seed, panel=seed_note(seed), year=year, method=name, policy=policy, **stats)
            outcome.append(record)
            values[name, policy] = (record, hits, first_hits(x, hits))
    pairs = []
    candidates = [("baseline", name) for name in recipes if name != "baseline"]
    candidates.extend([("ridge_last", "ridge_average15"), ("map_F1", "map_AP")])
    for base, tested in candidates:
        for policy in POLICIES:
            before, before_hits, before_date = values[base, policy]
            after, after_hits, after_date = values[tested, policy]
            counts = compare_episodes(before_date, after_date)
            overlap = int((before_hits & after_hits).sum())
            pairs.append(dict(
                seed=seed, panel=seed_note(seed), year=year, policy=policy, baseline=base, method=tested,
                positives=before["positives"], baseline_tp=before["tp"], baseline_fp=before["fp"],
                tp=after["tp"], fp=after["fp"],
                **{f"delta_{key}": after[key] - before[key] for key in ("ap", "auc", "f1", "tp", "fp", "detected")},
                true_dates_retained=overlap, true_dates_lost=int(before_hits.sum()) - overlap,
                true_dates_added=int(after_hits.sum()) - overlap,
                exact_true_dates=bool(np.array_equal(before_hits, after_hits)),
                all_old_first_dates_preserved=counts["same_first"] == len(before_date),
                exact_first_date_set=before_date.equals(after_date), **counts,
            ))
    return outcome, pairs


def prepare_seed(out, known, query, seed, recipes):
    directory = out / f"seed_{seed}"
    directory.mkdir(exist_ok=True)
    tables = {}
    start = time.perf_counter()
    newly_fitted = 0
    for year in YEARS_TO_SCORE:
        sample = query.loc[query[DATE].dt.year.eq(year)].reset_index(drop=True)
        result, fitted = score_year(directory, known, sample, year, seed)
        tables[year] = score_fields(result)
        newly_fitted += fitted
        print(f"seed={seed}, year={year}, rows={len(result)}, new_fits={fitted}", flush=True)
    complete = [compare_year(seed, year, tables[year - 1], tables[year], recipes) for year in ASSESS]
    for part, key in (("metrics.csv", 0), ("paired.csv", 1)):
        atomic_table(pd.DataFrame([row for result in complete for row in result[key]]), directory / part)
    marker = dict(
        seed=seed, fitted_this_launch=newly_fitted, elapsed_seconds=round(time.perf_counter() - start, 2),
        files={file: digest(directory / file) for file in ("metrics.csv", "paired.csv")},
    )
    atomic_json(marker, directory / "complete.json")
    print(f"completed seed={seed}, newly fitted {newly_fitted} in {marker['elapsed_seconds']:.1f}s", flush=True)


BY_SEED = ["seed", "panel", "policy", "baseline", "method"]
BY_PANEL = BY_SEED[1:]
DELTA_COLUMNS = ["delta_ap", "delta_f1", "delta_tp", "delta_fp", "delta_detected"]


def pooled_by_seed(pairs):
    groups = pairs.groupby(BY_SEED, sort=True)
    fields = ["delta_tp", "delta_fp", "delta_detected", "lost", "new", "earlier", "later"]
    total = groups[["positives", "tp", "fp", "baseline_tp", "baseline_fp", *fields]].sum()
    before = 2 * total.baseline_tp / (total.positives + total.baseline_tp + total.baseline_fp)
    after = 2 * total.tp / (total.positives + total.tp + total.fp)
    exact = groups[["exact_true_dates", "all_old_first_dates_preserved", "exact_first_date_set"]].all()
    return total[fields].assign(n_years=groups.size(), delta_f1=after - before,
                                delta_ap=groups.delta_ap.mean()).join(exact).reset_index()


def summarize_variation(frame, groups):
    records = []
    for keys, data in frame.groupby(groups, sort=True):
        record = dict(zip(groups, keys, strict=True), n_seeds=len(data))
        record.update(
            ap_better=int(data.delta_ap.gt(1e-12).sum()), f1_better=int(data.delta_f1.gt(1e-12).sum()),
            fp_lower=int(data.delta_fp.lt(0).sum()),
            more_hit_and_fewer_fp=int((data.delta_tp.gt(0) & data.delta_fp.lt(0)).sum()),
            f1_better_and_fewer_fp=int((data.delta_f1.gt(1e-12) & data.delta_fp.lt(0)).sum()),
            exact_true_alert_dates=int(data.exact_true_dates.sum()),
            all_old_first_dates_preserved=int(data.all_old_first_dates_preserved.sum()),
            exact_first_date_set=int(data.exact_first_date_set.sum()),
            fewer_fp_same_true_and_first=int((data.delta_fp.lt(0) & data.exact_true_dates
                                                & data.exact_first_date_set).sum()),
        )
        for var in [*DELTA_COLUMNS, "lost", "new", "earlier", "later"]:
            quantiles = data[var].quantile([.025, .25, .5, .75, .975])
            for suffix, value in zip(("p025", "p25", "median", "p75", "p975"), quantiles, strict=True):
                record[f"{var}_{suffix}"] = value
        records.append(record)
    return pd.DataFrame(records)


def output_summary(out):
    done, raw, paired = [], [], []
    for seed in SEEDS:
        directory = out / f"seed_{seed}"
        marker = directory / "complete.json"
        if not marker.is_file():
            continue
        saved = json.loads(marker.read_text(encoding="utf-8"))
        assert saved["seed"] == seed
        for file, block in (("metrics.csv", raw), ("paired.csv", paired)):
            path = directory / file
            assert digest(path) == saved["files"][file]
            table = pd.read_csv(path)
            assert set(table.year) == set(ASSESS) and table.seed.eq(seed).all()
            block.append(table)
        done.append(seed)
    if not done:
        return []
    pairs = pd.concat(paired, ignore_index=True)
    atomic_table(pd.concat(raw, ignore_index=True), out / "per_seed_year_metrics.csv")
    atomic_table(pairs, out / "per_seed_year_paired_changes.csv")
    historical = pairs.loc[pairs.year.isin(HISTORICAL)]
    by_seed = pd.concat([
        pooled_by_seed(historical).assign(period="2018_2024"),
        pooled_by_seed(pairs.loc[pairs.year.eq(2026)]).assign(period="2026"),
    ], ignore_index=True)
    atomic_table(by_seed, out / "paired_by_seed_and_period.csv")
    atomic_table(summarize_variation(by_seed, ["period", *BY_PANEL]), out / "empirical_seed_variation.csv")
    atomic_table(summarize_variation(pairs, ["year", *BY_PANEL]), out / "chronological_year_differences.csv")
    loo = [pooled_by_seed(historical.loc[historical.year.ne(year)]).assign(held_out_year=year) for year in HISTORICAL]
    atom = pd.concat(loo, ignore_index=True)
    atomic_table(summarize_variation(atom, ["held_out_year", *BY_PANEL]), out / "leave_one_year_out_variation.csv")
    return done


def preflight(known, query, recipes):
    this = query.loc[query[DATE].dt.year.eq(2017)].reset_index(drop=True)
    crops = tuple(sorted(this.item.unique()))
    assert len(crops) == 4 and all(set(recipe) == set(crops) for recipe in recipes.values())
    historical_files = 0
    for seed in STAGES[0]:
        for year in YEARS_TO_SCORE[:-2]:
            for crop in crops:
                path = str(year), str(seed), f"{crop}.csv"
                for base in (GUARD_ARCHIVE, GUARD_ARCHIVE / "strict_replay"):
                    assert (base / "score_cache").joinpath(*path).is_file()
                    historical_files += 1
    signed_recent = 0
    for seed in (*STAGES[0], *STAGES[1]):
        for year in YEARS_TO_SCORE[-2:]:
            sample = query.loc[query[DATE].dt.year.eq(year)].reset_index(drop=True)
            assert len(recent_path(seed, year, sample)) == len(sample)
            signed_recent += 1
    snapshots = [score_fields(recent_path(STAGES[0][0], year, query.loc[query[DATE].dt.year.eq(year)]))
                 for year in YEARS_TO_SCORE[-2:]]
    results, differences = compare_year(STAGES[0][0], 2026, *snapshots, recipes)
    assert len(results) == 12 and len(differences) == 14
    checked = pooled_by_seed(pd.DataFrame(differences))
    assert len(summarize_variation(checked, BY_PANEL)) == len(differences)
    for crop, block in this.groupby("item", sort=True):
        historical_path(block, 2017, STAGES[0][0], crop)
    for year in YEARS_TO_SCORE:
        cutoff = pd.Timestamp(year=year, month=1, day=1)
        before = known.loc[known.resolved_at.lt(cutoff)]
        sample = query.loc[query[DATE].dt.year.eq(year)]
        assert before.resolved_at.max() < cutoff <= sample[DATE].min()
        assert before.groupby("item").spike_label.nunique().eq(2).all()
        print(f"year={year}, training_rows={len(before)}, scoring_rows={len(sample)}, spikes={sample.spike_label.sum()}",
              flush=True)
    print(f"Preflight passed: {historical_files} historical files and {signed_recent} signed recent seed vintages. "
          "Planned new fits: 512 + 3072 + 6400. No fitting performed.", flush=True)


def write_progress(out, done, reason, active=None):
    atomic_json(dict(
        updated_utc=datetime.now(timezone.utc).isoformat(), status=reason, active_seed=active,
        stages=[dict(first_seed=pool[0], last_seed=pool[-1], finished=[s for s in pool if s in done])
                for pool in STAGES],
    ), out / "progress.json")


def can_start(out, seed):
    clock = datetime.now(timezone.utc)
    if clock >= STOP:
        return False
    partial = (out / f"seed_{seed}" / "crop_cache").is_dir()
    buffer_seconds = 180 if seed in STAGES[0] else 720
    return partial or (STOP - clock).total_seconds() >= buffer_seconds


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.summarize_only:
        assert (OUT / "protocol.json").is_file()
        completed = output_summary(OUT)
        print(f"Summarized complete seeds: {len(completed)}", flush=True)
        return
    torch.set_num_threads(2)
    set_log_level("ERROR")
    if not hasattr(pl_callbacks, "ProgressBarBase"):
        pl_callbacks.ProgressBarBase = pl_callbacks.ProgressBar
    panel, manifest = load_diff_panel()
    known, query = model_rows(panel, fixed_query())
    recipes = map_recipes()
    if args.preflight:
        preflight(known, query, recipes)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    lock_protocol(OUT, manifest["sha256"], recipes)
    done = output_summary(OUT)
    reason = "complete"
    for seed in SEEDS:
        if seed in done:
            continue
        if not can_start(OUT, seed):
            reason = "time_limit_all_completed_seeds_included"
            break
        write_progress(OUT, done, "fitting", seed)
        try:
            prepare_seed(OUT, known, query, seed, recipes)
        except StopFitting:
            reason = "time_limit_partial_seed_saved"
            break
        done = output_summary(OUT)
    write_progress(OUT, done, reason)
    print(f"Completed {len(done)} of {len(SEEDS)} seeded chronology blocks. {reason}", flush=True)


if __name__ == "__main__":
    main()
