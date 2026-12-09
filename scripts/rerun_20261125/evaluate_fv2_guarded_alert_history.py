"""Replay one locked guard using 16 predetermined voters and prior-year outcomes."""

from datetime import datetime, timezone
import faulthandler
import json
import time

from neuralprophet import set_log_level
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_fv2_logit_historical_mixtures import HISTORY_FILE
from evaluate_fv2_neuralprophet_logit_path import DATE, KEYS, LABELS, OUT as DOSE_OUT, ROOT, column, fit_probabilities, model_rows
from evaluate_fv2_next_distribution_rank import FOLDS
from evaluate_fv2_next_guarded_alert_reduction import BASE, decisions, hit_days, label, measure
from evaluate_fv2_next_logit_path_mixture import annual
from evaluate_fv2_next_np_seed_pool import read_scores
from evaluate_fv2_np_early_annual_mixtures import OUT as EARLY


OUT = ROOT / "model_results/fv2_next_np_guard_history"
SEEDS = tuple(range(27100, 27116))
DOSES = (10, 20, 40)
YEAR_ORDER = (2021, 2022, 2023, 2024, 2020, 2019, 2018, 2017)
STOP = datetime.fromisoformat("2026-12-09T23:28:00+09:00")
RAW_MODEL = "raw_mean_01_02_04"
STRICT_MODEL = "no_penalty"
RAW = (RAW_MODEL, 5.0, 0.05)
STRICT = (STRICT_MODEL, 0.30, 0.05)
FAMILIES = (RAW_MODEL, STRICT_MODEL)
VOTE_COLUMNS = [f"voter_{seed}" for seed in SEEDS]
IDENTITY = KEYS + ["spike_label", "run_id"]


def write_table(frame, path):
    pending = path.with_name(path.name + ".part")
    frame.to_csv(pending, index=False, encoding="utf-8-sig",
                 compression="gzip" if path.suffix == ".gz" else None)
    pending.replace(path)


def freeze_plan(manifest):
    plan = {
        "source_sha256": manifest["sha256"], "seeds": list(SEEDS),
        "raw_average_lambdas": [dose / 1000 for dose in DOSES], "frozen_guard": label(RAW),
        "voter_discreteness": "agreeing fraction <=.05 means zero of 16, versus at most two of 40",
        "baseline": "existing seed 20261204, lambda zero; positive original probability margin",
        "calibration": "preceding calendar year predictions only, each model and crop threshold selected on resolved nonspike cases at 10% maximum",
        "forecast_fit": "strictly prior to January 1 of prediction year, same 30 epoch direct NeuralProphet",
        "historical_execution_order": list(YEAR_ORDER), "no_new_fits_after_kst": STOP.isoformat(),
        "frozen_2025": "quarter Q2-Q4 cutoff replays on Jan-2025-fit scores with only labels resolved before quarter",
        "frozen_2026": "thresholds from previously fixed full 2025 predictions, same 1,099 test rows, all measures descriptive",
        "notes": "No selection. 2025/2026 include the second previously locked strict rule as a cached-data check.",
    }
    dest = OUT / "protocol_before_training.json"
    if dest.exists():
        assert json.loads(dest.read_text(encoding="utf-8"))["settings"] == plan
    else:
        dest.write_text(json.dumps(dict(locked_utc=datetime.now(timezone.utc).isoformat(), settings=plan),
                                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def describe(ledger, n):
    results = measure(ledger)
    baseline = measure(ledger.assign(alert=ledger.baseline))
    before = hit_days(ledger, "baseline")
    after = hit_days(ledger, "alert")
    former = ledger.spike_label.eq(1) & ledger.baseline
    later = ledger.spike_label.eq(1) & ledger.alert
    return dict(
        n_voters=n, **results,
        baseline_tp=baseline["tp"], baseline_fp=baseline["fp"], baseline_f1=baseline["f1"],
        baseline_detected=baseline["detected"], retained_first_dates=int((after.reindex(before.index) == before).sum()),
        exact_true_dates=bool(former.equals(later)), exact_incident_first_dates=bool(before.equals(after)),
    )


def compare_cached_current():
    summaries, quarters, frames = [], [], []
    prior = annual()[IDENTITY + [BASE]].sort_values(KEYS, ignore_index=True)
    test = pd.read_csv(DOSE_OUT / "test_scores.csv", usecols=IDENTITY + [BASE], parse_dates=KEYS[1:],
                       float_precision="round_trip").sort_values(KEYS, ignore_index=True)
    for seeds in (SEEDS, tuple(range(27100, 27140))):
        valid_keys, valid_inputs = read_scores(seeds, "validation", FAMILIES)
        test_keys, test_inputs = read_scores(seeds, "test", FAMILIES)
        pd.testing.assert_frame_equal(valid_keys, prior[IDENTITY], check_dtype=False)
        pd.testing.assert_frame_equal(test_keys, test[IDENTITY], check_dtype=False)
        for spec in (RAW, STRICT):
            recent = []
            for begin, end in zip(FOLDS[1:-1], FOLDS[2:], strict=True):
                hist = np.flatnonzero(prior.resolved_at.lt(begin))
                look = np.flatnonzero(prior[DATE].ge(begin) & prior[DATE].lt(end))
                local = decisions(prior.iloc[hist], prior.iloc[look], spec,
                                  {k: v[hist] for k, v in valid_inputs.items()},
                                  {k: v[look] for k, v in valid_inputs.items()})
                stats = describe(local, len(seeds))
                quarters.append(dict(year=2025, quarter=str(begin.date()), guard=label(spec), **stats))
                recent.append(local)
            extended = pd.concat(recent, ignore_index=True).sort_values(KEYS, ignore_index=True)
            assert (len(extended), int(extended.spike_label.sum())) == (899, 124)
            final = decisions(prior, test, spec, valid_inputs, test_inputs)
            for year, kind, ledger in ((2025, "fixed_2025_quarter_screens", extended),
                                        (2026, "fixed_2026_followup", final)):
                summaries.append(dict(year=year, evaluation=kind, guard=label(spec), **describe(ledger, len(seeds))))
                frames.append(ledger.assign(year=year, evaluation=kind, guard=label(spec), n_voters=len(seeds),
                                            agreeing_voters=np.rint(len(seeds) * ledger.agreeing_fraction).astype(int)))
    table = pd.DataFrame(summaries)
    write_table(table, OUT / "fixed_2025_2026_subset_comparison.csv")
    write_table(pd.DataFrame(quarters), OUT / "fixed_2025_quarter_comparison.csv")
    write_table(pd.concat(frames, ignore_index=True), OUT / "fixed_2025_2026_alert_ledgers.csv.gz")
    fields = ["year", "n_voters", "guard", "baseline_tp", "baseline_fp", "tp", "fp", "lost_tp",
              "lost_episode", "first_delayed", "removed_fp"]
    print(table[fields].to_string(index=False), flush=True)


def old_calendars():
    field = column(0, "seed_first")
    earlier = pd.read_csv(EARLY / "early_pair_scores.csv.gz", usecols=LABELS + ["seed", field],
                          parse_dates=KEYS[1:], float_precision="round_trip")
    earlier = earlier.loc[earlier.seed.eq(20261204) & earlier[DATE].dt.year.le(2020)].drop(columns="seed")
    later = pd.read_csv(HISTORY_FILE, usecols=LABELS + [field], parse_dates=KEYS[1:], float_precision="round_trip")
    combined = pd.concat([earlier, later], ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert sorted(combined[DATE].dt.year.unique()) == sorted(YEAR_ORDER)
    assert combined.resolved_at.dt.year.eq(combined[DATE].dt.year).all()
    assert not combined.duplicated(KEYS).any()
    return combined


def train_year(known, query, year, *, output=OUT, doses=DOSES):
    start = pd.Timestamp(year=year, month=1, day=1)
    learning = known.loc[known.resolved_at.lt(start)]
    sample = query.loc[query[DATE].dt.year.eq(year)].reset_index(drop=True)
    accum = sample[LABELS].copy()
    began = time.perf_counter()
    runs = 0
    for seed, voter in zip(SEEDS, VOTE_COLUMNS, strict=True):
        pieces = []
        for crop, held in sample.groupby("item", sort=True):
            cache = output / "score_cache" / str(year) / str(seed) / f"{crop}.csv"
            if cache.exists():
                saved = pd.read_csv(cache, parse_dates=KEYS[1:], float_precision="round_trip")
                pd.testing.assert_frame_equal(saved[IDENTITY], held[IDENTITY].reset_index(drop=True))
                pieces.append(saved)
                continue
            history = learning.loc[learning.item.eq(crop)]
            assert history.resolved_at.max() < start <= held[DATE].min()
            cache.parent.mkdir(parents=True, exist_ok=True)
            saved = held[IDENTITY].reset_index(drop=True)
            components = []
            for dose in doses:
                if datetime.now(timezone.utc) >= STOP:
                    print(f"Stop launching fits at 23:28 KST, {year} {seed} {crop} may remain partial.", flush=True)
                    return None
                faulthandler.dump_traceback_later(150)
                try:
                    prob = fit_probabilities(history, held, dose, seed)
                finally:
                    faulthandler.cancel_dump_traceback_later()
                saved[f"lambda_{dose:03d}"] = prob
                components.append(prob)
                runs += 1
            saved[voter] = np.mean(components, axis=0)
            assert np.isfinite(saved[voter]).all()
            write_table(saved, cache)
            pieces.append(saved)
        votes = pd.concat(pieces, ignore_index=True).sort_values(KEYS, ignore_index=True)
        pd.testing.assert_frame_equal(votes[IDENTITY], sample[IDENTITY])
        accum[voter] = votes[voter]
        print(f"{year} seed {seed}: {len(sample)} complete scores, {runs} newly trained fits", flush=True)
    print(f"{year}: {len(VOTE_COLUMNS)} voters complete in {time.perf_counter()-began:.1f}s", flush=True)
    return accum


def replay_available(baseline, *, output=OUT, spec=RAW):
    results, overlap = [], []
    for year in range(2018, 2025):
        candidates = {n: output / f"votes_{n}.csv.gz" for n in (year - 1, year)}
        if not all(path.exists() for path in candidates.values()):
            continue
        years = {}
        for n, path in candidates.items():
            votes = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
            original = baseline.loc[baseline[DATE].dt.year.eq(n)].reset_index(drop=True)
            pd.testing.assert_frame_equal(votes[IDENTITY], original[IDENTITY])
            years[n] = votes.assign(**{BASE: original[BASE]})
        previous, current = years[year - 1], years[year]
        assert previous.resolved_at.max() < current[DATE].min()
        family = spec[0]
        revised = decisions(previous, current, spec, {family: previous[VOTE_COLUMNS].to_numpy()},
                            {family: current[VOTE_COLUMNS].to_numpy()})
        stats = describe(revised, len(SEEDS))
        results.append(dict(year=year, calibration_year=year - 1, guard=label(spec), **stats))
        votes = np.rint(revised.agreeing_fraction * len(SEEDS)).astype(int)
        assert votes.loc[revised.baseline & ~revised.alert].eq(0).all()
        write_table(revised.assign(agreeing_voters=votes), output / f"historical_alerts_{year}.csv.gz")
        before = hit_days(revised, "baseline")
        after = hit_days(revised, "alert")
        changes = pd.concat([before.rename("first_original"), after.rename("first_guarded")], axis=1).reset_index()
        changes["year"] = year
        overlap.append(changes)
    if results:
        table = pd.DataFrame(results)
        write_table(table, output / "annual_guard_metrics.csv")
        write_table(pd.concat(overlap, ignore_index=True), output / "annual_first_dates.csv")
        fields = ["year", "baseline_tp", "baseline_fp", "tp", "fp", "lost_tp", "lost_episode", "first_delayed"]
        print(table[fields].to_string(index=False), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    set_log_level("ERROR")
    panel, manifest = load_diff_panel()
    freeze_plan(manifest)
    compare_cached_current()
    baseline = old_calendars()
    known, query = model_rows(panel, baseline[LABELS])
    replay_available(baseline)
    for year in YEAR_ORDER:
        path = OUT / f"votes_{year}.csv.gz"
        if path.exists():
            continue
        if datetime.now(timezone.utc) >= STOP:
            break
        votes = train_year(known, query, year)
        if votes is None:
            break
        write_table(votes, path)
        replay_available(baseline)
    print("Completed calendar score years:", [year for year in YEAR_ORDER if (OUT / f"votes_{year}.csv.gz").exists()],
          flush=True)


if __name__ == "__main__":
    main()
