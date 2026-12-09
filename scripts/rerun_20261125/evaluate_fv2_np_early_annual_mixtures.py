"""Replay the two locked mixtures on annual cohorts before 2022."""

import argparse
from datetime import datetime, timezone
import faulthandler
import json
from pathlib import Path

from neuralprophet import set_log_level
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_fv2_logit_historical_mixtures import HISTORY_FILE, MIXTURES
from evaluate_fv2_next_logit_path_mixture import annual, probabilities
from evaluate_fv2_neuralprophet_logit_path import (
    DATE, DOSES_MILLI, HISTORICAL_LOCK, KEYS, LABELS, OUT as DOSE_OUT, ROOT, column, fit_probabilities, model_rows,
)
from recheck_exact7_on_2016_release import read_frozen_crops
from summarize_direct_spike_2026 import metrics, select_alerts


OUT = ROOT / "model_results/fv2_next_np_early_history"
SEEDS = (20261204, 18301)
EARLY = (2017, 2018, 2019, 2020, 2021)
FIELDS = [column(dose, "seed_first") for dose in DOSES_MILLI]
DEADLINE = datetime.fromisoformat("2026-12-10T00:00:00+09:00")
STOP_LAUNCH = datetime.fromisoformat("2026-12-09T23:50:00+09:00")


def early_lock():
    crops, manifest = read_frozen_crops()
    eligible = pd.concat(crops.values(), ignore_index=True).rename(columns={"endpoint_price": "actual_price"})
    start, end = EARLY[0], EARLY[-1]
    exact = eligible.loc[
        eligible[DATE].dt.year.between(start, end) & eligible.resolved_at.dt.year.eq(eligible[DATE].dt.year)
    ].assign(split="past_forward").sort_values(KEYS, ignore_index=True)
    result = exact[LABELS]
    assert not result.duplicated(KEYS).any()
    assert (result.resolved_at - result[DATE]).eq(pd.Timedelta(days=7)).all()
    assert result.spike_label.eq(result.actual_price.ge(1.2 * result.origin_price)).all()
    reference = pd.read_csv(HISTORICAL_LOCK, parse_dates=KEYS[1:], usecols=LABELS[:-1], float_precision="round_trip")
    reference = reference.loc[reference[DATE].dt.year.between(2020, end)
                              & reference.resolved_at.dt.year.eq(reference[DATE].dt.year)]
    known = result.loc[result[DATE].dt.year.ge(2020)].reset_index(drop=True)
    reference = reference.sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(known[LABELS[:3] + ["spike_label", "run_id"]],
                                  reference[LABELS[:3] + ["spike_label", "run_id"]])
    for price in ("origin_price", "actual_price"):
        np.testing.assert_allclose(known[price], reference[price], atol=1e-9, rtol=0)
    return result, manifest


def audit(known, source, out):
    records = []
    for (year, item), held in source.groupby([source[DATE].dt.year, "item"], sort=True):
        cut = pd.Timestamp(year=year, month=1, day=1)
        trained = known.loc[known.item.eq(item) & known.resolved_at.lt(cut)]
        assert trained.spike_label.nunique() == 2
        assert trained.resolved_at.max() < cut <= held[DATE].min()
        assert len(held) > 29
        records.append(dict(year=year, item=item, fit_samples=len(trained), fit_spikes=int(trained.spike_label.sum()),
                            scored_samples=len(held), scored_spikes=int(held.spike_label.sum()),
                            forecast_first_issue=held[DATE].min(), forecast_last_issue=held[DATE].max(),
                            fit_last_target=trained.resolved_at.max()))
    result = pd.DataFrame(records)
    result.to_csv(out / "cohort_audit.csv", index=False, encoding="utf-8-sig")
    print(result[["year", "item", "fit_samples", "fit_spikes", "scored_samples", "scored_spikes"]]
          .to_string(index=False), flush=True)


def freeze(out, manifest, frozen_manifest):
    fixed = {
        "price_and_diff_sha256": manifest["sha256"],
        "parent_weather_panel_sha256": frozen_manifest["sha256"],
        "seeds": list(SEEDS), "calibration_first_year": EARLY[0],
        "early_test_years": list(EARLY[1:]), "same_alarm_count_by_crop": 29,
        "target": "observed price exactly seven calendar days after issue at least 20% above origin price",
        "annual_maturity": "each score kept only if issue and target dates in the same year; fit labels resolved before Jan 1",
        "cutoff": "prior whole year only, nonspike FPR<=10% by crop and variant",
        "calculation": "fixed historical simulation of existing recipes; do not choose models from these results",
        "cohort_provenance": "original frozen common-eligible cohort generator, archive crosscheck for 2020–21",
        "additional_comparison": "existing seed20261204 annual forecasts for 2022–24 and frozen 2026, all matched at 29 alerts per crop",
    }
    path = out / "protocol_before_training.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))["settings"] == fixed
    else:
        path.write_text(json.dumps(dict(locked_utc=datetime.now(timezone.utc).isoformat(), settings=fixed),
                                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def train_early(known, queries, output):
    existing = pd.read_csv(HISTORY_FILE, parse_dates=KEYS[1:], usecols=LABELS + FIELDS,
                           float_precision="round_trip")
    outputs = []
    for seed in SEEDS:
        for year in EARLY:
            start = pd.Timestamp(year=year, month=1, day=1)
            sample = queries.loc[queries[DATE].dt.year.eq(year)]
            if seed == SEEDS[0] and year == 2021:
                saved = existing.loc[existing[DATE].dt.year.eq(year)].reset_index(drop=True)
                pd.testing.assert_frame_equal(saved[LABELS], sample[LABELS].reset_index(drop=True))
                outputs.append(saved.assign(seed=seed))
                continue
            if datetime.now(timezone.utc) >= STOP_LAUNCH:
                print(f"Stopped before {seed} {year} at 23:50 KST.", flush=True)
                return pd.concat(outputs, ignore_index=True)
            eligible = known.loc[known.resolved_at.lt(start)]
            pieces = []
            folder = output / "score_cache" / str(seed) / str(year)
            folder.mkdir(parents=True, exist_ok=True)
            for crop, held in sample.groupby("item", sort=True):
                path = folder / f"{crop}.csv"
                if path.exists():
                    cache = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
                    pd.testing.assert_frame_equal(cache[LABELS], held[LABELS].reset_index(drop=True))
                    pieces.append(cache)
                    continue
                training = eligible.loc[eligible.item.eq(crop)]
                assert training.resolved_at.max() < start <= held[DATE].min()
                scores = held[LABELS].reset_index(drop=True)
                for dose, field in zip(DOSES_MILLI, FIELDS, strict=True):
                    if datetime.now(timezone.utc) >= DEADLINE:
                        print("Stopped at midnight KST; completed crop scores remain available.", flush=True)
                        return pd.concat(outputs, ignore_index=True)
                    faulthandler.dump_traceback_later(180)
                    try:
                        scores[field] = fit_probabilities(training, held, dose, seed)
                    finally:
                        faulthandler.cancel_dump_traceback_later()
                temp = path.with_suffix(".pending")
                scores.to_csv(temp, index=False, encoding="utf-8-sig")
                temp.replace(path)
                pieces.append(scores)
                print(f"seed {seed}, {year}, {crop}: seven lambdas; "
                      f"fit {len(training)}, scored {len(held)}", flush=True)
            outputs.append(pd.concat(pieces, ignore_index=True).assign(seed=seed))
    return pd.concat(outputs, ignore_index=True)


def flags_and_validate(scores):
    result, overlap, audit_rows = [], [], []
    for seed, group in scores.groupby("seed"):
        for year in sorted(group[DATE].dt.year.unique()):
            prior = group.loc[group[DATE].dt.year.eq(year - 1)].reset_index(drop=True)
            current = group.loc[group[DATE].dt.year.eq(year)].reset_index(drop=True)
            if prior.empty:
                continue
            assert prior.resolved_at.max() < current[DATE].min()
            old_hits = {}
            for name, settings in MIXTURES.items():
                prior["score"] = probabilities(prior, *settings)
                current["score"] = probabilities(current, *settings)
                audit_rows.extend(dict(seed=seed, test_year=year, **audit) for audit in
                                  select_alerts(prior, current, "neuralprophet", name, "score", "active"))
                same = np.zeros(len(current), dtype=bool)
                for _, crop in current.groupby("item", sort=True):
                    order = crop.sort_values(["score", DATE], ascending=[False, True]).head(29)
                    same[order.index] = True
                assert same.sum() == 116
                for rule, flags in (("previous_annual_cutoff", current.active.to_numpy(dtype=bool)), ("equal116", same)):
                    result.append(dict(seed=seed, year=year, model=name, rule=rule,
                                       **metrics(current, current.score.to_numpy(), flags)))
                    hits = current.loc[current.spike_label.eq(1) & flags].groupby(["item", "run_id"])[DATE].min()
                    if name == "incumbent_seed04":
                        old_hits[rule] = hits
                    else:
                        ref = old_hits[rule]
                        shared = ref.index.intersection(hits.index)
                        overlap.append(dict(seed=seed, year=year, model=name, rule=rule, retained=len(shared),
                                            new=len(hits.index.difference(ref.index)), lost=len(ref.index.difference(hits.index)),
                                            earlier=int((hits.loc[shared] < ref.loc[shared]).sum()),
                                            later=int((hits.loc[shared] > ref.loc[shared]).sum())))
    return pd.DataFrame(result), pd.DataFrame(overlap), pd.DataFrame(audit_rows)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    set_log_level("ERROR")
    panel, manifest = load_diff_panel()
    lock, parent = early_lock()
    freeze(args.out, manifest, parent)
    known, query = model_rows(panel, lock)
    lock.to_csv(args.out / "early_cohort.csv.gz", index=False, encoding="utf-8-sig")
    audit(known, query, args.out)
    if args.audit_only:
        return
    new = train_early(known, query, args.out)
    new.to_csv(args.out / "early_pair_scores.csv.gz", index=False, encoding="utf-8-sig")
    history = pd.read_csv(HISTORY_FILE, parse_dates=KEYS[1:], usecols=KEYS + ["spike_label", "run_id"] + FIELDS)
    extra = history.loc[history[DATE].dt.year.ge(2022)].assign(seed=SEEDS[0])
    prior = annual().assign(seed=SEEDS[0])
    test = pd.read_csv(DOSE_OUT / "test_scores.csv", parse_dates=KEYS[1:],
                       usecols=KEYS + ["spike_label", "run_id"] + FIELDS).assign(seed=SEEDS[0])
    columns = ["seed", *KEYS, "spike_label", "run_id", *FIELDS]
    combined = pd.concat([new[columns], extra[columns], prior[columns], test[columns]], ignore_index=True)
    assert not combined.duplicated(["seed", *KEYS]).any()
    result, overlap, thresholds = flags_and_validate(combined)
    result["interpretation"] = result.year.map({2025: "development_year", 2026: "previously_examined_test_year"}).fillna(
        "retrospective_annual_replay")
    result.to_csv(args.out / "annual_metrics.csv", index=False, encoding="utf-8-sig")
    overlap.to_csv(args.out / "episode_overlap.csv", index=False, encoding="utf-8-sig")
    thresholds.to_csv(args.out / "thresholds.csv", index=False, encoding="utf-8-sig")
    fields = ["seed", "year", "model", "rule", "ap", "f1", "tp", "fp", "detected_episodes"]
    print(result[fields].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
