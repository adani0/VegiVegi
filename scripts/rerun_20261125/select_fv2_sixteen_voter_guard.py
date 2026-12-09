"""Screen a small fixed 16-voter guard grid under per-year date preservation."""

from datetime import datetime, timezone
import argparse
import hashlib
import json
from itertools import product

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_fv2_guarded_alert_history import (
    BASE, DATE, DOSE_OUT, FOLDS, HISTORY_FILE, IDENTITY, KEYS, RAW_MODEL, SEEDS, STRICT_MODEL, VOTE_COLUMNS,
    OUT as GUARD_OUT, annual, decisions, describe, old_calendars, read_scores, write_table,
)


OUT = GUARD_OUT / "sixteen_voter_screen"
MARGINS = (.15, .30, .55, .85, 5.0)
MAX_VOTES = (0, 1, 2, 3)
FAMILIES = (STRICT_MODEL, RAW_MODEL)
GRID = list(product(FAMILIES, MARGINS, MAX_VOTES))
NOOP = ("no_veto", 0.0, 0)
HARD_YEARS = (2022, 2023, 2024)
EARLIER = (2018, 2019, 2020, 2021)


def key(spec):
    family, margin, votes = spec
    return "no_veto" if spec == NOOP else f"{family}__margin{margin:.2f}__votes{votes:02d}_of_16"


def freeze_protocol():
    plan = {
        "seeds": list(SEEDS), "baseline_score": BASE, "margins": MARGINS, "maximum_agreeing_voters": MAX_VOTES,
        "families": FAMILIES, "preservation_years": HARD_YEARS, "earlier_sensitivity_years": EARLIER,
        "preservation_requirement": "All true alert dates in each 2022–24 annual replay and 2025Q2–Q4",
        "score": "number of false alert removals pooled across 2025Q2–Q4",
        "ties": "smaller logit margin, then fewer yes votes, then zero-penalty family",
        "no_op": "If no preserving candidate removes any 2025 quarterly false alert",
        "yearly_cut": "all resolved previous-year nonspike scores; 2025Q2–Q4 uses scores resolved before each quarter",
        "postselection": "evaluate fixed 2026 and retrospective 2018–21 without changing the selected rule",
        "interpretation": "Only 2022–25 enter this recipe screen. 2018–21 and 2026 have prior alternative-policy analyses.",
    }
    plan = json.loads(json.dumps(plan))
    path = OUT / "protocol_before_screen.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))["settings"] == plan
    else:
        path.write_text(json.dumps(dict(locked_utc=datetime.now(timezone.utc).isoformat(), settings=plan),
                                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_annual_scores(baseline, year):
    cases = baseline.loc[baseline[DATE].dt.year.eq(year), IDENTITY + [BASE]].reset_index(drop=True)
    raw = GUARD_OUT / f"votes_{year}.csv.gz"
    strict = GUARD_OUT / "strict_replay" / f"votes_{year}.csv.gz"
    scores = {}
    for family, path in zip((RAW_MODEL, STRICT_MODEL), (raw, strict), strict=True):
        voters = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
        pd.testing.assert_frame_equal(cases[IDENTITY], voters[IDENTITY])
        scores[family] = voters[VOTE_COLUMNS].to_numpy()
    return cases, scores


def voter_ledgers(prior, cases):
    before, before_scores = prior
    after, after_scores = cases
    assert before.resolved_at.max() < after[DATE].min()
    ledgers = {}
    for family in FAMILIES:
        first = decisions(before, after, (family, 0.0, 0.0), before_scores, after_scores)
        assert first.baseline.equals(first.alert)
        votes = len(SEEDS) * first.agreeing_fraction
        first["agreeing_voters"] = np.rint(votes).astype(int)
        assert np.equal(votes, first.agreeing_voters).all()
        ledgers[family] = first
    return ledgers


def threshold_for(spec, ledgers):
    family, margin, limit = spec
    if spec == NOOP:
        reference = ledgers[FAMILIES[0]]
        return reference.assign(alert=reference.baseline)
    reference = ledgers[family]
    veto = reference.original_margin.le(margin) & reference.agreeing_voters.le(limit)
    return reference.assign(alert=reference.baseline & ~veto)


def annual_ledgers(baseline, year):
    return voter_ledgers(read_annual_scores(baseline, year - 1), read_annual_scores(baseline, year))


def quarter_ledgers(prior, prior_scores):
    quarters = {}
    for begin, end in zip(FOLDS[1:-1], FOLDS[2:], strict=True):
        hist = np.flatnonzero(prior.resolved_at.lt(begin))
        look = np.flatnonzero(prior[DATE].ge(begin) & prior[DATE].lt(end))
        local = []
        for indices in (hist, look):
            local.append((prior.iloc[indices], {name: array[indices] for name, array in prior_scores.items()}))
        quarters[begin] = voter_ledgers(*local)
    return quarters


def combined_quarters(quarters):
    result = {family: pd.concat([q[family] for q in quarters.values()], ignore_index=True)
              .sort_values(KEYS, ignore_index=True) for family in FAMILIES}
    assert all((len(frame), int(frame.spike_label.sum())) == (899, 124) for frame in result.values())
    return result


def locked_choice(hard, selection):
    passed = hard.groupby("rule").exact_true_dates.all()
    proper = selection.loc[selection.rule.map(passed) & selection.exact_true_dates & selection.removed_fp.gt(0)].copy()
    proper = proper.sort_values(["removed_fp", "max_margin", "max_votes", "family_order"],
                                ascending=[False, True, True, True], kind="stable")
    chosen = NOOP if proper.empty else GRID[int(proper.iloc[0].family_grid_index)]
    settings = {
        "rule": key(chosen), "spec": list(chosen), "eligible_2022_2024_and_2025_before_positive_gain": int(
            (selection.rule.map(passed) & selection.exact_true_dates).sum()),
        "eligible_improving": len(proper),
        "validation_false_removed": 0 if proper.empty else int(proper.iloc[0].removed_fp),
        "hard_table_sha256": hashlib.sha256((OUT / "hard_2022_2024_grid.csv").read_bytes()).hexdigest(),
        "selection_table_sha256": hashlib.sha256((OUT / "validation_2025_grid.csv").read_bytes()).hexdigest(),
    }
    dest = OUT / "selection_before_2026.json"
    if dest.exists():
        assert json.loads(dest.read_text(encoding="utf-8"))["settings"] == settings
    else:
        dest.write_text(json.dumps(dict(locked_utc=datetime.now(timezone.utc).isoformat(), settings=settings),
                                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return chosen


def measure_grid(ledgers, period):
    rows = []
    for n, spec in enumerate([*GRID, NOOP]):
        family, margin, votes = spec
        used = threshold_for(spec, ledgers)
        rows.append(dict(period=period, family_grid_index=n, family_order=FAMILIES.index(family) if spec != NOOP else 2,
                         rule=key(spec), family=family, max_margin=margin, max_votes=votes,
                         **describe(used, len(SEEDS))))
    return rows


def report_selected(ledgers, period, chosen):
    rows = []
    for role, spec in (("baseline", NOOP), ("selected", chosen)):
        ledger = threshold_for(spec, ledgers)
        rows.append(dict(period=period, role=role, rule=key(spec), **describe(ledger, len(SEEDS))))
        if role == "selected":
            write_table(ledger, OUT / f"selected_alerts_{period}.csv.gz")
    return rows


def fixed_prior(seeds):
    prior = annual()[IDENTITY + [BASE]].sort_values(KEYS, ignore_index=True)
    valid_keys, valid_inputs = read_scores(seeds, "validation", FAMILIES)
    pd.testing.assert_frame_equal(valid_keys, prior[IDENTITY], check_dtype=False)
    return prior, valid_inputs


def fixed_test(seeds):
    test = pd.read_csv(DOSE_OUT / "test_scores.csv", usecols=IDENTITY + [BASE], parse_dates=KEYS[1:],
                       float_precision="round_trip").sort_values(KEYS, ignore_index=True)
    test_keys, test_inputs = read_scores(seeds, "test", FAMILIES)
    pd.testing.assert_frame_equal(test_keys, test[IDENTITY], check_dtype=False)
    assert (len(test), int(test.spike_label.sum())) == (1099, 126)
    return test, test_inputs


def alternate_seed_check():
    chosen_path = OUT / "selection_before_2026.json"
    spec = tuple(json.loads(chosen_path.read_text(encoding="utf-8"))["settings"]["spec"])
    assert spec in GRID or spec == NOOP
    seeds = tuple(range(27116, 27132))
    path = OUT / "alternate_seeds_27116_27131"
    path.mkdir(exist_ok=True)
    plan = {"seeds": list(seeds), "rule": key(spec), "reselections": 0,
            "selection_sha256": hashlib.sha256(chosen_path.read_bytes()).hexdigest()}
    frozen = path / "protocol_before_reading_scores.json"
    if frozen.exists():
        assert json.loads(frozen.read_text(encoding="utf-8"))["settings"] == plan
    else:
        frozen.write_text(json.dumps(dict(locked_utc=datetime.now(timezone.utc).isoformat(), settings=plan),
                                     indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    prior, valid_inputs = fixed_prior(seeds)
    combined = combined_quarters(quarter_ledgers(prior, valid_inputs))
    latest = voter_ledgers((prior, valid_inputs), fixed_test(seeds))
    rows = []
    for year, ledgers in ((2025, combined), (2026, latest)):
        for role, rule in (("baseline", NOOP), ("selected", spec)):
            ledger = threshold_for(rule, ledgers)
            rows.append(dict(period=year, role=role, rule=key(rule), **describe(ledger, len(seeds))))
            if role == "selected":
                write_table(ledger, path / f"selected_alerts_{year}.csv.gz")
    summary = pd.DataFrame(rows)
    write_table(summary, path / "fixed_2025_2026_comparison.csv")
    print(summary[["period", "role", "tp", "fp", "lost_tp", "lost_episode", "first_delayed", "removed_fp"]]
          .to_string(index=False), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock-only", action="store_true")
    parser.add_argument("--alternate-seed-check", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    freeze_protocol()
    if args.lock_only:
        return
    if args.alternate_seed_check:
        alternate_seed_check()
        return
    recent = pd.read_csv(HISTORY_FILE, usecols=IDENTITY + [BASE], parse_dates=KEYS[1:],
                         float_precision="round_trip").sort_values(KEYS, ignore_index=True)
    assert set(recent[DATE].dt.year.unique()) == {2021, *HARD_YEARS}
    hard_rows = []
    for year in HARD_YEARS:
        hard_rows.extend(measure_grid(annual_ledgers(recent, year), year))
    hard = pd.DataFrame(hard_rows)
    write_table(hard, OUT / "hard_2022_2024_grid.csv")
    prior, valid_inputs = fixed_prior(SEEDS)
    quarters = quarter_ledgers(prior, valid_inputs)
    combined = combined_quarters(quarters)
    selection = pd.DataFrame(measure_grid(combined, 2025))
    selection["historical_all_dates_retained"] = selection.rule.map(hard.groupby("rule").exact_true_dates.all())
    write_table(selection, OUT / "validation_2025_grid.csv")
    quarterly_rows = [row for begin, ledgers in quarters.items()
                      for row in measure_grid(ledgers, begin.strftime("%Y-%m-%d"))]
    write_table(pd.DataFrame(quarterly_rows), OUT / "validation_2025_quarter_grid.csv")
    chosen = locked_choice(hard, selection)
    print(f"Locked {key(chosen)} from 2022–2025. Opening comparison cohorts.", flush=True)
    latest = voter_ledgers((prior, valid_inputs), fixed_test(SEEDS))
    baseline = old_calendars()
    annual_replays = [row for year in EARLIER for row in report_selected(annual_ledgers(baseline, year), year, chosen)]
    write_table(pd.DataFrame(annual_replays), OUT / "earlier_2018_2021_comparison.csv")
    post = pd.DataFrame([*report_selected(combined, 2025, chosen), *report_selected(latest, 2026, chosen)])
    write_table(post, OUT / "fixed_2025_2026_comparison.csv")
    fields = ["period", "role", "tp", "fp", "lost_tp", "lost_episode", "first_delayed", "removed_fp"]
    print(pd.concat([pd.DataFrame(annual_replays), post], ignore_index=True)[fields].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
