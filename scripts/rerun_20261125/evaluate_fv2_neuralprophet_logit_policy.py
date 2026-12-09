"""Select a prior-only fixed threshold under episode and false-alarm constraints."""

from datetime import datetime, timezone
import json
from math import floor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_exact7_distribution import cohorts
from evaluate_fv2_logit_historical_mixtures import HISTORY_FILE, OUT, POLICY_DOSES
from evaluate_fv2_neuralprophet_logit_path import DATE, KEYS, LABELS, OUT as DOSE_OUT, column
from summarize_direct_spike_2026 import metrics
from summarize_exact7_route_ablation import bootstrap_weights


MODES = ("seed_first", "mean_two")
BASE_POLICY = "annual_fpr10"
EPISODE_VALUE = 6
YEARS = (2023, 2024, 2025)
POLICIES = {
    BASE_POLICY: (1, 0.10, "fpr"),
    "annual_fpr08": (1, 0.08, "fpr"),
    "two_year_fpr10": (2, 0.10, "fpr"),
    "annual_f1_cap10": (1, 0.10, "f1"),
    "two_year_f1_cap10": (2, 0.10, "f1"),
    "annual_episode6_cap10": (1, 0.10, "episode"),
    "two_year_episode6_cap10": (2, 0.10, "episode"),
}
SCORES = [column(dose, mode) for dose in POLICY_DOSES for mode in MODES]


def annual_history():
    lock = cohorts()
    past = pd.read_csv(HISTORY_FILE, usecols=LABELS + SCORES, parse_dates=KEYS[1:],
                       float_precision="round_trip")
    annual = lock.loc[lock.split.eq("validation")].reset_index(drop=True)
    for dose in POLICY_DOSES:
        folder = DOSE_OUT / "score_folds/2025-01-01"
        fields = KEYS + [column(dose, mode) for mode in MODES]
        sampled = pd.concat([pd.read_csv(path, usecols=fields, parse_dates=KEYS[1:])
                             for path in sorted(folder.glob(f"*_{dose:03d}.csv"))], ignore_index=True)
        annual = annual.merge(sampled, on=KEYS, validate="one_to_one")
        assert len(annual) == 1191
    data = pd.concat([past, annual], ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert not data.duplicated(KEYS).any() and np.isfinite(data[SCORES].to_numpy()).all()
    return data.assign(issue_year=data[DATE].dt.year), lock


def cutoff(frame, field, cap, objective):
    y = frame.spike_label.to_numpy(dtype=bool)
    n0 = int((~y).sum())
    limit = floor(cap * n0)
    if objective == "fpr":
        boundary = np.sort(frame.loc[~y, field].to_numpy())[::-1][limit]
        return np.nextafter(boundary, np.inf), limit
    sample = frame.sort_values([field, DATE], ascending=[False, True], ignore_index=True)
    values = sample[field].to_numpy()
    positives = sample.spike_label.to_numpy(dtype=bool)
    fp = (~positives).cumsum()
    tp = positives.cumsum()
    first = np.zeros(len(sample), dtype=bool)
    first[positives] = ~sample.loc[positives, ["issue_year", "run_id"]].duplicated()
    closes = np.r_[values[1:] != values[:-1], True]
    table = pd.DataFrame(dict(
        threshold=values[closes], tp=tp[closes], fp=fp[closes], detected=first.cumsum()[closes],
    ))
    table.loc[len(table)] = [np.nextafter(values[0], np.inf), 0, 0, 0]
    table["f1"] = 2 * table.tp / (int(y.sum()) + table.tp + table.fp)
    table["cost_utility"] = EPISODE_VALUE * table.detected - table.fp
    criterion = "f1" if objective == "f1" else "cost_utility"
    best = table.loc[table.fp.le(limit)].sort_values(
        [criterion, "fp", "tp", "threshold"], ascending=[False, True, False, False],
    ).iloc[0]
    return float(best.threshold), limit


def apply_policy(history, test, year, field, name):
    depth, cap, objective = POLICIES[name]
    prior = history.loc[history.issue_year.between(year - depth, year - 1)]
    split = pd.Timestamp(year=year, month=1, day=1)
    assert prior.resolved_at.max() < split <= test[DATE].min()
    thresholds, audit = {}, []
    for crop, frame in prior.groupby("item", sort=True):
        value, limit = cutoff(frame, field, cap, objective)
        false = int((frame.spike_label.eq(0) & frame[field].ge(value)).sum())
        assert false <= limit
        thresholds[crop] = value
        audit.append(dict(test_year=year, item=crop, score_field=field, policy=name, threshold=value,
                          calibration_n=len(frame), earliest_calibration_issue=frame[DATE].min(),
                          last_calibration_outcome=frame.resolved_at.max(),
                          calibration_fp=false, calibration_fp_limit=limit))
    assert len(thresholds) == 4
    flags = test[field].ge(test.item.map(thresholds)).to_numpy(dtype=bool)
    return flags, audit


def dated_hits(frame, flags):
    return frame.loc[frame.spike_label.eq(1) & flags].groupby(["item", "run_id"])[DATE].min()


def episode_change(before, after):
    common = before.index.intersection(after.index)
    return dict(retained=len(common), new=len(after.index.difference(before.index)),
                lost=len(before.index.difference(after.index)),
                first_earlier=int((after.loc[common] < before.loc[common]).sum()),
                first_later=int((after.loc[common] > before.loc[common]).sum()))


def replay(history, years, policies):
    results, thresholds, identity = [], [], []
    for year in years:
        target = history.loc[history.issue_year.eq(year)].reset_index(drop=True)
        for mode in MODES:
            for dose in POLICY_DOSES:
                field = column(dose, mode)
                baseline = {}
                for policy in policies:
                    flags, audit = apply_policy(history, target, year, field, policy)
                    measure = metrics(target, target[field].to_numpy(), flags)
                    results.append(dict(year=year, mode=mode, penalty=dose / 1000, policy=policy, **measure,
                                        utility=EPISODE_VALUE * measure["detected_episodes"] - measure["fp"]))
                    thresholds.extend(audit)
                    hits = dated_hits(target, flags)
                    if policy == BASE_POLICY:
                        baseline[policy] = hits
                    else:
                        identity.append(dict(year=year, mode=mode, penalty=dose / 1000, policy=policy,
                                             **episode_change(baseline[BASE_POLICY], hits)))
    return pd.DataFrame(results), pd.DataFrame(thresholds), pd.DataFrame(identity)


def select_policy(replays):
    tally = (replays.groupby(["mode", "penalty", "policy"], sort=False)
             [["tp", "fp", "fn", "detected_episodes", "utility"]].sum().reset_index())
    tally["f1"] = 2 * tally.tp / (2 * tally.tp + tally.fp + tally.fn)
    tally["prior_order"] = tally.policy.map({name: i for i, name in enumerate(POLICIES)})
    tally["admissible"], tally["selected"] = False, False
    choices = {}
    for (mode, penalty), group in tally.groupby(["mode", "penalty"], sort=False):
        reference = group.loc[group.policy.eq(BASE_POLICY)].iloc[0]
        valid = group.fp.le(reference.fp) & group.detected_episodes.ge(reference.detected_episodes)
        tally.loc[group.index, "admissible"] = valid
        choice = group.loc[valid].sort_values(["utility", "f1", "prior_order"], ascending=[False, False, True]).index[0]
        tally.loc[choice, "selected"] = True
        choices[(mode, penalty)] = tally.loc[choice, "policy"]
    return tally.drop(columns="prior_order"), choices


def equal_budget(test, prior, field):
    count = prior.groupby("item").size() // 10
    flags = np.zeros(len(test), dtype=bool)
    for item, group in test.groupby("item", sort=True):
        ranked = group.sort_values([field, DATE], ascending=[False, True]).head(count[item])
        flags[ranked.index] = True
    assert flags.sum() == 116
    return flags


def evaluate_frozen(history, test, choices):
    results, cutoffs, matched, intervals = [], [], [], []
    prior = history.loc[history.issue_year.eq(2025)]
    outcome = test.spike_label.to_numpy(dtype=bool)
    weights = bootstrap_weights(test)
    positives = weights @ outcome
    flags = {}
    for mode in MODES:
        for dose in POLICY_DOSES:
            field = column(dose, mode)
            for policy in (*POLICIES, "equal116"):
                if policy == "equal116":
                    alarm = equal_budget(test, prior, field)
                else:
                    alarm, audit = apply_policy(history, test, 2026, field, policy)
                    cutoffs.extend(audit)
                flags[mode, dose, policy] = alarm
                test[f"alert_{field}_{policy}"] = alarm
                for item, group in [("전체", test), *test.groupby("item", sort=True)]:
                    measured = metrics(group, group[field].to_numpy(), alarm[group.index])
                    results.append(dict(mode=mode, penalty=dose / 1000, policy=policy, item=item,
                                        selected=policy == choices[mode, dose / 1000], **measured,
                                        utility=EPISODE_VALUE * measured["detected_episodes"] - measured["fp"]))
    for (mode, penalty), policy in choices.items():
        dose = round(penalty * 1000)
        after = flags[mode, dose, policy]
        for comparison, before in (
            ("same_model_annual_fpr10", flags[mode, dose, BASE_POLICY]),
            ("unpenalized_annual_fpr10", flags[mode, 0, BASE_POLICY]),
        ):
            matched.append(dict(mode=mode, penalty=penalty, policy=policy, baseline=comparison,
                                **episode_change(dated_hits(test, before), dated_hits(test, after))))
            tp_a, tp_b = weights @ (outcome & after), weights @ (outcome & before)
            fp_a, fp_b = weights @ (~outcome & after), weights @ (~outcome & before)
            f1_a = 2 * tp_a / (positives + tp_a + fp_a)
            f1_b = 2 * tp_b / (positives + tp_b + fp_b)
            for measure, delta in (("f1", f1_a - f1_b), ("tp", tp_a - tp_b), ("fp", fp_a - fp_b)):
                lo, hi = np.nanquantile(delta, [0.025, 0.975])
                intervals.append(dict(mode=mode, penalty=penalty, policy=policy, baseline=comparison,
                                      metric=measure, lower_95=lo, upper_95=hi))
    return pd.DataFrame(results), pd.DataFrame(cutoffs), pd.DataFrame(matched), pd.DataFrame(intervals)


@threadpool_limits.wrap(limits=2)
def main():
    plan = json.loads((OUT / "protocol_before_test.json").read_text(encoding="utf-8"))
    assert plan["cutoff_policies"] == list(POLICIES)
    history, lock = annual_history()
    current, calibration, matches = replay(history, YEARS, tuple(POLICIES))
    ranking, choices = select_policy(current)
    current.to_csv(OUT / "prior_replay_metrics.csv", index=False, encoding="utf-8-sig")
    calibration.to_csv(OUT / "prior_replay_thresholds.csv", index=False, encoding="utf-8-sig")
    matches.to_csv(OUT / "prior_replay_episode_change.csv", index=False, encoding="utf-8-sig")
    ranking.to_csv(OUT / "policy_selection.csv", index=False, encoding="utf-8-sig")
    selection = {f"{mode}_{penalty}": policy for (mode, penalty), policy in choices.items()}
    selected = OUT / "selection_before_2026.json"
    if selected.exists():
        assert selection == json.loads(selected.read_text(encoding="utf-8"))["choices"]
    else:
        selected.write_text(json.dumps(dict(locked_at_utc=datetime.now(timezone.utc).isoformat(), choices=selection),
                                       indent=2) + "\n", encoding="utf-8")
    print(ranking.loc[ranking.selected | ranking.policy.eq(BASE_POLICY)].round(5).to_string(index=False), flush=True)
    # Test scores and outcomes are accessed only after the historical policy choice is committed.
    scored = pd.read_csv(DOSE_OUT / "test_scores.csv", usecols=LABELS + SCORES, parse_dates=KEYS[1:],
                         float_precision="round_trip")
    scored = scored.sort_values(KEYS, ignore_index=True)
    reference = lock.loc[lock.split.eq("test"), LABELS].reset_index(drop=True)
    pd.testing.assert_frame_equal(scored[LABELS], reference)
    assert (len(scored), int(scored.spike_label.sum())) == (1099, 126)
    result, thresholds, episodes, intervals = evaluate_frozen(history, scored, choices)
    result.to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    thresholds.to_csv(OUT / "test_thresholds.csv", index=False, encoding="utf-8-sig")
    episodes.to_csv(OUT / "test_episode_changes.csv", index=False, encoding="utf-8-sig")
    intervals.to_csv(OUT / "paired_28day_intervals.csv", index=False, encoding="utf-8-sig")
    scored.to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    older, _, _ = replay(history, (2022,), (BASE_POLICY, "annual_episode6_cap10"))
    older.to_csv(OUT / "historical_2022_policy_metrics.csv", index=False, encoding="utf-8-sig")
    focus = result.item.eq("전체") & (result.selected | result.policy.isin([BASE_POLICY, "equal116"]))
    fields = ["mode", "penalty", "policy", "selected", "ap", "f1", "alerts", "tp", "fp", "detected_episodes", "utility"]
    print(result.loc[focus, fields].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
