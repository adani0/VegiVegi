"""Train a second-stage confirmation model on historical NeuralProphet alarms."""

import argparse
from itertools import product
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate_fv2_next_distribution_rank import ROOT, DATE, KEYS, budget, input_panel, summarize
from evaluate_fv2_guarded_alert_history import RAW_MODEL, SEEDS, STRICT_MODEL, describe, old_calendars, write_table
from select_fv2_sixteen_voter_guard import annual_ledgers, fixed_prior, fixed_test, quarter_ledgers, voter_ledgers


OUT = ROOT / "model_results/fv2_morning_20261210/alert_confirmation"
SCORE_FIELDS = ["original_margin", "votes_raw", "votes_unpenalized"]
CONTEXT = ["change_1", "change_3", "change_7", "distance_high_14", "distance_mean_28",
           "volatility_7", "volatility_28", "relative_volume", "season_sin", "season_cos"]
START_YEARS = (2022, 2023, 2024)
LEARNERS = ("logistic", "histogram")
FEATURES = {"score": SCORE_FIELDS, "score_context": SCORE_FIELDS + CONTEXT}
ALARM_MARGINS = (0.15, 0.30, 0.55, 1.00, 4.00)
VETO_RISKS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
NO_OP = ("none", "score", 0.0, 0.0)


def assemble(vote_frames, features):
    raw = vote_frames[RAW_MODEL]
    unpenalized = vote_frames[STRICT_MODEL]
    pd.testing.assert_frame_equal(raw[KEYS], unpenalized[KEYS])
    combined = raw.assign(votes_raw=raw.agreeing_fraction, votes_unpenalized=unpenalized.agreeing_fraction)
    merged = combined.merge(features, on=KEYS, how="left", validate="one_to_one", sort=False)
    assert np.isfinite(merged[SCORE_FIELDS + CONTEXT]).all().all()
    return merged


def train(history, tag, scope, before):
    cutoff = pd.Timestamp(before, 1, 1)
    known = history.loc[history.resolved_at.lt(cutoff) & history.baseline]
    x = known[FEATURES[scope]]
    y = known.spike_label
    assert y.nunique() == 2 and len(x) > 200
    if tag == "logistic":
        candidate = make_pipeline(StandardScaler(), LogisticRegression(C=0.20, max_iter=500))
    else:
        candidate = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=5, max_depth=2, min_samples_leaf=32,
            l2_regularization=4.0, learning_rate=0.045, early_stopping=False, random_state=20261210,
        )
    return candidate.fit(x, y)


def probabilities(assess, roster):
    return {config: fitted.predict_proba(assess[FEATURES[config[1]]])[:, 1]
            for config, fitted in roster.items()}


def ledger(assess, predictions, rule):
    if rule == NO_OP:
        return assess.assign(veto=False, alert=assess.baseline)
    tag, scope, max_margin, risk_limit = rule
    risk = predictions[(tag, scope)]
    veto = assess.baseline & assess.original_margin.le(max_margin) & (risk < risk_limit)
    return assess.assign(veto=veto, confirm_risk=risk, alert=assess.baseline & ~veto)


def screen_row(assess, predictions, rule, year):
    confirmed = ledger(assess, predictions, rule)
    removed = confirmed.veto
    positive = confirmed.spike_label.eq(1)
    return dict(
        year=year, removed_tp=int((removed & positive).sum()),
        removed_fp=int((removed & ~positive).sum()),
    )


def select(table, exact):
    totals = table.pivot(index="candidate", columns="year", values="removed_tp")
    validation = table.loc[table.year.eq(2025)].copy()
    validation["old_lost"] = validation.candidate.map(totals.loc[:, list(START_YEARS)].sum(axis=1))
    if exact:
        allowed = validation.loc[validation.old_lost.eq(0) & validation.removed_tp.eq(0)]
    else:
        allowed = validation.loc[validation.old_lost.le(1) & validation.removed_tp.le(1)]
    return allowed.sort_values(["removed_fp", "removed_tp", "old_lost", "candidate"],
                               ascending=[False, True, True, True]).iloc[0].candidate


def name(spec):
    tag, scope, margin, risk = spec
    return f"{tag}__{scope}__margin{margin:.2f}__risk{risk:.2f}"


def same_116(frame):
    reranked = frame.assign(score=frame.score.mask(frame.veto, -1.0))
    flags = budget(reranked, 29)
    assert int(flags.sum()) == 116
    # The confirmation policy acts on warnings. Its diagnostic uses the original AP.
    return summarize(frame, flags)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    panel, _, data_sha = input_panel()
    features = panel[KEYS + CONTEXT]
    older = old_calendars()
    rosters = list(product(LEARNERS, FEATURES))
    specs = {name(rule): rule for rule in [NO_OP, *product(LEARNERS, FEATURES, ALARM_MARGINS, VETO_RISKS)]}
    histories = {year: assemble(annual_ledgers(older, year), features) for year in range(2018, 2025)}
    historical = pd.concat(histories.values(), ignore_index=True)
    prior, sources = fixed_prior(SEEDS)
    val_blocks = [assemble(block, features) for block in quarter_ledgers(prior, sources).values()]
    val = pd.concat(val_blocks, ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert (len(prior), int(prior.spike_label.sum())) == (1191, 133)
    assert (len(val), int(val.spike_label.sum())) == (899, 124)
    heads = {}
    records = []
    for year in (*START_YEARS, 2025):
        heads = {r: train(historical, *r, year) for r in rosters}
        year_data = val if year == 2025 else histories[year]
        probs = probabilities(year_data, heads)
        records.extend(dict(candidate=label, **screen_row(year_data, probs, rule, year))
                       for label, rule in specs.items())
    table = pd.DataFrame(records)
    write_table(table, OUT / "historical_and_2025_screen.csv")
    locked = {"baseline": name(NO_OP), "exact_retention": select(table, True), "allow_one": select(table, False)}
    settings = dict(
        selected=locked, dataset_sha256=data_sha, fields=FEATURES, model_training="prior resolved alarms only",
        earlier_fit_start=2018, historical_replay=START_YEARS, validation="2025Q2-Q4, prior resolved 2025 for base cutoffs",
        test="first-stage cutoffs use full 2025; confirmation models fit before 2025 and unchanged",
        warning_budget="per-crop 29; vetoed scores last; AP stays at the original score",
    )
    lock = OUT / "selection_before_2026.json"
    text = json.dumps(settings, indent=2) + "\n"
    if lock.is_file():
        assert lock.read_text(encoding="utf-8") == text
    else:
        lock.write_text(text, encoding="utf-8")
    print(f"Selected with 2025 only: {locked}", flush=True)
    if args.screen_only:
        return
    future = assemble(voter_ledgers((prior, sources), fixed_test(SEEDS)), features)
    assert (len(future), int(future.spike_label.sum())) == (1099, 126)
    test_probs = probabilities(future, heads)
    output = []
    for label, candidate in locked.items():
        verified = ledger(future, test_probs, specs[candidate])
        output.extend([
            dict(role=label, candidate=candidate, policy="prior_year_cutoff", **describe(verified, len(SEEDS))),
            dict(role=label, candidate=candidate, policy="same_116", **same_116(verified)),
        ])
        write_table(verified, OUT / f"test_{label}.csv.gz")
    result = pd.DataFrame(output)
    write_table(result, OUT / "test_metrics.csv")
    print(result[["role", "policy", "tp", "fp", "f1", "detected", "lost_tp", "first_delayed"]].to_string(index=False))


if __name__ == "__main__":
    main()
