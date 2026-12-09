"""Audit leave-one-year-out policy choices and paired historical mixture uncertainty."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from evaluate_exact7_matched_alert_budget import top_budget
from evaluate_fv2_logit_historical_mixtures import HISTORY_FILE, MIXTURES, OUT, probabilities
from evaluate_fv2_neuralprophet_logit_policy import DATE, KEYS, select_policy
from summarize_direct_spike_2026 import select_alerts
from summarize_exact7_route_ablation import boot_scores


YEARS = (2022, 2023, 2024)
DRAWS = 2000
BASE = "incumbent_seed04"


def weights_within_year(sample, year):
    offsets = (sample[DATE] - sample[DATE].min()).dt.days.to_numpy() // 28
    blocks = int(offsets.max()) + 1
    return np.random.default_rng(20261209 + year).multinomial(
        blocks, np.full(blocks, 1 / blocks), size=DRAWS,
    )[:, offsets].astype(float)


def measures(total_positive, hits, false, matched_hits, budget):
    return dict(tp=hits, fp=false, f1=2 * hits / (total_positive + hits + false),
                equal_budget_tp=matched_hits, equal_budget_f1=2 * matched_hits / (total_positive + budget))


def compute_year(old, test, year, weights, truth):
    quota = old.groupby("item").size() // 10
    groups = test.groupby("item", sort=True).indices
    assert old.resolved_at.max() < test[DATE].min()
    outcomes, draws, prediction = {}, {}, {}
    for name, setup in MIXTURES.items():
        reference = old.assign(score=probabilities(old, *setup))
        current = test.assign(score=probabilities(test, *setup))
        select_alerts(reference, current, "neuralprophet", name, "score", "alarm")
        alerts = current.alarm.to_numpy(dtype=bool)
        point_hits = 0
        boot_hits = np.zeros(DRAWS)
        for item, indexes in groups.items():
            budget = quota[item]
            chosen, samples, _ = top_budget(current, indexes, [budget], weights)[budget]
            boot_hits += samples
            point_hits += int(truth[chosen].sum())
        predictions = current.score.to_numpy()
        totals = weights @ truth
        tp = weights @ (truth & alerts)
        fp = weights @ (~truth & alerts)
        n_budget = int(quota.sum())
        outcomes[name] = dict(
            positive=int(truth.sum()), budget=n_budget, ap=average_precision_score(truth, predictions),
            **measures(int(truth.sum()), int((truth & alerts).sum()), int((~truth & alerts).sum()), point_hits, n_budget),
        )
        draws[name] = dict(ap=boot_scores(truth, predictions, alerts, weights)["ap"],
                           **measures(totals, tp, fp, boot_hits, n_budget))
        prediction[name] = predictions
    return outcomes, draws, prediction


def paired(summary, draws, group):
    records = []
    for name, sample in draws.items():
        if name == BASE:
            continue
        for measure, values in sample.items():
            delta = values - draws[BASE][measure]
            low, high = np.nanquantile(delta, [0.025, 0.975])
            records.append(dict(window=group, model=name, metric=measure,
                                difference=summary[name][measure] - summary[BASE][measure],
                                lower_95=low, upper_95=high))
    return records


def historical_uncertainty(historical):
    all_summary, all_draws, all_predictions = {name: [] for name in MIXTURES}, {name: [] for name in MIXTURES}, {name: [] for name in MIXTURES}
    all_truth, all_weights, comparisons = [], [], []
    for year in YEARS:
        reference = historical.loc[historical[DATE].dt.year.eq(year - 1)].reset_index(drop=True)
        test = historical.loc[historical[DATE].dt.year.eq(year)].reset_index(drop=True)
        truth = test.spike_label.to_numpy(dtype=bool)
        weights = weights_within_year(test, year)
        results, draws, predictions = compute_year(reference, test, year, weights, truth)
        for name in MIXTURES:
            all_summary[name].append(results[name])
            all_draws[name].append(draws[name])
            all_predictions[name].append(predictions[name])
        all_truth.append(truth)
        all_weights.append(weights)
        comparisons.extend(paired(results, draws, str(year)))
    truth = np.concatenate(all_truth)
    weights = np.column_stack(all_weights)
    totals = weights @ truth
    pooled, draws = {}, {}
    for name in MIXTURES:
        outcomes = pd.DataFrame(all_summary[name]).sum()
        tp, fp, budget_hits = (sum(draw[measure] for draw in all_draws[name]) for measure in ("tp", "fp", "equal_budget_tp"))
        budget = outcomes.budget
        score = np.concatenate(all_predictions[name])
        pooled[name] = dict(ap=average_precision_score(truth, score),
                            **measures(outcomes.positive, outcomes.tp, outcomes.fp, outcomes.equal_budget_tp, budget))
        draws[name] = dict(ap=boot_scores(truth, score, np.zeros(len(truth), dtype=bool), weights)["ap"],
                           **measures(totals, tp, fp, budget_hits, budget))
    comparisons.extend(paired(pooled, draws, "2022-2024"))
    pd.DataFrame([dict(model=name, **row) for name, row in pooled.items()]).to_csv(
        OUT / "locked_mixtures_historical_pooled.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(comparisons).to_csv(OUT / "locked_mixtures_historical_intervals.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(pooled).T.round(5).to_string(), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    prior = pd.read_csv(OUT / "prior_replay_metrics.csv")
    variants = []
    for year in sorted(prior.year.unique()):
        ranking, _ = select_policy(prior.loc[prior.year.ne(year)])
        variants.append(ranking.loc[ranking.selected].assign(omitted_year=year))
    check = pd.concat(variants, ignore_index=True)
    check.to_csv(OUT / "policy_leave_one_year_out.csv", index=False, encoding="utf-8-sig")
    print(check[["omitted_year", "mode", "penalty", "policy", "utility"]].to_string(index=False), flush=True)
    historical = pd.read_csv(HISTORY_FILE, parse_dates=KEYS[1:], float_precision="round_trip")
    historical_uncertainty(historical)


if __name__ == "__main__":
    main()
