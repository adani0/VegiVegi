"""Validate pooling fixed NeuralProphet recipes across completed initialization panels."""

from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from evaluate_fv2_next_distribution_rank import BASE, DATE, ROOT, budget, cuts, old_score, summarize
from replicate_fv2_np_chronology_seed_panel import (
    IDENTITY, KEYS, OUT as SOURCE, STAGES, first_hits, map_recipes, read_scores, score_fields,
)


OUT = ROOT / "model_results/fv2_morning_20261210/pooled_chronology"
PANELS = {"first16": STAGES[0], "first40": STAGES[0] + STAGES[1], "fresh40": STAGES[2]}
POOLING = ("mean_probability", "median_probability", "mean_log_odds")


def study_scores(year, seed_ids, recipes):
    arrays = {}
    identity = None
    for seed in seed_ids:
        frame = read_scores(SOURCE / f"seed_{seed}" / f"scores_{year}.csv.gz")
        frame = score_fields(frame.sort_values(KEYS, ignore_index=True))
        keys = frame[IDENTITY]
        if identity is None:
            identity = keys
            assert not keys.duplicated(KEYS).any()
        else:
            pd.testing.assert_frame_equal(keys, identity, check_dtype=False)
        per_recipe = {}
        for name, recipe in recipes.items():
            values = np.empty(len(frame))
            for crop, idx in frame.groupby("item", sort=True).indices.items():
                values[idx] = frame[recipe[crop]].to_numpy()[idx]
            assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
            per_recipe[name] = values
        arrays[seed] = per_recipe
    return identity, arrays


def pool(identity, seed_scores, seeds, recipe, style):
    values = np.stack([seed_scores[s][recipe] for s in seeds])
    if style == "mean_probability":
        aggregated = values.mean(axis=0)
    elif style == "median_probability":
        aggregated = np.median(values, axis=0)
    else:
        aggregated = expit(logit(np.clip(values, 1e-6, 1 - 1e-6)).mean(axis=0))
    return identity.assign(score=aggregated)


def alerts(prior, assessment):
    assert prior.resolved_at.max() < assessment[DATE].min()
    return {
        "prior_year_cutoff": assessment.score.gt(assessment.item.map(cuts(prior))).to_numpy(),
        "same_116": budget(assessment, 29),
    }


def row_for_year(panel_name, name, year, prior, current, base_prior, base_current):
    y = current.spike_label.to_numpy(bool)
    base_flags = alerts(base_prior, base_current)
    for policy, predicted in alerts(prior, current).items():
        was = base_flags[policy]
        old_hits = y & was
        new_hits = y & predicted
        old_events = first_hits(base_current, old_hits)
        new_events = first_hits(current, new_hits)
        shared = old_events.index.intersection(new_events.index)
        same_first = int((old_events.loc[shared] == new_events.loc[shared]).sum())
        advanced = int((old_events.loc[shared] > new_events.loc[shared]).sum())
        delayed = int((old_events.loc[shared] < new_events.loc[shared]).sum())
        baseline = summarize(base_current, was)
        metrics = summarize(current, predicted)
        yield dict(
            year=year, seed_panel=panel_name, candidate=name, policy=policy, **metrics,
            **{f"delta_{k}": metrics[k] - baseline[k] for k in ("ap", "f1", "tp", "fp", "detected")},
            lost_true_dates=int((old_hits & ~new_hits).sum()),
            lost_episodes=len(old_events) - len(shared),
            same_first=same_first, earlier_first=advanced, later_first=delayed,
        )


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    completed = {seed for seeds in PANELS.values() for seed in seeds
                 if (SOURCE / f"seed_{seed}/complete.json").is_file()}
    panels = {name: seeds for name, seeds in PANELS.items() if set(seeds) <= completed}
    assert panels, "No complete prespecified initialization panel"
    seed_union = sorted(set().union(*panels.values()))
    recipes = map_recipes()
    run_source = json.loads((SOURCE / "protocol.json").read_text(encoding="utf-8"))
    protocol = {
        "data_sha256": run_source["settings"]["dataset_sha256"], "prespecified_panels": PANELS, "used_panels": panels,
        "fixed_recipes": recipes, "pooling": POOLING,
        "selection": "2025 labels only: maximum AP and maximum F1 with false alerts no higher than unpenalized probability mean",
        "cutoffs": "Each year uses the immediately preceding year's actual nonspikes; 2026 cutoff uses 2025 only",
        "test": "same exact7/four-crop 1099 rows, matched warning budget 116 for separate diagnostics",
        "counting": "Same recipe and pool selected for 2025 then replayed without switching through historical years and 2026",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    prior_2024 = study_scores(2024, seed_union, recipes)
    validation = study_scores(2025, seed_union, recipes)
    assert len(validation[0]) == 1191 and validation[0].spike_label.sum() == 133
    baseline = ("baseline", "mean_probability")
    entries = {f"{recipe}__{method}": (recipe, method) for recipe, method in product(recipes, POOLING)}
    baseline_name = "__".join(baseline)
    table = []
    locked = {}
    for panel, seeds in panels.items():
        for candidate, entry in entries.items():
            prev = pool(*prior_2024, seeds, *entry)
            now = pool(*validation, seeds, *entry)
            found = summarize(now, alerts(prev, now)["prior_year_cutoff"])
            table.append(dict(panel=panel, candidate=candidate, **found))
        view = pd.DataFrame(table).query("panel == @panel")
        control = view.loc[view.candidate.eq(baseline_name)].iloc[0]
        picks = {baseline_name: ["control"]}
        for role, metric, subset in (
            ("AP", "ap", view), ("F1_no_extra_FP", "f1", view.loc[view.fp.le(control.fp)]),
        ):
            choice = subset.sort_values([metric, "fp", "candidate"], ascending=[False, True, True]).iloc[0].candidate
            picks.setdefault(choice, []).append(role)
        locked[panel] = picks
    pd.DataFrame(table).to_csv(OUT / "selection_screen_2025.csv", index=False, encoding="utf-8-sig")
    (OUT / "selection_2025.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")
    rows = []
    prev = study_scores(2017, seed_union, recipes)
    for year in (2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026):
        nxt = prior_2024 if year == 2024 else validation if year == 2025 else study_scores(year, seed_union, recipes)
        if year == 2026:
            anchor = old_score(BASE, "arima", "test", "both").sort_values(KEYS, ignore_index=True)
            pd.testing.assert_frame_equal(nxt[0], anchor[IDENTITY], check_dtype=False)
            assert len(nxt[0]) == 1099 and nxt[0].spike_label.sum() == 126
        for panel, seeds in panels.items():
            before = pool(*prev, seeds, *baseline)
            after = pool(*nxt, seeds, *baseline)
            for name in locked[panel]:
                p = pool(*prev, seeds, *entries[name])
                t = pool(*nxt, seeds, *entries[name])
                rows.extend(row_for_year(panel, name, year, p, t, before, after))
                if year == 2026:
                    t.assign(**alerts(p, t)).to_csv(OUT / f"test_{panel}__{name}.csv", index=False)
        prev = nxt
    timeline = pd.DataFrame(rows)
    timeline.to_csv(OUT / "annual_metrics.csv", index=False, encoding="utf-8-sig")
    timeline.query("year == 2026").to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    print("Completed paired chronological score pooling:", ", ".join(panels), flush=True)


if __name__ == "__main__":
    main()

