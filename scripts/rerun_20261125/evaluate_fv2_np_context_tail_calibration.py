"""Calibrate the negative-score upper tail conditional on issue-date context."""

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import QuantileRegressor
from threadpoolctl import threadpool_limits

from build_exact7_price_diff_panel import PRICE, load_diff_panel
from evaluate_common_exact7_weather import WEATHER
import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_np_crop_assignment import IDENTITY, OUT as ASSIGNMENT, combine, form
from evaluate_fv2_next_logit_path_mixture import SOURCE, annual
from evaluate_fv2_np_assignment_history import compare_episodes, read_archive


OUT = common.ROOT / "model_results/fv2_overnight_np_context_tail_calibration"
MAP = ASSIGNMENT / "selection_2025.json"
DATE = common.DATE
KEYS = common.KEYS
ISSUE = KEYS[:2]
FAMILIES = ("baseline", "ridge_average15", "map_AP")
FOLDS = common.FOLDS
VOLATILITY = ("log_vol7", "log_vol27", "drawdown28")
PRICE_PATH = (*VOLATILITY, "momentum1", "momentum7")
PRICE_WEATHER = (*PRICE_PATH, WEATHER[0], "log_rain_lag3")
FEATURE_PACKS = {"volatility": VOLATILITY, "path": PRICE_PATH, "weather": PRICE_WEATHER}
FRACTIONS = (.5, 1.)
ALPHA = .025
Q = .90
FIRST_FIT_YEAR = 2018
BASELINE = ("raw", 0.)
GRID = (BASELINE, *product(FEATURE_PACKS, FRACTIONS))
DEADLINE = datetime.fromisoformat("2026-12-10T09:00:00+09:00")


def read(path):
    return pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(payload, path):
    scratch = path.with_suffix(".part")
    scratch.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    scratch.replace(path)


def inputs(panel):
    fields = ISSUE + [PRICE, *WEATHER]
    group = panel[fields].sort_values(ISSUE, ignore_index=True)
    assert group[PRICE].gt(0).all() and not group.duplicated(ISSUE).any()
    pieces = []
    for _, rows in group.groupby("item", sort=True):
        px = np.log(rows[PRICE])
        jumps = px.diff()
        piece = rows[ISSUE].copy()
        for window in (7, 27):
            piece[f"log_vol{window}"] = np.log(jumps.rolling(window).std(ddof=0).clip(lower=1e-4))
        piece["drawdown28"] = px - px.rolling(28).max()
        piece["momentum1"] = jumps
        piece["momentum7"] = px.diff(7)
        piece[WEATHER[0]] = rows[WEATHER[0]]
        piece["log_rain_lag3"] = np.log1p(rows[WEATHER[1]])
        pieces.append(piece)
    return pd.concat(pieces, ignore_index=True)


def attach(matrix, features, maps):
    scored = combine(matrix, maps["AP"]).rename(columns={"score": "map_AP"})
    scored = matrix[IDENTITY + list(FAMILIES[:2])].merge(scored, on=IDENTITY, validate="one_to_one")
    out = scored.merge(features, on=ISSUE, how="left", validate="many_to_one").sort_values(KEYS, ignore_index=True)
    assert not out.duplicated(KEYS).any() and len(out) == len(matrix)
    assert (out.resolved_at - out[DATE]).eq(pd.Timedelta(days=7)).all()
    assert np.isfinite(out[[*FAMILIES, *PRICE_WEATHER]].to_numpy()).all()
    assert out[list(FAMILIES)].apply(lambda col: col.between(0., 1.)).all().all()
    return out


def validation_inputs(features, maps):
    historical = attach(read_archive(), features, maps)
    historical = historical.loc[historical[DATE].dt.year.ge(FIRST_FIT_YEAR)].reset_index(drop=True)
    stable = attach(form(annual(), FOLDS[0]), features, maps)
    scores = read(SOURCE / "validation_rolling_scores.csv")
    rolling = []
    for start, stop in zip(FOLDS[1:-1], FOLDS[2:], strict=True):
        frame = scores.loc[scores[DATE].ge(start) & scores[DATE].lt(stop)]
        block = attach(form(frame, start), features, maps)
        ref = stable.loc[stable[DATE].ge(start) & stable[DATE].lt(stop)]
        pd.testing.assert_frame_equal(block[IDENTITY], ref[IDENTITY].reset_index(drop=True), check_dtype=False)
        rolling.append((start, block))
    assert (len(stable), int(stable.spike_label.sum())) == (1191, 133)
    assert sum(len(block) for _, block in rolling) == 899
    assert sum(block.spike_label.sum() for _, block in rolling) == 124
    assert historical.resolved_at.max() < FOLDS[0] <= stable[DATE].min()
    return historical, stable, rolling


def standardize(frame, fields, center, scale):
    return np.clip((frame[list(fields)].to_numpy() - center) / scale, -5, 5)


def fit_tail(history, cutoff, family, pack):
    assert history.resolved_at.max() < cutoff
    predictors = FEATURE_PACKS[pack]
    records = {}
    for crop, frame in history.loc[history.spike_label.eq(0)].groupby("item", sort=True):
        years = frame[DATE].dt.year
        x = frame[list(predictors)].to_numpy()
        center = np.median(x, axis=0)
        low, high = np.quantile(x, [.25, .75], axis=0)
        scale = np.where(high - low >= 1e-8, high - low, 1.)
        z = pd.Series(logit(frame[family].clip(.0001, .9999)), index=frame.index)
        y = z - z.groupby(years).transform("median")
        weight = 1 / years.map(years.value_counts())
        model = QuantileRegressor(quantile=Q, alpha=ALPHA, solver="highs")
        model.fit(standardize(frame, predictors, center, scale), y, sample_weight=weight.to_numpy())
        records[crop] = dict(fields=list(predictors), center=center.tolist(), scale=scale.tolist(),
                             coefficients=model.coef_.tolist(), negatives=len(frame),
                             fit_years=sorted(int(i) for i in years.unique()),
                             max_resolved=str(frame.resolved_at.max().date()))
    assert len(records) == 4
    return records


def adjusted(frame, family, parameters, weight):
    if weight == 0:
        return frame[IDENTITY].assign(score=frame[family])
    score = np.empty(len(frame))
    for crop, positions in frame.groupby("item", sort=True).indices.items():
        spec = parameters[crop]
        group = frame.iloc[positions]
        z = logit(group[family].clip(.0001, .9999))
        x = standardize(group, spec["fields"], np.array(spec["center"]), np.array(spec["scale"]))
        score[positions] = expit(z - weight * (x @ np.array(spec["coefficients"])))
    return frame[IDENTITY].assign(score=score)


def flags(prior, assessed):
    assert prior.resolved_at.max() < assessed[DATE].min()
    cuts = common.cuts(prior)
    fit = assessed.copy()
    fit["cutoff"] = fit.item.map(cuts)
    fit["alert"] = fit.score.gt(fit.cutoff)
    return fit


def dated_hits(frame, column):
    return frame.loc[frame.spike_label.eq(1) & frame[column]].groupby(["item", "run_id"])[DATE].min()


def measure(previous, current, rule):
    pd.testing.assert_frame_equal(previous[IDENTITY], current[IDENTITY])
    y = current.spike_label.eq(1)
    old = y & previous[rule]
    new = y & current[rule]
    before = dated_hits(previous, rule)
    after = dated_hits(current, rule)
    metrics = common.summarize(current, current[rule].to_numpy())
    return {**metrics, **compare_episodes(before, after),
            "lost_true_dates": int((old & ~new).sum()), "new_true_dates": int((~old & new).sum()),
            "exact_true_dates": old.equals(new), "exact_first_dates": before.equals(after)}


def name(spec):
    profile, weight = spec
    return f"{profile}_{weight:.2f}" if weight else "raw"


def rolled_ledger(reference, rolling, family, options, models):
    pack, weight = options
    fit = models.get(pack)
    valid = adjusted(reference, family, fit, weight)
    replays = []
    for cutoff, quarter in rolling:
        eligible = valid.loc[valid.resolved_at.lt(cutoff)]
        scored = adjusted(quarter, family, fit, weight)
        replays.append(flags(eligible, scored))
    return pd.concat(replays, ignore_index=True).sort_values(KEYS, ignore_index=True)


def screen(history, reference, rolling):
    records, picked, parameters = [], {}, {}
    for family in FAMILIES:
        fitted = {pack: fit_tail(history, FOLDS[0], family, pack) for pack in FEATURE_PACKS}
        parameters[family] = fitted
        anchor = rolled_ledger(reference, rolling, family, BASELINE, fitted)
        rows = []
        for options in GRID:
            look = rolled_ledger(reference, rolling, family, options, fitted)
            rows.append(dict(family=family, pack=options[0], weight=options[1], candidate=name(options),
                             feature_count=len(FEATURE_PACKS.get(options[0], ())),
                             **measure(anchor, look, "alert")))
        candidates = pd.DataFrame(rows)
        original = candidates.loc[candidates.candidate.eq("raw")].iloc[0]
        operating = candidates.loc[candidates.fp.le(original.fp)].sort_values(
            ["f1", "lost_true_dates", "fp", "weight", "feature_count", "candidate"],
            ascending=[False, True, True, True, True, True],
        ).iloc[0]
        preserves = candidates.loc[candidates.lost_true_dates.eq(0) & candidates.fp.lt(original.fp)].sort_values(
            ["fp", "weight", "feature_count", "candidate"], ascending=True,
        )
        strict = original if preserves.empty else preserves.iloc[0]
        candidates["selected_F1"] = candidates.candidate.eq(operating.candidate)
        candidates["selected_preserving"] = candidates.candidate.eq(strict.candidate)
        records.append(candidates)
        picked[family] = {tag: [row.pack, float(row.weight)] for tag, row in
                          (("baseline", original), ("F1_no_more_FP", operating), ("preserve_all_true", strict))}
    return pd.concat(records, ignore_index=True), picked, parameters


def final_ledger(prior, cases, family, options, models):
    pack, weight = options
    p = adjusted(prior, family, models.get(pack), weight)
    t = adjusted(cases, family, models.get(pack), weight)
    decided = flags(p, t)
    decided["equal116"] = common.budget(decided, 29)
    assert decided.equal116.sum() == 116
    return decided


def test_report(locked, prior, cases):
    out = []
    assert (len(cases), int(cases.spike_label.sum())) == (1099, 126)
    assert prior.resolved_at.max() < FOLDS[-1] <= cases[DATE].min()
    for family, choices in locked["selected"].items():
        models = locked["coefficients"][family]
        control = final_ledger(prior, cases, family, BASELINE, models)
        for role, options in choices.items():
            final = final_ledger(prior, cases, family, options, models)
            for policy in ("alert", "equal116"):
                out.append(dict(family=family, role=role, candidate=name(options), policy=policy,
                                **measure(control, final, policy)))
            ledger = final.assign(baseline_score=control.score, baseline_alert=control.alert,
                                  baseline_equal116=control.equal116)
            ledger.to_csv(OUT / f"test_{family}_{role}.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(out)


def descriptor(manifest):
    return dict(
        dataset_sha256=manifest["sha256"], map_sha256=checksum(MAP), estimators=FAMILIES,
        target="Calendar +7, actual price >= 120% of issue price", fit="2018–24 resolved negatives",
        regression="crop-wise logit 0.90 quantile on issue-time context, pooled with per-year median centering",
        alpha=ALPHA, feature_columns=FEATURE_PACKS, mixing=FRACTIONS,
        calibration="adjust score first, then same cropwise top-10% of resolved prior 2025 negatives",
        validation="expanding head predictions in 2025 Q2–Q4; fit coefficients fixed before 2025",
        selection="F1 under no-more-FP or fewest FP under zero lost true dates, otherwise raw benchmark",
        test="only opened after selection lock; unchanged 1099 retrospective rows; no 2026 recalibration",
    )


def score_held(settings, prior, features, metadata):
    held_logit_path = read(SOURCE / "test_scores.csv")
    matching_label = held_logit_path.actual_price.ge(1.2 * held_logit_path.origin_price)
    assert held_logit_path.spike_label.eq(matching_label).all()
    held = attach(form(held_logit_path, FOLDS[-1]), features, metadata)
    scores = test_report(settings, prior, held)
    scores.to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    print(scores[["family", "role", "candidate", "policy", "tp", "fp", "f1", "lost_true_dates", "lost", "later"]]
          .to_string(index=False), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--screen-only", action="store_true")
    modes.add_argument("--test-locked", action="store_true")
    args = parser.parse_args()
    if not args.preflight and datetime.now(timezone.utc) >= DEADLINE:
        print("Passed 09:00 KST budget for new work.", flush=True)
        return
    panel, manifest = load_diff_panel()
    features = inputs(panel)
    metadata = json.loads(MAP.read_text(encoding="utf-8"))
    lock = OUT / "selection_before_test.json"
    historical = descriptor(manifest)
    if args.test_locked:
        assert json.loads((OUT / "protocol.json").read_text(encoding="utf-8")) == json.loads(json.dumps(historical))
        settings = json.loads(lock.read_text(encoding="utf-8"))["settings"]
        assert settings["screen_sha256"] == checksum(OUT / "screen_2025.csv")
        prior = attach(form(annual(), FOLDS[0]), features, metadata)
        score_held(settings, prior, features, metadata)
        return
    history, prior, windows = validation_inputs(features, metadata)
    same = inputs(panel.loc[panel[DATE].lt(FOLDS[0])])
    pd.testing.assert_frame_equal(same, features.loc[features[DATE].lt(FOLDS[0])].reset_index(drop=True))
    if args.preflight:
        pack = next(iter(FEATURE_PACKS))
        fitted = {pack: fit_tail(history, FOLDS[0], FAMILIES[0], pack)}
        result = rolled_ledger(prior, windows, FAMILIES[0], (pack, FRACTIONS[0]), fitted)
        assert len(result) == 899 and result.alert.any()
        print(f"Preflight checked causal input prefixes, {len(history)} historical rows and {len(result)} "
              "2025 quarter rows with four light quantile fits. No held score files opened.", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(historical, OUT / "protocol.json")
    board, chosen, coefficients = screen(history, prior, windows)
    board.to_csv(OUT / "screen_2025.csv", index=False, encoding="utf-8-sig")
    settings = dict(selected=chosen, coefficients=coefficients, screen_sha256=checksum(OUT / "screen_2025.csv"))
    if lock.exists():
        assert json.loads(lock.read_text(encoding="utf-8"))["settings"] == settings
    else:
        write_json(dict(locked_utc=datetime.now(timezone.utc).isoformat(), settings=settings), lock)
    print(f"Locked {len(board)} pre-2026 comparisons at {lock.name}.", flush=True)
    if args.screen_only or datetime.now(timezone.utc) >= DEADLINE:
        return
    score_held(settings, prior, features, metadata)


if __name__ == "__main__":
    main()
