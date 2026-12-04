"""Fit paired ridge targets and connect price forecasts to the same alert evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits

from build_exact7_price_paper_tables import CROPS, block_range, emit
from build_exact7_peer_review_tables import ROOT as PRIOR
from evaluate_exact7_peer_review import BUDGET, DATE, KEY_COLUMNS, MARKET, ORIGINAL_POINTS, REFERENCE
from evaluate_exact7_price_levels import EVALUATION_STARTS, direct_models, prepare
from window_anomaly_fixed_fpr import cutoff


PRICE_SCORES = {
    "lgb_price_market": "LightGBM 예상 변화율",
    "lgb_price_weather": "LightGBM 예상 변화율+기상",
}
BASE_SCORES = {
    "historical_rate": "과거 급등률",
    "lr_market": "로지스틱",
    "lr_weather": "로지스틱+기상",
    "fno_tail_market": "FNO",
    "fno_tail_weather": "FNO+기상",
}


def ridge_targets(crop, fields, price):
    rows, _, _ = prepare(crop, fields)
    rows["log_current_price"] = np.log(rows.origin_price)
    rows["log_endpoint_price"] = rows.log_current_price + rows.y_current
    columns = ["ridge_market_replayed", "ridge_return_market"]
    parts = []
    for start in EVALUATION_STARTS:
        train = rows.loc[rows.resolved_at.lt(start)]
        test = rows.loc[rows[DATE].ge(start) & rows[DATE].lt(start + pd.DateOffset(months=3))]
        assert train.resolved_at.max() < test[DATE].min()
        part = test[KEY_COLUMNS].copy()
        for name, target, anchor in zip(columns, ["log_endpoint_price", "y_current"], [1, test.origin_price]):
            model = direct_models()["ridge"]
            model.fit(train[MARKET], train[target])
            part[name] = anchor * np.exp(model.predict(test[MARKET]))
        parts.append(part)
    predictions = pd.concat(parts, ignore_index=True)
    pd.testing.assert_frame_equal(price[KEY_COLUMNS], predictions[KEY_COLUMNS])
    np.testing.assert_allclose(price.ridge_market, predictions.ridge_market_replayed, rtol=0, atol=1e-7)
    return predictions[columns]


def extend_events(price, archived):
    price = price.assign(
        lgb_price_market=price.lightgbm_return_market / price.origin_price - 1,
        lgb_price_weather=price.lightgbm_return_weather / price.origin_price - 1,
    )
    parts, audit = [], []
    for year in range(2023, 2027):
        start = pd.Timestamp(year, 1, 1)
        known = price.loc[price.resolved_at.lt(start)]
        past_negative = known.loc[known[DATE].dt.year.eq(year - 1) & known.spike_label.eq(0)]
        test = price.loc[price[DATE].dt.year.eq(year), KEY_COLUMNS + list(PRICE_SCORES)].copy()
        assert known.resolved_at.max() < test[DATE].min()
        for score in PRICE_SCORES:
            # Unlike the existing probability-like scores, the forecast return already lives on a real-valued scale.
            classifier = LogisticRegression(C=1., max_iter=1000)
            classifier.fit(known[[score]], known.spike_label)
            test[f"p_{score}"] = classifier.predict_proba(test[[score]])[:, 1]
            threshold, false_count = cutoff(past_negative[score].to_numpy(), BUDGET)
            assert false_count <= np.floor(BUDGET * len(past_negative))
            test[f"alert_{score}"] = test[score].ge(threshold)
            audit.append({"item": test.item.iloc[0], "year": year, "model": score, "threshold": threshold,
                          "last_calibration_target": known.resolved_at.max(),
                          "last_threshold_target": past_negative.resolved_at.max(),
                          "previous_negatives": len(past_negative), "previous_false": false_count})
        parts.append(test)
    predictions = pd.concat(parts, ignore_index=True)
    pd.testing.assert_frame_equal(archived[KEY_COLUMNS], predictions[KEY_COLUMNS])
    return archived.join(predictions.drop(columns=KEY_COLUMNS)), audit


def annual_events(events, crop):
    for method in BASE_SCORES | PRICE_SCORES:
        positive = events.spike_label.eq(1)
        each_year = events.groupby(events[DATE].dt.year)
        yearly_ap = {year: average_precision_score(rows.spike_label, rows[method]) for year, rows in each_year}
        overall = {
            "item": crop, "model": method, "n": len(events), "positives": positive.sum(),
            "episodes": events.loc[positive, "run_id"].nunique(), "ap": np.mean(list(yearly_ap.values())),
            "brier": brier_score_loss(positive, events[f"p_{method}"]),
        }
        if method != "historical_rate":
            alert = events[f"alert_{method}"]
            hits = int((alert & positive).sum())
            false = int((alert & ~positive).sum())
            overall.update(detected=events.loc[alert & positive, "run_id"].nunique(), true_alerts=hits,
                           false_alerts=false, fpr=false / (~positive).sum(), precision=hits / (hits + false))
        yield overall, {"item": crop, "model": method, **yearly_ap}


def weighted_ap(labels, scores, weights):
    order = np.argsort(-scores, kind="stable")
    cut = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(labels) - 1]
    tp = (weights[:, order] * labels[order]).cumsum(axis=1)[:, cut]
    total = weights[:, order].cumsum(axis=1)[:, cut]
    precision = np.divide(tp, total, out=np.zeros_like(tp, dtype=float), where=total > 0)
    return (precision * np.diff(tp, prepend=0, axis=1)).sum(axis=1) / np.maximum(tp[:, -1], 1)


def paired_event_ranges(events, crop):
    for days in (14, 28):
        rng = np.random.default_rng(83)
        gaps = {"lr": [], "fno_tail": []}
        for _, year in events.groupby(events[DATE].dt.year):
            block_ids = (year[DATE] - year[DATE].min()).dt.days // days
            _, inverse = np.unique(block_ids, return_inverse=True)
            n_blocks = inverse.max() + 1
            choices = rng.integers(n_blocks, size=(4000, n_blocks))
            weights = np.zeros((4000, n_blocks), dtype=np.int16)
            np.add.at(weights, (np.arange(len(weights))[:, None], choices), 1)
            weights = weights[:, inverse]
            for model in gaps:
                before = weighted_ap(year.spike_label.to_numpy(), year[f"{model}_market"].to_numpy(), weights)
                after = weighted_ap(year.spike_label.to_numpy(), year[f"{model}_weather"].to_numpy(), weights)
                gaps[model].append(after - before)
        for model, differences in gaps.items():
            lower, upper = np.quantile(np.mean(differences, axis=0), [.025, .975])
            yield {"item": crop, "model": model, "block_days": days, "lower": lower, "upper": upper}


def paired_price(frame, candidate, reference):
    diff = (frame[candidate] - frame.actual_price).abs() - (frame[reference] - frame.actual_price).abs()
    lower, upper = block_range(frame, diff, np.ones(len(frame)), 14, np.random.default_rng(83))
    return {"difference": diff.mean(), "lower": lower, "upper": upper}


def tables(path, targets, comparison, events, yearly, bands, annual_price):
    combined = BASE_SCORES | PRICE_SCORES
    metrics = events.set_index(["item", "model"])
    annual = yearly.set_index(["item", "model"])
    weather_bands = bands.loc[bands.block_days.eq(14)].set_index(["item", "model"])
    prices = annual_price.set_index(["item", "year", "model"], verify_integrity=True).mae
    best = comparison.set_index("item").new
    sections = [
        emit("RevisionRidgeRows", [
            (row.item, f"{row.level:.1f}", f"{row.change:.1f}", f"{row.difference:+.1f}",
             f"[{row.lower:+.1f}, {row.upper:+.1f}]") for row in targets.itertuples()
        ]),
        emit("RevisionStrongBaselineRows", [
            (row.item, row.old_label, f"{row.old_mae:.1f}", f"{row.new_mae:.1f}", f"{row.difference:+.1f}")
            for row in comparison.itertuples()
        ]),
        emit("RevisionAnnualPriceRows", [
            (crop, *(f"{prices.loc[(crop, year, best[crop])] - prices.loc[(crop, year, 'carry')]:+.1f}"
                     for year in range(2022, 2027))) for crop in CROPS
        ]),
        emit("RevisionEventRows", [
            (label, *(f"{metrics.loc[(crop, code), 'ap']:.3f} / {metrics.loc[(crop, code), 'brier']:.3f}"
                      for crop in CROPS)) for code, label in combined.items()
        ]),
        emit("RevisionAlertRows", [
            (label, *(
                f"{metrics.loc[(crop, code), 'detected']:.0f} / {metrics.loc[(crop, code), 'false_alerts']:.0f}"
                f" / {100 * metrics.loc[(crop, code), 'fpr']:.1f}"
                for crop in CROPS
            )) for code, label in combined.items() if code != "historical_rate"
        ]),
        emit("RevisionWeatherRows", [
            (label, *(f"{annual.loc[('배추', model + '_market'), year]:.3f} $\\to$ "
                      f"{annual.loc[('배추', model + '_weather'), year]:.3f}" for year in range(2023, 2027)),
             f"[{weather_bands.loc[('배추', model), 'lower']:+.3f}, "
             f"{weather_bands.loc[('배추', model), 'upper']:+.3f}]")
            for model, label in (("lr", "로지스틱"), ("fno_tail", "FNO"))
        ]),
    ]
    path.write_text("\n".join(sections), encoding="utf-8")


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    args = parser.parse_args()
    fields = json.loads((REFERENCE / "protocol.json").read_text(encoding="utf-8"))["fields"]
    args.out.mkdir(parents=True, exist_ok=False)
    options = dict(parse_dates=[DATE, "resolved_at"], float_precision="round_trip")
    targets, comparison, events, yearly, bands, fits, annual_price = [], [], [], [], [], [], []
    labels = {"fno_weather": "기상 FNO", "arima": "ARIMA", "ridge_market": "능형회귀"}
    for crop in CROPS:
        price = pd.read_csv(PRIOR / f"{crop}_price_predictions.csv", **options)
        price = price.join(ridge_targets(crop, fields, price))
        target = paired_price(price, "ridge_return_market", "ridge_market_replayed")
        point_columns = [*ORIGINAL_POINTS, "lightgbm_return_market", "lightgbm_return_weather",
                         "ridge_market_replayed", "ridge_return_market"]
        mae = price[point_columns].sub(price.actual_price, axis=0).abs().mean()
        targets.append({"item": crop, "level": mae.ridge_market_replayed, "change": mae.ridge_return_market, **target})
        old = mae[list(ORIGINAL_POINTS)].idxmin()
        new = mae[["lightgbm_return_market", "lightgbm_return_weather"]].idxmin()
        comparison.append({"item": crop, "new": new, "old": old, "old_label": labels[old],
                           "old_mae": mae[old], "new_mae": mae[new], **paired_price(price, new, old)})
        price_cols = ["carry", old, new, "ridge_market_replayed", "ridge_return_market"]
        for year, chunk in price.groupby(price[DATE].dt.year):
            for model in price_cols:
                annual_price.append({"item": crop, "year": year, "model": model,
                                     "mae": (chunk[model] - chunk.actual_price).abs().mean()})
        augmented, audit = extend_events(price, pd.read_csv(PRIOR / f"{crop}_event_predictions.csv", **options))
        for item, year in annual_events(augmented, crop):
            events.append(item)
            yearly.append(year)
        bands.extend(paired_event_ranges(augmented, crop))
        fits.extend(audit)
        price[KEY_COLUMNS + ["ridge_market_replayed", "ridge_return_market"]].to_csv(
            args.out / f"{crop}_ridge_predictions.csv", index=False, encoding="utf-8-sig"
        )
        augmented.to_csv(args.out / f"{crop}_event_predictions.csv", index=False, encoding="utf-8-sig")
    outputs = {"ridge_target_metrics": targets, "strong_baseline_metrics": comparison, "event_metrics": events,
               "annual_event_ap": yearly, "paired_event_ap_ranges": bands, "alert_fit_audit": fits,
               "annual_price_metrics": annual_price}
    frames = {key: pd.DataFrame(records) for key, records in outputs.items()}
    for name, frame in frames.items():
        frame.to_csv(args.out / f"{name}.csv", index=False, encoding="utf-8-sig")
    tables(args.tables, targets=frames["ridge_target_metrics"], comparison=frames["strong_baseline_metrics"],
           events=frames["event_metrics"], yearly=frames["annual_event_ap"], bands=frames["paired_event_ap_ranges"],
           annual_price=frames["annual_price_metrics"])
    print(frames["ridge_target_metrics"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
