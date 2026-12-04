"""Fit the two volume-dependent cabbage rescue conditions using 2025 only."""
import argparse
import numpy as np
import pandas as pd
from evaluate_exact7_distribution import OUT
from evaluate_cabbage_arima_rescue import events
from freeze_exact7_weather_panel import DATE, load_frozen_panel

DEST = OUT / "cabbage_arima_two_branch_v01"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-low-volume-branch", action="store_true")
    args = parser.parse_args()
    keys = ["item", DATE, "resolved_at", "split", "spike_label", "run_id"]
    a = pd.read_csv(OUT / "arima/predictions.csv", float_precision="round_trip")
    c = pd.read_csv(OUT / "chronos_volume_weather/predictions.csv", float_precision="round_trip")
    d = a[keys + ["quantile_score", "alert_quantile_score"]].merge(
        c[keys + ["median_score", "alert_median_score"]], on=keys, validate="one_to_one"
    )
    assert len(d) == 2290
    panel, _ = load_frozen_panel()
    p = panel.loc[panel.item.eq("배추")].sort_values(DATE).copy()
    p["volume"] = p["거래물량_kg"] / p["거래물량_kg"].shift().rolling(28).median()
    p["price_flow"] = p["가격_원kg"].pct_change(7)
    p[DATE] = p[DATE].dt.strftime("%Y-%m-%d")
    d = d.merge(p[["item", DATE, "volume", "price_flow"]], on=["item", DATE], how="left", validate="one_to_one")
    for label, model, field, method, saved in [
        ("arima", "arima", "quantile_score", "quantile_score", "alert_quantile_score"),
        ("chronos", "chronos_volume_weather", "median_score", "median_score", "alert_median_score"),
    ]:
        cuts = pd.read_csv(OUT / model / "thresholds.csv", float_precision="round_trip")
        cut = cuts.loc[cuts.method.eq(method)].set_index("item").threshold
        d[label] = d[field].ge(d.item.map(cut))
        test = d.split.eq("test")
        assert (d.loc[test, label] == d.loc[test, saved].astype(bool)).all()
    d["hybrid"] = d.arima.where(d.item.ne("배추"), d.chronos)
    d["eligible"] = d.item.eq("배추") & d.arima & ~d.chronos
    v = d.loc[d.split.eq("validation")].copy()
    assert v.resolved_at.str.startswith("2025").all()
    reference = events(v, v.arima)
    cand = v.loc[v.eligible]
    assert np.isfinite(cand[["volume", "price_flow", "quantile_score"]]).all().all()
    high = cand.loc[cand.volume.ge(1)]
    low = cand.loc[cand.volume.lt(1)]
    # Low-volume scores must meet at least the upper quartile among validation disagreement scores.
    low_floor = low.quantile_score.quantile(.75)
    score_candidates = [low_floor, *low.loc[low.quantile_score.ge(low_floor), "quantile_score"].unique(), np.inf]
    volume_candidates = [1., *high.volume.unique(), np.inf]
    flow_candidates = [-np.inf, *high.price_flow.unique(), np.inf]

    def masks(rows, volume_cut, flow_cut, score_cut):
        eligible = rows.eligible
        return (
            eligible & rows.volume.ge(volume_cut) & rows.price_flow.ge(flow_cut),
            eligible & rows.volume.lt(1) & rows.quantile_score.ge(score_cut),
        )

    trials = []
    for volume_cut in volume_candidates:
        for flow_cut in flow_candidates:
            for score_cut in score_candidates:
                h, l = masks(v, volume_cut, flow_cut, score_cut)
                alerts = v.hybrid | h | l
                found = events(v, alerts)
                fp = int(((h | l) & v.spike_label.eq(0)).sum())
                trials.append((len(reference - found), fp, -(len(found)), int((h | l).sum()),
                               volume_cut, flow_cut, score_cut))
    order = ["lost_2025", "added_fp_2025", "negative_detected_2025", "restored_2025",
             "volume_cut", "flow_cut", "score_cut"]
    results = pd.DataFrame(sorted(trials), columns=order)
    pool = results.loc[np.isfinite(results.score_cut)] if args.require_low_volume_branch else results
    selected = pool.iloc[0]
    t = d.loc[d.split.eq("test")].copy()
    t["high_branch"], t["low_branch"] = masks(t, selected.volume_cut, selected.flow_cut, selected.score_cut)
    t["combined"] = t.hybrid | t.high_branch | t.low_branch
    base = events(t, t.arima)
    print("selected", selected.to_dict(), "low_floor", low_floor)
    for col in ("arima", "hybrid", "combined"):
        found = events(t, t[col])
        print(col, "detected", len(found), "retained", len(base & found), "lost", sorted(base - found),
              "false", int((t[col] & t.spike_label.eq(0)).sum()))
    for col in ("high_branch", "low_branch"):
        chosen = t[t[col]]
        print(col, "count", len(chosen), "false", int(chosen.spike_label.eq(0).sum()))
    print(t.loc[t.item.eq("배추") & t.run_id.isin([507, 540]) & t.eligible,
                [DATE, "run_id", "volume", "price_flow", "quantile_score", "high_branch", "low_branch"]].to_string(index=False))
    destination = DEST / "required_both" if args.require_low_volume_branch else DEST
    destination.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination / "validation_rules.csv", index=False, encoding="utf-8-sig")
    t.to_csv(destination / "test_alerts.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
