"""Select a cabbage ARIMA rescue rule on 2025 only; audit the 2026 hybrid."""
import numpy as np
import pandas as pd

from evaluate_exact7_distribution import OUT
from freeze_exact7_weather_panel import DATE, load_frozen_panel

FOLDER = OUT / "cabbage_arima_rescue_v01"


def events(rows, alerts):
    return set(zip(rows.loc[alerts & rows.spike_label.eq(1), "item"], rows.loc[alerts & rows.spike_label.eq(1), "run_id"]))


def main():
    keys = ["item", DATE, "resolved_at", "split", "spike_label", "run_id"]
    fields = ["quantile_score", "alert_quantile_score"]
    ar = pd.read_csv(OUT / "arima/predictions.csv", parse_dates=[DATE, "resolved_at"])
    ch = pd.read_csv(OUT / "chronos_volume_weather/predictions.csv", parse_dates=[DATE, "resolved_at"])
    data = ar[keys + fields + ["origin_price", "actual_price"]].merge(
        ch[keys + ["median_score", "quantile_score", "alert_median_score"]], on=keys,
        suffixes=("_arima", "_chronos"), validate="one_to_one",
    )
    assert len(data) == 2290
    for name, model, method, score in (
        ("arima", "arima", "quantile_score", "quantile_score_arima"),
        ("chronos", "chronos_volume_weather", "median_score", "median_score"),
    ):
        cuts = pd.read_csv(OUT / model / "thresholds.csv", float_precision="round_trip")
        cut = cuts.loc[cuts.method.eq(method)].set_index("item").threshold
        data[name] = data[score].ge(data.item.map(cut))
    panel, _ = load_frozen_panel()
    p = panel.loc[panel.item.eq("배추")].sort_values(DATE).copy()
    price = p["가격_원kg"]
    volume = p["거래물량_kg"]
    p["return_1obs"] = price.pct_change()
    p["return_7obs"] = price.pct_change(7)
    p["distance_high_28obs"] = price / price.shift(1).rolling(28).max() - 1
    p["relative_volume_28obs"] = volume / volume.shift(1).rolling(28).median()
    fields = ["return_1obs", "return_7obs", "distance_high_28obs", "relative_volume_28obs"]
    data = data.merge(p[["item", DATE, *fields]], on=["item", DATE], how="left", validate="one_to_one")
    fields = ["quantile_score_arima", "median_score", "quantile_score_chronos", *fields]
    data["hybrid"] = data.arima.where(data.item.ne("배추"), data.chronos)
    data["eligible"] = data.item.eq("배추") & data.arima & ~data.chronos

    val = data.loc[data.split.eq("validation")].copy()
    assert val.resolved_at.dt.year.eq(2025).all()
    base_events = events(val, val.arima)
    eligible = val.eligible
    candidates = []
    for field in fields:
        assert np.isfinite(val.loc[eligible, field]).all()
        for sign in (1, -1):
            values = sign * val[field]
            for cut in [float("-inf"), *np.sort(values[eligible].unique()), float("inf")]:
                restore = eligible & values.ge(cut)
                alert = val.hybrid | restore
                lost = len(base_events - events(val, alert))
                fp = int((restore & val.spike_label.eq(0)).sum())
                candidates.append((lost, fp, int(restore.sum()), field, sign, float(cut)))
    selected = min(candidates)
    lost, fp, count, field, sign, cut = selected
    test = data.loc[data.split.eq("test")].copy()
    test["restored"] = test.eligible & (sign * test[field]).ge(cut)
    test["proposed"] = test.hybrid | test.restored
    base = events(test, test.arima)
    FOLDER.mkdir(exist_ok=True)
    pd.DataFrame(candidates, columns=["lost_2025", "added_fp_2025", "restored_2025", "feature", "sign", "threshold"]).sort_values(
        ["lost_2025", "added_fp_2025", "restored_2025", "feature", "sign", "threshold"]
    ).to_csv(FOLDER / "validation_rules.csv", index=False, encoding="utf-8-sig")
    test.to_csv(FOLDER / "test_alerts.csv", index=False, encoding="utf-8-sig")
    print("validation", selected, "candidate alerts", int(eligible.sum()), "positive", int((eligible & val.spike_label.eq(1)).sum()))
    for col in ("arima", "hybrid", "proposed"):
        hit = events(test, test[col])
        print(col, "detected", len(hit), "retained", len(base & hit), "lost", sorted(base - hit),
              "false", int((test[col] & test.spike_label.eq(0)).sum()))
    missed = base - events(test, test.hybrid)
    g = test.loc[test.eligible].copy()
    near = g.loc[g.apply(lambda row: (row["item"], row.run_id) in missed and row.spike_label == 1, axis=1)]
    compare_fields = ["origin_price", *fields]
    print(near[[DATE, "run_id", "restored", *compare_fields]].to_string(index=False))
    print("False alarm quantiles among eligible", len(g.loc[g.spike_label.eq(0)]))
    print(g.loc[g.spike_label.eq(0), compare_fields].quantile([.25,.5,.75]).to_string())


if __name__ == "__main__":
    main()
