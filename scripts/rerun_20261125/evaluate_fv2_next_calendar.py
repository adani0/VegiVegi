"""Compare trade-row and causal calendar-day input reconstructions on fv2."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATA, DATE, FOLDS, KEYS, PRICE, ROOT

OUT = ROOT / "model_results/fv2_next_calendar"
MODELS = ("return_forest", "survival_forest", "lgb", "lgb_recency", "logistic")
ARMS = ("trade", "calendar", "robust", "calendar_robust", "calendar_robust_weather")


def transform(origins):
    x = np.log(origins[PRICE])
    prior = x.shift(1).rolling(28, min_periods=8)
    center = prior.median()
    scale = ((prior.quantile(.75) - prior.quantile(.25)) / 1.349).clip(lower=.04)
    robust = x.clip(center - 3 * scale, center + 3 * scale).fillna(x)
    rob = {
        "robust_last_innovation": (x - robust),
        "robust_dispersion": scale,
        "robust_loc": x - center,
        "robust_tail_fraction": (x.ne(robust)).rolling(14).mean(),
    }
    for lag in (1, 3, 7, 14, 21, 27):
        rob[f"robust_lag_{lag}"] = robust - robust.shift(lag)
    clean = pd.DataFrame(rob)
    daily_idx = pd.date_range(origins.index.min(), origins.index.max())
    daily = x.reindex(daily_idx)
    seen = daily.notna().astype(float)
    carried = daily.ffill()
    info = {}
    for span in (1, 2, 3, 5, 7, 14, 21, 28):
        info[f"calendar_change_{span}"] = carried - carried.shift(span)
        info[f"calendar_trade_{span}"] = seen.shift(span)
    for span in (7, 14, 28):
        info[f"calendar_missing_{span}"] = 1 - seen.rolling(span).mean()
        info[f"calendar_distance_high_{span}"] = carried - daily.rolling(span, min_periods=1).max()
        info[f"calendar_distance_low_{span}"] = carried - daily.rolling(span, min_periods=1).min()
    cal = pd.DataFrame(info, index=daily_idx).reindex(origins.index)
    return cal, clean


def build_features():
    panel, base, data_hash = shared.input_panel()
    spec = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(DATA / spec["panel"], usecols=["item", DATE, PRICE], parse_dates=[DATE])
    chunks, checks = [], []
    for crop, group in raw.groupby("item"):
        origins = group.set_index(DATE).sort_index()
        calendar, robust = transform(origins)
        for i in (300, len(origins) - 250):
            truncated_calendar, truncated_robust = transform(origins.iloc[:i])
            pd.testing.assert_frame_equal(calendar.iloc[:i], truncated_calendar, check_freq=False)
            pd.testing.assert_frame_equal(robust.iloc[:i], truncated_robust, check_freq=False)
            checks.append({"item": crop, "as_of": str(origins.index[i - 1].date()), "prefix_invariant": True})
        chunks.append(pd.concat([calendar, robust], axis=1).assign(item=crop).reset_index())
    derived = pd.concat(chunks, ignore_index=True)
    table = panel.merge(derived, on=["item", DATE], validate="one_to_one")
    ca, ro = list(calendar.columns), list(robust.columns)
    trade = base["shape"]
    arms = {
        "trade": trade,
        "calendar": trade + ca,
        "robust": trade + ro,
        "calendar_robust": trade + ca + ro,
        "calendar_robust_weather": base["shape_both_volume"] + ca + ro,
    }
    assert set(arms) == set(ARMS)
    assert np.isfinite(table[list(dict.fromkeys(sum(arms.values(), [])))]).all().all()
    pd.DataFrame(checks).to_csv(OUT / "causality_checks.csv", index=False)
    frame = table[KEYS + ["actual_price", "origin_price", "spike_label", *ca, *ro]]
    frame.to_csv(OUT / "derived_input_panel.csv.gz", index=False, compression="gzip")
    return table, arms, data_hash


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    panel, arms, data_hash = build_features()
    validation = shared.held("validation", panel)
    protocol = {"data_sha256": data_hash, "target": "Exact calendar day +7 actual price >=120%",
                "training": "2025 expanding-quarter validation; fit labels resolved before each split",
                "calendar": "Forward fill from past only; retain separate trading indicators; no price interpolation for labels",
                "robust": "Trailing 28 same-crop trades excluding current; caps at median ±3 robust scales. Original price retained.",
                "audit": "Prefix reconstruction rerun twice per crop; evaluation rows/labels from fv2",
                "policies": ["2025 FPR cutoff", "2026 fixed count 29 per crop"],
                "model_inputs": arms, "models": MODELS}
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics = []
    for name, fields in arms.items():
        for model in MODELS:
            candidate = f"{model}__{name}"
            path = OUT / f"validation_{candidate}.csv"
            if path.name in {p.name for p in OUT.iterdir()}:
                saved = pd.read_csv(path, parse_dates=KEYS[1:])
                frames = [saved.loc[saved[DATE].ge(a) & saved[DATE].lt(b)]
                          for a, b in zip(FOLDS[:-1], FOLDS[1:], strict=True)]
            else:
                frames = []
                for a, b in zip(FOLDS[:-1], FOLDS[1:], strict=True):
                    q = validation.loc[validation[DATE].ge(a) & validation[DATE].lt(b)]
                    frames.append(shared.fit_score(model, panel, q, fields, a))
            values, combined = shared.screen(frames)
            if path.name not in {p.name for p in OUT.iterdir()}:
                combined.to_csv(path, index=False)
            metrics.append(dict(candidate=candidate, model=model, arm=name, **values))
            pd.DataFrame(metrics).to_csv(OUT / "screen_2025.csv", index=False)
            print(f"{len(metrics)}/25 {candidate}: AP {values['quarter_mean_ap']:.4f}; "
                  f"matched alerts TP {values['quarter_budget_tp']}", flush=True)
    summary = pd.DataFrame(metrics)
    picked = set()
    for _, group in summary.groupby("arm"):
        picked.add(group.sort_values(["quarter_mean_ap", "candidate"], ascending=[False, True]).iloc[0].candidate)
        picked.add(group.sort_values(["quarter_budget_tp", "candidate"], ascending=[False, True]).iloc[0].candidate)
    picked.update(f"{name.split('__')[0]}__trade" for name in list(picked))
    (OUT / "selection_2025.json").write_text(json.dumps(sorted(picked), indent=2), encoding="utf-8")
    test = shared.held("test", panel)
    test_output, thresholds = [], {}
    for name in sorted(picked):
        model, arm = name.split("__")
        v = shared.fit_score(model, panel, validation, arms[arm], FOLDS[0])
        t = shared.fit_score(model, panel, test, arms[arm], FOLDS[-1])
        scores, thresholds[name] = shared.evaluate(name, v, t)
        test_output.extend(scores)
        print(f"Locked 2026 complete: {name}", flush=True)
    pd.DataFrame(test_output).to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=2),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()

