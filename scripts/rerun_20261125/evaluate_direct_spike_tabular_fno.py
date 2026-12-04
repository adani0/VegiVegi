"""Fit direct exact-seven-day binary logistic regression, XGBoost, and FNO."""
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from xgboost import XGBClassifier

from build_exact7_price_diff_panel import DIFF_COLUMNS, PANEL, load_diff_panel
from evaluate_exact7_price_levels import DATE, KEY_COLUMNS, MARKET, fno
from evaluate_price_diffs_nonlinear import XGBOOST_PARAMETERS, prepare
from freeze_exact7_weather_panel import CROPS, ROOT
from window_external_fno import fit as fit_fno


LOCK = ROOT / "model_results/four_crop_exact7_frozen_paper_v01"
OUT = ROOT / "model_results/four_crop_exact7_direct_spike_2026_v01"
START = {"validation": pd.Timestamp("2025-01-01"), "test": pd.Timestamp("2026-01-01")}
KEYS = ["item", DATE, "resolved_at"]
XGB = {name: value for name, value in XGBOOST_PARAMETERS.items() if name != "quantile_alpha"}
XGB["objective"] = "binary:logistic"


def locked_cohort(split):
    file = "rolling_predictions.csv" if split == "validation" else "fixed_2026_predictions.csv"
    rows = pd.read_csv(LOCK / file, parse_dates=KEYS[1:], float_precision="round_trip")
    if split == "validation":
        rows = rows.loc[rows[DATE].dt.year.eq(START[split].year) & rows.resolved_at.lt(START["test"])]
    return rows


@threadpool_limits.wrap(limits=2)
def main():
    torch.set_num_threads(2)
    panel, manifest = load_diff_panel()
    fields = MARKET + manifest["weather_columns"] + DIFF_COLUMNS
    locked = {split: locked_cohort(split) for split in START}
    periods = {split: [] for split in START}
    audit = []
    with TemporaryDirectory(prefix="direct-spike-") as temp:
        for crop in CROPS:
            daily = panel.loc[panel.item.eq(crop)].sort_values(DATE, ignore_index=True)
            rows, sequence, _ = prepare(daily, Path(temp) / f"{crop}.csv.gz", manifest["weather_columns"])
            for split, start in START.items():
                target = locked[split].loc[locked[split].item.eq(crop)].reset_index(drop=True)
                positions = pd.Index(rows[DATE]).get_indexer(target[DATE])
                assert (positions >= 0).all()
                train, test = rows.loc[rows.resolved_at.lt(start)], rows.iloc[positions]
                assert train.resolved_at.max() < start <= test[DATE].min()
                pd.testing.assert_frame_equal(test[KEY_COLUMNS].reset_index(drop=True), target[KEY_COLUMNS])
                np.testing.assert_allclose(test.origin_price, target.origin_price, atol=1e-9, rtol=0)
                np.testing.assert_allclose(test.endpoint_price, target.actual_price, atol=1e-9, rtol=0)
                response = train.spike_label.to_numpy()
                assert np.array_equal(response, train.endpoint_price.ge(1.20 * train.origin_price))
                assert set(response) == {0, 1}
                models = {
                    "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                              LogisticRegression(C=1, max_iter=1000)),
                    "xgboost": XGBClassifier(**XGB),
                }
                scored = test[KEY_COLUMNS].copy()
                for name, model in models.items():
                    model.fit(train[fields], response)
                    scored[f"score_{name}"] = model.predict_proba(test[fields])[:, 1]
                scored["score_fno"] = fit_fno(sequence, train.index.to_numpy(), test.index.to_numpy(),
                                               response, arm=fno.ARM, binary=True)
                scores = scored.filter(like="score_").to_numpy()
                assert np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()
                periods[split].append(scored)
                audit.append({"item": crop, "split": split, "train": len(train),
                              "train_spike": int(response.sum()), "scored": len(test),
                              "last_train_label": str(train.resolved_at.max().date())})
                print(f"{crop}/{split}: n_train={len(train)}, n_scored={len(test)}", flush=True)
    assert len(locked["test"]) == 1099
    assert sum(row["train"] for row in audit if row["split"] == "test") == 12048
    out = OUT / "tabular_fno"
    out.mkdir(parents=True, exist_ok=False)
    for split, pieces in periods.items():
        combined = pd.concat(pieces, ignore_index=True)
        assert len(combined) == len(locked[split]) and not combined.duplicated(KEYS).any()
        combined.to_csv(out / f"{split}_scores.csv", index=False, encoding="utf-8-sig")
    info = {"data": str(PANEL.relative_to(ROOT)), "data_sha256": manifest["sha256"],
            "response": "1 if observed price exactly 7 calendar days later is at least 1.20 times origin price",
            "fit": "crop-specific, 2 independent fits using labels resolved strictly before the origin year",
            "versions": {name: version(name) for name in ("scikit-learn", "xgboost", "torch")},
            "tabular_features": fields,
            "logistic": {"C": 1, "max_iter": 1000, "scaling_and_imputation": "train-only"},
            "xgboost": XGB,
            "fno": {"binary_loss": "binary_cross_entropy_with_logits", "output": "mean sigmoid score",
                    "window_trades": fno.WINDOW, "modes": fno.ARM.modes, "epochs": fno.EPOCHS,
                    "seeds": fno.SEEDS, "feature_format": "same input windows as the price FNO"},
            "cohorts": audit}
    (out / "protocol.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")


if __name__ == "__main__":
    main()

