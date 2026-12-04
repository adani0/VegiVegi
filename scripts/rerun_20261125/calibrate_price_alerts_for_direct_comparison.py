"""Generate 2025 price-based scores to calibrate like-for-like XGBoost and FNO alerts."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from xgboost import XGBRegressor

from build_exact7_price_diff_panel import DIFF_COLUMNS, load_diff_panel
from evaluate_direct_spike_tabular_fno import OUT, START, locked_cohort
from evaluate_exact7_price_levels import DATE, KEY_COLUMNS, MARKET, fno
from evaluate_price_diffs_nonlinear import MEDIAN_INDEX, XGBOOST_PARAMETERS, prepare
from freeze_exact7_weather_panel import CROPS


@threadpool_limits.wrap(limits=2)
def main():
    torch.set_num_threads(2)
    panel, manifest = load_diff_panel()
    weather = manifest["weather_columns"]
    fields = MARKET + weather + DIFF_COLUMNS
    locked = locked_cohort("validation")
    scored = []
    with TemporaryDirectory(prefix="direct-spike-calibrate-price-") as temp:
        for crop in CROPS:
            daily = panel.loc[panel.item.eq(crop)].sort_values(DATE, ignore_index=True)
            rows, sequences, _ = prepare(daily, Path(temp) / f"{crop}.csv.gz", weather)
            cohort = locked.loc[locked.item.eq(crop)].reset_index(drop=True)
            positions = pd.Index(rows[DATE]).get_indexer(cohort[DATE])
            assert (positions >= 0).all()
            train = rows.loc[rows.resolved_at.lt(START["validation"])]
            test = rows.iloc[positions]
            assert train.resolved_at.max() < START["validation"] <= test[DATE].min()
            pd.testing.assert_frame_equal(test[KEY_COLUMNS].reset_index(drop=True), cohort[KEY_COLUMNS])
            xgb = XGBRegressor(**XGBOOST_PARAMETERS).fit(train[fields], train.y_current)
            log_return_xgb = xgb.predict(test[fields]).astype(np.float64)
            train_x, test_x = fno.normalized(sequences, train.index.to_numpy(), test.index.to_numpy())
            _, quantiles = fno.fit(train_x, test_x, train.y_current.to_numpy(), test.current_cut.to_numpy(),
                                   "quantile", return_quantiles=True)
            scored.append(test[KEY_COLUMNS].assign(
                price_xgboost=np.expm1(log_return_xgb),
                price_fno=np.expm1(quantiles[:, MEDIAN_INDEX].astype(np.float64)),
            ))
            print(f"{crop}: {len(train)} train, {len(test)} validation price scores", flush=True)
    output = pd.concat(scored, ignore_index=True)
    assert len(output) == 1191 and np.isfinite(output[["price_xgboost", "price_fno"]]).all().all()
    OUT.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUT / "price_validation_scores.csv", index=False, encoding="utf-8-sig", mode="x")


if __name__ == "__main__":
    main()

