"""Add four causal trading-observation price differences to the frozen panel."""
import json

import numpy as np
import pandas as pd

from freeze_exact7_weather_panel import DATE, KEYS, PANEL as SOURCE_PANEL, READ, ROOT, load_frozen_panel, sha256


FOLDER = ROOT / "data/at_four_crop_exact7_weather_diffs_v01"
PANEL = FOLDER / "national_exact7_weather_diffs_2016_2026.csv.gz"
TRADE_LAGS = (1, 3, 5, 7)
DIFF_COLUMNS = [f"price_diff_obs{lag}" for lag in TRADE_LAGS]
PRICE = "가격_원kg"


def load_diff_panel():
    manifest = json.loads((FOLDER / "manifest.json").read_text(encoding="utf-8"))
    if sha256(PANEL) != manifest["sha256"]:
        raise ValueError("The price-difference panel differs from its recorded SHA-256")
    return pd.read_csv(PANEL, **READ), manifest


def main():
    source, old_manifest = load_frozen_panel()
    panel = source.sort_values(KEYS, ignore_index=True).copy()
    assert not panel.duplicated(KEYS).any() and panel[PRICE].gt(0).all()
    reference = panel.groupby("item", sort=False)[PRICE]
    for lag, column in zip(TRADE_LAGS, DIFF_COLUMNS, strict=True):
        panel[column] = reference.diff(lag)
        assert panel[column].isna().sum() == lag * panel.item.nunique()
        past_date = panel.groupby("item", sort=False)[DATE].shift(lag)
        assert past_date.dropna().lt(panel.loc[past_date.notna(), DATE]).all()
    for _, rows in panel.groupby("item"):
        width = rows[PRICE].to_numpy()
        for lag, column in zip(TRADE_LAGS, DIFF_COLUMNS, strict=True):
            np.testing.assert_array_equal(rows[column].to_numpy()[lag:], width[lag:] - width[:-lag])
    pd.testing.assert_frame_equal(panel[source.columns], source, check_exact=True)
    FOLDER.mkdir(parents=True, exist_ok=False)
    panel.to_csv(PANEL, index=False, encoding="utf-8-sig", compression={"method": "gzip", "mtime": 0})
    pd.testing.assert_frame_equal(pd.read_csv(PANEL, **READ), panel, check_exact=True)
    complete = panel[DIFF_COLUMNS].notna().all(axis=1)
    manifest = {
        "panel": PANEL.name, "sha256": sha256(PANEL), "key": KEYS,
        "parent_panel": str(SOURCE_PANEL.relative_to(ROOT)), "parent_sha256": old_manifest["sha256"],
        "first_origin": old_manifest["origin_first"], "last_origin": old_manifest["origin_last"],
        "trading_row_count": len(panel), "price_target_observed_count": int(panel.target_price.notna().sum()),
        "new_columns": DIFF_COLUMNS, "trade_lags": TRADE_LAGS, "difference_units": "KRW/kg",
        "difference_rule": "issue-date price minus price at kth earlier observed trade date of the same crop",
        "weather_columns": old_manifest["weather_columns_for_common_point_forecast"],
        "weather_policy": old_manifest["weather_policy"], "target_policy": old_manifest["target_policy"],
        "rows_with_all_differences": int(complete.sum()),
        "rows_with_all_differences_and_target": int((complete & panel.target_price.notna()).sum()),
        "missing_by_difference": {column: int(panel[column].isna().sum()) for column in DIFF_COLUMNS},
    }
    (FOLDER / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    print(f"{len(panel):,} rows; {int(complete.sum()):,} complete difference vectors", flush=True)


if __name__ == "__main__":
    main()
