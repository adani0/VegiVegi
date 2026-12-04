"""Freeze the four reconstructed crop releases as one verifiable analysis panel."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/at_four_crop_origin_weather_interpolated_v01"
FROZEN = ROOT / "data/at_four_crop_exact7_weather_fixed_v01"
PANEL = FROZEN / "national_exact7_weather_2016_2026.csv.gz"
DATE = "경매일자"
KEYS = ["item", DATE]
CROPS = ("배추", "무", "양파", "대파")
READ = dict(parse_dates=[DATE, "target_date"], float_precision="round_trip")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_frozen_panel():
    manifest = json.loads((FROZEN / "manifest.json").read_text(encoding="utf-8"))
    if sha256(PANEL) != manifest["sha256"]:
        raise ValueError("The frozen analysis panel differs from its recorded SHA-256")
    return pd.read_csv(PANEL, **READ), manifest


def main():
    audit = pd.read_csv(SOURCE / "weather_imputation_audit.csv")
    fields = audit.loc[audit.item.eq(CROPS[0]) & audit.feature.str.endswith("_lag3"), "feature"].tolist()
    assert len(fields) == len(set(fields)) == 18
    changes = pd.read_csv(SOURCE / "imputed_daily_cells.csv")
    changes = changes.loc[changes.feature.isin(fields)]
    frames, coverage, upstream_hashes = [], [], {}
    for crop in CROPS:
        path = SOURCE / f"{crop}_release.csv.gz"
        frame = pd.read_csv(path, **READ).sort_values(DATE, ignore_index=True)
        assert frame.item.eq(crop).all() and frame[DATE].is_unique
        assert frame[DATE].min() == pd.Timestamp("2016-01-05")
        assert frame[DATE].max() == pd.Timestamp("2026-12-01")
        assert (frame.target_date - frame[DATE]).eq(pd.Timedelta(days=7)).all()
        expected = frame.set_index(DATE)["가격_원kg"].reindex(frame.target_date).to_numpy()
        np.testing.assert_allclose(frame.target_price, expected, rtol=0, atol=1e-9, equal_nan=True)
        assert np.isfinite(frame[fields].to_numpy()).all()
        known = frame.target_price.notna()
        assert frame.loc[~known, "spike20"].isna().all()
        assert frame.loc[known, "spike20"].eq(
            frame.loc[known, "target_price"].ge(1.20 * frame.loc[known, "가격_원kg"])
        ).all()
        imputed = changes.loc[changes.item.eq(crop)]
        assert len(imputed) == audit.loc[audit.item.eq(crop) & audit.feature.isin(fields), "original_missing"].sum()
        coverage.append({
            "item": crop, "trading_rows": len(frame), "all_weather_fields_present": len(frame),
            "rows_with_original_weather_gap": int(imputed.date.nunique()), "weather_filled_cells": len(imputed),
            "observed_exact7_targets": int(known.sum()), "spikes_20_pct": int(frame.spike20.sum()),
            "no_target_trade": int(frame.target_status.eq("no_matching_trade_date").sum()),
            "target_after_source_end": int(frame.target_status.eq("pending_after_extract").sum()),
        })
        frames.append(frame)
        upstream_hashes[crop] = sha256(path)
    assert all(frame.columns.equals(frames[0].columns) for frame in frames)
    panel = pd.concat(frames, ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert not panel.duplicated(KEYS).any()
    FROZEN.mkdir(parents=True, exist_ok=False)
    panel.to_csv(PANEL, index=False, encoding="utf-8-sig", compression={"method": "gzip", "mtime": 0})
    pd.testing.assert_frame_equal(pd.read_csv(PANEL, **READ), panel, check_exact=True)
    totals = {key: sum(row[key] for row in coverage) for key in coverage[0] if key != "item"}
    manifest = {
        "panel": PANEL.name, "sha256": sha256(PANEL), "key": KEYS,
        "origin_first": str(panel[DATE].min().date()), "origin_last": str(panel[DATE].max().date()),
        "markets": 32, "weather_columns_for_common_point_forecast": fields,
        "weather_policy": "shipment-weighted observed weather summaries ending t-3; causal carry, with a pre-2016 station seed at the start",
        "target_policy": "same crop's observed price exactly seven calendar days after issue, left missing if unavailable",
        "exclude_from_inputs": [col for col in panel.columns if col.startswith(("target_", "return"))
                                or col in ("spike20", "new_spike_episode")],
        "source": str(SOURCE.relative_to(ROOT)), "source_sha256_by_crop": upstream_hashes,
        "audit_file": str((SOURCE / "weather_imputation_audit.csv").relative_to(ROOT)),
        "coverage_by_crop": coverage, "totals": totals,
    }
    (FROZEN / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    print(pd.DataFrame([*coverage, {"item": "전체", **totals}]).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
