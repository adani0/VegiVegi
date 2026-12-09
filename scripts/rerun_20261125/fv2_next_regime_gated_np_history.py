"""Re-fit the unchanged fv2 direct NeuralProphet for 2022–24 annual OOT folds."""
from __future__ import annotations

import json
import os
from pathlib import Path
import warnings

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
import torch

from build_exact7_price_diff_panel import DIFF_COLUMNS, PANEL, PRICE, load_diff_panel
from threadpoolctl import threadpool_limits

if not hasattr(threadpool_limits, "wrap"):
    # The imported CLI has a decorator newer than this host's threadpoolctl.
    # This experiment calls its model function directly and sets thread counts itself.
    threadpool_limits.wrap = staticmethod(lambda **kw: lambda function: function)

from evaluate_direct_spike_neuralprophet import EPOCHS, predict_spikes, set_log_level
from fv2_next_regime_gated import ARCHIVE, BENCHMARK, COLUMNS, DATE, KEYS, NP_SCORE, OUT, WEATHER, read_spine
from fv2_next_score_ensemble import hash_file, label_scores

FOLDER = OUT / "np_annual_checkpoints"
LAGS = [f"price_lag{k}" for k in reversed(range(28))]
INPUTS = [*LAGS, *WEATHER, *DIFF_COLUMNS]


def load_panel():
    panel, manifest = load_diff_panel()
    panel = panel.rename(columns={"target_date": "resolved_at"}).sort_values(["item", DATE], ignore_index=True)
    panel["origin_price"] = panel[PRICE]
    panel["actual_price"] = panel.target_price
    panel["spike_label"] = panel.actual_price.ge(1.2 * panel.origin_price).astype(int)
    panel["history_start"] = panel.groupby("item")[DATE].shift(27)
    p = np.log(panel[PRICE]).groupby(panel.item, sort=False)
    lags = pd.DataFrame({f"price_lag{k}": p.shift(k) for k in range(28)}, dtype=np.float32)
    panel[INPUTS[-6:]] = panel[INPUTS[-6:]].astype(np.float32)
    frame = pd.concat([panel, lags], axis=1)
    frame = frame.loc[frame.history_start.notna() & frame.actual_price.notna()]
    assert np.isfinite(frame[INPUTS].to_numpy()).all()
    return frame, manifest


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    set_log_level("ERROR")
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"pandas..*")
    panel, manifest = load_panel()
    archived = read_spine(ARCHIVE)
    records, forecasts = [], []
    for year in (2022, 2023, 2024, 2025):
        cutoff = pd.Timestamp(f"{year}-01-01")
        if year == 2025:
            # The two archived fits use the identical configuration and training boundary.
            benchmark = pd.read_csv(NP_SCORE / "validation_raw.csv", float_precision="round_trip", parse_dates=KEYS[1:])
            frame = benchmark[COLUMNS + ["score"]].sort_values(KEYS, ignore_index=True)
            assert (len(frame), frame.spike_label.sum()) == (1191, 133)
            train = panel.loc[panel.resolved_at.lt(cutoff)]
        else:
            subset = archived.loc[archived[DATE].dt.year.eq(year)].sort_values(KEYS, ignore_index=True)
            query = subset[KEYS + ["run_id"]].merge(panel, on=KEYS, validate="one_to_one", how="left")
            np.testing.assert_array_equal(query.spike_label, subset.spike_label)
            np.testing.assert_allclose(query.actual_price, subset.actual_price, atol=1.e-8, rtol=0)
            train = panel.loc[panel.resolved_at.lt(cutoff)]
            assert train.resolved_at.max() < query[DATE].min()
            pieces = []
            for index, (crop, held) in enumerate(query.groupby("item"), 1):
                path = FOLDER / f"{year}_{index}.csv"
                fit = train.loc[train.item.eq(crop)]
                if path.exists():
                    current = pd.read_csv(path, float_precision="round_trip", parse_dates=KEYS[1:])
                    pd.testing.assert_frame_equal(current[COLUMNS], held[COLUMNS].reset_index(drop=True))
                else:
                    score = predict_spikes(fit.copy(), held.copy(), INPUTS)
                    current = held[COLUMNS].assign(score=score)
                    assert np.isfinite(score).all()
                    current.to_csv(path, index=False, encoding="utf-8-sig")
                pieces.append(current)
                print("NP", year, crop, len(fit), len(held), flush=True)
            frame = pd.concat(pieces, ignore_index=True).sort_values(KEYS, ignore_index=True)
        ap, macro = label_scores(frame, frame.score.to_numpy())
        records.append(dict(candidate=BENCHMARK, year=year, train_n=len(train), n=len(frame),
                            events=int(frame.spike_label.sum()), ap=ap, macro_ap=macro,
                            latest_train_target=str(train.resolved_at.max().date())))
        forecasts.append(frame.assign(candidate=BENCHMARK, year=year))
    pd.DataFrame(records).to_csv(OUT / "np_annual_2022_2025.csv", index=False, encoding="utf-8-sig")
    pd.concat(forecasts, ignore_index=True).to_csv(OUT / "np_pre2026_predictions.csv", index=False, encoding="utf-8-sig")
    protocol = {"same_fv2_neuralprophet_config": True, "epochs": EPOCHS, "inputs": INPUTS,
                "historical_years": [2022, 2023, 2024], "archived_year": 2025,
                "training_condition": "target date strictly before year start, recent 28 observations from source start",
                "historical_spine_sha256": hash_file(ARCHIVE), "panel_sha256": manifest["sha256"],
                "np_2025_file_sha256": hash_file(NP_SCORE / "validation_raw.csv"),
                "script_sha256": hash_file(Path(__file__))}
    (OUT / "np_history_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(pd.DataFrame(records).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

