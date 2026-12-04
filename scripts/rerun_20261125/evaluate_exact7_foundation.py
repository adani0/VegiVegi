"""Zero-shot price forecasts on the frozen exact-seven-day test cohort."""
import argparse

import numpy as np
import pandas as pd
import torch

from evaluate_common_exact7_weather import KEYS, REFERENCE
from freeze_exact7_weather_panel import DATE, ROOT, load_frozen_panel


OUT = ROOT / "model_results/four_crop_exact7_foundation_v01"
CHECKPOINTS = {"chronos2": "amazon/chronos-2", "bolt": "amazon/chronos-bolt-base", "tirex": "NX-AI/TiRex"}


def load_predictor(name):
    checkpoint = CHECKPOINTS[name]
    if name == "tirex":
        from tirex import load_model
        model = load_model(checkpoint, device="cpu", backend="torch")

        def predict(batch):
            quantiles, _ = model.forecast(torch.from_numpy(batch), prediction_length=7)
            return np.asarray(quantiles)[:, 6, 4]

        return predict

    from chronos import BaseChronosPipeline

    model = BaseChronosPipeline.from_pretrained(checkpoint, device_map="cpu")

    def predict(batch):
        context = torch.from_numpy(batch)
        if name == "chronos2":
            context = context.unsqueeze(1)
        quantiles, _ = model.predict_quantiles(context, prediction_length=7, quantile_levels=[0.5])
        return np.asarray(torch.stack(list(quantiles)).reshape(len(batch), 7))[:, 6]

    return predict


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("model", choices=CHECKPOINTS)
    args = cli.parse_args()
    torch.set_num_threads(4)
    panel, _ = load_frozen_panel()
    test = pd.read_csv(REFERENCE, parse_dates=[DATE, "resolved_at"]).sort_values(KEYS).reset_index(drop=True)
    assert len(test) == 1099 and test.spike_label.sum() == 126
    assert (test.resolved_at - test[DATE]).eq(pd.Timedelta(days=7)).all()
    windows = np.empty((len(test), 128), dtype=np.float32)
    for item, positions in test.groupby("item").groups.items():
        price = panel.loc[panel.item.eq(item)].set_index(DATE)["가격_원kg"].sort_index()
        dense = np.log(price.asfreq("D").ffill())
        dates = test.loc[positions, DATE]
        np.testing.assert_allclose(price.reindex(dates), test.loc[positions, "origin_price"])
        np.testing.assert_allclose(price.reindex(test.loc[positions, "resolved_at"]), test.loc[positions, "actual_price"])
        end = dense.index.get_indexer(dates)
        assert end.min() >= 127
        windows[positions] = dense.to_numpy()[end[:, None] + np.arange(-127, 1)]
    assert np.isfinite(windows).all()
    predict = load_predictor(args.model)
    OUT.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(test), 32):
        batch = test.iloc[start:start+32].copy()
        path = OUT / f"{args.model}_{start:04d}.csv"
        if path.exists():
            continue
        with torch.inference_mode():
            batch["forecast"] = np.exp(predict(windows[start:start+32]))
        assert batch.forecast.gt(0).all() and np.isfinite(batch.forecast).all()
        batch[[*KEYS,"origin_price","actual_price","spike_label","run_id","forecast"]].to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        print(args.model, start + len(batch), flush=True)
    results = pd.concat([pd.read_csv(f, parse_dates=[DATE,"resolved_at"]) for f in sorted(OUT.glob(f"{args.model}_[0-9]*.csv"))])
    pd.testing.assert_frame_equal(results[KEYS].reset_index(drop=True), test[KEYS])
    results.to_csv(OUT / f"{args.model}_predictions.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
