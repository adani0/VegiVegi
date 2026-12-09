"""Compare sequence architectures and train objectives using the same fv2 windows."""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATA, DATE, FOLDS, KEYS, PRICE, ROOT, VOLUME, WEATHER, DIFFS

OUT = ROOT / "model_results/fv2_next_sequence_architectures"
WIDTH = 32
WINDOW = 28
MINI_BATCH = 384
SEEDS = (1905, 2987, 7119)
EPOCHS = 20
ENCODERS = ("linear", "mlp", "gru", "dilated", "multiscale", "attention")
INPUT_NAMES = ("price", "fv2_both", "dynamic_weather_volume")
OBJECTIVES = ("bce", "joint_return", "balanced")


class Encoder(nn.Module):
    def __init__(self, family, channels, static_dim):
        super().__init__()
        self.family = family
        if family in ("linear", "mlp"):
            dim = WINDOW * channels + static_dim
            self.layers = nn.Linear(dim, 2) if family == "linear" else nn.Sequential(
                nn.Linear(dim, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(.1), nn.Linear(64, 2))
            return
        self.projection = nn.Linear(channels, WIDTH)
        if family == "gru":
            self.layers = nn.GRU(WIDTH, WIDTH, batch_first=True)
        elif family == "dilated":
            self.blocks = nn.ModuleList(nn.Conv1d(WIDTH, WIDTH, 3, padding=d, dilation=d)
                                        for d in (1, 2, 4))
            self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in self.blocks)
        elif family == "multiscale":
            self.blocks = nn.ModuleList(nn.Conv1d(WIDTH, WIDTH // 4, k, padding=k // 2)
                                        for k in (1, 3, 7, 15))
        else:
            assert family == "attention"
            self.position = nn.Parameter(torch.zeros(WINDOW, WIDTH))
            layer = nn.TransformerEncoderLayer(WIDTH, 4, 2 * WIDTH, .12,
                                               batch_first=True, activation="gelu", norm_first=True)
            self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.Linear(2 * WIDTH + static_dim, WIDTH),
                                    nn.LayerNorm(WIDTH), nn.SiLU(), nn.Dropout(.10), nn.Linear(WIDTH, 2))

    def forward(self, seq, context):
        if self.family in ("linear", "mlp"):
            return self.layers(torch.cat([seq.flatten(1), context], dim=1))
        h = self.projection(seq)
        if self.family == "gru":
            h, _ = self.layers(h)
        elif self.family == "dilated":
            for op, norm in zip(self.blocks, self.norms, strict=True):
                h = norm(h + F.silu(op(h.transpose(1, 2)).transpose(1, 2)))
        elif self.family == "multiscale":
            channels = h.transpose(1, 2)
            h = h + F.silu(torch.cat([op(channels) for op in self.blocks], dim=1).transpose(1, 2))
        else:
            h = self.layers(h + self.position)
        return self.output(torch.cat([h[:, -1], h.mean(dim=1), context], dim=1))


def make_data():
    panel, _, digest = shared.input_panel()
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    groups = pd.read_csv(DATA / manifest["panel"],
                         usecols=["item", DATE, PRICE, VOLUME, *WEATHER, *DIFFS],
                         parse_dates=[DATE]).sort_values(["item", DATE])
    pieces = []
    for crop, raw in groups.groupby("item"):
        data = np.column_stack([np.log(raw[PRICE]), np.log1p(raw[VOLUME].clip(lower=0)),
                                raw[WEATHER], raw[DIFFS]]).astype(np.float32)
        win = np.lib.stride_tricks.sliding_window_view(data, WINDOW, axis=0).swapaxes(1, 2).copy()
        names = raw.iloc[WINDOW - 1:][["item", DATE]].copy()
        names.reset_index(drop=True, inplace=True)
        pieces.append((names, win))
    key = pd.concat([entry[0] for entry in pieces], ignore_index=True)
    streams = np.concatenate([entry[1] for entry in pieces])
    panel = panel.merge(key.assign(seq_id=np.arange(len(key))), on=["item", DATE],
                        validate="one_to_one")
    current = streams[:, -1:]
    price = streams[:, :, :1]
    relative = price - current[:, :, :1]
    timestamp = key[DATE].dt.dayofyear.to_numpy() * (2 * np.pi / 365.2425)
    week = key[DATE].dt.dayofweek.to_numpy() * (2 * np.pi / 7)
    crop = pd.get_dummies(key.item, dtype=np.float32).to_numpy()
    season = np.column_stack([crop, np.sin(timestamp), np.cos(timestamp), np.sin(week), np.cos(week)]).astype(np.float32)
    return panel, {
        "price": (np.concatenate([price, relative], axis=-1), season),
        "fv2_both": (np.concatenate([price, relative], axis=-1),
                     np.column_stack([season, current[:, 0, 2:]]).astype(np.float32)),
        "dynamic_weather_volume": (np.concatenate([price, relative, streams[:, :, 1:4]], axis=-1),
                                   np.column_stack([season, current[:, 0, 4:]]).astype(np.float32)),
    }, digest


def predict(family, objective, train, query, inputs, device, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    seq, context = inputs
    it, iq = train.seq_id.to_numpy(), query.seq_id.to_numpy()
    center = np.nanmean(seq[it], axis=(0, 1))
    spread = np.nanstd(seq[it], axis=(0, 1)).clip(1e-5)
    center_context = np.nanmean(context[it], axis=0)
    spread_context = np.nanstd(context[it], axis=0).clip(1e-5)

    def standard(value, loc, scale):
        clipped = np.nan_to_num(((value-loc) / scale).clip(-8, 8))
        return torch.as_tensor(clipped, dtype=torch.float32, device=device)

    training = standard(seq[it], center, spread)
    training_context = standard(context[it], center_context, spread_context)
    x = standard(seq[iq], center, spread)
    x_context = standard(context[iq], center_context, spread_context)
    y = torch.as_tensor(train.spike_label.to_numpy(), dtype=torch.float32, device=device)
    r = torch.as_tensor(train.log_return.to_numpy(), dtype=torch.float32, device=device)
    scale = r.std().clamp_min(.05)
    age = pd.Series(train[DATE].dt.year.to_numpy()).map(train[DATE].dt.year.value_counts()).to_numpy()
    year_weight = torch.as_tensor((np.median(age) / age) ** .5, dtype=torch.float32, device=device)
    model = Encoder(family, seq.shape[-1], context.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.015)
    model.train()
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(y), device=device).split(MINI_BATCH):
            logits = model(training[batch], training_context[batch])
            base = F.binary_cross_entropy_with_logits(logits[:, 0], y[batch], reduction="none")
            if objective == "balanced":
                weights = torch.where(y[batch] == 1, 2., 1.) * year_weight[batch]
                loss = (base * weights).sum() / weights.sum()
            elif objective == "joint_return":
                loss = base.mean() + .35 * F.smooth_l1_loss(logits[:, 1], r[batch] / scale)
            else:
                loss = base.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        result = torch.sigmoid(model(x, x_context)[:, 0]).cpu().numpy().astype(float)
    assert len(result) == len(query) and np.isfinite(result).all()
    return result


def fitted(family, objective, panel, query, inputs, cutoff, device, seeds):
    train = panel.loc[panel.resolved_at.lt(cutoff)]
    assert train.resolved_at.max() < cutoff <= query[DATE].min()
    probabilities = [predict(family, objective, train, query, inputs, device, seed) for seed in seeds]
    return query[KEYS + ["spike_label", "run_id"]].assign(score=np.mean(probabilities, axis=0))


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    panel, inputs, digest = make_data()
    validation = shared.held("validation", panel)
    protocol = {"panel_sha256": digest, "target": "+7 calendar days and >=20%",
                "window": WINDOW, "device": device, "seeds": list(SEEDS), "epochs": EPOCHS,
                "classes": ENCODERS, "inputs": INPUT_NAMES, "objectives": OBJECTIVES,
                "selection": ["quarter_mean_ap", "quarter_budget_tp", "forward_cut_f1"],
                "score_calibration": "fixed no-later-than-2024 validation fit for full 2025 cut",
                "test": "train labels resolved before 2026; frozen original cohort; retrospective",
                "sources": ["https://arxiv.org/abs/1803.01271", "https://arxiv.org/abs/1909.04939",
                            "https://arxiv.org/abs/2205.13504"]}
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    cache = OUT / "validation"
    cache.mkdir(exist_ok=True)
    done = {f.name for f in cache.iterdir()}
    rows = []
    for family, scope, objective in product(ENCODERS, INPUT_NAMES, OBJECTIVES):
        name = "__".join((family, scope, objective))
        folds = []
        for a, b in zip(FOLDS[:-1], FOLDS[1:], strict=True):
            path = cache / f"{name}_{a:%Y%m%d}.csv"
            if path.name in done:
                frame = pd.read_csv(path, parse_dates=KEYS[1:])
            else:
                query = validation.loc[validation[DATE].ge(a) & validation[DATE].lt(b)]
                frame = fitted(family, objective, panel, query, inputs[scope], a, device, SEEDS[:1])
                frame.to_csv(path, index=False)
            folds.append(frame)
        metrics, _ = shared.screen(folds)
        rows.append({"candidate": name, "family": family, "input": scope, "objective": objective, **metrics})
        pd.DataFrame(rows).to_csv(OUT / "screen_2025.csv", index=False)
        print(f"{len(rows)}/54 {name}: AP {metrics['quarter_mean_ap']:.4f}; "
              f"2025 alerts at equal count TP {metrics['quarter_budget_tp']}", flush=True)
    screened = pd.DataFrame(rows)
    winners = set()
    for criterion in protocol["selection"]:
        winners.add(screened.sort_values([criterion, "candidate"], ascending=[False, True]).iloc[0].candidate)
    for _, group in screened.groupby("family"):
        winners.add(group.sort_values(["quarter_mean_ap", "candidate"], ascending=[False, True]).iloc[0].candidate)
    primary = screened.sort_values(["quarter_mean_ap", "candidate"], ascending=[False, True]).iloc[0].candidate
    winners.add(primary + "__three_seeds")
    (OUT / "selection_2025.json").write_text(json.dumps(sorted(winners), indent=2), encoding="utf-8")
    test = shared.held("test", panel)
    items, thresholds = [], {}
    for name in sorted(winners):
        family, scope, objective = name.split("__")[:3]
        seeds = SEEDS if name.endswith("__three_seeds") else SEEDS[:1]
        v = fitted(family, objective, panel, validation, inputs[scope], FOLDS[0], device, seeds)
        t = fitted(family, objective, panel, test, inputs[scope], FOLDS[-1], device, seeds)
        results, thresholds[name] = shared.evaluate(name, v, t)
        items.extend(results)
        print(f"Frozen test complete {name}", flush=True)
    pd.DataFrame(items).to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

