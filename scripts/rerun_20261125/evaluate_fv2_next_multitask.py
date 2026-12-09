"""Compare an identical direct classifier with auxiliary price and ranking tasks."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
import torch.nn.functional as F

from evaluate_fv2_next_distribution_rank import (
    DATE, FOLDS, KEYS, ROOT, evaluate, held, input_panel, screen,
)
import evaluate_fv2_next_distribution_rank as shared

OUT = ROOT / "model_results/fv2_next_multitask"
ARMS = ("price_both", "shape", "shape_both", "shape_both_volume")
OBJECTIVES = ("binary", "return_auxiliary", "ordinal_auxiliary", "low_fpr_pairwise")
SEEDS = (702, 703)
EPOCHS = 22


def fit_view(objective, train, query, fields, seed):
    torch.manual_seed(seed)
    scaler = StandardScaler()
    x = torch.tensor(scaler.fit_transform(train[fields]), dtype=torch.float32).clamp(-8, 8)
    z = torch.tensor(scaler.transform(query[fields]), dtype=torch.float32).clamp(-8, 8)
    labels = torch.tensor(train.spike_label.to_numpy(), dtype=torch.float32)
    returns = torch.tensor(train.log_return.to_numpy(), dtype=torch.float32)
    scale = returns.std().clamp_min(.05)
    auxiliary = (returns[:, None] >= torch.log1p(torch.tensor([.05, .10, .15, .25, .35]))).float()
    net = nn.Sequential(nn.Linear(x.shape[1], 48), nn.LayerNorm(48), nn.SiLU(),
                        nn.Dropout(.10), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 7))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.015)
    net.train()
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(train)).split(384):
            values = net(x[batch])
            current = labels[batch]
            logit = values[:, 0]
            loss = F.binary_cross_entropy_with_logits(logit, current)
            if objective == "return_auxiliary":
                loss += .35 * F.smooth_l1_loss(values[:, 1], returns[batch] / scale)
            elif objective == "ordinal_auxiliary":
                loss += .45 * F.binary_cross_entropy_with_logits(values[:, 2:], auxiliary[batch])
            elif objective == "low_fpr_pairwise":
                positive, negative = logit[current == 1], logit[current == 0]
                if len(positive) and len(negative):
                    high = negative.topk(max(1, int(.10 * len(negative)))).values
                    loss += .35 * F.softplus(high[None, :] - positive[:, None]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    net.eval()
    with torch.inference_mode():
        return torch.sigmoid(net(z)[:, 0]).numpy()


def forecast(objective, panel, query, fields, cutoff):
    train = panel.loc[panel.resolved_at.lt(cutoff)]
    assert train.resolved_at.max() < cutoff <= query[DATE].min()
    scores = np.mean([fit_view(objective, train, query, fields, seed) for seed in SEEDS], axis=0)
    assert np.isfinite(scores).all()
    return query[KEYS + ["spike_label", "run_id"]].assign(score=scores)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    panel, fields, data_hash = input_panel()
    validation = held("validation", panel)
    protocol = {"data_sha256": data_hash, "target": "fixed fv2 exact +7 calendar days, 20%",
                "seeds": SEEDS, "epochs": EPOCHS, "screen": "2025 expanding quarter splits",
                "rules": ["quarter_mean_ap", "quarter_budget_tp", "quarter_mean_pauc_010"],
                "labels_for_training": "resolved strictly before fold starts",
                "test": "locked, previously inspected 2026; fixed train through 2025",
                "thresholds": "2025 validation scores with fixed fit through 2024"}
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    reports = []
    for arm in ARMS:
        for obj in OBJECTIVES:
            name = f"{obj}__{arm}"
            path = OUT / f"validation_{name}.csv"
            if path.exists():
                previous = pd.read_csv(path, parse_dates=KEYS[1:])
                frames = [previous.loc[previous[DATE].ge(a) & previous[DATE].lt(b)]
                          for a, b in zip(FOLDS[:-1], FOLDS[1:], strict=True)]
            else:
                frames = []
                for a, b in zip(FOLDS[:-1], FOLDS[1:], strict=True):
                    q = validation.loc[validation[DATE].ge(a) & validation[DATE].lt(b)]
                    frames.append(forecast(obj, panel, q, fields[arm], a))
            scores, oof = screen(frames)
            if not path.exists():
                oof.to_csv(path, index=False)
            reports.append({"candidate": name, "objective": obj, "arm": arm, **scores})
            pd.DataFrame(reports).to_csv(OUT / "screen_2025.csv", index=False)
            print(f"{len(reports)}/16 {name}: AP {scores['quarter_mean_ap']:.4f}; "
                  f"matched alerts TP {scores['quarter_budget_tp']}", flush=True)
    report = pd.DataFrame(reports)
    selected = set()
    for _, block in report.groupby("objective"):
        top = block.sort_values(["quarter_mean_ap", "candidate"], ascending=[False, True]).iloc[0]
        selected.add(top.candidate)
    for criterion in protocol["rules"]:
        top = report.sort_values([criterion, "candidate"], ascending=[False, True]).iloc[0]
        selected.add(top.candidate)
    # Each selected auxiliary loss is compared against BCE under the same input arm.
    selected.update(f"binary__{name.split('__')[1]}" for name in list(selected))
    (OUT / "selection_2025.json").write_text(json.dumps(sorted(selected), indent=2), encoding="utf-8")
    test = held("test", panel)
    results, thresholds = [], {}
    for name in sorted(selected):
        obj, arm = name.split("__")
        v = forecast(obj, panel, validation, fields[arm], FOLDS[0])
        t = forecast(obj, panel, test, fields[arm], FOLDS[-1])
        metrics, thresholds[name] = evaluate(name, v, t)
        results.extend(metrics)
        print(f"Fixed test completed for {name}", flush=True)
    pd.DataFrame(results).to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=2),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()

