"""Compare fixed-threshold binary and ordered return-bin targets on an identical trunk."""
from __future__ import annotations

from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from fv2_next_boosting_families import OUT as BOOST_OUT, dataset, history
from fv2_next_crop_budget import difference
from fv2_next_regime_gated import BENCHMARK, COLUMNS, incumbent_scores
from fv2_next_regime_gated_high_target import probability_metrics, reliability
from fv2_next_score_ensemble import (
    ROOT, fixed_count, hash_file, label_scores, summarize, threshold_alert, validation_thresholds, weighted_metrics,
)

OUT = ROOT / "model_results/fv2_next_ordinal_targets"
HALVES = (1., 1.10, 1.20, 1.35)
MERGE_EDGE = (1., 1.20, 1.35)
NAME = ("non_rise", "zero_to_10", "10_to_20", "20_to_35", "35_or_more")
KINDS = ("binary", "softmax", "softmax_merge_near", "ordered", "ordered_spike_weighted")
WIDTH = (24, 48)
EPOCHS = 35
BATCH = 192
LR = .003
SEED = 3017
THREADS = 2


def outcome_bins(frame, edges=HALVES):
    before = frame.origin_price.to_numpy()
    after = frame.actual_price.to_numpy()
    groups = (after[:, None] >= before[:, None] * np.asarray(edges)).sum(axis=1)
    spike_class = list(edges).index(1.20) + 1
    np.testing.assert_array_equal(groups >= spike_class, frame.spike_label.eq(1).to_numpy())
    return groups


def matrix(train, held, fields):
    fit = train[fields].to_numpy()
    query = held[fields].to_numpy()
    missing = np.isnan(fit).any(axis=0)
    center = np.nanmedian(fit, axis=0)
    center = np.where(np.isfinite(center), center, 0)
    raw_fit, raw_query = fit, query
    fit = np.where(np.isnan(raw_fit), center, raw_fit)
    query = np.where(np.isnan(raw_query), center, raw_query)
    scale = np.maximum(fit.std(axis=0), 1.e-7)
    mean = fit.mean(axis=0)
    fit, query = np.clip((fit - mean) / scale, -8., 8.), np.clip((query - mean) / scale, -8., 8.)
    fit = np.column_stack([fit, np.isnan(raw_fit[:, missing])])
    query = np.column_stack([query, np.isnan(raw_query[:, missing])])
    assert np.isfinite(fit).all() and np.isfinite(query).all()
    return tuple(torch.as_tensor(value, dtype=torch.float32) for value in (fit, query))


def logit(p):
    p = np.clip(p, 1.e-4, 1 - 1.e-4)
    return np.log(p) - np.log1p(-p)


class PriceNet(nn.Module):
    def __init__(self, width, inputs, kind, groups):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width // 2), nn.SiLU())
        self.kind = kind
        if kind == "binary":
            positive = groups >= 3
            initial = np.array([logit(positive.mean())])
        elif kind in ("softmax", "softmax_merge_near"):
            total_classes = 5 if kind == "softmax" else 4
            rate = np.bincount(groups, minlength=total_classes) + .5
            initial = np.log(rate / rate.sum())
        else:
            quantile = logit((groups[:, None] > np.arange(4)).mean(axis=0))
            spacing = np.maximum(quantile[:-1] - quantile[1:], 1.e-4)
            initial = np.r_[quantile[0], np.log(np.expm1(spacing))]
        self.head = nn.Linear(width // 2, len(initial))
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.copy_(torch.as_tensor(initial, dtype=torch.float32))

    def forward(self, x):
        h = self.head(self.trunk(x))
        if not self.kind.startswith("ordered"):
            return h
        return torch.cat([h[:, :1], h[:, :1] - F.softplus(h[:, 1:]).cumsum(dim=1)], dim=1)

    def score(self, prediction):
        if self.kind == "binary":
            return prediction[:, 0].sigmoid()
        if self.kind.startswith("softmax"):
            rank = 3 if self.kind == "softmax" else 2
            return prediction.softmax(dim=1)[:, rank:].sum(dim=1)
        return prediction[:, 2].sigmoid()

    def class_probabilities(self, prediction):
        if self.kind.startswith("softmax"):
            return prediction.softmax(dim=1)
        survival = prediction.sigmoid()
        if self.kind == "binary":
            return torch.cat([1 - survival, survival], dim=1)
        return torch.cat([1 - survival[:, :1], survival[:, :-1] - survival[:, 1:], survival[:, -1:]], dim=1)


def estimate(x, z, full_y, merged_y, width, kind, seed=SEED):
    torch.manual_seed(seed)
    groups = merged_y if kind == "softmax_merge_near" else full_y
    model = PriceNet(width, x.shape[1], kind, groups)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.015)
    if kind == "binary":
        target = torch.as_tensor(groups >= 3, dtype=torch.float32)
    elif kind.startswith("softmax"):
        target = torch.as_tensor(groups, dtype=torch.long)
    else:
        target = torch.as_tensor(groups[:, None] > np.arange(4), dtype=torch.float32)
    loss_weights = torch.tensor([1., 1., 2., 1.]) if kind == "ordered_spike_weighted" else None
    shuffle = torch.Generator().manual_seed(seed + 1)
    stats = []
    start = perf_counter()
    for epoch in range(EPOCHS):
        current = 0.
        for choice in torch.randperm(len(x), generator=shuffle).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            values = model(x[choice])
            if kind == "binary":
                loss = F.binary_cross_entropy_with_logits(values[:, 0], target[choice])
            elif kind.startswith("softmax"):
                loss = F.cross_entropy(values, target[choice])
            elif loss_weights is None:
                loss = F.binary_cross_entropy_with_logits(values, target[choice])
            else:
                loss = (F.binary_cross_entropy_with_logits(values, target[choice], reduction="none")
                        * loss_weights).sum() / (loss_weights.sum() * len(choice))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            optimizer.step()
            current += loss.detach().item() * len(choice)
        if epoch in (0, EPOCHS - 1):
            stats.append(current / len(x))
    model.eval()
    with torch.inference_mode():
        prediction = model(z).double()
        score = model.score(prediction).numpy().astype(float)
        bins = model.class_probabilities(prediction).numpy().astype(float)
    assert np.isfinite(score).all() and np.isfinite(bins).all()
    assert (bins >= 0).all()
    np.testing.assert_allclose(bins.sum(axis=1), np.ones(len(bins)), rtol=0, atol=1.e-12)
    spike_class = 1 if kind == "binary" else (2 if kind == "softmax_merge_near" else 3)
    np.testing.assert_allclose(score, bins[:, spike_class:].sum(axis=1), rtol=0, atol=1.e-12)
    return score, bins, dict(training_loss_first=stats[0], training_loss_last=stats[-1],
                            fit_predict_seconds=perf_counter() - start, params=sum(p.numel() for p in model.parameters()))


def diagnostics(held, score, candidate, alarms):
    bins = outcome_bins(held)
    core = np.isin(bins, [2, 3])
    y = bins >= 3
    record = {
        "candidate": candidate, "near_comparison_n_10to35": int(core.sum()),
        "near_comparison_positives_20to35": int(y[core].sum()),
        "near_comparison_ap": average_precision_score(y[core], score[core]),
        "near_comparison_auc": roc_auc_score(y[core], score[core]),
    }
    rows = []
    for policy, which in alarms.items():
        for b, label in enumerate(NAME):
            selected = bins == b
            rows.append({"candidate": candidate, "policy": policy, "bin": label,
                         "n": int(selected.sum()), "alerts": int((which & selected).sum()),
                         "alert_rate": float(which[selected].mean()), "mean_spike_score": float(score[selected].mean())})
    return record, rows


def build_records(estimates, validation, snapshots, performance, year, stage, fit_rows):
    reference = validation.item.map(fit_rows.groupby("item").spike_label.mean()).to_numpy()
    for name, score in estimates.items():
        ap, macro = label_scores(validation, score)
        diag = probability_metrics(validation, score, reference)[0]
        performance.append({"candidate": name, "year": year, "stage": stage, "n": len(validation),
                            "events": int(validation.spike_label.sum()), "train_n": len(fit_rows),
                            "last_train_target": str(fit_rows.resolved_at.max().date()), "ap": ap,
                            "macro_ap": macro, "brier": diag["brier"]})
        snapshots.append(validation[COLUMNS].assign(candidate=name, year=year, stage=stage, score=score))


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    panel, fields, sha, market_n = dataset()
    input_reference = json.loads((BOOST_OUT / "protocol_2025_lock.json").read_text(encoding="utf-8"))
    assert sha == input_reference["panel_sha256"] and fields == input_reference["same_inputs"]
    performance, history_scores, timing = [], [], []
    selection = {}
    for year in (2023, 2024, 2025):
        train, held = history(panel, year)
        x, z = matrix(train, held, fields)
        groups, merged = outcome_bins(train), outcome_bins(train, MERGE_EDGE)
        if year == 2025:
            aggregated = pd.DataFrame(performance).groupby("candidate", sort=False).macro_ap.mean()
            selection = {name: max(WIDTH, key=lambda width: aggregated[f"{name}|{width}"]) for name in KINDS}
            matched = [("binary", width) for width in selection.values()]
            matched.extend([("softmax_merge_near", selection["softmax"]),
                            ("ordered", selection["ordered_spike_weighted"])])
            profiles = list(dict.fromkeys([*selection.items(), *matched]))
            stage = "2025_selection"
        else:
            profiles = list(product(KINDS, WIDTH))
            stage = "depth_screen"
        calibration = {}
        for name, width in profiles:
            score, _, stamp = estimate(x, z, groups, merged, width, name)
            key = f"{name}|{width}"
            calibration[key] = score
            timing.append(dict(year=year, stage=stage, candidate=key, **stamp))
        if year == 2025:
            calibration[BENCHMARK] = incumbent_scores(held, "validation")
        build_records(calibration, held, history_scores, performance, year, stage, train)
        print("ordinal historical fit", year, "n", len(held), "seconds", round(perf_counter() - start, 1), flush=True)

    chosen = [f"{kind}|{width}" for kind, width in selection.items()]
    select_table = pd.DataFrame(performance).loc[lambda f: f.year.eq(2025)].set_index("candidate").loc[chosen]
    best_ap = select_table.macro_ap.idxmax()
    best_brier = select_table.brier.idxmin()
    expanded = select_table.loc[~select_table.index.str.startswith("binary|")]
    best_nonbinary = expanded.macro_ap.idxmax()
    cuts = {name: validation_thresholds(held, score) for name, score in calibration.items()}
    quotas = {crop: len(group) // 10 for crop, group in held.groupby("item")}
    assert sum(quotas.values()) == 116
    protocol = {
        "cohort": "Exact seven calendar days; 2025 validation 1191, 2026 test 1099. All novel candidates share source, features, rows, preprocessing, seed, optimizer and network trunk.",
        "frozen_panel_sha256": sha, "market_days_reconciled": market_n, "columns": fields,
        "input_protocol_sha256": hash_file(BOOST_OUT / "protocol_2025_lock.json"),
        "label_construction": "Observed target price vs origin multipliers 1.00/1.10/1.20/1.35; binary label identical by assertion. In merge-near ablation collapse 0-10 and 10-20 while keeping same +20 label.",
        "thresholds_multiplier": HALVES, "near_miss": "10% <= return <20%; near-only AP/AUC calculated on 10–20 vs 20–35 held observations.",
        "ordered": "Monotone survival logits [a0, a0-softplus(d1), ...]; unweighted or double BCE on the exact 20% boundary. Class probabilities derived by differencing; direct probability exactly S_20.",
        "softmax": "Five nominal classes; sum probabilities of last two above +20. Merge-near uses four classes with same spike threshold.",
        "binary": "Direct BCE for exact +20 threshold. Same trunk with a scalar output. Include same-width binary control for each new width selected.",
        "epochs": EPOCHS, "batch": BATCH, "learning_rate": LR, "seed": SEED, "threads": THREADS,
        "selection": "Width 24/48 chosen per kind by 2023–24 mean crop-macro AP. 2025 picks highest crop-macro AP and separately lowest Brier. Cutoffs estimated from 2025 negatives before test read.",
        "selected_widths": selection, "best_ap": best_ap, "best_brier": best_brier,
        "best_nonbinary_ap": best_nonbinary, "thresholds": cuts, "quotas": quotas,
        "script_sha256": hash_file(Path(__file__)), "torch": torch.__version__,
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(performance).to_csv(OUT / "historical_selection.csv", index=False, encoding="utf-8-sig")
    pd.concat(history_scores, ignore_index=True).to_csv(OUT / "pre2026_predictions.csv", index=False, encoding="utf-8-sig")
    print("ordinal 2025 lock", best_ap, best_brier, "best nonbinary", best_nonbinary, flush=True)

    train, held = history(panel, 2026)
    assert (len(held), int(held.spike_label.sum())) == (1099, 126)
    assert len(held.loc[held.spike_label.eq(1), ["item", "run_id"]].drop_duplicates()) == 54
    x, z = matrix(train, held, fields)
    groups, merged = outcome_bins(train), outcome_bins(train, MERGE_EDGE)
    forecasts, retained_prob = {}, {}
    for kind, width in profiles:
        key = f"{kind}|{width}"
        forecasts[key], retained_prob[key], stamp = estimate(x, z, groups, merged, width, kind)
        timing.append(dict(year=2026, stage="test", candidate=key, **stamp))
    forecasts[BENCHMARK] = incumbent_scores(held, "test")
    assert set(forecasts) == set(calibration)
    reference = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    alert = {name: threshold_alert(held, score, cuts[name]) for name, score in forecasts.items()}
    top = {name: fixed_count(held, score, quotas) for name, score in forecasts.items()}
    test_rows, cal, curves, records, bin_score, near_miss, echanges, saved = [], [], [], [], [], [], [], []
    for name, score in forecasts.items():
        policies = {"operating_2025": alert[name], "top116": top[name]}
        for line, which in policies.items():
            test_rows.extend(summarize(held, score, which, candidate=name, policy=line))
            echanges.append({"candidate": name, "policy": line, **difference(
                held, which, alert[BENCHMARK] if line == "operating_2025" else top[BENCHMARK])})
        diagnostic, breakdown = diagnostics(held, score, name, policies)
        cal.extend(probability_metrics(held, score, reference, candidate=name))
        curves.extend(reliability(held, score, candidate=name))
        near_miss.append(diagnostic)
        bin_score.extend(breakdown)
        case = held[COLUMNS].assign(candidate=name, score=score, alert=alert[name], top116=top[name],
                                    return_bin=outcome_bins(held))
        saved.append(case)
        if name in retained_prob:
            for i, values in enumerate(retained_prob[name].T):
                case = case.assign(**{f"p_class{i}": values})
            records.append(case)
    draw, blocks = resample_weights(held, DRAWS)
    pairs = [(name, BENCHMARK) for name in dict.fromkeys((best_ap, best_brier, best_nonbinary))]
    for method in KINDS[1:]:
        w = selection[method]
        pairs.append((f"{method}|{w}", f"binary|{w}"))
    w = selection["softmax"]
    if f"softmax_merge_near|{w}" in forecasts:
        pairs.append((f"softmax|{w}", f"softmax_merge_near|{w}"))
    pairs.append((f"ordered_spike_weighted|{selection['ordered_spike_weighted']}",
                  f"ordered|{selection['ordered_spike_weighted']}"))
    y = held.spike_label.to_numpy()
    drift = {name: weighted_metrics(held, forecasts[name], alert[name], quotas, draw)
             for name in dict.fromkeys(name for pair in pairs for name in pair)}
    intervals = []
    for name, base in pairs:
        delta = {key: drift[name][key] - drift[base][key] for key in drift[name]}
        delta["brier"] = (draw @ ((forecasts[name] - y) ** 2 - (forecasts[base] - y) ** 2)) / draw.sum(axis=1)
        for metric, value in delta.items():
            lo, hi = np.nanquantile(value, [.025, .975])
            intervals.append({"candidate": name, "baseline": base, "metric": metric, "lo95": lo, "hi95": hi,
                              "blocks": blocks, "block_days": BLOCK_DAYS, "draws": DRAWS})
    result = pd.DataFrame(test_rows)
    for name, rows in (("test_metrics", result), ("test_calibration", cal), ("test_reliability", curves),
                       ("near_miss_at_boundary", near_miss), ("score_and_alert_by_bin", bin_score),
                       ("episode_changes", echanges), ("test_bootstrap", intervals), ("runtime", timing)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    pd.concat(saved, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    pd.concat(records, ignore_index=True).to_csv(OUT / "test_class_probabilities.csv", index=False, encoding="utf-8-sig")
    print(result.loc[result.item.eq("전체"), ["candidate", "policy", "ap", "macro_ap", "f1", "tp",
                                              "fp", "detected"]].to_string(index=False))
    print(pd.DataFrame(near_miss).to_string(index=False))
    print("elapsed seconds", round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main()


