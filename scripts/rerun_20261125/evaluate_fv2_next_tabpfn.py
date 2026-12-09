"""Evaluate TabPFN-3 on the locked fv2 test, with input choice from 2025 only."""
from __future__ import annotations

from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tabpfn import TabPFNClassifier
import torch

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATA, DATE, FOLDS, KEYS, ROOT, held, input_panel, screen

OUT = ROOT / "model_results/fv2_next_tabpfn"
CHECKPOINT = ROOT / ".tabpfn-v3-weights/tabpfn-v3-classifier-v3_default.ckpt"
EXPECTED_SHA = "d0d865d54dfbc524f5703104be90620182dca7e5fb2c16de72e9959ea18f3988"
MARKET = ["n_markets", "fraction_up_3", "fraction_up_five_pct_1", "median_return_3",
          "within_market_price_3", "mix_3", "within_market_price_7d", "mix_7d"]
SEED = 20261203


def forecast(panel, query, fields, cutoff, kind):
    train = panel.loc[panel.resolved_at.lt(cutoff)]
    assert train.resolved_at.max() < cutoff <= query[DATE].min()
    pieces = []
    for crop, q in query.groupby("item"):
        ref = train.loc[train.item.eq(crop)]
        if kind == "tabpfn":
            model = TabPFNClassifier(model_path=CHECKPOINT, device="cuda", n_estimators=4,
                                     random_state=SEED, fit_mode="fit_preprocessors")
            score = model.fit(ref[fields], ref.spike_label).predict_proba(q[fields])[:, 1]
            del model
            torch.cuda.empty_cache()
        else:
            score = shared.predict("lgb", ref, q, fields, cutoff)
        assert np.isfinite(score).all() and len(score) == len(q)
        pieces.append(q[KEYS + ["spike_label", "run_id"]].assign(score=score))
    return pd.concat(pieces)


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    with CHECKPOINT.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == EXPECTED_SHA
    panel, fields, data_hash = input_panel()
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    market = pd.read_csv(DATA / manifest["panel"], usecols=["item", DATE, *MARKET], parse_dates=[DATE])
    panel = panel.merge(market, on=["item", DATE], how="left", validate="one_to_one")
    arms = {
        "shape": fields["shape"],
        "shape_both_volume": fields["shape_both_volume"],
        "shape_market": [*fields["shape_both_volume"], *MARKET],
    }
    protocol = {
        "data_sha256": data_hash, "checkpoint_sha256": EXPECTED_SHA, "tabpfn": version("tabpfn"),
        "fit": "Fixed architecture parameters and separate model per crop; outcome must resolve before fit",
        "market": "Current/preceding observed market measures from the same frozen data; missing retained",
        "candidate_selection": ["2025 quarter-mean AP", "2025 equal-quota TP"],
        "test": "Frozen retrospective 2026, same fv2 2025 fixed cutoff fit convention",
        "seed": SEED, "estimators": 4, "inputs": arms,
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    validation = held("validation", panel)
    reports = []
    for kind in ("tabpfn", "lgb"):
        for arm, columns in arms.items():
            name = f"{kind}__{arm}"
            frames = []
            for a, b in zip(FOLDS[:-1], FOLDS[1:], strict=True):
                q = validation.loc[validation[DATE].ge(a) & validation[DATE].lt(b)]
                save = OUT / f"{name}_{a:%Y%m%d}.csv"
                if save.exists():
                    data = pd.read_csv(save, parse_dates=KEYS[1:])
                else:
                    data = forecast(panel, q, columns, a, kind)
                    data.to_csv(save, index=False)
                frames.append(data)
                print(f"Completed {name}: {a.date()} quarter", flush=True)
            scores, _ = screen(frames)
            reports.append(dict(candidate=name, model=kind, arm=arm, **scores))
            pd.DataFrame(reports).to_csv(OUT / "screen_2025.csv", index=False)
    report = pd.DataFrame(reports)
    tabular = report.loc[report.model.eq("tabpfn")]
    picked = set(tabular.sort_values(["quarter_mean_ap", "candidate"], ascending=[False, True]).candidate.head(1))
    picked.add(tabular.sort_values(["quarter_budget_tp", "candidate"], ascending=[False, True]).candidate.iloc[0])
    picked.update(f"lgb__{name.split('__')[1]}" for name in list(picked))
    (OUT / "selection_2025.json").write_text(json.dumps(sorted(picked), indent=2), encoding="utf-8")
    test = held("test", panel)
    results, cutoffs = [], {}
    for name in sorted(picked):
        kind, arm = name.split("__")
        columns = arms[arm]
        v = forecast(panel, validation, columns, FOLDS[0], kind)
        t = forecast(panel, test, columns, FOLDS[-1], kind)
        additions, cutoffs[name] = shared.evaluate(name, v, t)
        results.extend(additions)
        print(f"Finished locked 2026 test for {name}", flush=True)
    pd.DataFrame(results).to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(
        json.dumps(cutoffs, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

