"""Paired inference for the 10–20% vs 20–35% boundary discrimination check."""
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, KEYS, ROOT, resample_weights
from fv2_next_score_ensemble import hash_file

OUT = ROOT / "model_results/fv2_next_ordinal_targets"
PAIR = (("ordered|48", "binary|48"), ("softmax|24", "binary|24"),
        ("softmax|24", "softmax_merge_near|24"), ("softmax_merge_near|24", "binary|24"),
        ("ordered|48", "fv2_neuralprophet_direct"))


def weighted(y, scores, weights):
    order = np.argsort(-scores, kind="stable")
    cuts = np.flatnonzero(np.r_[scores[order][1:] != scores[order][:-1], True])
    multiplicity = weights[:, order]
    a = (multiplicity * y[order]).cumsum(axis=1)[:, cuts]
    total = multiplicity.cumsum(axis=1)[:, cuts]
    neg = total - a
    hit = np.diff(a, axis=1, prepend=0)
    fp = np.diff(neg, axis=1, prepend=0)
    precision = np.divide(a, total, where=total > 0, out=np.zeros(total.shape))
    n, p = neg[:, -1], a[:, -1]
    ap = np.divide((precision * hit).sum(axis=1), p, where=p > 0, out=np.full(len(p), np.nan))
    concordant = (hit * (n[:, None] - neg + .5 * fp)).sum(axis=1)
    auc = np.divide(concordant, n * p, where=n * p > 0, out=np.full(len(p), np.nan))
    return {"ap_10_35": ap, "auc_10_35": auc}


def main():
    path = OUT / "test_predictions.csv"
    frame = pd.read_csv(path, float_precision="round_trip", parse_dates=KEYS[1:])
    reference = frame.loc[frame.candidate.eq("binary|24")].sort_values(KEYS, ignore_index=True)
    weights, blocks = resample_weights(reference, DRAWS)
    subset = reference.return_bin.isin([2, 3]).to_numpy()
    y = reference.spike_label.to_numpy()[subset]
    assert (len(reference), int(subset.sum()), int(y.sum())) == (1099, 197, 68)
    comparisons = {name: part.sort_values(KEYS, ignore_index=True) for name, part in frame.groupby("candidate")}
    outcomes = {}
    for name, part in comparisons.items():
        shared = KEYS + ["spike_label", "return_bin", "run_id"]
        pd.testing.assert_frame_equal(reference[shared], part[shared])
        outcomes[name] = weighted(y, part.score.to_numpy()[subset], weights[:, subset])
    rows = []
    provenance = {"script_sha256": hash_file(Path(__file__)), "forecast_sha256": hash_file(path)}
    for alternative, base in PAIR:
        for metric in outcomes[alternative]:
            values = outcomes[alternative][metric] - outcomes[base][metric]
            low, high = np.nanquantile(values, [.025, .975])
            rows.append({"candidate": alternative, "baseline": base, "metric": metric, "lo95": low, "hi95": high,
                         "draws": DRAWS, "blocks": blocks, "block_days": BLOCK_DAYS, **provenance})
    pd.DataFrame(rows).to_csv(OUT / "paired_near_boundary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
