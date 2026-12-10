"""Fit NeuralProphet with issue-context-matched hard-negative pairs."""

import argparse
from datetime import datetime, timezone
import faulthandler
import json
from itertools import product

from neuralprophet import set_log_level
import numpy as np
import pandas as pd
from pytorch_lightning import callbacks as pl_callbacks
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as fn

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_exact7_distribution import REFERENCE, VALIDATION
from evaluate_fv2_neuralprophet_fit_protocol import LABELS, model_rows
from evaluate_fv2_neuralprophet_retrain import PRICE_FIELDS
import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_np_epoch_average import EpochRecorder, average, replace
from evaluate_fv2_next_np_tail_objectives import forecast_logits, train_forecaster
from evaluate_fv2_np_context_tail_calibration import flags, measure
from replicate_fv2_np_chronology_seed_panel import atomic_json, atomic_table, digest


OUT = common.ROOT / "model_results/fv2_overnight_np_context_matched_pairs"
DATE = common.DATE
KEYS = common.KEYS
IDENTITY = KEYS + ["spike_label", "run_id"]
FOLDS = common.FOLDS
SEEDS = (20261204, *range(28501, 28512))
CONTROL_METHODS = ("bce", "ridge_02", "pair_hard", "pair_hard_ridge")
MATCHED_METHODS = {
    "season45": (45, False, False, 0.),
    "season90": (90, False, False, 0.),
    "season60_price_state": (60, True, False, 0.),
    "season60_price_state_near_miss": (60, True, True, 0.),
    "season60_price_state_penalty": (60, True, False, .02),
}
METHODS = (*CONTROL_METHODS, *MATCHED_METHODS)
MODES = ("last", "avg15")
BASELINE = ("bce", "last")
CALENDAR = 366
BASE = 8192
PAIR_WEIGHT = .35
HARD_SHARE = .20
STOP = datetime.fromisoformat("2026-12-10T08:45:00+09:00")


class TrainingClosed(Exception):
    pass


def load_cohort(split):
    path = VALIDATION if split == "validation" else REFERENCE
    data = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip").assign(split=split)
    data = data[LABELS].sort_values(KEYS, ignore_index=True)
    assert not data.duplicated(KEYS).any()
    assert (data.resolved_at - data[DATE]).eq(pd.Timedelta(days=7)).all()
    assert data.spike_label.eq(data.actual_price.ge(1.2 * data.origin_price)).all()
    expected = (1191, 133) if split == "validation" else (1099, 126)
    assert (len(data), int(data.spike_label.sum())) == expected
    return data


def make_packed_targets(train):
    dates = pd.to_datetime("2000" + train[DATE].dt.strftime("%m%d"), format="%Y%m%d")
    phase = dates.dt.dayofyear.to_numpy() - 1
    return7 = train[PRICE_FIELDS[-1]].to_numpy() - train[PRICE_FIELDS[-8]].to_numpy()
    regime = np.digitize(return7, [-np.log1p(.05), np.log1p(.05)])
    ratio = train.target_price / train.origin_price
    label = train.spike_label.to_numpy()
    close = (ratio.ge(1.10) & ratio.lt(1.20) & (label == 0)).to_numpy(dtype=int)
    code = phase + CALENDAR * (regime + 3 * close)
    assert np.max(code) < BASE and np.min(code) >= 0
    return train.assign(spike_label=label + code / BASE)


def unpack(target):
    rounded = (target.reshape(-1) * BASE).round().long()
    code = rounded.remainder(BASE)
    label = rounded.div(BASE, rounding_mode="floor").to(target.dtype)
    phase = code.remainder(CALENDAR)
    state = code.div(CALENDAR, rounding_mode="floor").remainder(3)
    near = code.div(CALENDAR * 3, rounding_mode="floor").bool()
    return label, phase, state, near


def contextual_loss(config, logits, target, diagnostics=None):
    radius, match_price, prefer_near, penalty = config
    level = logits.reshape(-1)
    label, phase, state, near = unpack(target)
    pointwise = fn.binary_cross_entropy_with_logits(level, label, reduction="none") + penalty * level.square()
    positive = label.eq(1)
    negative = label.eq(0)
    if diagnostics is not None:
        diagnostics["batches"] += 1
    if not positive.any() or not negative.any():
        return pointwise.reshape_as(logits)
    order = level[negative].argsort(descending=True)
    actual = level[positive]
    distractor = level[negative][order]
    gap = (phase[positive, None] - phase[negative][order][None, :]).abs()
    eligible = torch.minimum(gap, CALENDAR - gap).le(radius)
    if match_price:
        same = eligible & state[positive, None].eq(state[negative][order][None, :])
        eligible = torch.where(same.sum(dim=1, keepdim=True).ge(2), same, eligible)
    if prefer_near:
        close = eligible & near[negative][order][None, :]
        eligible = torch.where(close.any(dim=1, keepdim=True), close, eligible)
    count = eligible.sum(dim=1, keepdim=True)
    top = torch.ceil(HARD_SHARE * count).to(count.dtype)
    hardest = eligible & eligible.cumsum(dim=1).le(top)
    if diagnostics is not None:
        diagnostics["paired_positives"] += int(count.gt(0).sum())
        diagnostics["pairs"] += int(hardest.sum())
    per_pair = fn.softplus(distractor[None, :] - actual[:, None])
    per_positive = (per_pair * hardest).sum(dim=1) / top.clamp_min(1).reshape(-1)
    mean = per_positive.sum() / count.gt(0).sum().clamp_min(1)
    return (pointwise + PAIR_WEIGHT * mean).reshape_as(logits)


def run_fit(train, held, seed, method):
    if datetime.now(timezone.utc) >= STOP:
        raise TrainingClosed
    capture = EpochRecorder()
    trainer = dict(enable_model_summary=False, enable_progress_bar=False, logger=False, callbacks=[capture])
    options = dict(trainer_config=trainer)
    selected = method
    diagnostics = {"batches": 0, "paired_positives": 0, "pairs": 0}
    if method in MATCHED_METHODS:
        config = MATCHED_METHODS[method]

        def matching_loss(z, y):
            return contextual_loss(config, z, y, diagnostics)

        options["loss_func"] = matching_loss
        train = make_packed_targets(train)
        selected = "bce"
    faulthandler.dump_traceback_later(180)
    try:
        model, conditions = train_forecaster(train, held, seed, selected, options=options)
        assert len(capture.history) == 30
        last = expit(forecast_logits(model, conditions))
        replace(model.model, average(capture.history[-15:]))
        averaged = expit(forecast_logits(model, conditions))
    finally:
        faulthandler.cancel_dump_traceback_later()
    if method in MATCHED_METHODS:
        assert diagnostics["batches"] and diagnostics["pairs"] >= diagnostics["paired_positives"] > 0
    return np.column_stack([last, averaged]), diagnostics


def method_scores(known, sample, cutoff, method):
    cache = OUT / "scores" / f"{cutoff:%Y%m%d}" / method
    control = known.loc[known.resolved_at.lt(cutoff)]
    assert control.resolved_at.max() < cutoff <= sample[DATE].min()
    result = {}
    for seed in SEEDS:
        chunks = []
        new = 0
        for crop, held in sample.groupby("item", sort=True):
            folder = cache / str(seed)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{crop}.csv.gz"
            held = held.reset_index(drop=True)
            if path.exists():
                got = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
                pd.testing.assert_frame_equal(held[IDENTITY], got[IDENTITY], check_dtype=False)
            else:
                train = control.loc[control.item.eq(crop)]
                assert train.resolved_at.max() < cutoff <= held[DATE].min() and train.spike_label.nunique() == 2
                outputs, audit = run_fit(train, held, seed, method)
                got = held[IDENTITY].assign(**dict(zip(MODES, outputs.T, strict=True)), training_rows=len(train),
                                            last_training_resolution=str(train.resolved_at.max().date()), **audit)
                assert np.isfinite(outputs).all()
                atomic_table(got, path)
                new += 1
            chunks.append(got)
        result[seed] = pd.concat(chunks, ignore_index=True).sort_values(KEYS, ignore_index=True)
        print(f"{cutoff:%Y-%m-%d} {method} seed={seed}, new fits={new}", flush=True)
    anchor = result[SEEDS[0]][IDENTITY]
    for values in result.values():
        pd.testing.assert_frame_equal(anchor, values[IDENTITY], check_dtype=False)
    avg = anchor.assign(**{mode: np.mean([values[mode].to_numpy() for values in result.values()], axis=0)
                           for mode in MODES})
    return {"ens": avg, **result}


def validation_ledger(data, mode):
    score = data[IDENTITY].assign(score=data[mode])
    quarters = []
    for start, end in zip(FOLDS[1:-1], FOLDS[2:], strict=True):
        q = score.loc[score[DATE].ge(start) & score[DATE].lt(end)]
        prior = score.loc[score.resolved_at.lt(start)]
        quarters.append(flags(prior, q))
    sample = pd.concat(quarters, ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert (len(sample), int(sample.spike_label.sum())) == (899, 124)
    sample["equal116"] = common.budget(sample, 29)
    return sample


def screen(scores):
    records = []
    for seed in ("ens", *SEEDS):
        control = validation_ledger(scores["bce"][seed], "last")
        for method, mode in product(METHODS, MODES):
            validated = validation_ledger(scores[method][seed], mode)
            for policy in ("alert", "equal116"):
                records.append(dict(seed=seed, method=method, mode=mode, policy=policy,
                                    **measure(control, validated, policy)))
    return pd.DataFrame(records)


def select(table):
    ens = table.loc[table.seed.eq("ens") & table.policy.eq("alert")]
    reference = ens.loc[ens.method.eq("bce") & ens["mode"].eq("last")].iloc[0]
    best = ens.loc[ens.fp.le(reference.fp)].sort_values(
        ["f1", "lost_true_dates", "fp", "method", "mode"], ascending=[False, True, True, True, True],
    ).iloc[0]
    safe = ens.loc[ens.lost_true_dates.eq(0) & ens.fp.lt(reference.fp)].sort_values(
        ["fp", "f1", "method", "mode"], ascending=[True, False, True, True],
    )
    preserving = reference if safe.empty else safe.iloc[0]
    ordering = table.loc[table.seed.eq("ens") & table.policy.eq("equal116")].sort_values(
        ["tp", "detected", "ap", "method", "mode"], ascending=[False, False, False, True, True],
    ).iloc[0]
    matched = ens.loc[ens.method.isin(MATCHED_METHODS)].assign(over_cap=lambda x: x.fp.gt(reference.fp))
    strongest_matched = matched.sort_values(["over_cap", "f1", "lost_true_dates", "fp", "method", "mode"],
                                             ascending=[True, False, True, True, True, True]).iloc[0]
    tagged = {"F1_no_more_FP": best, "preserve_all_true": preserving, "equal116": ordering,
              "best_matched": strongest_matched}
    locked = dict(bce=BASELINE, ridge_average=("ridge_02", "avg15"),
                  global_pairs=("pair_hard", "last"), global_pairs_ridge=("pair_hard_ridge", "last"))
    locked.update({role: (r.method, r["mode"]) for role, r in tagged.items()})
    return locked


def fixed_ledger(prior, future, mode):
    p = prior[IDENTITY].assign(score=prior[mode])
    t = future[IDENTITY].assign(score=future[mode])
    report = flags(p, t)
    report["equal116"] = common.budget(report, 29)
    assert report.equal116.sum() == 116
    return report


def test_evaluation(locked, prior, future):
    records = []
    for seed in ("ens", *SEEDS):
        control = fixed_ledger(prior["bce"][seed], future["bce"][seed], "last")
        for role, (name, mode) in locked.items():
            fitted = fixed_ledger(prior[name][seed], future[name][seed], mode)
            for policy in ("alert", "equal116"):
                records.append(dict(seed=seed, role=role, method=name, mode=mode, policy=policy,
                                    **measure(control, fitted, policy)))
            if seed == "ens":
                result = fitted.assign(baseline_score=control.score, baseline_alert=control.alert,
                                       baseline_equal116=control.equal116)
                atomic_table(result, OUT / f"test_{role}_ensemble.csv.gz")
    atomic_table(pd.DataFrame(records), OUT / "test_metrics.csv")
    return pd.DataFrame(records)


def signature(manifest):
    return json.loads(json.dumps(dict(
        dataset=manifest["sha256"], frozen_seeds=SEEDS, matched_methods=MATCHED_METHODS,
        controls=CONTROL_METHODS, modes=MODES, pair_weight=PAIR_WEIGHT, hard_share=HARD_SHARE,
        training="One Jan-2025 origin fit for all 2025 validation. All training endpoint dates precede each fit.",
        qualification="Same exact-seven-day target, locked 1191/1099 cohorts, unchanged incumbent regressors",
        validation="Q2–Q4 of the locked 2025 score vintage, using only earlier resolved nonspikes for each cutoff",
        target_metadata="Training labels and exact issue phase, known seven-observation return regime, realized "
                        "10–20% near-miss indicator packed into fractional labels for the custom loss only",
        pairing="Top-scoring negative observations among allowable matches of each positive in its minibatch",
        deadline=STOP.isoformat(),
    )))


def check_loss():
    metadata = torch.tensor([10, 11, 180, 12], dtype=torch.float64)
    logits = torch.tensor([.4, -.6, 2., .3], requires_grad=True, dtype=torch.float64)
    label = torch.tensor([1., 0., 0., 0.], dtype=torch.float64)
    packed = label + metadata / BASE
    seen, dates, regimes, near = unpack(packed)
    assert torch.equal(label, seen) and torch.equal(dates, metadata.long())
    assert not regimes.any() and not near.any()
    selected = contextual_loss(MATCHED_METHODS["season45"], logits, packed)
    exact = fn.binary_cross_entropy_with_logits(logits, label, reduction="none")
    expected = exact + PAIR_WEIGHT * fn.softplus(logits[3] - logits[0])
    torch.testing.assert_close(selected, expected)
    selected.mean().backward()
    assert torch.isfinite(logits.grad).all()


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    set_log_level("ERROR")
    torch.set_num_threads(2)
    if not hasattr(pl_callbacks, "ProgressBarBase"):
        pl_callbacks.ProgressBarBase = pl_callbacks.ProgressBar
    check_loss()
    panel, manifest = load_diff_panel()
    known, validation = model_rows(panel, load_cohort("validation"))
    if args.preflight:
        first_crop, sample = next(iter(validation.groupby("item", sort=True)))
        history = known.loc[known.item.eq(first_crop) & known.resolved_at.lt(FOLDS[0])]
        packed = make_packed_targets(history).spike_label.to_numpy(np.float32)
        actual, *codes = unpack(torch.tensor(packed))
        np.testing.assert_array_equal(actual.numpy(), history.spike_label)
        assert torch.unique(codes[0]).numel() > 350 and codes[-1].any()
        raw, audit = run_fit(history, sample, SEEDS[0], "season60_price_state_near_miss")
        assert np.unique(raw[:, 0]).size > 50
        print(f"Preflight: exact metadata round-trip, checked loss/gradient and one genuine 30-epoch "
              f"fit on {len(history)} resolved rows; {len(sample)} 2025 scores verified. {audit}", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = OUT / "protocol_before_training.json"
    expected = signature(manifest)
    if protocol.exists():
        assert json.loads(protocol.read_text(encoding="utf-8"))["settings"] == expected
    else:
        atomic_json(dict(locked_utc=datetime.now(timezone.utc).isoformat(), settings=expected), protocol)
    try:
        scorebook = {}
        for method in METHODS:
            scorebook[method] = method_scores(known, validation, FOLDS[0], method)
            rolling = screen_partial(scorebook)
            atomic_table(rolling, OUT / "screen_2025_partial.csv")
        results = screen(scorebook)
        atomic_table(results, OUT / "screen_2025.csv")
        choices = select(results)
        choice_file = OUT / "selection_before_test.json"
        state = dict(choices={key: list(value) for key, value in choices.items()},
                     selection_sha256=digest(OUT / "screen_2025.csv"))
        if choice_file.exists():
            assert json.loads(choice_file.read_text(encoding="utf-8"))["settings"] == state
        else:
            atomic_json(dict(locked_utc=datetime.now(timezone.utc).isoformat(), settings=state), choice_file)
        print(f"Selected from fixed 2025 validation: {choices}", flush=True)
        known, held = model_rows(panel, load_cohort("test"))
        targets = {}
        for estimator in dict.fromkeys(method for method, _ in choices.values()):
            targets[estimator] = method_scores(known, held, FOLDS[-1], estimator)
        test = test_evaluation(choices, scorebook, targets)
        print(test.loc[test.seed.eq("ens"), ["role", "method", "mode", "policy", "tp", "fp", "f1",
                                              "lost_true_dates", "lost", "later"]].to_string(index=False), flush=True)
    except TrainingClosed:
        print("No new model fits after 08:45 KST. Completed crops and validation comparisons are saved.", flush=True)


def screen_partial(scores):
    reference = validation_ledger(scores["bce"]["ens"], "last")
    rows = []
    for method, mode in product(scores, MODES):
        current = validation_ledger(scores[method]["ens"], mode)
        for policy in ("alert", "equal116"):
            rows.append(dict(method=method, mode=mode, policy=policy, **measure(reference, current, policy)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
