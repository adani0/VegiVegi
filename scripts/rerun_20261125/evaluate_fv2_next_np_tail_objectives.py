"""Matched short-tail training objectives for the exact seven-day NeuralProphet alarm."""

from datetime import datetime, timezone
import json
import warnings

from neuralprophet import NeuralProphet, set_log_level, set_random_seed
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as fn

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_fv2_neuralprophet_fit_protocol import DATE, KEYS, LABELS, ROOT, model_rows
from evaluate_fv2_neuralprophet_retrain import BASE
from evaluate_price_diffs_neuralprophet import BATCH_SIZE, LEARNING_RATE
from evaluate_fv2_neuralprophet_logit_path import column
import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_logit_path_mixture import SOURCE, annual as bce_annual


OUT = ROOT / "model_results/fv2_next_np_tail_objectives"
SEEDS = (20261204, 20261205)
POINTWISE = {
    "focal_05": (.5, .5, 0.),
    "focal_10": (1., 1., 0.),
    "focal_20": (2., 2., 0.),
    "focal_negative": (0., 2., 0.),
    "focal_positive": (2., 0., 0.),
    "focal_ridge": (1., 1., .02),
}
METHODS = ("bce", *POINTWISE, "log_brier", "pair_mean", "pair_hard", "pair_hard_ridge")
MODES = ("original", "paired_mean")


def objective(name, z, y):
    if name in POINTWISE:
        g_pos, g_neg, penalty = POINTWISE[name]
        if g_pos == g_neg:
            wrong = torch.sigmoid(torch.where(y > .5, -z, z))
            return fn.binary_cross_entropy_with_logits(z, y, reduction="none") * wrong.pow(g_pos) + penalty * z.square()
        positive = fn.softplus(-z) * torch.sigmoid(-z).pow(g_pos)
        negative = fn.softplus(z) * torch.sigmoid(z).pow(g_neg)
        return torch.where(y > .5, positive, negative) + penalty * z.square()
    binary = fn.binary_cross_entropy_with_logits(z, y, reduction="none")
    if name == "log_brier":
        return .5 * binary + 2 * (torch.sigmoid(z) - y).square()
    if name == "bce":
        return binary
    if name == "ridge_02":
        return binary + .02 * z.square()
    penalty = .02 if name == "pair_hard_ridge" else 0.
    positive, negative = z[y > .5], z[y <= .5]
    if positive.numel() == 0 or negative.numel() == 0:
        return binary + penalty * z.square()
    if name != "pair_mean":
        negative = negative.topk(max(1, int(np.ceil(.2 * negative.numel())))).values
    pairwise = fn.softplus(negative[:, None] - positive[None, :]).mean()
    return binary + .35 * pairwise + penalty * z.square()


def transform_scores(raw, method, invert):
    if not invert:
        return expit(raw)
    logits = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    neg, pos = objective(method, logits, torch.zeros_like(logits)), objective(method, logits, torch.ones_like(logits))
    a = -torch.autograd.grad(pos.sum(), logits)[0]
    b = torch.autograd.grad(neg.sum(), logits)[0]
    assert torch.all(a + b > 0)
    return torch.clip(b / (a + b), .0001, .9999).detach().numpy()


def train_forecaster(train, query, seed, method, *, fields=BASE, options=None):
    def loss(z, y):
        return objective(method, z, y)

    set_random_seed(seed)
    configuration = dict(
        growth="off", yearly_seasonality=6, weekly_seasonality=3, daily_seasonality=False,
        future_regressors_model="shared_neural_nets", future_regressors_d_hidden=16,
        future_regressors_num_hidden_layers=2, n_lags=0, n_forecasts=1, normalize="off",
        loss_func=loss, newer_samples_weight=1., learning_rate=LEARNING_RATE, epochs=30,
        batch_size=BATCH_SIZE, collect_metrics=False, impute_missing=False, accelerator="cpu",
        trainer_config={"enable_model_summary": False, "enable_progress_bar": False, "logger": False},
    )
    configuration.update(options or {})
    model = NeuralProphet(**configuration)
    for field in fields:
        model.add_future_regressor(field, normalize="standardize")
    frame = train[[DATE, "spike_label", *fields]].rename(columns={DATE: "ds", "spike_label": "y"})
    frame["y"] = frame.y.astype(float)
    inputs = query[[DATE, *fields]].rename(columns={DATE: "ds"}).assign(y=0.)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"neuralprophet\.")
        warnings.filterwarnings("ignore", message=r"You called .* but have no logger configured\.")
        warnings.filterwarnings("ignore", message=r"Trying to infer the .* from an ambiguous collection\.")
        warnings.filterwarnings("ignore", message=r"Attribute 'config_train' removed from hparams because it cannot be pickled\.")
        model.fit(frame, freq="D", minimal=True, progress=None, checkpointing=False, num_workers=0)
    return model, inputs

def forecast_logits(model, inputs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"neuralprophet\.")
        result = model.predict(inputs, decompose=False, auto_extend=False).set_index("ds")
    assert result.index.is_unique and len(result) == len(inputs)
    logits = result.yhat1.reindex(inputs.ds).to_numpy(dtype=np.float64)
    assert np.isfinite(logits).all()
    return logits


def fit(train, query, seed, method, *, fields=BASE, options=None):
    model, inputs = train_forecaster(train, query, seed, method, fields=fields, options=options)
    return forecast_logits(model, inputs)


def make_scores(known, sample, start, method, control):
    results = []
    for item, part in sample.groupby("item", sort=True):
        part = part.sort_values(KEYS, ignore_index=True)
        if method == "bce":
            cols = [column(0, f"seed_{which}") for which in ("first", "second")]
            aligned = part[KEYS].merge(control[KEYS + cols], on=KEYS, how="left", validate="one_to_one")
            raw = aligned[cols].to_numpy()
        else:
            folder = OUT / "logits" / f"{start:%Y%m%d}"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{item}_{method}.csv"
            if path.exists():
                aligned = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
                pd.testing.assert_frame_equal(aligned[KEYS], part[KEYS])
                logits = aligned[list(map(str, SEEDS))].to_numpy()
            else:
                train = known.loc[known.item.eq(item) & known.resolved_at.lt(start)]
                assert train.resolved_at.max() < start <= part[DATE].min()
                logits = np.column_stack([fit(train, part, seed, method) for seed in SEEDS])
                aligned = part[KEYS].assign(**dict(zip(map(str, SEEDS), logits.T, strict=True)))
                pending = path.with_suffix(".part")
                aligned.to_csv(pending, index=False, encoding="utf-8-sig")
                pending.replace(path)
                print(f"{start:%Y-%m-%d} {item} {method}", flush=True)
            raw = transform_scores(logits, method, False)
            if method in POINTWISE:
                invert = transform_scores(logits, method, True)
                part["original__inverse"] = invert[:,0]
                part["paired_mean__inverse"] = invert.mean(axis=1)
        assert np.isfinite(raw).all()
        for mode, values in zip(MODES, [raw[:,0], raw.mean(axis=1)], strict=True):
            part[f"{mode}__raw"] = values
        results.append(part)
    return pd.concat(results, ignore_index=True).sort_values(KEYS, ignore_index=True)


def score_settings(method):
    kinds = ("raw", "inverse") if method in POINTWISE else ("raw",)
    return [f"{mode}__{kind}" for mode in MODES for kind in kinds]


def validate(past, pending, kind):
    prior = past.assign(score=past[kind])
    rows = []
    for next_frame in pending:
        candidate = next_frame.assign(score=next_frame[kind])
        previous = prior.loc[prior.resolved_at.lt(candidate[DATE].min())]
        active = candidate.score.gt(candidate.item.map(common.cuts(previous))).to_numpy()
        rows.append(common.summarize(candidate, active))
    return dict(mean_ap=np.mean([r["ap"] for r in rows]), mean_f1=np.mean([r["f1"] for r in rows]),
                fp=sum(r["fp"] for r in rows), tp=sum(r["tp"] for r in rows), detected=sum(r["detected"] for r in rows))


@threadpool_limits.wrap(limits=2)
def main():
    torch.set_num_threads(2)
    set_log_level("ERROR")
    OUT.mkdir(exist_ok=True)
    common.OUT = OUT
    panel, manifest = load_diff_panel()
    protocol = dict(
        panel=manifest["sha256"], methods=METHODS, focal=POINTWISE, seeds=SEEDS,
        fixed="same long/exact7/both NeuralProphet arch, epochs and rows as the paper",
        selection="Q2–Q4 2025 mean AP and F1 subject to original FP ceiling, per initialization scheme",
        threshold="full 2025 negatives by crop for test, resolved before each validation quarter",
        pair="minibatch logistic pair loss, mean or top 20% negative hardness with 0.35 coefficient",
        references=["https://arxiv.org/abs/1708.02002", "https://arxiv.org/abs/2011.09172"],
    )
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    known, matrix = model_rows(panel, cohorts())
    valid = matrix.loc[matrix.split.eq("validation")]
    bce_prior = bce_annual()
    bce_rolling = pd.read_csv(SOURCE / "validation_rolling_scores.csv", parse_dates=KEYS[1:])
    annual, scored, board = {}, {}, []
    for method in METHODS:
        annual[method] = make_scores(known, valid, common.FOLDS[0], method, bce_prior)
        scored[method] = []
        for start, stop in zip(common.FOLDS[1:-1], common.FOLDS[2:], strict=True):
            in_quarter = valid.loc[valid[DATE].ge(start) & valid[DATE].lt(stop)]
            scored[method].append(make_scores(known, in_quarter, start, method, bce_rolling))
        for kind in score_settings(method):
            board.append(dict(method=method, kind=kind, mode=kind.split("__")[0],
                              **validate(annual[method], scored[method], kind)))
        pd.DataFrame(board).to_csv(OUT / "screen_2025.csv", index=False)
        print(f"{method} validation checkpoint", flush=True)
    ranked = pd.DataFrame(board)
    chosen = {}
    for mode in MODES:
        group = ranked.loc[ranked["mode"].eq(mode)]
        base = group.loc[group.method.eq("bce")].iloc[0]
        op = group.loc[group.fp.le(base.fp)].sort_values(["mean_f1", "fp", "method", "kind"], ascending=[False, True, True, True]).iloc[0]
        ap = group.sort_values(["mean_ap", "method", "kind"], ascending=[False, True, True]).iloc[0]
        for row, role in [(base,"control"), (op,"operating"), (ap,"AP")]:
            chosen.setdefault((row.method, row.kind), []).append(role)
    selection = {"__".join(k):v for k,v in chosen.items()}
    (OUT / "selection_2025.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(selection, flush=True)

    holdout = matrix.loc[matrix.split.eq("test")]
    bce_test = pd.read_csv(SOURCE / "test_scores.csv", parse_dates=KEYS[1:])
    assert (len(holdout), int(holdout.spike_label.sum())) == (1099,126)
    holder, summary, thresholds, calibration = {}, [], {}, []
    for method, kind in chosen:
        if method not in holder:
            holder[method] = make_scores(known, holdout, common.FOLDS[-1], method, bce_test)
        name = f"{method}__{kind}"
        old = annual[method][LABELS].assign(score=annual[method][kind])
        final = holder[method][LABELS].assign(score=holder[method][kind])
        rows, thresholds[name] = common.evaluate(name, old, final)
        summary.extend(rows)
        calibration.append(dict(candidate=name,
                                validation_brier=np.mean((old.score-old.spike_label)**2),
                                test_brier=np.mean((final.score-final.spike_label)**2)))
    pd.DataFrame(summary).to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(calibration).to_csv(OUT / "brier.csv", index=False)
    (OUT / "thresholds_2025.json").write_text(json.dumps(thresholds,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{len(ranked)} policies, {len(chosen)} frozen tests complete.", flush=True)


if __name__=="__main__":
    main()
