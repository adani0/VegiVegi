"""Time-bounded, nested historical search for the fixed fv2 spike task."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

from lightgbm import LGBMClassifier, LGBMRanker
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATA, DATE, KEYS, ROOT
from evaluate_fv2_next_episode_loss import weights as event_weights

OUT = ROOT / "model_results/fv2_midnight_stability_search"
FAMILIES = ("logistic", "lgb_binary", "lgb_rank", "extra_binary", "return_forest", "histogram")
SCOPES = ("price_both", "shape_both", "shape_both_volume", "calendar_robust", "origin_market", "all_weather")
MARKET = ["n_markets", "fraction_up_3", "fraction_up_five_pct_1", "median_return_3",
          "within_market_price_3", "mix_3", "within_market_price_7d", "mix_7d"]
SEED = 20261209


@dataclass(frozen=True)
class Candidate:
    family: str
    scope: str
    lookback_years: int
    half_life_days: int
    child: int
    complexity: int
    iterations: int
    rate: float
    reg: float
    feature_ratio: float
    weighting: str


def choose_configs(trials):
    gen = np.random.default_rng(SEED)
    configurations = []
    seen = set()
    for i in range(trials):
        family = FAMILIES[i % len(FAMILIES)]
        while True:
            c = Candidate(
                family, str(gen.choice(SCOPES)),
                int(gen.choice([3, 5, 7, 20], p=[.15, .25, .15, .45])),
                int(gen.choice([0, 0, 730, 1460])),
                int(gen.choice([12, 20, 30, 45, 60, 90])), int(gen.choice([7, 12, 20, 31])),
                int(gen.choice([80, 120, 160, 240])), float(gen.choice([.018, .03, .05, .08])),
                float(gen.choice([.04, .12, .35, 1., 3., 8.])),
                float(gen.choice([.55, .75, .9, 1.])),
                str(gen.choice(["bce", "event_equal", "early_event", "near_miss"], p=[.55,.15,.15,.15])),
            )
            if c not in seen:
                seen.add(c)
                configurations.append(c)
                break
    return configurations


def full_panel():
    panel, fields, data_sha = shared.input_panel()
    spec = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    weather = spec["weather_columns"]
    needed = [DATE, "item", *[x for x in weather if x not in panel], *MARKET]
    raw = pd.read_csv(DATA / spec["panel"], parse_dates=[DATE], usecols=needed).sort_values(["item", DATE])
    raw["trade_index"] = raw.groupby("item").cumcount()
    sample = panel.merge(raw, on=["item", DATE], validate="one_to_one")
    cal_path = ROOT / "model_results/fv2_next_calendar/derived_input_panel.csv.gz"
    extras = pd.read_csv(cal_path, parse_dates=[DATE, "resolved_at"])
    shapes = [name for name in extras if name.startswith(("calendar_", "robust_"))]
    sample = sample.merge(extras[KEYS + shapes], on=KEYS, validate="one_to_one")
    fields["calendar_robust"] = fields["shape_both"] + shapes
    fields["origin_market"] = fields["shape_both_volume"] + MARKET
    fields["all_weather"] = list(dict.fromkeys(fields["shape_both_volume"] + weather))
    return sample, fields, data_sha


def select_fit_window(data, cutoff, years):
    return data.loc[data.resolved_at.lt(cutoff) & data.history_start.ge(cutoff - pd.DateOffset(years=years))]


def calculate(config, data, q, columns, cutoff):
    train = select_fit_window(data, cutoff, config.lookback_years)
    assert train.resolved_at.max() < cutoff <= q[DATE].min()
    x_train = train[columns].to_numpy(float)
    z = q[columns].to_numpy(float)
    median = np.nan_to_num(np.nanmedian(x_train, axis=0))
    x_train = np.where(np.isfinite(x_train), x_train, median)
    z = np.where(np.isfinite(z), z, median)
    y = train.spike_label.to_numpy()
    weight = event_weights(train, config.weighting).copy()
    if config.half_life_days:
        weight *= np.exp2(-(cutoff - train.resolved_at).dt.days.to_numpy() / config.half_life_days)
    weight /= weight.mean()
    p = config
    if p.family == "logistic":
        scale = StandardScaler()
        x = scale.fit_transform(x_train)
        return LogisticRegression(C=p.reg, max_iter=500).fit(x, y, sample_weight=weight).predict_proba(scale.transform(z))[:,1]
    if p.family in ("lgb_binary", "lgb_rank"):
        options = dict(n_estimators=p.iterations, num_leaves=p.complexity, min_child_samples=p.child,
                       learning_rate=p.rate, reg_lambda=p.reg, colsample_bytree=p.feature_ratio,
                       n_jobs=2, deterministic=True, force_col_wise=True, verbosity=-1, random_state=SEED)
        if p.family == "lgb_binary":
            return LGBMClassifier(**options).fit(x_train, y, sample_weight=weight).predict_proba(z)[:,1]
        groups = (train.item + "-" + train[DATE].dt.year.astype(str)).to_numpy()
        order = np.argsort(groups, kind="stable")
        _, sizes = np.unique(groups[order], return_counts=True)
        m = LGBMRanker(objective="lambdarank", lambdarank_truncation_level=35, **options)
        return m.fit(x_train[order], y[order], group=sizes, sample_weight=weight[order]).predict(z)
    if p.family == "histogram":
        estimator = HistGradientBoostingClassifier(max_iter=p.iterations, learning_rate=p.rate,
                    min_samples_leaf=p.child, max_leaf_nodes=p.complexity, l2_regularization=p.reg,
                    random_state=SEED, early_stopping=False)
        return estimator.fit(x_train, y, sample_weight=weight).predict_proba(z)[:,1]
    options = dict(n_estimators=max(64,p.iterations), min_samples_leaf=p.child,
                   max_features=p.feature_ratio, max_depth=max(4,p.complexity//2),
                   n_jobs=2, random_state=SEED)
    if p.family == "extra_binary":
        return ExtraTreesClassifier(**options).fit(x_train, y, sample_weight=weight).predict_proba(z)[:,1]
    assert p.family == "return_forest"
    estimator = ExtraTreesRegressor(**options).fit(x_train, train.log_return, sample_weight=weight)
    rate = np.average(y, weights=weight)
    outputs = []
    for tree in estimator.estimators_:
        leaf = tree.apply(x_train)
        size = tree.tree_.node_count
        positive = np.bincount(leaf, weights=weight*y, minlength=size)
        total = np.bincount(leaf, weights=weight, minlength=size)
        outputs.append(((positive+8*rate)/(total+8))[tree.apply(z)])
    return np.mean(outputs, axis=0)


def annual(panel, year):
    cutoff = pd.Timestamp(year=year, month=1, day=1)
    query = panel.loc[panel[DATE].ge(cutoff) & panel.resolved_at.lt(cutoff + pd.DateOffset(years=1))].copy()
    is_event = query.spike_label.eq(1)
    # One ID per consecutive positive trade run. A missing target breaks the run.
    by_item = query.groupby("item", sort=False)
    boundary = by_item.trade_index.diff().ne(1) | by_item.spike_label.diff().ne(0)
    query["run_id"] = boundary.cumsum().where(is_event, -1)
    assert len(query) > 1000 and is_event.sum() > 50
    return cutoff, query


def infer(config, panel, pair, fields):
    date, query = pair
    with_score = query[KEYS + ["spike_label", "run_id"]].copy()
    result = calculate(config, panel, query, fields[config.scope], date)
    assert np.isfinite(result).all()
    with_score["score"] = result
    return with_score


def record(frame):
    each = frame.groupby("item").apply(lambda g: average_precision_score(g.spike_label,g.score),
                                       include_groups=False)
    return shared.summarize(frame, shared.budget(frame, 29)) | {"macro_ap": each.mean()}


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_checkpoint(frame, path):
    pending = path.with_suffix(path.suffix + ".part")
    frame.to_csv(pending, index=False)
    pending.replace(path)


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=720)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--refine-per-family", type=int, default=22)
    parser.add_argument("--screen-until", default="2026-12-09T14:22:00+00:00")
    parser.add_argument("--refine-until", default="2026-12-09T14:43:00+00:00")
    args = parser.parse_args()
    OUT = args.output.resolve()
    stop_screen = datetime.fromisoformat(args.screen_until)
    stop_refine = datetime.fromisoformat(args.refine_until)
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    panel, columns, data_sha = full_panel()
    history = {year: annual(panel, year) for year in (2022,2023,2024)}
    validation = (pd.Timestamp("2025-01-01"), shared.held("validation", panel))
    test_date = pd.Timestamp("2026-01-01")
    config = choose_configs(args.trials)
    protocol = {
        "utc_open": stamp(), "sha256": data_sha, "scope": "fixed 7 days 20%",
        "stages": ["2023 and 2024 screen", "2022 robustness and full 2025 comparison to choose candidates",
                   "freeze; fit final candidates through 2025 and test on locked retrospective 2026"],
        "cutoffs": "10% per crop of earlier negatives; final uses full 2025 fixed fit",
        "screen_utc_deadline": args.screen_until, "refine_utc_deadline": args.refine_until,
        "refine_per_family": args.refine_per_family, "configurations": [asdict(c) for c in config],
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    track = OUT / "historical_screen.csv"
    old = pd.read_csv(track).to_dict("records") if track.name in {p.name for p in OUT.iterdir()} else []
    for item in old:
        trial = int(item["trial"])
        expected = asdict(config[trial])
        assert all(np.isclose(item[key], value) if isinstance(value, float) else item[key] == value
                   for key, value in expected.items()), f"Archived candidate {trial} changed"
    completed = {item["trial"] for item in old}
    for trial, specification in enumerate(config):
        if trial in completed:
            continue
        if datetime.now(timezone.utc) >= stop_screen:
            break
        result = {}
        for year in (2023, 2024):
            frame = infer(specification, panel, history[year], columns)
            result[year] = record(frame)
        row = {"trial": trial, "completed_utc": stamp(), **asdict(specification)}
        for metric in ("macro_ap", "ap", "tp", "detected"):
            for year in (2023, 2024):
                row[f"{metric}_{year}"] = result[year][metric]
        old.append(row)
        if trial % 5 == 0:
            save_checkpoint(pd.DataFrame(old), track)
            print(f"{stamp()} historical search {len(old)}/{len(config)}", flush=True)
    board = pd.DataFrame(old)
    save_checkpoint(board, track)
    assert len(board)
    rank_key = .65 * board[["macro_ap_2023","macro_ap_2024"]].mean(axis=1) + \
               .35 * board[["macro_ap_2023","macro_ap_2024"]].min(axis=1)
    board = board.assign(early_score=rank_key, budget_score=board[["tp_2023","tp_2024"]].mean(axis=1))
    focus = {}
    for _, candidates in board.groupby("family", sort=False):
        chosen = []
        for metric in ("early_score", "budget_score"):
            chosen.extend(candidates.sort_values([metric, "trial"], ascending=[False,True]).trial.head(args.refine_per_family//2))
        focus.update({trial: metric for trial in set(chosen)})
    progress = OUT / "validation_2025.csv"
    finished = pd.read_csv(progress).to_dict("records") if progress.name in {p.name for p in OUT.iterdir()} else []
    done = {r["trial"] for r in finished}
    cache = OUT / "validation_forecasts"
    cache.mkdir(exist_ok=True)
    ranked = board.loc[board.trial.isin(focus)].sort_values(["early_score","trial"], ascending=[False,True])
    for row in ranked.itertuples(index=False):
        if row.trial in done:
            continue
        if datetime.now(timezone.utc) >= stop_refine and finished:
            break
        choice = config[row.trial]
        checks = {year: infer(choice, panel, history[year], columns) for year in (2022, 2024)}
        v = infer(choice, panel, validation, columns)
        archive = cache / f"trial_{row.trial:04d}.csv"
        v.to_csv(archive, index=False)
        transported = v.score.gt(v.item.map(shared.cuts(checks[2024])))
        v_record = record(v)
        t_record = shared.summarize(v, transported.to_numpy())
        finished.append(dict(trial=row.trial, family=choice.family, scope=choice.scope,
                             early_score=row.early_score, macro_ap_2022=record(checks[2022])["macro_ap"],
                             ap_2025=v_record["ap"], macro_ap_2025=v_record["macro_ap"],
                             tp_116_2025=v_record["tp"], episodes_116_2025=v_record["detected"],
                             transported_2025_f1=t_record["f1"], transported_2025_fp=t_record["fp"],
                             completed_utc=stamp()))
        save_checkpoint(pd.DataFrame(finished), progress)
        if len(finished) % 5 == 0:
            print(f"{stamp()} 2025 screen {len(finished)}/{len(ranked)}", flush=True)
    valid = pd.DataFrame(finished)
    assert len(valid)
    selected = {}
    for metric in ("ap_2025","macro_ap_2025","tp_116_2025","episodes_116_2025","transported_2025_f1"):
        best = valid.sort_values([metric, "ap_2025","trial"], ascending=[False,False,True]).iloc[0].trial
        selected.setdefault(f"trial_{int(best):04d}", []).append(metric)
    for _, group in valid.groupby("family"):
        best = group.sort_values(["ap_2025","trial"], ascending=[False,True]).iloc[0].trial
        selected.setdefault(f"trial_{int(best):04d}", []).append("within_family_2025_ap")
    (OUT / "selection_2025.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    testing = (test_date, shared.held("test", panel))
    report, thresholds = [], {}
    for candidate in sorted(selected):
        number = int(candidate.split("_")[1])
        v = pd.read_csv(cache / f"{candidate}.csv", parse_dates=KEYS[1:])
        t = infer(config[number], panel, testing, columns)
        items, thresholds[candidate] = shared.evaluate(candidate, v, t)
        report.extend(items)
        print(f"{stamp()} frozen test complete: {candidate}", flush=True)
    pd.DataFrame(report).to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

