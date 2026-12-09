"""Test other crops' as-of price and shipment signals without changing the predicted crop label."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from fv2_next_adjacency_history import historical_cohort
from fv2_next_causal_analogs import frozen_weather_reference
from fv2_next_fixed_basket_features import fit, select, test_eval
from fv2_next_weather_preprocess import DATA, DATE, ROOT, held, json_write, load_panel, stats, top_budget

OUT = ROOT / "model_results/fv2_next_peer_crop_inputs"
VOLUME = "거래물량_kg"
LAGS = (1, 3, 7)
STUDIED = ("base", "calendar", "same_day_aggregate", "prior_day_aggregate", "same_day_specific",
           "same_day_price_volume", "peer_common_residual")


def trailing_z(values):
    prior = values.shift().rolling(252, min_periods=90)
    middle = prior.median()
    spread = (prior.quantile(.75) - prior.quantile(.25)).clip(lower=.025)
    return ((values - middle) / spread).clip(-8., 8.)


def raw_views(source, manifest):
    volume = pd.read_csv(DATA / manifest["panel"], usecols=["item", DATE, VOLUME],
                         parse_dates=[DATE], float_precision="round_trip")
    panel = source[["item", DATE, "origin_price"]].merge(volume, on=["item", DATE], validate="one_to_one")
    assert panel.origin_price.gt(0).all() and panel[VOLUME].gt(0).all()
    groups = []
    for item, group in panel.groupby("item", sort=True):
        price = np.log(group.origin_price)
        amount = np.log(group[VOLUME])
        fields = {f"own_change{lag}": price.diff(lag) for lag in LAGS}
        fields.update({f"return_z{lag}": trailing_z(change) for lag, change in zip(LAGS, fields.values(), strict=True)})
        fields["shipment_gap"] = amount - amount.shift().rolling(28, min_periods=14).median()
        fields["shipment_z"] = trailing_z(fields["shipment_gap"])
        groups.append(group[["item", DATE]].assign(**fields))
    base = pd.concat(groups, ignore_index=True)
    calendar = pd.date_range(base[DATE].min(), base[DATE].max())
    return base, calendar


def direct_signals(table, calendar, out):
    files = []
    all_signal = [f"return_z{lag}" for lag in LAGS] + ["shipment_z"]
    pivot = {name: table.pivot(index=DATE, columns="item", values=name).reindex(calendar) for name in all_signal}
    quote = table.assign(observed=1).pivot(index=DATE, columns="item", values="observed").reindex(calendar)
    source_dates = pd.DataFrame(dict.fromkeys(quote.columns, calendar.to_numpy()), index=calendar).where(quote.notna())
    previous_dates = source_dates.ffill(limit=3).shift(1)
    dates = pd.Series(calendar, index=calendar)
    assert previous_dates.lt(dates, axis=0).where(previous_dates.notna(), True).all().all()
    prev = {key: x.ffill(limit=3).shift(1) for key, x in pivot.items()}
    timing = []
    for item, group in table.groupby("item"):
        local_dates = pd.DatetimeIndex(group[DATE])
        other = [name for name in quote if name != item]
        sample = group[["item", DATE]].copy()
        for name, data in pivot.items():
            current = data.reindex(local_dates)[other]
            delayed = prev[name].reindex(local_dates)[other]
            for prefix, frame in (("same", current), ("prev", delayed)):
                sample[f"{prefix}_{name}_mean"] = frame.mean(axis=1).to_numpy()
                sample[f"{prefix}_{name}_dispersion"] = (frame.max(axis=1) - frame.min(axis=1)).to_numpy()
                sample[f"{prefix}_{name}_n"] = frame.notna().sum(axis=1).to_numpy()
            for crop in quote:
                sample[f"same_{name}_peer_{crop}"] = current[crop].to_numpy() if crop != item else np.nan
        quoted = previous_dates.reindex(local_dates)[other]
        oldest = quoted.min(axis=1)
        age = (pd.Series(local_dates, index=local_dates) - oldest).dt.days
        sample["max_peer_age"] = age.to_numpy()
        timing.append(dict(
            item=item, rows=len(sample), same_day_all_three_peers=int(quote.reindex(local_dates)[other].notna().all(axis=1).sum()),
            prior_peer_dates_checked=int(quoted.notna().sum().sum()), maximum_prior_peer_lag=int(age.max()),
        ))
        files.append(sample)
    pd.DataFrame(timing).to_csv(out / "peer_data_cutoff_audit.csv", index=False)
    return pd.concat(files, ignore_index=True), pivot


def fitted_peers(table, pivots, out):
    vintages = pd.date_range("2017-01-01", "2027-01-01", freq="YS")
    parts, audit = [], []
    for item, group in table.groupby("item"):
        events = group[["item", DATE]].copy()
        become = pd.DatetimeIndex(group[DATE])
        for horizon in LAGS:
            wide = pivots[f"return_z{horizon}"]
            peers = [crop for crop in wide if crop != item]
            expected = np.full(len(become), np.nan)
            residual = np.full(len(become), np.nan)
            for cutoff, stop in zip(vintages[:-1], vintages[1:], strict=True):
                history = wide.loc[wide.index < cutoff].dropna()
                current = (become >= cutoff) & (become < stop)
                assert len(history) >= 100 and history.index.max() < become[current].min()
                fit_peers = Ridge(alpha=10).fit(history[peers], history[item])
                right = wide.reindex(become[current])
                signal = fit_peers.predict(right[peers].fillna(0))
                enough = right[peers].notna().sum(axis=1).ge(2)
                expected[current] = np.where(enough, signal, np.nan)
                residual[current] = np.where(enough, right[item] - signal, np.nan)
                for crop, beta in zip(peers, fit_peers.coef_, strict=True):
                    audit.append(dict(item=item, peer=crop, lag=horizon, cutoff=cutoff, n_train=len(history),
                                      last_train_day=history.index.max(), first_issued=become[current].min(), beta=beta))
            events[f"peer_expected{horizon}"] = expected
            events[f"price_deviation_peer{horizon}"] = residual
        parts.append(events)
    pd.DataFrame(audit).to_csv(out / "rolling_peer_relation.csv", index=False)
    return pd.concat(parts, ignore_index=True)


def panel(source, weather, manifest, out):
    values, days = raw_views(source, manifest)
    signals, pivot = direct_signals(values, days, out)
    peer_model = fitted_peers(values, pivot, out)
    observations = signals.merge(peer_model, on=["item", DATE], validate="one_to_one")
    observations.to_csv(out / "peer_price_features.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    rows, base = frozen_weather_reference(source, weather)
    rows = rows.merge(observations, on=["item", DATE], validate="one_to_one")
    year_turn = 2 * np.pi * (rows[DATE].dt.dayofyear - 1) / 365.25
    week_turn = 2 * np.pi * rows[DATE].dt.dayofweek / 7
    for name, phase in (("ann", year_turn), ("wday", week_turn)):
        rows[f"{name}_sin"], rows[f"{name}_cos"] = np.sin(phase), np.cos(phase)
    common = base + [f"{name}_{phase}" for name in ("ann", "wday") for phase in ("sin", "cos")]
    same = [f"same_return_z{lag}_{kind}" for lag in LAGS for kind in ("mean", "dispersion", "n")]
    prior = [name.replace("same_", "prev_", 1) for name in same]
    specific = [f"same_return_z{lag}_peer_{item}" for lag in LAGS for item in sorted(rows.item.unique())]
    units = [f"same_shipment_z_{kind}" for kind in ("mean", "dispersion", "n")]
    design = {
        "base": base, "calendar": common, "same_day_aggregate": common + same,
        "prior_day_aggregate": common + prior + ["max_peer_age"], "same_day_specific": common + specific + same,
        "same_day_price_volume": common + same + units,
        "peer_common_residual": common + [f"{name}{lag}" for lag in LAGS
                                          for name in ("peer_expected", "price_deviation_peer")],
    }
    assert tuple(design) == STUDIED
    return rows, design


def historical(rows, source, designs, selected, out):
    table = []
    for year in (2022, 2023, 2024):
        exact = historical_cohort(rows, source, year)
        periods = pd.date_range(f"{year}-01-01", f"{year+1}-01-01", freq="QS")
        for start, stop in zip(periods[:-1], periods[1:], strict=True):
            history = rows.loc[rows.resolved_at.lt(start)]
            query = exact.loc[exact[DATE].between(start, stop, inclusive="left")]
            for model, choice in selected.items():
                for arm in dict.fromkeys(("base", "calendar", "prior_day_aggregate", choice)):
                    score = fit(model, history, query, start, designs[arm])
                    table.append(dict(year=year, fold=start, model=model, inputs=arm,
                                      latest_train_label=history.resolved_at.max(), **stats(score, top_budget(score))))
        print(f"Peer-crop transfer inputs replayed for {year}.", flush=True)
    pd.DataFrame(table).to_csv(out / "historical_quarter_metrics.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    source, weather, manifest = load_panel()
    with threadpool_limits(limits=2):
        rows, designs = panel(source, weather, manifest, out)
        validation = held(rows, "validation")
        record = dict(
            frozen_source_sha256=manifest["sha256"], same_target="exact 7 calendar days, 20% national price rise",
            predicted_item="current item's own national target; the other three crops are only predictors",
            own_baseline="current operational price and weather18 plus calendar-matched comparison",
            same_day="other crops actual market quotes available by the issue-day aggregation",
            past_day="observed prices at most 4 calendar days old, latest source cut strictly before issue day",
            scaling="prior 252 trading observations only with a minimum of 90; limit scaled values to [-8,8]",
            peer_fit="crop-specific ridge of its current returns on peers' current returns, only prior years fit",
            choices=designs,
        )
        json_write(out / "design.json", record)
        selected = select(rows, validation, designs, out, eligible=STUDIED)
        json_write(out / "protocol_before_test.json", dict(**record, selected=selected))
        test = held(rows, "test")
        test_eval(rows, validation, test, designs, selected, out)
        historical(rows, source, designs, selected, out)


if __name__ == "__main__":
    main()
