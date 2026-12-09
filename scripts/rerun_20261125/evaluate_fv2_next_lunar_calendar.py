"""Use only advance-known lunar holidays and observed trade gaps as extra inputs."""
from __future__ import annotations

from itertools import product
import json

import holidays
import numpy as np
import pandas as pd

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATA, DATE, FOLDS, ROOT

OUT = ROOT / "model_results/fv2_next_lunar_calendar"
MODELS = ("logistic", "lgb", "return_forest")
FEATURE_ARMS = ("control", "lunar_date", "holiday_window", "holiday_and_past_gaps")


def calendar_inputs(panel):
    days = pd.date_range("2015-12-01", "2026-12-31")
    events = holidays.KR(years=range(2015, 2027), observed=False, language="en_US")
    centers = pd.DataFrame([(pd.Timestamp(date), name) for date,name in sorted(events.items())
                            if name in {"Korean New Year","Chuseok"}], columns=["event_day","name"])
    assert len(centers) == 24
    for exact in ("2025-01-29","2025-10-06","2026-02-17","2026-09-25"):
        assert pd.Timestamp(exact) in set(centers.event_day)
    centers.to_csv(OUT / "verified_holiday_centers.csv", index=False)
    date = panel[DATE]
    future = date + pd.Timedelta(days=7)
    new, windows = {}, {}
    for label in ("Korean New Year","Chuseok"):
        relevant = centers.loc[centers.name.eq(label),"event_day"].to_numpy()
        desc = "seollal" if label == "Korean New Year" else "chuseok"
        offset = (date.to_numpy()[:,None] - relevant[None,:]) / np.timedelta64(1,"D")
        nearest = np.abs(offset).argmin(axis=1)
        days_to = offset[np.arange(len(offset)),nearest]
        new[f"{desc}_near"] = np.abs(days_to) <= 14
        new[f"{desc}_signed"] = np.where(np.abs(days_to)<=14,days_to/14,0.)
        windows[f"{desc}_core_issue"] = np.abs(offset).min(axis=1) <= 1
        lead = (future.to_numpy()[:,None] - relevant[None,:]) / np.timedelta64(1,"D")
        windows[f"{desc}_core_target"] = np.abs(lead).min(axis=1) <= 1
        windows[f"{desc}_before"] = ((offset<-1)&(offset>=-12)).any(axis=1)
        windows[f"{desc}_after"] = ((offset>1)&(offset<=12)).any(axis=1)
        overlap = sum((np.abs(offset+d)<=1).any(axis=1) for d in range(1,8))
        windows[f"{desc}_core_during"] = overlap
    core = set(centers.event_day)
    closure = pd.Series(dates_off(days, core), index=days, dtype=int)
    sum_next = sum(closure.shift(-k, fill_value=0) for k in range(1,8))
    recent = sum(closure.shift(k, fill_value=0) for k in range(7))
    windows["planned_gap_next7"] = date.map(sum_next).to_numpy()
    windows["planned_gap_past7"] = date.map(recent).to_numpy()
    spec = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    trades = pd.read_csv(DATA / spec["panel"], usecols=["item",DATE], parse_dates=[DATE]).sort_values(["item",DATE])
    trades["observed_trade_gap"] = trades.groupby("item")[DATE].diff().dt.days
    trades["observed_days_3_trades"] = (trades[DATE] - trades.groupby("item")[DATE].shift(3)).dt.days
    result = pd.concat([panel.reset_index(drop=True),pd.DataFrame(new),pd.DataFrame(windows)],axis=1)
    result = result.merge(trades,on=["item",DATE],validate="one_to_one")
    gap = ["observed_trade_gap","observed_days_3_trades"]
    assert np.isfinite(result[list(new)+list(windows)+gap].to_numpy(float)).all()
    return result, list(new), list(windows), gap


def dates_off(days, centers):
    core = {day + pd.Timedelta(days=d) for day in centers for d in (-1,0,1)}
    return [day.dayofweek >= 5 or day in core for day in days]


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    panel, fields, digest = shared.input_panel()
    panel, lunar, windows, gap = calendar_inputs(panel)
    base = fields["shape_both_volume"]
    levels = {
        "control": base,
        "lunar_date": base+lunar,
        "holiday_window": base+lunar+windows,
        "holiday_and_past_gaps": base+lunar+windows+gap,
    }
    assert tuple(levels) == FEATURE_ARMS
    valid = shared.held("validation",panel)
    protocol = {"data_sha256":digest,"target":"fv2 exact +7 calendar day, +20%",
                "calendar_source":"holidays.KR() actual traditional lunar centers verified against official calendar dates of 2025 and 2026",
                "official":["https://astro.kasi.re.kr/kor/life/post/calendarData?year=2025",
                            "https://www.kasa.go.kr/prog/plcyBrf/brief/kor/sub01_01_04/view.do?plcyBrfNo=202"],
                "rule":"lunar statutory core only; no temporary holidays or future trading counts; weekends are calendar flags",
                "arms":levels,"models":MODELS,"selection":["quarter_mean_ap","quarter_budget_tp","forward_cut_f1"]}
    (OUT / "protocol.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf-8")
    measures = []
    for estimator, arm in product(MODELS,FEATURE_ARMS):
        frames = []
        for a,b in zip(FOLDS[:-1],FOLDS[1:],strict=True):
            q = valid.loc[valid[DATE].ge(a) & valid[DATE].lt(b)]
            frames.append(shared.fit_score(estimator,panel,q,levels[arm],a))
        metrics, _ = shared.screen(frames)
        name = f"{estimator}__{arm}"
        measures.append({"candidate":name,"model":estimator,"arm":arm,**metrics})
        pd.DataFrame(measures).to_csv(OUT / "screen_2025.csv",index=False)
        print(f"{name}: 2025 AP {metrics['quarter_mean_ap']:.4f}",flush=True)
    board = pd.DataFrame(measures)
    chosen = {f"{m}__control" for m in MODELS}
    for metric in protocol["selection"]:
        for _,group in board.groupby("model"):
            chosen.add(group.sort_values([metric,"candidate"],ascending=[False,True]).candidate.iloc[0])
    (OUT / "selection_2025.json").write_text(json.dumps(sorted(chosen),indent=2),encoding="utf-8")
    test = shared.held("test",panel)
    results, cutoffs = [], {}
    for name in sorted(chosen):
        model,level = name.split("__")
        v = shared.fit_score(model,panel,valid,levels[level],FOLDS[0])
        t = shared.fit_score(model,panel,test,levels[level],FOLDS[-1])
        additions, cutoffs[name] = shared.evaluate(name,v,t)
        results.extend(additions)
    pd.DataFrame(results).to_csv(OUT / "test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(json.dumps(cutoffs,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()

