"""Verify the frozen extended-search selection against the recorded validation ledger."""

from dataclasses import asdict
import json

import numpy as np
import pandas as pd

from audit_fv2_followup_comparable import IDENTITY, KEY as KEYS, ROOT, keys, read
from evaluate_fv2_midnight_stability_search import choose_configs


ROOT_OUT=ROOT/"model_results/fv2_midnight_extended_search"
SUMMARY=ROOT/"model_results/fv2_midnight_report"


def expected_picks(rows):
    selected={}
    criteria=("ap_2025","macro_ap_2025","tp_116_2025","episodes_116_2025","transported_2025_f1")
    for metric in criteria:
        best=rows.sort_values([metric,"ap_2025","trial"],ascending=[False,False,True]).iloc[0].trial
        selected.setdefault(f"trial_{int(best):04d}",[]).append(metric)
    for _,group in rows.groupby("family"):
        best=group.sort_values(["ap_2025","trial"],ascending=[False,True]).iloc[0].trial
        selected.setdefault(f"trial_{int(best):04d}",[]).append("within_family_2025_ap")
    return selected


def main():
    protocol=json.loads((ROOT_OUT/"protocol.json").read_text(encoding="utf-8"))
    history=pd.read_csv(ROOT_OUT/"historical_screen.csv")
    assert len(history)>0 and not history.trial.duplicated().any()
    configs=choose_configs(len(protocol["configurations"]))
    for row in history.itertuples(index=False):
        spec=asdict(configs[row.trial])
        assert spec==protocol["configurations"][row.trial]
        for label,value in spec.items():
            fact=getattr(row,label)
            assert np.isclose(fact,value) if isinstance(value,float) else fact==value
    report={"planned":len(configs),"historical_candidates":len(history),
            "existing_before_extended_run":int((history.completed_utc<protocol["utc_open"]).sum()),
            "screen_2023_2024_min_trial":int(history.trial.min()),
            "screen_2023_2024_max_trial":int(history.trial.max()),
            "refined_2025":0,"selected_2026":0}
    screen=ROOT_OUT/"validation_2025.csv"
    frozen=ROOT_OUT/"selection_2025.json"
    if screen.is_file():
        known=pd.read_csv(screen)
        assert not known.trial.duplicated().any() and known.trial.isin(history.trial).all()
        report["refined_2025"]=len(known)
        if frozen.is_file():
            pick=json.loads(frozen.read_text(encoding="utf-8"))
            assert pick==expected_picks(known)
            report["selected_2026"]=len(pick)
            report["study_complete"]=(ROOT_OUT/"test_metrics.csv").is_file()
            if report["study_complete"]:
                chosen_scores=pd.read_csv(ROOT_OUT/"test_metrics.csv")
                assert set(chosen_scores.candidate)==set(pick)
                anchor=read(ROOT/"model_results/fv2_next_distribution_rank/test_fv2_direct_neuralprophet_both.csv")
                cohort=keys(anchor)
                calibration=keys(read(ROOT/"model_results/four_crop_exact7_factorial_direct_v01/arima/long/both/validation_raw.csv"))
                for candidate in pick:
                    forecast=read(ROOT_OUT/f"test_{candidate}.csv")
                    pd.testing.assert_frame_equal(cohort, keys(forecast),check_dtype=False)
                    valid=read(ROOT_OUT/"validation_forecasts"/f"{candidate}.csv")
                    pd.testing.assert_frame_equal(calibration,keys(valid),check_dtype=False)
                verify=chosen_scores.loc[chosen_scores.scope.eq("전체")].assign(roles=lambda p:p.candidate.map(
                    {cand:" | ".join(reasons) for cand,reasons in pick.items()}))
                verify.to_csv(SUMMARY/"extended_search_2026_verified.csv",index=False,encoding="utf-8-sig")
    (SUMMARY/"extended_search_audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()

