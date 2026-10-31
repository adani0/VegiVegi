"""Verify actual downloads, time joins, model sample parity and LLM traces."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from run_current_session_models import report_features,OUT,DATA,ROOT

def main():
    checks={}
    docs=pd.read_csv(DATA/'krei/documents.csv')
    assert len(docs)==68 and not docs.duplicated(['category','year','month']).any()
    for r in docs.itertuples():
        p=Path(r.local_pdf)
        assert p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==r.sha256
    checks['68_original_crop_reports_with_verified_hashes']=True
    f=pd.read_csv(DATA/'national_joined.csv',parse_dates=['경매일자','future_date','available_date','annual_available_date'])
    assert len(f)==3110
    assert (f.available_date<=f['경매일자']).all()
    mask=f.annual_available_date.notna()
    assert (f.loc[mask,'annual_available_date']<=f.loc[mask,'경매일자']).all()
    checks['all_report_and_annual_assumption_dates_asof']=True
    obs=pd.read_csv(DATA/'weather/region_observed.csv',parse_dates=['date'])
    for _,g in obs.groupby('region'):
        g=g.sort_values('date')
        expected=g.precipitation_sum.shift(1).rolling(3,min_periods=3).sum()
        assert np.allclose(g.rain_prev3_sum,expected,equal_nan=True)
    checks['regional_rain_t_minus3_through_t_minus1']=True
    runs=pd.read_csv(DATA/'weather/single_run_forecasts.csv',parse_dates=['origin_date','forecast_date','run_utc'])
    assert (runs.hours==24).all() and runs.rain_mm.notna().all()
    assert (runs.forecast_date>runs.origin_date).all()
    assert (runs.run_utc+pd.Timedelta(hours=15)<=runs.origin_date+pd.Timedelta(hours=23,minutes=59)).all()
    checks['explicit_single_runs_dates_and_full_forecast_days']=True
    # Regression against a concrete incorrect production/shipment association.
    sample=pd.DataFrame([dict(item='배추',document='test',page=1,
        available_date=pd.Timestamp('2024-01-01'),url='test',
        text='생산량 및 저장량 증가로 전년 대비 출하량 증가\n출하량: 전년 대비 8.7% 증가')])
    parsed=report_features(sample).iloc[0]
    assert pd.isna(parsed.report_production_yoy) and parsed.report_shipment_yoy==8.7
    checks['production_not_confused_with_shipment']=True
    metrics=pd.read_csv(OUT/'new_sources_metrics.csv')
    assert len(metrics)==52 and not metrics.duplicated(['item','model','feature_set']).any()
    assert np.isfinite(metrics[['average_precision','recall','f1','accuracy']]).all().all()
    for _,g in metrics.groupby('item'):
        assert g.n.nunique()==1 and g.positives.nunique()==1
    checks['52_new_source_and_bayesian_comparisons']=True
    annual=pd.read_csv(DATA/'production/annual_production.csv')
    green=annual[annual.item=='대파'].iloc[0]
    assert green.year==2022 and green.production_thousand_t==324.056 and green.area_thousand_ha==10.55
    checks['green_onion_is_separate_from_combined_scallion_total']=True
    tasks=json.loads((OUT/'llm_tasks.json').read_text(encoding='utf-8'))
    assert len(tasks)==128 and len({t['task_id'] for t in tasks})==128
    assert all(t['report_available_date']<=t['date']<t['target_date'] for t in tasks)
    checks['128_label_independent_LLM_tasks_with_asof_evidence']=True
    meta=json.loads((OUT/'llm_run_manifest.json').read_text())
    logs=pd.read_json(OUT/meta['inference_log'],lines=True).drop_duplicates(['task_id','mode'],keep='last')
    assert len(logs)==384 and logs.probability.notna().all() and logs.probability.between(0,1).all()
    for r in logs.itertuples():
        assert '"actual"' not in r.prompt and '"target_date"' not in r.prompt
        assert hashlib.sha256(r.prompt.encode()).hexdigest()==r.prompt_sha256
    checks['384_actual_local_LLM_calls_valid_probabilities_no_outcome_prompt']=True
    preds=pd.read_csv(OUT/'new_sources_predictions.csv')
    baseline=preds[(preds.feature_set=='combined')&(preds.model=='ExtraTrees')]
    for t in tasks:
        if t['role']!='test':continue
        r=baseline[(baseline.item==t['item'])&(baseline['경매일자']==t['date'])].iloc[0]
        assert np.isclose(r.score,t['numerical_probability']) and r.spike_label==t['actual']
    checks['LLM_numerical_comparator_matches_saved_heldout_model']=True
    sim=pd.read_csv(OUT/'paper1_bayesian_simulation.csv')
    assert len(sim)==90 and (sim.error_mean>=0).all()
    checks['paper1_equation_simulation_three_noise_cases']=True
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    paths=[p for p in (ROOT/'scripts').glob('*.py') if any(k in p.name for k in ['current_session','local_event','single_run'])]
    (OUT/'code_hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2),encoding='utf-8')
    print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
