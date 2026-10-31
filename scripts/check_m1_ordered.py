"""Check saved experiment coverage, targets, and temporal transforms."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import run_m1_ordered as m
from run_m1_external_followup import drought_transform

def main():
    p=m.OUT
    checks={}
    clean,n=m.prepare()
    q=pd.read_csv(p/'01_cleaning_counts.csv')
    assert q.before.sum()==92243 and q.after.sum()==92239
    checks['cleaning_rows']=True
    for name,count,keys in [('03_core_metrics',48,['item','feature_set','model']),
        ('04_sensitivity_metrics',144,['item','feature_set','model','horizon','spike']),
        ('05_supplement_metrics',48,['item','model','variant'])]:
        d=pd.read_csv(p/(name+'.csv'));assert len(d)==count and not d.duplicated(keys).any()
        assert np.isfinite(d[['average_precision','precision','recall','f1','accuracy']]).all().all()
        checks[name+'_coverage']=True
    manifest=json.loads((p/'03_feature_manifest.json').read_text(encoding='utf-8'))
    for config in manifest.values():
        for cols in config.values():
            assert len(cols)==len(set(cols))
            assert not any(c.startswith('future') or c=='spike_label' for c in cols)
            assert not any(c.startswith(('price_','volume_','markets_')) and c.rsplit('_',1)[-1] in {'2','21','28'} for c in cols)
    checks['feature_allowlist_and_M1_windows']=True
    s=pd.read_csv(p/'05_supplement_metrics.csv')
    paired=s[s.variant=='control'].merge(s[s.variant=='pooled_oof'],on=['item','model'],suffixes=('_control','_oof'))
    assert np.allclose(paired.average_precision_control,paired.average_precision_oof)
    checks['OOF_changes_threshold_not_AP']=True
    pred=pd.read_csv(p/'03_core_predictions.csv',parse_dates=['경매일자','future_date'])
    assert (pred['경매일자']>=m.old.TEST_START).all()
    for item in m.old.ITEMS:
        f,_=m.features(n[n['품목명']==item]);tr,va,tv,te=m.split(f)
        assert tr.future_date.max()<va['경매일자'].min()
        assert tv.future_date.max()<te['경매일자'].min()
        check=pred[(pred.item==item)&(pred.feature_set=='price_only')&(pred.model=='LogisticRegression')]
        assert np.array_equal(check.spike_label,te.spike_label.astype(int))
    checks['national_target_and_purge']=True
    ext=pd.read_csv(p/'06_market_external/metrics.csv')
    assert len(ext)==40 and not ext.duplicated(['item','model','feature_set']).any()
    for _,g in ext.groupby(['item','model']):
        assert g.n.nunique()==1 and g.positives.nunique()==1
    checks['external_same_test_samples']=True
    # Perturb holdout soil moisture radically. Training normalization must stay
    # unchanged and the held-out transform must use the original train moments.
    train=pd.DataFrame({'도매시장코드':[1,1], 'month_number':[1,1],
        '경매일자':pd.to_datetime(['2024-01-01','2024-01-02']),
        '토양수분_직전3일평균':[1.,3.]})
    test=train.iloc[:1].copy();test['경매일자']=pd.to_datetime(['2026-01-01']);test['토양수분_직전3일평균']=100.
    a,b=drought_transform(train,test)
    test['토양수분_직전3일평균']=1000.
    c,d=drought_transform(train,test)
    assert np.allclose(a.drought_train_z,c.drought_train_z)
    assert np.isclose(d.drought_train_z.iloc[0],(2.-1000.)/np.sqrt(2.))
    checks['drought_holdout_invariance']=True
    (p/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    hashes={s.name:hashlib.sha256(s.read_bytes()).hexdigest() for s in (m.ROOT/'scripts').glob('*m1*.py')}
    (p/'code_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
