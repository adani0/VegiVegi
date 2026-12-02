"""Require a second market signal before withholding a high-volume LightGBM alert."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from combine_exact7_fno_lightgbm import FNO, verify
from core import sha, writejson
from evaluate_exact7_market_motion_rules import Fold, Gate, read
from window_external_cohort import DATE, TEST_START


LOW = ('up_share_lag3','median_price_lag3','within_lag3','market_support',
       'score_and_market_support',FNO)
HIGH = ('largest_share','share_shift_day7','absolute_mix_day7')


class Check(Fold):
    def __init__(self,known,issue,choice):
        self.breadth = Gate(**choice['rescue'])
        super().__init__(known,issue,(None,),(self.breadth,))
        self.fixed = self.send(choice['source'],None,self.breadth)
        self.signal = {}
        for key, tail in [('volume_vs_28','high'),*((f,'low') for f in LOW),*((f,'high') for f in HIGH)]:
            fractions=(.05,.10,.15,.20,.25,.35) if key=='volume_vs_28' else (.10,.25,.50,.70)
            for q in fractions:
                gate=Gate(key,tail,q)
                self.signal[(key,tail,q)] = self.rejection(gate)

    def apply(self, rule):
        if rule is None:
            return self.fixed.copy()
        volume,feature,tail,level,require_fno_disagreement=rule
        rejected = self.signal['volume_vs_28','high',volume] & self.signal[feature,tail,level]
        if require_fno_disagreement:
            rejected &= ~self.fno
        return self.fixed & ~(self.base & rejected)

    def compare(self, rule):
        sent=self.apply(rule)
        counts=self.metrics(sent)
        counts['original_tp_lost']=int((self.base&self.y&~sent).sum())
        counts['blocked_false']=int((self.fixed&~self.y&~sent).sum())
        return counts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--fno',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((args.parent/'protocol_before_test.json').read_text(encoding='utf-8'))
    parent_rule=protocol['selected']['short_breadth_rescue_only']
    daily=pd.read_csv(args.fno/'origin_market_features.csv',parse_dates=[DATE],float_precision='round_trip')
    daily['diffuse_price_support']=daily.up_share_lag3*(1.-daily.largest_share)
    daily['coverage_adjusted_breadth']=((daily.up_share_lag3+daily.up_share_day7)/2).where(
        daily.common_coverage_day7.ge(.8), daily.up_share_lag3)
    source=args.fno/'past_predictions.csv'
    past=read(source,daily)
    verify(past,811,72)
    if not past.resolved_at.lt(TEST_START).all() or sha(source)!=protocol['past_predictions_sha']:
        raise ValueError('Historical score records differ from the locked rescue plan')
    checks=[Check(past,past,parent_rule)]
    checks.extend(Check(past[past.resolved_at.lt(pd.Timestamp(fold))],issue,parent_rule)
                  for fold,issue in list(past.groupby('fold'))[1:])
    grid=[None,*[(q,key,tail,level,agree) for q,(key,tail),level,agree in product(
        (.05,.10,.15,.20,.25,.35), [*((x,'low') for x in LOW),*((x,'high') for x in HIGH)],
        (.10,.25,.50,.70),(True,False))]]
    records=[(rule,[check.compare(rule) for check in checks]) for rule in grid]
    protected=[r for r in records if all(x['base_lost']==x['extra_lost']==0 for x in r[1])]

    def stability(record):
        pool,first,second=record[1]
        return min(pool['blocked_false'],first['blocked_false'],second['blocked_false']),+            pool['blocked_false']+first['blocked_false']+second['blocked_false']

    def total(record):
        pool,first,second=record[1]
        return first['blocked_false']+second['blocked_false'],pool['blocked_false']

    primary=max(protected,key=stability,default=records[0])
    best_total=max(protected,key=total,default=records[0])
    strict=max([r for r in protected if all(x['original_tp_lost']==0 for x in r[1])],
               key=stability,default=records[0])
    selected=dict(rescue_only=records[0],stable_market_veto=primary,
                  most_removed_market_veto=best_total,no_historical_tp_lost=strict)
    writejson(args.out/'protocol_before_test.json',dict(
        target_days=7,gain=.20,n_rules=len(grid),past_sha=sha(source),parent_rule=parent_rule,
        past_last_label=past.resolved_at.max(),
        chosen={k:dict(spec=v[0],past=v[1]) for k,v in selected.items()}))
    pd.DataFrame([dict(rule=str(r),pooled=b,quarter_one=q1,quarter_two=q2)
                  for r,(b,q1,q2) in records]).to_csv(args.out/'past_rules.csv',index=False)
    print('Conditional rules frozen', {k:v[0] for k,v in selected.items()},flush=True)
    test=read(args.fno/'test_predictions.csv',daily)
    verify(test,464,68)
    check=Check(past,test,parent_rule)
    if (check.base_hits.sum(),check.target_hits.sum(),check.base_fp)!=(24,2,61):
        raise ValueError('The comparison baseline changed')
    rows=[]
    for name,(rule,_) in selected.items():
        sent=check.apply(rule)
        result=check.compare(rule)
        rows.append(dict(method=name,qualifies=result['fp']<61 and result['base_lost']==result['extra_lost']==0,
                         **result))
        test[name+'_alert']=sent
    results=pd.DataFrame(rows)
    for name,table in [('test_metrics',results),('test_predictions',test)]:
        table.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(results.to_string(index=False))


if __name__=='__main__':
    main()
