"""Preserve existing and cabbage-only alerts with past-calibrated market confirmation."""
import argparse
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from combine_exact7_fno_lightgbm import EPISODE, FNO, LGB, Calibration, Validation, verify
from core import sha, writejson
from evaluate_window_external_fno_qwen import model_cuts
from exact7_market_motion import MARKET, MOTION, VOLUME_MIX, load
from fit_exact7_fno_market_motion import GROUPS
from window_external_cohort import DATE, KEYS, PRICE, VOLUME, TEST_START


SCOPES = ('original_fno','price_fno','volume_fno','joint_fno','majority_fno','original_and_new')
LEARNED = ('market_support','score_and_market_support')
GUARD_FIELDS = ('up_share_lag3','up_share_day7','within_day7','fixed_day7','volume_vs_weekday',
                'volume_vs_28','largest_share','share_shift_day7','absolute_mix_day7',*LEARNED)
BREADTH_FIELDS = ('up_share_lag1','up_share_lag3','median_price_lag3','within_lag3',
                  'coverage_adjusted_breadth','diffuse_price_support')


@dataclass(frozen=True)
class Gate:
    feature: str
    tail: str
    fraction: float
    only_fno_disagrees: bool = False


FEATURE_GATES = tuple(Gate(f,t,q) for f,t,q in product(GUARD_FIELDS,('low','high'),(.10,.25))
                      if f not in LEARNED or t == 'low')
BASE_GATES = (None,*FEATURE_GATES,*(Gate(g.feature,g.tail,g.fraction,True) for g in FEATURE_GATES))
RESCUE_GATES = (None,*FEATURE_GATES)
BREADTH_RESCUE = tuple(Gate(key,'low',q) for key,q in product(BREADTH_FIELDS,(.35,.50,.65,.80)))
BREADTH_GUARDS = tuple(Gate(key,direction,q,disagree)
                       for key,direction,q,disagree in product(
                           ('up_share_lag3','coverage_adjusted_breadth','volume_vs_28','largest_share',
                            'share_shift_day7'),('low','high'),(.05,.15,.20),(False,True)))


class Fold:
    def __init__(self, known, issue, base_gates=BASE_GATES, rescue_gates=RESCUE_GATES):
        self.issue = issue
        calibration=Calibration(known)
        current=Validation(calibration,issue)
        self.base, self.fno, self.y = current.base, current.fno, current.y
        self.cabbage = issue.item.eq('배추').to_numpy()
        self.extra = self.fno & self.cabbage & ~self.base
        self.ids, self.keys = pd.factorize(pd.MultiIndex.from_frame(issue.loc[self.y,EPISODE]))
        self.base_hits = self.hits(self.base)
        self.target_hits = self.hits(self.extra) & ~self.base_hits
        self.base_fp = int((self.base & ~self.y).sum())
        self.cuts = model_cuts(known,GROUPS)
        self.alerts = {'original_fno':self.fno}
        for key,new_key in zip(list(GROUPS),('price_fno','volume_fno','joint_fno'),strict=True):
            self.alerts[new_key] = issue[key].ge(issue.item.map(self.cuts[key])).to_numpy()
        new_alerts = np.stack([self.alerts[k] for k in ('price_fno','volume_fno','joint_fno')])
        self.alerts['majority_fno'] = (new_alerts.sum(axis=0)+self.fno) >= 2
        self.alerts['original_and_new'] = self.fno & new_alerts.any(axis=0)
        self.known = known.copy()
        self.scored = issue.copy()
        self.learned = {}
        for name, columns in zip(LEARNED,[list(GUARD_FIELDS[:-2]),[*GUARD_FIELDS[:-2],LGB,FNO]],strict=True):
            estimator = make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),
                                      LogisticRegression(C=.1,max_iter=350))
            estimator.fit(known[columns],known.spike_label)
            self.known[name] = estimator.predict_proba(known[columns])[:,1]
            self.scored[name] = estimator.predict_proba(issue[columns])[:,1]
            self.learned[name] = estimator
        self.base_gates = {gate:self.rejection(gate)&self.base for gate in base_gates}
        self.rescue_gates = {gate:self.rejection(gate) for gate in rescue_gates}

    def hits(self, mask):
        return np.bincount(self.ids,weights=mask[self.y],minlength=len(self.keys)).astype(bool)

    def rejection(self, gate):
        if gate is None:
            return np.zeros(len(self.issue),dtype=bool)
        limits = self.gate_cutoff(gate)
        values = self.scored[gate.feature]
        cut = self.issue.item.map(limits)
        reject = values.lt(cut) if gate.tail == 'low' else values.gt(cut)
        if gate.only_fno_disagrees:
            reject &= ~self.fno
        return reject.to_numpy()

    def gate_cutoff(self, gate):
        levels = self.known.loc[self.known.spike_label.eq(0)].groupby('item')[gate.feature]
        return levels.quantile(gate.fraction if gate.tail == 'low' else 1.-gate.fraction).to_dict()

    def send(self, source, guard, rescue):
        base = self.base & ~self.base_gates[guard]
        if source == 'none':
            return base
        extra = self.alerts[source] & self.cabbage & ~self.base
        return base | (extra & ~self.rescue_gates[rescue])

    def metrics(self, sent):
        found = self.hits(sent)
        tp, fp = int((sent & self.y).sum()), int((sent & ~self.y).sum())
        return dict(tp=tp,fp=fp,episodes=int(found.sum()),base_kept=int((found&self.base_hits).sum()),
                    base_lost=int((~found&self.base_hits).sum()),extra_kept=int((found&self.target_hits).sum()),
                    extra_lost=int((~found&self.target_hits).sum()),extra_total=int(self.target_hits.sum()),
                    fp_saved=self.base_fp-fp)


def fit(past, base_gates, rescue_gates):
    pooled=Fold(past,past,base_gates,rescue_gates)
    forward = [Fold(past[past.resolved_at.lt(pd.Timestamp(fold))],current,base_gates,rescue_gates)
               for fold,current in list(past.groupby('fold'))[1:]]
    if any(not fold.known.resolved_at.lt(fold.issue[DATE].min()).all() for fold in forward):
        raise ValueError('A historical validation used outcomes not finalized before its dates')
    trials = []
    grid = [('none',gate,None) for gate in base_gates]
    grid.extend(product(SCOPES,base_gates,rescue_gates))
    for source,guard,rescue in grid:
        p=pooled.metrics(pooled.send(source,guard,rescue))
        future = [v.metrics(v.send(source,guard,rescue)) for v in forward]
        f={k:sum(x[k] for x in future) for k in p}
        trials.append((source,guard,rescue,p,f))
    return pooled,trials


def select(trials):
    def protect(row):
        return all(m['base_lost']==m['extra_lost']==0 for m in row[3:])

    def saved(row):
        return row[4]['fp_saved'],row[3]['fp_saved']

    def choose(options):
        return max(options,key=saved,default=None)

    full=[x for x in trials if protect(x)]
    short_confirmation=[x for x in full if x[2] in BREADTH_RESCUE]
    return {
        'market_joint_goal':choose([x for x in full if min(saved(x))>0]),
        'protected_least_false':choose(full),
        'protected_old_fno':choose([x for x in full if x[0]=='original_fno']),
        'protected_new_fno':choose([x for x in full if x[0] in SCOPES[1:]]),
        'short_breadth_confirmed':choose(short_confirmation),
        'short_breadth_rescue_only':choose([x for x in short_confirmation if x[1] is None]),
        'lightgbm_confirmed':choose([x for x in trials if x[0]=='none'
                                    and all(m['base_lost']==0 for m in x[3:])]),
    }


def encode(row):
    if row is None:
        return None
    source,guard,rescue,pooled,forward=row
    return dict(source=source,guard=asdict(guard) if guard else None,rescue=asdict(rescue) if rescue else None,
                pooled=pooled,forward=forward)


def detail(test, daily, future, trades, extra):
    selected=test.loc[extra,KEYS+['spike_label',LGB,FNO,*GROUPS]]
    cases=selected.merge(daily,on=KEYS,validate='one_to_one').merge(
        future.rename(columns={c:'future_'+c for c in future if c not in KEYS}),on=KEYS,validate='one_to_one')
    cases=cases.rename(columns={'future_future_volume_ratio':'future_volume_ratio','future_actual_return':'actual_return'})
    if (len(cases),int(cases.spike_label.sum())) != (14,2):
        raise ValueError('The two known hits and twelve false alerts must reproduce')
    positions=[]
    for lag in (-7,0,7):
        positions.append(selected[KEYS].rename(columns={DATE:'origin_date'}).assign(
            offset=lag,**{DATE:selected[DATE]+pd.Timedelta(days=lag)}))
    days=pd.concat(positions,ignore_index=True)
    paths=days.merge(trades,on=KEYS,validate='many_to_many')
    paths['market_share']=paths[VOLUME].where(paths.valid_market_price&paths[VOLUME].gt(0))
    paths['market_share']=paths.market_share/paths.groupby(['item','origin_date','offset']).market_share.transform('sum')
    paths=paths[['item','origin_date','offset',DATE,MARKET,'website_market',PRICE,VOLUME,'market_share','valid_market_price']]
    return cases,paths


def read(path,daily):
    rows=pd.read_csv(path,parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    fields = list(dict.fromkeys((*MOTION,*VOLUME_MIX,*BREADTH_FIELDS)))
    return rows.merge(daily[KEYS+fields],on=KEYS,validate='one_to_one')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fno',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--breadth-confirmation',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    daily,future,trades=load()
    reliable = daily.common_coverage_day7.ge(.8)
    daily['coverage_adjusted_breadth'] = ((daily.up_share_lag3+daily.up_share_day7)/2).where(
        reliable,daily.up_share_lag3)
    daily['diffuse_price_support'] = daily.up_share_lag3*(1.-daily.largest_share)
    base_gates=(*BASE_GATES,*BREADTH_GUARDS) if args.breadth_confirmation else BASE_GATES
    rescue_gates=(*RESCUE_GATES,*BREADTH_RESCUE) if args.breadth_confirmation else RESCUE_GATES
    past_path=args.fno/'past_predictions.csv'
    past=read(past_path,daily)
    verify(past,811,72)
    if not past.resolved_at.lt(TEST_START).all():
        raise ValueError('A test outcome has entered market confirmation')
    pooled,trials=fit(past,base_gates,rescue_gates)
    selected=select(trials)
    table=pd.json_normalize([encode(r) for r in trials])
    table.to_csv(args.out/'past_rule_grid.csv',index=False,encoding='utf-8-sig')
    writejson(args.out/'protocol_before_test.json',dict(
        target_days=7,target_gain=.20,scopes=SCOPES,market_gate_features=GUARD_FIELDS,
        short_confirmation_features=BREADTH_FIELDS if args.breadth_confirmation else (),
        last_calibration_outcome=past.resolved_at.max(),past_predictions_sha=sha(past_path),
        source_script_sha=sha(Path(__file__)),source_feature_sha=sha(Path(__file__).with_name('exact7_market_motion.py')),
        n_rules=len(trials),new_fno_component_thresholds=pooled.cuts,
        selected={k:encode(v) for k,v in selected.items()},
        market_thresholds={k:{f:pooled.gate_cutoff(gate) for f,gate in zip(('guard','rescue'),v[1:3]) if gate is not None}
                           for k,v in selected.items() if v is not None}))
    print('Historical selection frozen', {k:encode(v) for k,v in selected.items()},flush=True)

    test=read(args.fno/'test_predictions.csv',daily)
    verify(test,464,68)
    check=Fold(past,test,base_gates,rescue_gates)
    if (check.base_hits.sum(),check.target_hits.sum(),check.base_fp)!=(24,2,61) or len(check.keys)!=33:
        raise ValueError('The comparison baseline changed')
    for key in (LGB,FNO,*GROUPS):
        expected=check.base if key==LGB else check.fno if key==FNO else check.alerts[
            {'motion_fno':'price_fno','volume_fno':'volume_fno','joint_fno':'joint_fno'}[key]]
        if not np.array_equal(expected,test['alert_'+key]):
            raise ValueError(f'The past-only cutoff did not reproduce for {key}')
    actions={'lightgbm':check.base, 'old_fno_cabbage':check.base|check.extra}
    actions.update({k+'_cabbage':check.send(k,None,None) for k in SCOPES[1:]})
    actions.update({k:check.send(*v[:3]) for k,v in selected.items() if v is not None})
    episodes=test.loc[check.y,EPISODE+[DATE,'resolved_at']].groupby(EPISODE).agg(
        first_origin=(DATE,'min'),last_origin=(DATE,'max'),first_endpoint=('resolved_at','min'),
        last_endpoint=('resolved_at','max')).reset_index()
    targets=set(check.keys[check.target_hits])
    episodes['target_cabbage']=np.array([k in targets for k in episodes[EPISODE].itertuples(index=False,name=None)])
    rows=[]
    for key,action in actions.items():
        m=check.metrics(action)
        alerts=m['fp']+m['tp']
        rows.append(dict(policy=key,alerts=alerts,precision=m['tp']/alerts,
                         qualifies=m['base_lost']==m['extra_lost']==0 and m['fp']<61,**m))
        first=test.loc[action&check.y].groupby(EPISODE)[DATE].min().rename(key+'_first').reset_index()
        episodes=episodes.merge(first,on=EPISODE,how='left',validate='one_to_one')
        test[key+'_alert']=action
    cases,paths=detail(test,daily,future,trades,check.extra)
    summary=pd.DataFrame(rows)
    for name,frame in [('test_metrics',summary),('episode_comparison',episodes),('test_predictions',test),
                       ('market_case_diagnostics',cases),('market_case_paths',paths)]:
        frame.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
