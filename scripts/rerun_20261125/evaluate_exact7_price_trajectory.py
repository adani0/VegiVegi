"""Test past-calibrated market-price vetoes on the locked 63-FP exact-day policy."""
import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from combine_exact7_fno_lightgbm import EPISODE, FNO, LGB, Calibration, verify
from core import sha, writejson
from evaluate_exact7_market_motion_rules import Fold, Gate
from exact7_market_motion import MARKET, NATIONAL, TRADES, read_markets
from window_external_cohort import DATE, KEYS, PRICE, TEST_START, VOLUME


HORIZONS = ('lag1','lag3','day7')
COLUMNS = tuple(f'{field}_{lag}' for field,lag in product(
    ('up_share','up_weight','median_price','within','fixed','price_iqr'), HORIZONS))
DERIVED = ('short_turn','market_persistence','breadth_turn','weighted_breadth_gap','price_weight_gap')
MARKET_SCORES = ('price_logistic','price_boosted')
DISPLAY = ('up_share_lag1','up_share_lag3','up_share_day7','median_price_lag3','median_price_day7',
           'within_lag3','within_day7','short_turn','market_persistence','breadth_turn','price_weight_gap')


@dataclass(frozen=True)
class Rule:
    signal: str
    tail: str
    quantile: float
    ceiling: float
    population: str
    recent_alert_days: int = 0
    compare_retained_score: str = 'none'


def features(path):
    daily=pd.read_csv(path,parse_dates=[DATE],float_precision='round_trip').sort_values(KEYS)
    for lag in HORIZONS:
        reliable=daily[f'common_coverage_{lag}'].ge(.8)
        columns=[x for x in COLUMNS if x.endswith('_'+lag)]
        daily[columns]=daily[columns].where(reliable,axis=0)
    daily['short_turn']=daily.within_lag1-daily.within_lag3/3.
    daily['market_persistence']=daily[['up_share_lag1','up_share_lag3','up_share_day7']].mean(axis=1,skipna=True)
    daily['breadth_turn']=daily.up_share_lag3-daily.up_share_day7
    daily['weighted_breadth_gap']=daily.up_weight_lag3-daily.up_share_lag3
    daily['price_weight_gap']=daily.within_lag3-daily.median_price_lag3
    daily['coverage_adjusted_breadth']=((daily.up_share_lag3+daily.up_share_day7)/2).where(
        daily.common_coverage_day7.ge(.8),daily.up_share_lag3)
    # Reproduce the locked rule on its original, unmasked short-window breadth.
    original=pd.read_csv(path,usecols=KEYS+['up_share_lag3'],parse_dates=[DATE],
                         float_precision='round_trip').sort_values(KEYS)
    if not original[KEYS].reset_index(drop=True).equals(daily[KEYS].reset_index(drop=True)):
        raise ValueError('Raw market dates were reordered')
    daily['diffuse_price_support']=original.up_share_lag3.to_numpy()*(1.-daily.largest_share)
    labels=pd.read_csv(NATIONAL,usecols=KEYS+['target_date','spike20'],parse_dates=[DATE,'target_date'],
                       float_precision='round_trip')
    return daily.merge(labels,on=KEYS,validate='one_to_one')


def auxiliary(daily, issue, cutoff):
    train=daily.loc[daily.spike20.notna()&daily.target_date.lt(cutoff)]
    if not train.target_date.max()<issue[DATE].min():
        raise ValueError('Auxiliary model trained on a still-unresolved price')
    raw=[*COLUMNS,*DERIVED]
    crops=sorted(daily.item.unique())
    x=lambda f: np.column_stack([f[raw],*(f.item.eq(crop) for crop in crops)])
    logistic=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),
                          LogisticRegression(C=.1,max_iter=400))
    trees=LGBMClassifier(n_estimators=200,num_leaves=9,min_child_samples=55,learning_rate=.04,
                         reg_lambda=1,n_jobs=2,verbosity=-1,random_state=61,
                         deterministic=True,force_col_wise=True)
    fitted=issue.copy()
    for name,model in zip(MARKET_SCORES,(logistic,trees),strict=True):
        fitted[name]=model.fit(x(train),train.spike20).predict_proba(x(issue))[:,1]
    return fitted


def attach(path,daily):
    issued=pd.read_csv(path,parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    return issued.merge(daily,on=KEYS,validate='one_to_one')


class Audit(Fold):
    def __init__(self, known, issue, parent):
        rescue=Gate(**parent['rescue'])
        # The earlier Fold needs its unchanged auxiliary fields; the present vetoes use price inputs.
        super().__init__(known,issue,(None,),(rescue,))
        self.fixed=self.send(parent['source'],None,rescue)
        self.rescue=~self.base & self.fixed
        self.unscoped_rescue=self.alerts[parent['source']] & ~self.base & ~self.rescue_gates[rescue]
        self.parent_hits=self.hits(self.fixed)
        calibration=Calibration(known)
        self.base_nearness=calibration.ranks(issue)[:,0]
        self.base_known=known[LGB].ge(known.item.map(calibration.base_cuts[LGB]))
        self.thresholds={}
        self.guards={}
        self.dates=issue[DATE].to_numpy(dtype='datetime64[D]').astype('int64')
        self.risk=issue[[LGB,FNO]].to_numpy()
        self.alert_indices=[]
        for positions in issue.groupby('item').indices.values():
            flags=positions[self.fixed[positions]]
            self.alert_indices.append(flags[np.argsort(self.dates[flags])])

    def threshold(self, rule):
        if rule is None:
            return {}
        key=(rule.signal,rule.tail,rule.quantile,rule.population)
        if key not in self.thresholds:
            neg=self.known.spike_label.eq(0)
            if rule.population=='alerts':
                neg &= self.base_known
            q=rule.quantile if rule.tail=='low' else 1.-rule.quantile
            groups=self.known.loc[neg].groupby('item')[rule.signal]
            levels=groups.quantile(q)
            self.thresholds[key]=levels.where(groups.count().ge(8)).to_dict()
        return self.thresholds[key]

    def blocked(self, rule):
        if rule is None:
            return np.zeros(len(self.issue),dtype=bool)
        if rule not in self.guards:
            cut=self.issue.item.map(self.threshold(rule))
            data=self.issue[rule.signal]
            fail=data.lt(cut) if rule.tail=='low' else data.gt(cut)
            candidates=self.base & fail.to_numpy() & (self.base_nearness<=rule.ceiling)
            self.guards[rule]=(self.repeat_filter(candidates,rule.recent_alert_days,rule.compare_retained_score)
                               if rule.recent_alert_days else candidates)
        return self.guards[rule]

    def repeat_filter(self, candidates, days, compare):
        blocked=np.zeros(len(candidates),dtype=bool)
        for positions in self.alert_indices:
            last=None
            for idx in positions:
                if (candidates[idx] and last is not None and self.dates[idx]-self.dates[last]<=days
                        and self.is_redundant(idx,last,compare)):
                    blocked[idx]=True
                else:
                    last=idx
        return blocked

    def is_redundant(self,today,last,compare):
        if compare=='none':
            return True
        increases=self.risk[today]>self.risk[last]
        return not (increases.any() if compare=='both' else increases[0])

    def measures(self, rule, item=None):
        scope=self.issue.item.eq(item).to_numpy() if item is not None else np.ones(len(self.issue),dtype=bool)
        blocked=self.blocked(rule)&scope
        hit=self.hits(self.fixed & ~blocked)
        dropped=self.parent_hits&~hit
        return dict(fp_removed=int((blocked&~self.y).sum()),tp_removed=int((blocked&self.y).sum()),
                    lost=int(dropped.sum()),known_tp=int((self.base&self.y&scope).sum()))


def trial_rules():
    signals=(*COLUMNS,*DERIVED,*MARKET_SCORES)
    return [None,*[Rule(signal,tail,q,limit,population)
                   for signal,tail,q,limit,population in product(
                       signals,('low','high'),(.05,.10,.20,.30,.40),(.93,.96,1.),('all','alerts'))
                   if signal not in MARKET_SCORES or tail=='low']]


def repeated_rules(compare=('none',)):
    signals=('up_share_lag1','up_share_lag3','median_price_lag3','within_lag3','fixed_day7',
             'breadth_turn','market_persistence','price_weight_gap',*MARKET_SCORES)
    return [None,*[Rule(signal,tail,q,1.,population,days,guard)
                   for signal,tail,q,population,days,guard in product(
                       signals,('low','high'),(.10,.20,.30,.40,.55),('all','alerts'),(1,2,3),compare)
                   if signal not in MARKET_SCORES or tail=='low']]


def choose(records, strict=False, family=None, near_only=False):
    feasible=[]
    for rule,metrics in records:
        if rule is None:
            continue
        if family is not None and (rule.signal in MARKET_SCORES) != (family=='learner'):
            continue
        if near_only and rule.ceiling==1.:
            continue
        if any(x['lost'] or (strict and x['tp_removed']) for x in metrics):
            continue
        saved=[x['fp_removed'] for x in metrics]
        if saved[0]>0 and sum(saved[1:])>0 and sum(x['known_tp'] for x in metrics[1:])>0:
            feasible.append((rule,metrics))
    if not feasible:
        return records[0]

    def score(record):
        rule,metrics=record
        pool,first,second=(x['fp_removed'] for x in metrics)
        return min(pool,first,second),min(pool,first+second),first+second,pool,-rule.quantile

    return max(feasible,key=score)


def table_for(audit, actions):
    summaries=[]
    episodes=audit.issue.loc[audit.y,EPISODE+[DATE,'resolved_at']].groupby(EPISODE).agg(
        first_origin=(DATE,'min'),last_origin=(DATE,'max'),first_actual=('resolved_at','min'),
        last_actual=('resolved_at','max')).reset_index()
    for name,mask in actions.items():
        first=audit.issue.loc[audit.y&mask].groupby(EPISODE)[DATE].min().rename(name+'_first').reset_index()
        episodes=episodes.merge(first,on=EPISODE,how='left',validate='one_to_one')
    for name,mask in actions.items():
        lost=episodes.fixed_63_first.notna()&episodes[name+'_first'].isna()
        added=episodes.fixed_63_first.isna()&episodes[name+'_first'].notna()
        for crop in ('ALL',*sorted(audit.issue.item.unique())):
            market=audit.issue.item.eq(crop).to_numpy() if crop!='ALL' else np.ones(len(mask),dtype=bool)
            group=episodes.item.eq(crop) if crop!='ALL' else pd.Series(True,index=episodes.index)
            chosen=mask & market
            tp,fp=int((audit.y&chosen).sum()),int((~audit.y&chosen).sum())
            summaries.append(dict(method=name,item=crop,alerts=tp+fp,tp=tp,fp=fp,
                                  precision=tp/(tp+fp) if tp+fp else np.nan,
                                  episodes=int((group&episodes[name+'_first'].notna()).sum()),
                                  fixed_episodes_lost=int((group&lost).sum()),
                                  fixed_episodes_added=int((group&added).sum()),
                                  base_and_cabbage_preserved=not (group&lost).any(),
                                  first_delayed=int((group&episodes[name+'_first'].gt(episodes.fixed_63_first)).sum())))
    return pd.DataFrame(summaries),episodes


def diagnostics(audit, test, daily):
    rows=test.loc[audit.base, [*KEYS,'spike_label',LGB,*DISPLAY,*MARKET_SCORES]].copy()
    summaries=[]
    for item,group in rows.groupby('item'):
        for kind,sets in group.groupby('spike_label'):
            for field in (*DISPLAY,*MARKET_SCORES):
                x=sets[field].dropna()
                summaries.append(dict(item=item,hit=kind,signal=field,n=len(sets),valid=len(x),
                                      median=x.median(),q25=x.quantile(.25),q75=x.quantile(.75)))
    markers=[]
    for item,group in daily.groupby('item'):
        dates=group[DATE].sort_values()
        moves=pd.DataFrame({DATE:dates,'item':item,'lag1':dates.shift(),
                            'lag3':dates.shift(3),'day7':dates-pd.Timedelta(days=7)})
        markers.append(moves)
    past_days=rows[KEYS+['spike_label']].merge(pd.concat(markers),on=KEYS,validate='one_to_one')
    snapshots=past_days.rename(columns={DATE:'origin_date'}).assign(origin=lambda x:x.origin_date).melt(
        id_vars=['item','origin_date','spike_label'],value_vars=['origin',*HORIZONS],
        var_name='time',value_name=DATE).dropna(subset=[DATE])
    trades=read_markets(TRADES)
    complete=snapshots.merge(trades,on=KEYS,validate='many_to_many')
    complete['share']=complete[VOLUME].where(complete.valid_market_price&complete[VOLUME].gt(0))
    complete['share']/=complete.groupby(['item','origin_date','time']).share.transform('sum')
    fields=['item','origin_date','spike_label','time',DATE,MARKET,'website_market',PRICE,VOLUME,
            'share','valid_market_price']
    return rows,pd.DataFrame(summaries),complete[fields]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--fno',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--use-repeats',action='store_true')
    parser.add_argument('--protect-new-risk',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((args.parent/'protocol_before_test.json').read_text(encoding='utf-8'))
    locked=protocol['selected']['short_breadth_rescue_only']
    feature_path=args.fno/'origin_market_features.csv'
    daily=features(feature_path)
    source=args.fno/'past_predictions.csv'
    past0=attach(source,daily)
    verify(past0,811,72)
    if not past0.resolved_at.lt(TEST_START).all() or sha(source)!=protocol['past_predictions_sha']:
        raise ValueError('Earlier outcome source changed')
    past=pd.concat([auxiliary(daily,g,pd.Timestamp(fold))
                    for fold,g in past0.groupby('fold')],ignore_index=True)
    checks=[Audit(past,past,locked)]
    checks.extend(Audit(past[past.resolved_at.lt(pd.Timestamp(fold))],issue,locked)
                  for fold,issue in list(past.groupby('fold'))[1:])
    rules=trial_rules()
    results=[(rule,[check.measures(rule) for check in checks]) for rule in rules]
    items=sorted(past.item.unique())
    crop_trials={crop:[(rule,[check.measures(rule,crop) for check in checks]) for rule in rules]
                 for crop in items}
    options={
        'price_shape_strict':choose(results,strict=True,family='shape'),
        'price_shape_episode':choose(results,family='shape'),
        'price_shape_near_cut':choose(results,family='shape',near_only=True),
        'price_auxiliary_strict':choose(results,strict=True,family='learner'),
        'price_auxiliary_episode':choose(results,family='learner'),
    }
    crop_options={
        'price_per_crop_strict':{crop:choose(trials,strict=True) for crop,trials in crop_trials.items()},
        'price_per_crop_episode':{crop:choose(trials) for crop,trials in crop_trials.items()},
    }
    if args.use_repeats:
        repeats=repeated_rules()
        repeat_trials=[(rule,[check.measures(rule) for check in checks]) for rule in repeats]
        options['repeat_price_strict']=choose(repeat_trials,strict=True)
        options['repeat_price_episode']=choose(repeat_trials)
        crop_options['repeat_per_crop_strict']={
            crop:choose([(rule,[check.measures(rule,crop) for check in checks]) for rule in repeats],strict=True)
            for crop in items}
        results.extend(repeat_trials[1:])
        rules.extend(repeats[1:])
    if args.protect_new_risk:
        risk_rules=repeated_rules(('lightgbm','both'))
        risk_trials=[(rule,[check.measures(rule) for check in checks]) for rule in risk_rules]
        options['new_risk_protected_strict']=choose(risk_trials,strict=True)
        options['new_risk_protected_episode']=choose(risk_trials)
        crop_trials_risk={
            crop:[(rule,[check.measures(rule,crop) for check in checks]) for rule in risk_rules]
            for crop in items}
        crop_options['new_risk_per_crop_strict']={crop:choose(rows,strict=True)
                                                 for crop,rows in crop_trials_risk.items()}
        results.extend(risk_trials[1:])
        rules.extend(risk_rules[1:])
    def describe(row):
        rule,outcomes=row
        return dict(rule=asdict(rule) if rule else None, historical=outcomes,limits=checks[0].threshold(rule))

    writejson(args.out/'protocol_before_test.json',dict(
        gain=.20,days=7,price_quality_coverage=.8,parent_sha=sha(args.parent/'protocol_before_test.json'),
        old_score_sha=sha(source),feature_sha=sha(feature_path),script_sha=sha(Path(__file__)),
        last_calibration_date=past.resolved_at.max(),rule_count=len(rules),
        pooled={k:describe(v) for k,v in options.items()},
        per_crop={name:{k:describe(v) for k,v in mapping.items()} for name,mapping in crop_options.items()}))
    pd.DataFrame([dict(item=crop,rule=str(rule),historical=history)
                  for crop,rows in [('ALL',results),*crop_trials.items()]
                  for rule,history in rows]).to_csv(args.out/'historical_trials.csv',index=False)
    print('Price-flow rules locked on prior quarters', {k:describe(v)['rule'] for k,v in options.items()},flush=True)

    test0=attach(args.fno/'test_predictions.csv',daily)
    verify(test0,464,68)
    test=auxiliary(daily,test0,TEST_START)
    audit=Audit(past,test,locked)
    parent=pd.read_csv(args.parent/'test_predictions.csv',parse_dates=[DATE])
    if not (parent[KEYS].equals(test[KEYS]) and
            np.array_equal(parent.short_breadth_rescue_only_alert,audit.fixed)):
        raise ValueError('Locked 63-FP alert mask changed')
    if (audit.base_hits.sum(),audit.target_hits.sum(),int((audit.fixed&~audit.y).sum()))!=(24,2,63):
        raise ValueError('The published episode baseline changed')
    actions={'fixed_63':audit.fixed,'lightgbm_original':audit.base}
    actions.update({name:audit.fixed&~audit.blocked(rule) for name,(rule,_) in options.items()})
    for name,mapping in crop_options.items():
        blocked=np.logical_or.reduce([audit.blocked(rule)&test.item.eq(crop).to_numpy()
                                      for crop,(rule,_) in mapping.items()])
        actions[name]=audit.fixed&~blocked
    actions['same_rescue_all_crops']=audit.fixed|audit.unscoped_rescue
    for crop in items:
        actions['same_rescue_'+crop]=audit.fixed|(audit.unscoped_rescue&test.item.eq(crop).to_numpy())
    summary,episodes=table_for(audit,actions)
    days,comparison,paths=diagnostics(audit,test,daily)
    for name,mask in actions.items():
        test[name+'_alert']=mask
    for name,table in [('test_metrics',summary),('episode_comparison',episodes),('alert_day_price_diagnostics',days),
                       ('hit_false_price_summary',comparison),('market_price_paths',paths),
                       ('test_predictions',test)]:
        table.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(summary.loc[summary.item.eq('ALL')].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
