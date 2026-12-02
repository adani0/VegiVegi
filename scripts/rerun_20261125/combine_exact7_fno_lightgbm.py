"""Freeze exact-seven-day two-model alert rules on earlier quarters, then evaluate."""
import argparse
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from core import sha, writejson
from window_anomaly_fixed_fpr import cutoff
from window_external_cohort import DATE, KEYS, ROOT, TEST_START


SOURCE = ROOT/'model_results/exact7_fno_market_v01'
LGB, FNO = 'tail_high', 'quantile_current'
EPISODE = ['fold','item','run_id']


@dataclass(frozen=True)
class Rule:
    family: str
    rescue: tuple | None = None
    veto: tuple | None = None
    combine: str | None = None
    rescue_crop: str | None = None
    weight: float = .5
    budget: float = .10


BASE = Rule('lightgbm')
STANDALONE = Rule('fno')
UNION = Rule('union')
CABBAGE_UNION = Rule('cabbage_union')
INTERSECTION = Rule('intersection')


def candidates():
    rescues = tuple(product((.90,.925,.95,.975,.99), (0.,.50,.70,.80)))
    vetos = tuple(product((.925,.95,.975,1.01), (.20,.35,.50,.65,.80,.90)))
    return (
        *(Rule('rescue', rescue=a, rescue_crop=crop) for a,crop in product(rescues,(None,'배추'))),
        *(Rule('veto', veto=b) for b in vetos),
        *(Rule('rescue_veto', rescue=a, veto=b, rescue_crop=crop)
          for a,b,crop in product(rescues,vetos,(None,'배추'))),
        *(Rule('fusion', combine='mean', weight=w, budget=b)
          for w,b in product((.25,.50,.75), (.05,.075,.10,.125))),
        *(Rule('fusion', combine=m, budget=b)
          for m,b in product(('minimum','maximum'), (.05,.075,.10,.125))),
        *(Rule('stack', combine=m, budget=b)
          for m,b in product(('logistic','logistic_by_crop'), (.05,.075,.10,.125))),
    )


class Calibration:
    def __init__(self, past):
        self.past = past
        self.negatives = past.loc[past.spike_label.eq(0)]
        self.references = {
            name: {item: np.sort(group[name].to_numpy())
                   for item, group in self.negatives.groupby('item')}
            for name in (LGB,FNO)}
        self.base_cuts = {name:{item:float(cutoff(values,.10)[0]) for item,values in groups.items()}
                          for name,groups in self.references.items()}
        self.reference_ranks = self.ranks(self.negatives)
        self.fusion_cuts = {}
        self.stack_models = {}

    def ranks(self, frame):
        ranks = np.empty((len(frame),2))
        for item, positions in frame.groupby('item').indices.items():
            for index, name in enumerate((LGB,FNO)):
                negatives = self.references[name][item]
                scores = frame[name].to_numpy()[positions]
                ranks[positions,index] = np.searchsorted(negatives, scores, side='right')/len(negatives)
        return ranks

    def fusion(self, rule):
        if rule not in self.fusion_cuts:
            scores = self.scores(self.reference_ranks,self.negatives,rule)
            self.fusion_cuts[rule] = {item:float(cutoff(scores[positions],rule.budget)[0])
                                     for item,positions in self.negatives.groupby('item').indices.items()}
        return self.fusion_cuts[rule]

    def stack_inputs(self, frame, ranks, kind):
        bounded = np.clip(ranks,.01,.99)
        scores = np.log(bounded/(1.-bounded))
        if kind == 'logistic_by_crop':
            crops = frame.item.to_numpy()[:,None] == np.sort(self.past.item.unique())[None,:]
            scores = np.column_stack([scores,crops,*(scores*crops[:,i,None] for i in range(crops.shape[1]))])
        return scores

    def scores(self, ranks, frame, rule):
        if not rule.combine.startswith('logistic'):
            return fused(ranks,rule)
        if rule.combine not in self.stack_models:
            x = self.stack_inputs(self.past,self.ranks(self.past),rule.combine)
            self.stack_models[rule.combine] = LogisticRegression(C=.1,max_iter=300).fit(x,self.past.spike_label)
        x = self.stack_inputs(frame,ranks,rule.combine)
        return self.stack_models[rule.combine].predict_proba(x)[:,1]


def fused(ranks, rule):
    if rule.combine == 'maximum':
        return ranks.max(axis=1)
    if rule.combine == 'minimum':
        return ranks.min(axis=1)
    return rule.weight*ranks[:,0] + (1-rule.weight)*ranks[:,1]


class Validation:
    def __init__(self, calibration, frame):
        self.calibration = calibration
        self.frame = frame
        self.ranks = calibration.ranks(frame)
        self.base = frame[LGB].ge(frame.item.map(calibration.base_cuts[LGB])).to_numpy()
        self.fno = frame[FNO].ge(frame.item.map(calibration.base_cuts[FNO])).to_numpy()
        self.y = frame.spike_label.eq(1).to_numpy()
        self.episode_keys = list(frame.loc[self.y,EPISODE].itertuples(index=False,name=None))
        self.base_episodes = self.hits(self.base)
        self.base_fp = int((self.base & ~self.y).sum())

    def hits(self, action):
        return {key for key, sent in zip(self.episode_keys, action[self.y], strict=True) if sent}

    def send(self, rule):
        if rule.combine:
            limits = self.frame.item.map(self.calibration.fusion(rule))
            return self.calibration.scores(self.ranks,self.frame,rule) >= limits.to_numpy()
        if rule == STANDALONE:
            return self.fno
        if rule == UNION:
            return self.base | self.fno
        if rule == CABBAGE_UNION:
            return self.base | (self.fno & self.frame.item.eq('배추').to_numpy())
        if rule == INTERSECTION:
            return self.base & self.fno
        alerts = self.base.copy()
        lgb, fno = self.ranks.T
        if rule.veto:
            max_lgb, max_fno = rule.veto
            alerts &= ~((lgb <= max_lgb) & (fno <= max_fno))
        if rule.rescue:
            min_fno, min_lgb = rule.rescue
            eligible = ~self.base & (fno >= min_fno) & (lgb >= min_lgb)
            if rule.rescue_crop is not None:
                eligible &= self.frame.item.eq(rule.rescue_crop).to_numpy()
            alerts |= eligible
        return alerts

    def metrics(self, action):
        hit = self.hits(action)
        tp, fp = int((action & self.y).sum()), int((action & ~self.y).sum())
        return dict(tp=tp, fp=fp, lost=len(self.base_episodes-hit),
                    added=len(hit-self.base_episodes), fp_saved=self.base_fp-fp)


def calibrate(past):
    full = Validation(Calibration(past), past)
    forward = []
    for fold, group in list(past.groupby('fold'))[1:]:
        known = past.loc[past.resolved_at.lt(pd.Timestamp(fold))]
        if known.empty or not known.resolved_at.lt(group[DATE].min()).all():
            raise ValueError('An outcome was unavailable during sequential calibration')
        forward.append(Validation(Calibration(known), group))
    trials = []
    for rule in (BASE, STANDALONE, UNION, CABBAGE_UNION, INTERSECTION, *candidates()):
        pool = full.metrics(full.send(rule))
        by_fold = [valid.metrics(valid.send(rule)) for valid in forward]
        totals = {key:sum(result[key] for result in by_fold) for key in pool}
        trials.append(dict(rule=rule, pooled=pool, forward=totals, forward_by_fold=by_fold))
    return full, trials


def select(trials):
    baseline = trials[0]
    calibrated = [r for r in trials if r['rule'] not in (BASE,STANDALONE,UNION,CABBAGE_UNION,INTERSECTION)]
    safe = [r for r in calibrated if r['pooled']['lost'] == r['forward']['lost'] == 0]

    def retained(r, field):
        return r['forward'][field], r['pooled'][field]

    def both(r, field):
        return min(retained(r,field)) > 0

    def best(pool, first, second):
        return max(pool, key=lambda r:(*retained(r,first), *retained(r,second)), default=baseline)

    def best_fusion(family):
        return min([r for r in calibrated if r['rule'].family == family],
                   key=lambda r:(r['forward']['lost'],-r['forward']['added'],
                                 -r['forward']['fp_saved'],r['pooled']['lost'],
                                 -r['pooled']['added'],-r['pooled']['fp_saved']))

    cabbage = [r for r in safe if r['rule'].rescue_crop == '배추']
    return {
        'joint_goal': best([r for r in safe if both(r,'added') and both(r,'fp_saved')], 'added','fp_saved'),
        'preserve_reduce': best([r for r in safe if both(r,'fp_saved')], 'fp_saved','added'),
        'preserve_expand': best([r for r in safe if both(r,'added')], 'added','fp_saved'),
        'cabbage_joint': best([r for r in cabbage if both(r,'added') and both(r,'fp_saved')], 'added','fp_saved'),
        'cabbage_expand': best([r for r in cabbage if both(r,'added')], 'added','fp_saved'),
        'rank_fusion': best_fusion('fusion'),
        'logistic_stack': best_fusion('stack'),
    }


def score_test(test, calibration, plans):
    val = Validation(calibration,test)
    flagged = {name:val.send(rule) for name,rule in plans.items()}
    if not np.array_equal(val.base, test['alert_'+LGB]) or not np.array_equal(val.fno,test['alert_'+FNO]):
        raise ValueError('The original published thresholds did not reproduce')
    if (len(val.base_episodes), val.base_fp, int((val.y & val.base).sum())) != (24,61,45):
        raise ValueError('The published LightGBM alert benchmark did not reproduce')
    targets = {key for key in val.hits(val.fno)-val.base_episodes if key[1] == '배추'}
    if len(targets) != 2:
        raise ValueError('The reported additional cabbage episodes did not reproduce')
    positive = test.loc[val.y, [*EPISODE,DATE,'resolved_at']].copy()
    episode = positive.groupby(EPISODE).agg(
        first_origin=(DATE,'min'), last_origin=(DATE,'max'), first_actual=('resolved_at','min'),
        last_actual=('resolved_at','max'), positive_days=(DATE,'size'))
    episode['target_cabbage'] = episode.index.isin(targets)
    outcomes = []
    for name, mask in flagged.items():
        identified = val.hits(mask)
        row = val.metrics(mask)
        first = positive.loc[mask[val.y]].groupby(EPISODE)[DATE].min()
        episode[name+'_first'] = first
        prior = episode.lightgbm_first
        early = int(first.reindex(episode.index).lt(prior).sum())
        late = int(first.reindex(episode.index).gt(prior).sum())
        cabbage_added = len(targets & identified)
        count = row['tp']+row['fp']
        outcomes.append(dict(policy=name, family=plans[name].family, alerts=count,
                             precision=row['tp']/count if count else np.nan,
                             false_alert_share=row['fp']/count if count else np.nan,
                             episodes=len(identified), original_24_kept=len(val.base_episodes & identified),
                             cabbage_targets_kept=cabbage_added, earlier=early, later=late,
                             satisfies=not row['lost'] and cabbage_added == 2 and row['fp'] < val.base_fp,
                             **row))
        test[name+'_alert'] = mask
    return pd.DataFrame(outcomes),episode.reset_index()


def read(path):
    columns = [*KEYS,'fold','run_id','resolved_at','spike_label',LGB,FNO,'alert_'+LGB,'alert_'+FNO]
    return pd.read_csv(path, usecols=columns, parse_dates=[DATE,'resolved_at'], float_precision='round_trip')


def verify(values, n, positives):
    if ((len(values),int(values.spike_label.sum())) != (n,positives) or values.duplicated(KEYS).any()
            or not np.isfinite(values[[LGB,FNO]]).all().all()
            or not values.resolved_at.eq(values[DATE]+pd.Timedelta(days=7)).all()):
        raise ValueError('Unexpected exact-day prediction cohort or model scores')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    past_path = args.source/'past_predictions.csv'
    past = read(past_path)
    verify(past,811,72)
    if not past.resolved_at.lt(TEST_START).all():
        raise ValueError('The frozen calibration contains a test outcome')
    full,trials = calibrate(past)
    if not np.array_equal(full.base,past['alert_'+LGB]) or not np.array_equal(full.fno,past['alert_'+FNO]):
        raise ValueError('Past component thresholds did not reproduce')
    selected = select(trials)
    plans = dict(lightgbm=BASE,fno=STANDALONE,union=UNION,cabbage_union=CABBAGE_UNION,intersection=INTERSECTION,
                 **{k:v['rule'] for k,v in selected.items()})
    diagnostics = [dict(**asdict(row['rule']),**{'pooled_'+k:v for k,v in row['pooled'].items()},
                        **{'forward_'+k:v for k,v in row['forward'].items()}) for row in trials]
    pd.DataFrame(diagnostics).to_csv(args.out/'past_candidates.csv',index=False,encoding='utf-8-sig')
    writejson(args.out/'protocol_before_test.json',dict(
        target_days=7,target_gain=.20,calibration_folds=sorted(past.fold.unique()),
        last_calibration_outcome=past.resolved_at.max(),selection_folds=sorted(past.fold.unique())[1:],
        past_predictions_sha=sha(past_path),script_sha=sha(Path(__file__)),n_rules=len(trials),
        calibration='within-crop score percentiles among known non-events',component_cutoffs=full.calibration.base_cuts,
        selection='pooled and sequential historical checks protect prior episodes; optimizations use only past',
        planned={k:asdict(v) for k,v in plans.items()},
        selected={name:{**result,'rule':asdict(result['rule'])} for name,result in selected.items()},
        fusion_cutoffs={k:full.calibration.fusion(v) for k,v in plans.items() if v.combine},
        stack_parameters={name:dict(coef=model.coef_.tolist(),intercept=model.intercept_.tolist())
                          for name,model in full.calibration.stack_models.items()},
        reference_distribution={name:{k:v.tolist() for k,v in by_crop.items()}
                                for name,by_crop in full.calibration.references.items()}))
    print('Past-only plans frozen', {k:v.family for k,v in plans.items()},flush=True)

    test = read(args.source/'test_predictions.csv')
    verify(test,464,68)
    if not test[DATE].ge(TEST_START).all() or test.loc[test.spike_label.eq(1),EPISODE].drop_duplicates().shape[0] != 33:
        raise ValueError('The published test period or episode count changed')
    scores, episodes = score_test(test,full.calibration,plans)
    for name, frame in [('test_metrics',scores),('episode_comparison',episodes),('test_predictions',test)]:
        frame.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(scores.to_string(index=False))


if __name__ == '__main__':
    main()
