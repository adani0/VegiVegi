"""Decompose exact-day false alarms and test causal market history against frozen FNO/Qwen."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

import exact7_rebound_followthrough as baseline
from evaluate_window_external_fno_qwen import model_cuts
from window_external_cohort import DATE, KEYS, PRICE, ROOT, TEST_START, VOLUME, read_panel


LOG_TARGET = np.log(1.2)
HORIZON = pd.Timedelta(days=7)
SCORES = ('fno_price', 'qwen_price')
SCORE_PAIRS = (SCORES, ('fno_reports_weather', 'qwen_reports_weather'))
OBSERVABLE = ('ret1', 'ret7', 'required_from_high', 'required_in_weekly_mad', 'price_above_median',
              'weekly_mad', 'log_weekday_volume', 'price_jump_on_thin_volume', 'price_acceleration',
              'breadth_3', 'within_3', 'mix_3', 'season_risk', 'analog_price', 'analog_market')
ANALOG = ('ret7', 'required_from_high', 'weekly_mad', 'price_acceleration', 'log_weekday_volume', 'month_sin', 'month_cos')
MARKET = ('breadth_3', 'within_3', 'mix_3')
ARCHIVE = ROOT/'model_results'
SOURCE = ARCHIVE/'exact7_external_fno_qwen_v01'


def historical_anchors():
    earlier = ARCHIVE/'exact7_joint_weekday_confirmation_v01'
    pin = ARCHIVE/'exact7_pinned_joint_veto_v02'
    ewma = ARCHIVE/'exact7_ewma_protection_v01'
    rebound = ARCHIVE/'exact7_rebound_followthrough_v01'
    load = lambda folder: json.loads((folder/'protocol_before_test.json').read_text(encoding='utf-8'))
    panel = read_panel(ROOT/'data/at_daily_external_2018_2026_v01/national_daily_with_reports_weather.csv')
    past = baseline.base.load(earlier,'past',baseline.base.signals(panel))
    past = baseline.attach(past,baseline.recovery(panel))
    past = baseline.historical_85(past,load(pin)['selected']['score_selected']['spec'],load(ewma)['legacy_ewma'])
    return past[KEYS].assign(anchor_84=baseline.apply(past,load(rebound)['thresholds']['recovered_share_q65_pooled']))


def build_features(path):
    raw = pd.read_csv(path,parse_dates=[DATE,'target_date']).sort_values(KEYS)
    feature_blocks, outcome_blocks = [], []
    for _, group in raw.groupby('item'):
        dates = pd.DatetimeIndex(group[DATE])
        p = np.log(group.set_index(DATE)[PRICE])
        previous_week = p.reindex(dates-HORIZON).set_axis(dates)
        returns = p-previous_week
        mad = returns.shift(1).rolling(84,min_periods=30).apply(
            lambda x: np.nanmedian(np.abs(x-np.nanmedian(x))),raw=True).mul(1.4826).clip(lower=.015)
        high = p.shift(1).rolling(28,min_periods=14).max()
        median = p.shift(1).rolling(28,min_periods=14).median()
        angle = 2*np.pi*(dates.month-1)/12
        q = np.log(group.set_index(DATE).volume_vs_same_weekday.clip(lower=.01))
        ret1 = p.diff()
        feature_blocks.append(group[KEYS].assign(ret1=ret1.to_numpy(),ret7=returns.to_numpy(),
            required_from_high=(LOG_TARGET+p-high).to_numpy(),required_in_weekly_mad=((LOG_TARGET+p-high)/mad).to_numpy(),
            price_above_median=(p-median).to_numpy(),weekly_mad=mad.to_numpy(),log_weekday_volume=q.to_numpy(),
            price_jump_on_thin_volume=(ret1.clip(lower=0)*(-q).clip(lower=0)).to_numpy(),
            price_acceleration=(ret1-ret1.shift(1)).to_numpy(),month_sin=np.sin(angle),month_cos=np.cos(angle),
            breadth_3=group.fraction_up_3,within_3=group.within_market_price_3,mix_3=group.mix_3))
        path_returns = pd.DataFrame({h:p.reindex(dates+pd.Timedelta(days=h)).to_numpy()-p.to_numpy()
                                      for h in range(5,10)},index=group.index)
        peak = path_returns.max(axis=1)
        best_day = path_returns.fillna(-np.inf).idxmax(axis=1).where(peak.notna())
        exact = path_returns[7]
        outcome_blocks.append(group[KEYS+['target_date','spike20']].assign(
            return7=np.expm1(exact),peak_return=np.expm1(peak),peak_day=best_day,
            log_threshold_gap=LOG_TARGET-exact,timing_penalty=peak-exact,
            endpoint_above_prior_median=exact+(p-median).to_numpy(),
            origin_below_prior_median=(median-p).to_numpy(),
            miss_reason=np.select([exact.ge(LOG_TARGET),peak.ge(LOG_TARGET)&best_day.lt(7),
                peak.ge(LOG_TARGET)&best_day.gt(7),peak.ge(np.log(1.1))],
                ['exact_hit','window_spike_early','window_spike_late','window_10_to_20'],default='window_under_10')))
    return pd.concat(feature_blocks,ignore_index=True),pd.concat(outcome_blocks,ignore_index=True)


def historical_risks(features, outcomes, origins, cutoff):
    known = features.merge(outcomes[KEYS+['spike20','target_date']],on=KEYS,validate='one_to_one')
    known = known[known.target_date.lt(cutoff)&known.spike20.notna()]
    if not known.target_date.lt(origins[DATE].min()).all():
        raise ValueError('Analog pool used an outcome unavailable at the forecast date')
    result = []
    for item, sample in origins.merge(features,on=KEYS,validate='one_to_one').groupby('item'):
        past = known[known.item.eq(item)]
        p0 = past.spike20.mean()
        seasonal = past.assign(month=past[DATE].dt.month).groupby('month').spike20.agg(['sum','count'])
        season = (seasonal['sum']+40*p0)/(seasonal['count']+40)
        pred = sample[KEYS].assign(season_risk=sample[DATE].dt.month.map(season))
        for name, cols in [('analog_price',ANALOG),('analog_market',(*ANALOG,*MARKET))]:
            cols=list(cols)
            analogs = past.dropna(subset=cols)
            complete = sample[cols].notna().all(axis=1)
            pred[name] = np.nan
            if len(analogs)<60 or not complete.any():
                continue
            scaler = RobustScaler().fit(analogs[cols])
            nn = NearestNeighbors(n_neighbors=60).fit(scaler.transform(analogs[cols]))
            indices = nn.kneighbors(scaler.transform(sample.loc[complete,cols]),return_distance=False)
            pred.loc[complete,name] = (analogs.spike20.to_numpy(dtype=float)[indices].sum(axis=1)+8*p0)/68
        result.append(pred)
    return pd.concat(result,ignore_index=True)


def attach_data(saved, features, outcomes):
    rows = saved.merge(features,on=KEYS,validate='one_to_one').merge(outcomes,on=KEYS,validate='one_to_one')
    if len(rows)!=len(saved) or not rows.spike_label.eq(rows.spike20).all() or not rows.resolved_at.eq(rows.target_date).all():
        raise ValueError('Official outcomes differ from the original exact-day evaluation')
    if not rows.peak_return.ge(.20).eq(rows.spike_window.astype(bool)).all():
        raise ValueError('The independent five-day return path disagrees with archived outcomes')
    return rows


def overlap(rows, pair, thresholds, split):
    a,b=pair
    alerts=[rows[s].ge(rows.item.map(thresholds[s])) for s in pair]
    y=rows.spike_label.eq(1)
    normalized=rows.groupby('item')[list(pair)].rank(pct=True)
    summary=dict(split=split,fno=a,llm=b,n=len(rows),within_crop_rank_rho=spearmanr(normalized[a],normalized[b]).statistic,
                 fno_ap=average_precision_score(y,rows[a]),llm_ap=average_precision_score(y,rows[b]))
    for key, flag in [('fp',~y),('tp',y)]:
        x1,x2=(p&flag for p in alerts)
        joint=x1&x2
        summary.update({f'fno_{key}':int(x1.sum()),f'llm_{key}':int(x2.sum()),f'joint_{key}':int(joint.sum()),
                        f'jaccard_{key}':float(joint.sum()/max(1,(x1|x2).sum()))})
    evidence=rows[KEYS+['spike_label','return7','peak_return','peak_day','log_threshold_gap','timing_penalty','miss_reason']].assign(
        fno_alert=alerts[0],llm_alert=alerts[1],split=split,pair=a)
    return summary,evidence[evidence.fno_alert|evidence.llm_alert]


def effects(rows, scope, split):
    """Within-crop Mann–Whitney concordance with shared date-block bootstrap weights."""
    days=(rows[DATE]-rows[DATE].min()).dt.days.to_numpy()//14 if len(rows) else np.array([],dtype=int)
    blocks, block_index=np.unique(days,return_inverse=True)
    rng=np.random.default_rng(20261201)
    weights=rng.multinomial(len(blocks),np.repeat(1/len(blocks),len(blocks)),size=600) if len(blocks)>1 else None
    results=[]
    for variable in (*OBSERVABLE,*SCORES):
        score=rows[variable].to_numpy(dtype=float)
        labels=rows.spike_label.to_numpy()
        pos,neg=[],[]
        for item in rows.item.unique():
            here=rows.item.eq(item).to_numpy()&np.isfinite(score)
            a,b=np.flatnonzero(here&(labels==1)),np.flatnonzero(here&(labels==0))
            if len(a) and len(b):
                pos.extend(np.repeat(a,len(b)))
                neg.extend(np.tile(b,len(a)))
        if not pos:
            continue
        signs=(np.sign(score[pos]-score[neg])+1)/2
        if weights is not None:
            mult=weights[:,block_index[pos]]*weights[:,block_index[neg]]
            valid=mult.sum(axis=1)>0
            low,high=np.quantile((mult[valid]@signs)/mult[valid].sum(axis=1),[.025,.975])
        else:
            low,high=np.nan,np.nan
        finite=np.isfinite(score)
        results.append(dict(split=split,scope=scope,feature=variable,n_true=int((finite&(labels==1)).sum()),
            n_false=int((finite&(labels==0)).sum()),pairs=len(signs),auc=float(signs.mean()),low=low,high=high,
            median_hit=np.nanmedian(score[finite&(labels==1)]),median_false=np.nanmedian(score[finite&(labels==0)])))
    return results


def rank_scores(known, rows):
    ranked=rows.copy()
    for item, sample in rows.groupby('item'):
        for score in SCORES:
            distribution=np.sort(known.loc[known.item.eq(item),score].dropna().to_numpy())
            if len(distribution):
                valid=sample[score].dropna()
                positions=np.searchsorted(distribution,valid,side='left')+np.searchsorted(distribution,valid,side='right')
                ranked.loc[valid.index,score+'_rank']=positions/(2*len(distribution))
    ranked['both_scores_weak']=ranked[[s+'_rank' for s in SCORES]].max(axis=1,skipna=False)
    return ranked


def fit(known, spec):
    variables,q,scope=spec
    anchors=known[known.anchor_84].dropna(subset=[v for v,_ in variables])
    groups=[('all',anchors)] if scope=='pooled' else anchors.groupby('item')
    plan={}
    for key,rows in groups:
        if len(rows)<(20 if scope=='pooled' else 10) or rows.spike_label.sum()<3:
            continue
        plan[key]={v:float((direction*rows[v]).quantile(q)) for v,direction in variables}
        # Back off the entire joint rule until every calibration hit is protected.
        weakness=np.column_stack([plan[key][v]-direction*rows[v] for v,direction in variables]).min(axis=1)
        guard=max(0.,float(weakness[rows.spike_label.eq(1)].max()))
        plan[key]={v:value-guard for v,value in plan[key].items()}
    return plan


def send(rows, spec, plan):
    if spec is None or not plan:
        return rows.anchor_84
    variables,_,scope=spec
    weak=pd.Series(True,index=rows.index)
    for v,direction in variables:
        cutoff=plan.get('all',{}).get(v,np.nan) if scope=='pooled' else rows.item.map({k:x[v] for k,x in plan.items()})
        weak &= (rows[v]*direction).lt(cutoff)
    return rows.anchor_84 & ~weak


def losses(rows,sent):
    removed=rows.loc[rows.anchor_84 & ~sent,'spike_label']
    return int(removed.eq(0).sum()),int(removed.eq(1).sum())


def calibrate(past):
    candidates={
        'model_scores':[(('both_scores_weak',1),)],
        'geometry':[(('required_in_weekly_mad',-1),),(('price_jump_on_thin_volume',-1),),
                    (('required_from_high',-1),('weekly_mad',1))],
        'historical_analogs':[((name,1),) for name in ('season_risk','analog_price','analog_market')],
        'scores_plus_data':[(('both_scores_weak',1),(name,d)) for name,d in
                            [('analog_price',1),('analog_market',1),('required_in_weekly_mad',-1),('price_jump_on_thin_volume',-1)]]}
    replays=[]
    for fold, valid in list(past.groupby('fold'))[1:]:
        raw=past[past.resolved_at.lt(pd.Timestamp(fold))]
        replays.append((rank_scores(raw,raw),rank_scores(raw,valid)))
    all_rows=rank_scores(past,past)
    selected,records={},[]
    for name,opts in candidates.items():
        family=[]
        for spec in product(opts,(.15,.25,.4),('pooled','crop')):
            forward=[losses(valid,send(valid,spec,fit(train,spec))) for train,valid in replays]
            plan=fit(all_rows,spec)
            fitted=losses(all_rows,send(all_rows,spec,plan))
            record=dict(family=name,spec=spec,plan=plan,forward_fp=sum(x[0] for x in forward),
                        forward_tp=sum(x[1] for x in forward),past_fp=fitted[0],past_tp=fitted[1])
            family.append(record)
            records.append(record)
        eligible=[r for r in family if r['forward_fp']>0 and r['forward_tp']==r['past_tp']==0]
        selected[name]=max(eligible,key=lambda x:(x['forward_fp'],x['past_fp'])) if eligible else None
    return selected,pd.DataFrame(records)


def native_anchor(rows, score, limits):
    return rows.assign(anchor_84=rows[score].ge(rows.item.map(limits)))


def calibrate_native(past):
    """Replay model-native cutoffs and data filters on subsequent past quarters."""
    candidates, selected = [], {}
    final_cuts = model_cuts(past,SCORES)
    for model, other in (SCORES, SCORES[::-1]):
        replays=[]
        for fold, valid in list(past.groupby('fold'))[1:]:
            known=past[past.resolved_at.lt(pd.Timestamp(fold))]
            limits=model_cuts(known,[model])[model]
            replays.append((native_anchor(rank_scores(known,known),model,limits),
                            native_anchor(rank_scores(known,valid),model,limits)))
        known=native_anchor(rank_scores(past,past),model,final_cuts[model])
        families={
            'other_model':[((other+'_rank',1),)],
            'distance_to_high':[(('required_from_high',-1),),(('required_in_weekly_mad',-1),),
                                (('required_from_high',-1),(model+'_rank',1))],
            'analog_support':[((x,1),) for x in ('analog_price','analog_market','season_risk')],
        }
        chosen={}
        for family, variables in families.items():
            records=[]
            for spec in product(variables,(.15,.25,.4),('pooled','crop')):
                via=[losses(valid,send(valid,spec,fit(train,spec))) for train,valid in replays]
                plan=fit(known,spec)
                prev=losses(known,send(known,spec,plan))
                records.append(dict(model=model,family=family,spec=spec,plan=plan,forward_fp=sum(x[0] for x in via),
                    forward_tp=sum(x[1] for x in via),past_fp=prev[0],past_tp=prev[1]))
            candidates.extend(records)
            eligible=[r for r in records if r['forward_fp']>0 and r['forward_tp']==r['past_tp']==0]
            chosen[family]=max(eligible,key=lambda x:(x['forward_fp'],x['past_fp'])) if eligible else None
        selected[model]=chosen
    return final_cuts,selected,pd.DataFrame(candidates)


def test_native(test, limits, selections):
    records, cases = [], []
    for model, families in selections.items():
        sample=native_anchor(test,model,limits[model])
        metric_input=sample.assign(anchor_70=sample.anchor_84)
        for family,rule in [('reference',None),*families.items()]:
            alert=send(sample,rule['spec'],rule['plan']) if rule else sample.anchor_84
            stats,timing=baseline.warning.metric(metric_input,alert)
            first=timing.old_first.notna()
            records.append(dict(model=model,family=family,active=rule is not None,
                first_dates_kept=int(timing.loc[first,'old_first'].eq(timing.loc[first,'new_first']).sum()),**stats))
            cases.append(sample.loc[sample.anchor_84&~alert,KEYS+['spike_label','return7','miss_reason',*OBSERVABLE]].assign(
                model=model,family=family))
    return pd.DataFrame(records),pd.concat(cases,ignore_index=True)


def read_scores(split):
    return pd.read_csv(SOURCE/f'{split}_predictions.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')


@threadpool_limits.wrap(limits=2)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    features,outcomes=build_features(args.data)
    past=attach_data(read_scores('past').merge(historical_anchors(),on=KEYS,validate='one_to_one'),features,outcomes)
    if len(past)!=811 or not past.resolved_at.lt(TEST_START).all():
        raise ValueError('Calibration cohort changed')
    risks=[historical_risks(features,outcomes,group[KEYS],pd.Timestamp(fold)) for fold,group in past.groupby('fold')]
    past=past.merge(pd.concat(risks),on=KEYS,validate='one_to_one')
    selected,candidates=calibrate(past)
    native_cuts,native_rules,native_candidates=calibrate_native(past)
    baseline.warning.c.writejson(args.out/'protocol_before_test.json',dict(
        label='exactly +7 calendar days and >=20% price increase', analogs=60, training_until=past.resolved_at.max(),
        gate='zero lost past hits, remove false alarms on rolling previous-quarter evaluation',selected=selected,
        native_cuts=native_cuts,native_rules=native_rules,input_sha=baseline.warning.c.sha(args.data),
        notes='2026 H2 was viewed in older work; aim is retrospective replication.'))
    fixed=pd.read_csv(ARCHIVE/'exact7_market_breadth_v02/test_predictions.csv',parse_dates=[DATE])[KEYS+['anchor_84']]
    test=attach_data(read_scores('test').merge(fixed,on=KEYS,validate='one_to_one'),features,outcomes)
    test=test.merge(historical_risks(features,outcomes,test[KEYS],TEST_START),on=KEYS,validate='one_to_one')
    test=rank_scores(past,test)
    native_summary,native_dates=test_native(test,native_cuts,native_rules)
    anchor=test.assign(anchor_70=test.anchor_84)
    check,_=baseline.warning.metric(anchor,test.anchor_84)
    if [check[k] for k in ('n','tp','fp','detected','early_kept')]!=[464,37,84,27,2]:
        raise ValueError('Frozen reference changed')
    compare, firsts, removed=[],[],[]
    for name,rule in [('reference_84',None),*selected.items()]:
        flag=send(test,rule['spec'],rule['plan']) if rule else test.anchor_84
        stats,timing=baseline.warning.metric(anchor,flag)
        found=timing.old_first.notna()
        compare.append(dict(family=name,active=rule is not None,first_dates_kept=int(timing.loc[found,'old_first'].eq(timing.loc[found,'new_first']).sum()),**stats))
        firsts.append(timing.assign(family=name))
        removed.append(test.loc[test.anchor_84&~flag,KEYS+['spike_label','return7','miss_reason',*OBSERVABLE]].assign(family=name))

    thresholds=json.loads((SOURCE/'thresholds_from_past.json').read_text(encoding='utf-8'))['thresholds']['full_new_score_on_exact7']
    overlap_rows, alarm_rows, association, timing_diagnostics, risk_summary=[],[],[],[],[]
    for split,group in [('past',past),('test',test)]:
        for pair in SCORE_PAIRS:
            result,evidence=overlap(group,pair,thresholds,split)
            overlap_rows.append(result)
            alarm_rows.append(evidence)
            false=evidence[evidence.spike_label.eq(0)]
            for kind,mask in [('fno',false.fno_alert),('qwen',false.llm_alert),('both',false.fno_alert&false.llm_alert)]:
                for reason,count in false.loc[mask].miss_reason.value_counts().items():
                    timing_diagnostics.append(dict(split=split,pair=pair[0],scope=kind,reason=reason,n=count))
        for scope,base in [('anchor84',group[group.anchor_84]),('fno',group[group.fno_price.ge(group.item.map(thresholds['fno_price']))]),
            ('qwen',group[group.qwen_price.ge(group.item.map(thresholds['qwen_price']))])]:
            association.extend(effects(base,scope,split))
            if scope=='anchor84':
                for reason,count in base[base.spike_label.eq(0)].miss_reason.value_counts().items():
                    timing_diagnostics.append(dict(split=split,pair='anchor_84',scope=scope,reason=reason,n=count))
        fields=['season_risk','analog_price','analog_market',*SCORES]
        shared=group.dropna(subset=fields)
        risk_summary.extend(dict(split=split,signal=signal,n=len(shared),positives=int(shared.spike_label.sum()),
            ap=average_precision_score(shared.spike_label,shared[signal])) for signal in fields)
    diagnostics=test.loc[test.anchor_84,KEYS+['spike_label','return7','peak_return','peak_day','miss_reason',
        'endpoint_above_prior_median','origin_below_prior_median',*OBSERVABLE,*SCORES]]
    for name,table in dict(overlap=pd.DataFrame(overlap_rows),alarm_dates=pd.concat(alarm_rows),
        conditional_effects=pd.DataFrame(association),false_alarm_paths=pd.DataFrame(timing_diagnostics),
        historical_candidates=candidates,rule_comparison=pd.DataFrame(compare), first_alert_dates=pd.concat(firsts),
        removed_alerts=pd.concat(removed),anchor_case_diagnostics=diagnostics,risk_ap=pd.DataFrame(risk_summary),
        native_rule_comparison=native_summary,native_removed_alerts=native_dates,native_candidates=native_candidates).items():
        table.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(overlap_rows).to_string(index=False),flush=True)
    print(pd.DataFrame(compare)[['family','active','fp','tp','detected','first_dates_kept']].to_string(index=False),flush=True)
    print(native_summary[['model','family','active','fp','tp','detected','first_dates_kept']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
