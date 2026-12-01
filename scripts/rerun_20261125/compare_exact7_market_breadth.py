"""Compare causal market breadth against the frozen exact-seven-day alert baseline."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import exact7_rebound_followthrough as reference
from window_market_breadth import market_features
from window_external_cohort import DATE, KEYS, ROOT, TEST_START, read_panel


FIELDS = ('day_gain', 'calendar_week_gain', 'near_week_high', 'recovered_share', 'volume_vs_same_weekday',
          'laplace_28_m6', 'stl_7', 'ewma', 'month_sin', 'month_cos', 'crop_code')
WINDOWS = ('1', '3', '7d')
UP = tuple(f'fraction_up_{w}' for w in WINDOWS)
BREADTH = tuple(f'{field}_{w}' for field in ('fraction_up', 'fraction_up_five_pct', 'median_return') for w in WINDOWS)
FULL = BREADTH + tuple(f'{field}_{w}' for field in ('mix', 'within_market_price') for w in WINDOWS)
MODELS = {f'{name}_{group}': (name, FIELDS + fields) for name, (group, fields) in product(
    ('lr', 'hgb'), [('national', ()), ('breadth', BREADTH), ('market', FULL)])}
GUARDS = {**{name: 'raw_market' for name in UP}, **{name: name.split('_')[1] for name in MODELS}}
BASELINE = 'anchor_84'


def features(national, market, audit):
    verified = audit.loc[audit.exact_national_totals, KEYS].assign(verified=True)
    usable = market.merge(verified, on=KEYS, validate='many_to_one')
    signals = market_features(usable, national, calendar_lags=(7,))
    frames = []
    for _, group in national.merge(signals, on=KEYS, how='left', validate='one_to_one').groupby('item'):
        group = group.sort_values(DATE).copy()
        qualified = []
        for window in WINDOWS:
            covered = (group[f'common_markets_{window}'].ge(10)
                & group[f'share_of_current_volume_matched_{window}'].ge(.8)
                & group[f'share_of_prior_volume_matched_{window}'].ge(.8))
            fields = [c for c in FULL if c.endswith('_'+window)]
            group[fields] = group[fields].where(covered, np.nan, axis=0)
            qualified.append(covered)
        group['market_available'] = pd.concat(qualified, axis=1).any(axis=1)
        frames.append(group)
    return pd.concat(frames, ignore_index=True)[KEYS + ['market_available','volume_vs_same_weekday',*FULL]]


def enrich(rows, signals):
    rows = rows.merge(signals, on=KEYS, how='left', validate='one_to_one')
    if rows.market_available.isna().any():
        raise ValueError('Some archived dates have no national source')
    angle = 2*np.pi*(rows[DATE].dt.month-1)/12
    return rows.assign(month_sin=np.sin(angle), month_cos=np.cos(angle),
                       crop_code=rows.item.map({'배추':0,'무':1,'양파':2,'대파':3}))


def fit_models(known):
    training = known[known.market_available]
    fitted = {}
    known = known.copy()
    for column, (family, fields) in MODELS.items():
        known[column] = np.nan
        if len(training) < 75 or training.spike_label.nunique() < 2:
            continue
        if family == 'lr':
            model = make_pipeline(SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True),
                                  StandardScaler(), LogisticRegression(C=.3, max_iter=600))
        else:
            model = HistGradientBoostingClassifier(max_iter=125, max_leaf_nodes=7,
                        min_samples_leaf=20, l2_regularization=2., random_state=47)
        predictors = list(fields)
        model.fit(training[predictors], training.spike_label)
        known.loc[training.index,column] = model.predict_proba(training[predictors])[:,1]
        fitted[column] = model, predictors
    return known, fitted, training.resolved_at.max()


def predict_models(validation, fitted, last_label):
    evaluation = validation[validation.market_available]
    validation = validation.copy()
    if not evaluation.empty and last_label >= evaluation[DATE].min():
        raise ValueError('A fitted model used a label unavailable on the validation dates')
    for column in MODELS:
        validation[column] = np.nan
    if not evaluation.empty:
        for column, (model, predictors) in fitted.items():
            validation.loc[evaluation.index,column] = model.predict_proba(evaluation[predictors])[:,1]
    return validation


def scores(known, validation):
    known, fitted, last_label = fit_models(known)
    validation = predict_models(validation, fitted, last_label)
    return known, validation


def cuts(known, spec):
    signal, scope, rank = spec
    eligible = known[known[BASELINE] & known[signal].notna()]
    groups = [('all', eligible)] if scope == 'pooled' else eligible.groupby('item')
    result = {}
    for label, group in groups:
        positives = group.loc[group.spike_label.eq(1), signal]
        if len(group) >= (20 if scope == 'pooled' else 12) and len(positives) >= 3:
            result[label] = float(min(group[signal].quantile(rank), positives.min()))
    return result


def apply(rows, spec, cutoff):
    if spec is None or not cutoff:
        return rows[BASELINE].copy()
    signal, scope, _ = spec
    minimum = cutoff.get('all', np.nan) if scope == 'pooled' else rows.item.map(cutoff)
    return rows[BASELINE] & ~rows[signal].lt(minimum)


def drops(rows, alerts):
    removed = rows.loc[rows[BASELINE] & ~alerts, 'spike_label']
    return int(removed.eq(0).sum()), int(removed.eq(1).sum())


def fold_metrics(frame, split):
    rows = []
    shared = frame.dropna(subset=list(MODELS))
    for item, group in [('ALL', shared), *shared.groupby('item')]:
        positives = int(group.spike_label.sum())
        if positives:
            for col in MODELS:
                rows.append(dict(split=split,item=item,model=col,n=len(group),positives=positives,
                                 ap=average_precision_score(group.spike_label,group[col])))
    return pd.DataFrame(rows)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('national','market','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if (args.out/'comparison.csv').exists():
        raise FileExistsError('Use a new results directory for a completed experiment')
    args.out.mkdir(parents=True, exist_ok=True)
    folders = ROOT/'model_results'
    histories = folders/'exact7_joint_weekday_confirmation_v01'
    newer = folders/'exact7_rebound_followthrough_v01'
    pinned = folders/'exact7_pinned_joint_veto_v02'
    stage85 = folders/'exact7_dapa_recovery_guard_v02'
    panel = read_panel(ROOT/'data/at_daily_external_2018_2026_v01/national_daily_with_reports_weather.csv')
    base_spec = json.loads((pinned/'protocol_before_test.json').read_text(encoding='utf-8'))['selected']['score_selected']['spec']
    old = json.loads((folders/'exact7_ewma_protection_v01'/'protocol_before_test.json').read_text(encoding='utf-8'))['legacy_ewma']
    original = json.loads((newer/'protocol_before_test.json').read_text(encoding='utf-8'))['thresholds']['recovered_share_q65_pooled']
    volume_reference = pd.read_csv(args.national, parse_dates=[DATE])
    market = pd.read_csv(args.market/'market_rows.csv',parse_dates=[DATE])
    totals = pd.read_csv(args.market/'daily_reconciliation.csv',parse_dates=[DATE])
    signal_rows = features(volume_reference, market, totals)
    signal_rows.to_csv(args.out/'market_features.csv',index=False,encoding='utf-8-sig')
    recovered = reference.recovery(panel)
    prices = reference.base.signals(panel)
    history = reference.attach(reference.base.load(histories,'past',prices),recovered)
    if len(history)!=811 or not history.resolved_at.lt(TEST_START).all():
        raise ValueError('The original pre-test cohort changed')
    past = reference.historical_85(history,base_spec,old)
    past = enrich(past.assign(**{BASELINE:reference.apply(past,original)}),signal_rows)
    replays = [scores(past.loc[past.resolved_at.lt(fold)], holdout)
               for fold,holdout in past.groupby('fold') if past.resolved_at.lt(fold).any()]

    specs = list(product(GUARDS,('pooled','crop'),(.15,.25,.4)))
    report = []
    for spec in specs:
        replay = [drops(valid,apply(valid,spec,cuts(known,spec))) for known,valid in replays]
        report.append(dict(spec=spec,family=GUARDS[spec[0]],fp=sum(a for a,_ in replay),tp=sum(b for _,b in replay)))
    # One specification per family is selected on chronological validation only.
    selected = {}
    for family in sorted(set(GUARDS.values())):
        useful = [row for row in report if row['family']==family and row['tp']==0 and row['fp']>0]
        selected[family] = max(useful,key=lambda row:row['fp'])['spec'] if useful else None
    known, fitted, last_label = fit_models(past)
    rules = {name: cuts(known,spec) if spec else {} for name,spec in [('reference_84',None),*selected.items()]}
    pd.DataFrame(report).to_csv(args.out/'past_candidates.csv',index=False,encoding='utf-8-sig')
    reference.warning.c.writejson(args.out/'protocol_before_test.json',dict(
        target={'calendar_days':7,'rise':.20},selected=selected,latest_calibration_label=past.resolved_at.max(),
        past_folds=[str(x) for x in past.fold.unique()],features=MODELS, cutoffs=rules,
        data_sha=reference.warning.c.sha(args.market/'market_rows.csv'),
        coverage_gate='exact national amount and volume; >=10 paired markets and >=80% matching volume',
        missing_market_action='keep original alert', selection='max earlier forward FP removal with zero earlier forward TP loss'))

    test = reference.attach(reference.base.load(pinned,'test',prices),recovered)
    test = enrich(test,signal_rows)
    archived = pd.read_csv(stage85/'test_predictions.csv',parse_dates=[DATE])
    test = test.merge(archived[KEYS+['sent_dapa_positive_history_day_median']],on=KEYS,validate='one_to_one')
    blocked = pd.read_csv(newer/'removed_alerts.csv',parse_dates=[DATE])
    blocked = blocked.loc[blocked.method.eq('recovered_share_q65_pooled'),KEYS].assign(blocked=True)
    test = test.merge(blocked,on=KEYS,how='left',validate='one_to_one')
    test[BASELINE] = test.sent_dapa_positive_history_day_median & ~test.blocked.eq(True)
    ref = test.assign(anchor_70=test[BASELINE])
    base,_ = reference.warning.metric(ref,test[BASELINE])
    if [base[k] for k in ('n','fp','tp','detected','early_kept')]!=[464,84,37,27,2]:
        raise ValueError('Frozen 84-FP alert reference did not reproduce')
    test = predict_models(test,fitted,last_label)

    metrics, first, dropped = [], [], []
    for name,spec in [('reference_84',None),*selected.items()]:
        rule = rules[name]
        sent = apply(test,spec,rule)
        test['sent_'+name] = sent
        stats,times = reference.warning.metric(ref,sent)
        before = times[times.old_first.notna()]
        fp,tp = drops(test,sent)
        metrics.append(dict(method=name,active=bool(rule),same_first_dates=bool(before.old_first.eq(before.new_first).all()),
                            **stats,filtered_false=fp,filtered_true=tp))
        first.append(times.assign(method=name))
        dropped.append(test.loc[test[BASELINE]&~sent,KEYS+['spike_label','resolved_at']].assign(method=name))
    summary = pd.DataFrame(metrics)
    ap = pd.concat([*(fold_metrics(b,str(b.fold.iloc[0])) for _,b in replays),fold_metrics(test,'test')],ignore_index=True)
    coverage = pd.concat([past.assign(split='past'),test.assign(split='test')]).groupby(['split','item']).agg(
        origins=(DATE,'size'),with_market=('market_available','sum')).reset_index()
    for name,table in [('comparison',summary),('first_alert_dates',pd.concat(first)),('removed_alerts',pd.concat(dropped)),
        ('matched_score_ap',ap),('coverage',coverage),('test_predictions',test.drop(columns=['blocked']))]:
        table.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    reference.warning.c.writejson(args.out/'applied_cutoffs.json',rules)
    print('Prior selection:',selected,flush=True)
    print(summary[['method','active','fp','tp','detected','same_first_dates']].to_string(index=False),flush=True)
    print(ap.loc[(ap.split=='test')&(ap.item=='ALL')].to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
