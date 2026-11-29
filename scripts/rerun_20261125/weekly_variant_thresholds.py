"""Compare +15%, +20%, and +25% on the same seven-calendar-day forecast origins."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import core as c
import weekly_variant_screen as screen
from alert_policy_audit_20261126 import calibrate, threshold as alert_threshold


LEVELS = (.15, .20, .25)
MODELS = ('LogisticRegression', 'HistGradientBoosting')


def predict(panels, bundle, test):
    date = screen.DATE
    splits = [(screen.w.public.TEST_START, None)] if test else screen.w.public.VALIDATION
    parts = []
    for start, end in splits:
        for _, (panel, features, _) in panels.items():
            for level in LEVELS:
                item = panel.assign(spike_label=panel.future_return.ge(level).astype(int))
                train, valid = item[item.future_date.lt(start)], item[item[date].ge(start)]
                if end:
                    valid = valid[valid.future_date.le(end)]
                if train.future_date.max() >= valid[date].min():
                    raise ValueError('A label was not available before the forecast')
                for model in MODELS:
                    score = c.predict(train, valid, features[bundle], model)
                    parts.append(valid[screen.KEY].assign(model=model, level=level, score=score,
                        fold='test' if test else start, train_target_max=train.future_date.max()))
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--directory', required=True, type=Path)
    args = parser.parse_args()
    out = args.directory
    selected_path = out / 'frozen_selection.json'
    selection = json.loads(selected_path.read_text(encoding='utf-8'))
    bundle = selection['horizons_fixed_hgb_bundle']
    c.writejson(out / 'severity_protocol.json', dict(selected_bundle=bundle, selection_sha256=c.sha(selected_path),
        data_sha256=c.sha(args.data), script_sha256=c.sha(Path(__file__)), levels=LEVELS, models=MODELS,
        fixed_target='First trading close on or after seven calendar days',
        selection='All severity levels disclosed; no selection by test performance'))
    raw = pd.read_csv(args.data, parse_dates=[screen.DATE])
    panels = {item: screen.prepare(part) for item, part in raw.groupby('item')}
    with threadpool_limits(limits=2):
        past = predict(panels, bundle, False)
        rules = pd.DataFrame([dict(level=level, model=model, item=item, policy=policy,
                threshold=alert_threshold(calibrate(group, policy)), oof_ap=average_precision_score(group.spike_label, group.score))
                for (level, model, item), group in past.groupby(['level', 'model', 'item']) for policy in screen.w.POLICY])
        rules.to_csv(out / 'severity_frozen_thresholds.csv', index=False)
        test = predict(panels, bundle, True)
    if not test.groupby(['level', 'model', 'item']).size().eq(120).all():
        raise ValueError('Severity settings are missing matched 120-origin test samples')
    rows = []
    for r in rules.itertuples(index=False):
        selected = test[test.level.eq(r.level) & test.model.eq(r.model) & test.item.eq(r.item)]
        score = c.metrics(selected.spike_label, selected.score, r.threshold)
        rows.append(dict(level=r.level, model=r.model, item=r.item, policy=r.policy, oof_ap=r.oof_ap,
                         tp=score['alerts'] - score['false_alerts'], **score))
    result = pd.DataFrame(rows)
    summary = result.groupby(['level', 'model', 'policy']).agg(oof_ap=('oof_ap', 'mean'), ap=('average_precision', 'mean'),
        prevalence=('prevalence', 'mean'), tp=('tp', 'sum'), fp=('false_alerts', 'sum'), positives=('positives', 'sum'))
    test.to_csv(out / 'severity_test_predictions.csv', index=False)
    result.to_csv(out / 'severity_per_crop.csv', index=False)
    summary.to_csv(out / 'severity_summary.csv')
    print(summary.round(4).to_string(), flush=True)


if __name__ == '__main__':
    main()
