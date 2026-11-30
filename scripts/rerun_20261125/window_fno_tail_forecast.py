"""Forecast continuous upper-tail risk with FNO and a matching CNN control."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

import window_fno_anomaly_forecast as previous


DATE, KEYS, c, veto = previous.DATE, previous.KEYS, previous.c, previous.veto
ARMS = {'fno_14': ('fno', 14), 'fno_28': ('fno', 28), 'cnn_28': ('cnn', 28)}
PEAK_CUT = np.log(1.20)
EPOCHS = 14


def read(path, extra=()):
    return pd.read_csv(path, parse_dates=[DATE, *extra], float_precision='round_trip')


def sample(raw):
    base, x = previous.sample(raw)
    outcomes = []
    for _, rows in raw.sort_values(KEYS).groupby('item'):
        dates = rows[DATE].to_numpy(dtype='datetime64[D]')
        p = rows[previous.PRICE].to_numpy()
        a = np.searchsorted(dates, dates + np.timedelta64(5, 'D'))
        b = np.searchsorted(dates, dates + np.timedelta64(9, 'D'), side='right')
        highest = [p[start:end].max() if start < end else np.nan for start, end in zip(a,b,strict=True)]
        outcomes.append(rows[KEYS + [previous.PRICE]].assign(highest=highest))
    t = base.merge(pd.concat(outcomes), on=KEYS, validate='one_to_one')
    t['continuous_target'] = np.log(t.highest/t[previous.PRICE])
    t['band_distance_log'] = np.log(t.upper_band/t[previous.PRICE])
    verified = t[t.available]
    if not verified.continuous_target.ge(PEAK_CUT).eq(verified.interval_spike).all():
        raise ValueError('The continuous peak target did not reproduce the binary outcome')
    return t, x


def tail(z):
    return np.where(z >= 0, .5*np.exp(-abs(z)), 1-.5*np.exp(-abs(z)))


def probability(kind, raw_train, y, raw_test, test_band):
    mean = np.nanmean(raw_train, axis=(0,1))
    scale = np.maximum(np.nanstd(raw_train, axis=(0,1)), 1e-6)
    x = torch.as_tensor(np.nan_to_num(((raw_train-mean)/scale).clip(-8,8)), dtype=torch.float32)
    test = torch.as_tensor(np.nan_to_num(((raw_test-mean)/scale).clip(-8,8)), dtype=torch.float32)
    y_scale = max(float(y.std()), .05)
    target = torch.as_tensor(y/y_scale, dtype=torch.float32)
    out = []
    for seed in previous.SEEDS:
        torch.manual_seed(seed)
        model = previous.WindowNetwork(x.shape[-1], kind)
        opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
        for _ in range(EPOCHS):
            for batch in torch.randperm(len(target)).split(128):
                loc, scale_raw = model(x[batch]).unbind(dim=-1)
                width = F.softplus(scale_raw)+.05
                loss = (width.log()+(target[batch]-loc).abs()/width).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                opt.step()
        model.eval()
        with torch.no_grad():
            loc, raw_width = model(test).unbind(dim=-1)
            center, width = loc.numpy()*y_scale, (F.softplus(raw_width).numpy()+.05)*y_scale
        out.append(np.array([tail((PEAK_CUT-center)/width), tail((test_band-center)/width)]).T)
    return np.mean(out, axis=0)


def predict(table, features, evaluation, x_eval, rows, cutoff):
    train = table[table.available & table.verified_through.lt(cutoff)]
    query = rows[KEYS].merge(evaluation, on=KEYS, validate='one_to_one')
    if len(query) != len(rows) or train.verified_through.max() >= query[DATE].min():
        raise ValueError('The forecast grid or chronology changed')
    if not rows[KEYS + ['spike_label']].merge(query[KEYS + ['interval_spike']], on=KEYS,
            validate='one_to_one').eval('spike_label == interval_spike').all():
        raise ValueError('The 20% labels changed')
    table = query[KEYS].copy()
    for name, (kind, length) in ARMS.items():
        risk = probability(kind, features[train.feature_index, -length:], train.continuous_target.to_numpy(),
                           x_eval[query.feature_index, -length:], query.band_distance_log.to_numpy())
        table[f'{name}_spike'] = risk[:,0]
        table[f'{name}_anomaly'] = np.where(query.inside, risk[:,1], np.nan)
    print(f'{cutoff.date()}: {len(train)} resolved origins; {len(rows)} evaluated', flush=True)
    return rows.merge(table, on=KEYS, validate='one_to_one')


def classify(past, test):
    out = []
    for name in ('distance','logistic','cnn','fno',*ARMS):
        score = name if name == 'distance' else f'{name}_anomaly'
        old = past[past.inside].dropna(subset=[score, 'upper_excursion'])
        new = test[test.inside].dropna(subset=[score, 'upper_excursion'])
        p, r, t = precision_recall_curve(old.upper_excursion, old[score])
        f1 = 2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1], 1e-12)
        idx = np.flatnonzero(np.isclose(f1, f1.max()))[-1]
        cut = t[idx]
        y, flags = new.upper_excursion.eq(1), new[score].ge(cut)
        tp, fp = int((y&flags).sum()), int((~y&flags).sum())
        out.append(dict(model=name, ap_past=average_precision_score(old.upper_excursion,old[score]),
            ap_test=average_precision_score(y,new[score]), n=len(new), positives=int(y.sum()), fp=fp,tp=tp,
            precision=tp/max(1,tp+fp), recall=tp/max(1,y.sum()), cutoff=cut))
    return pd.DataFrame(out)


@threadpool_limits.wrap(limits=2)
def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('data','archive','out'):
        parser.add_argument('--'+field, type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    raw = read(a.data)
    sources, xs = sample(raw[raw[DATE].lt(veto.START)])
    archive_past = read(a.archive/'past_predictions.csv',('future_date',))
    cfg = json.loads((a.archive/'protocol_before_test.json').read_text(encoding='utf-8'))['historical_only']['fno']['spec']
    archive_past['anchor_72'] = previous.audit.previous.issue(archive_past.assign(anchor_74=archive_past.anchor_73),cfg)
    if [(archive_past.anchor_72 & archive_past.spike_label.eq(y)).sum() for y in (0,1)] != [126,68]:
        raise ValueError('The historical 72-alarm comparator did not reproduce')
    past = pd.concat([predict(sources,xs,sources,xs,q,pd.Timestamp(f)) for f,q in archive_past.groupby('fold')],ignore_index=True)
    past.to_csv(a.out/'past_predictions.csv',index=False)
    c.writejson(a.out/'protocol_before_test.json', dict(days=[5,9],gain=.2,loss='Laplace negative log-likelihood for log maximum return',
        epochs=EPOCHS,arms=ARMS,seeds=previous.SEEDS,earliest_eval=veto.START,archive_past=c.sha(a.archive/'past_predictions.csv')))
    test = read(a.archive/'test_predictions.csv').assign(anchor_72=lambda t: t.alert_fno)
    tables, x = sample(raw)
    test = predict(sources,xs,tables,x,test,veto.START)
    if [(test.anchor_72 & test.spike_label.eq(y)).sum() for y in (0,1)] != [72,72]:
        raise ValueError('The archived set of 72 false and 72 true alerts changed')
    test.to_csv(a.out/'test_predictions.csv',index=False)
    result = classify(past,test)
    result.to_csv(a.out/'anomaly_comparison.csv',index=False)
    print(result.to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
