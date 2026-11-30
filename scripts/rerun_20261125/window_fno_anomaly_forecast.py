"""Forecast new upper-band excursions and the existing 5–9 day price-spike label."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

import window_alert_signal_correlations as audit


DATE, KEYS, veto, c = audit.DATE, audit.KEYS, audit.veto, audit.c
PRICE, VOLUME = audit.previous.PRICE, audit.previous.VOLUME
WINDOW = 28
SEEDS = (c.SEED, c.SEED + 1)
EPOCHS = 14
MODEL_NAMES = ('distance', 'logistic', 'cnn', 'fno')
FORECASTERS = ('logistic', 'cnn', 'fno')


class Fourier1D(nn.Module):
    def __init__(self, width, modes=6):
        super().__init__()
        self.modes = modes
        self.real = nn.Parameter(torch.randn(width, width, modes) / np.sqrt(width * modes))
        self.imaginary = nn.Parameter(torch.randn(width, width, modes) / np.sqrt(width * modes))
        self.local = nn.Conv1d(width, width, 1)

    def forward(self, x):
        spectrum = torch.fft.rfft(x, dim=-1, norm='ortho')
        weights = torch.complex(self.real, self.imaginary)
        low = torch.einsum('bim,iom->bom', spectrum[..., :self.modes], weights)
        transformed = F.pad(low, (0, spectrum.size(-1) - self.modes))
        return torch.fft.irfft(transformed, n=x.size(-1), norm='ortho') + self.local(x)


class WindowNetwork(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        width = 16 if mode == 'fno' else 24
        self.lift = nn.Conv1d(channels, width, 1)
        block = (lambda _: Fourier1D(width)) if mode == 'fno' else (
            lambda dilation: nn.Conv1d(width, width, kernel_size=5, padding=2*dilation, dilation=dilation))
        self.layers = nn.ModuleList([block(1), block(2)])
        self.readout = nn.Sequential(nn.Linear(2*width, width), nn.GELU(), nn.Linear(width, 2))

    def forward(self, x):
        latent = self.lift(x.transpose(1, 2).contiguous())
        for layer in self.layers:
            latent = F.gelu(layer(latent) + latent)
        return self.readout(torch.cat((latent[..., -1], latent.mean(dim=-1)), dim=-1))


def sample(raw):
    records, features = [], []
    for crop, frame in raw.sort_values(KEYS).groupby('item'):
        price = np.log(frame[PRICE].reset_index(drop=True))
        volume = np.log(frame[VOLUME].reset_index(drop=True))
        dates = frame[DATE].reset_index(drop=True)
        day = dates.to_numpy(dtype='datetime64[D]')
        median = price.shift().rolling(WINDOW, min_periods=14).median()
        scale = (1.4826 * price.shift().rolling(WINDOW, min_periods=14).apply(
            lambda x: np.median(np.abs(x - np.median(x))), raw=True)).clip(lower=.03)
        band = median + 3*scale
        peak_start = np.searchsorted(day, day + np.timedelta64(5, 'D'))
        peak_stop = np.searchsorted(day, day + np.timedelta64(9, 'D'), side='right')
        p = price.to_numpy()
        peak = np.array([p[a:b].max() if a < b else np.nan for a, b in zip(peak_start, peak_stop, strict=True)])
        phase = 2*np.pi*dates.dt.dayofyear / 365.25
        week = 2*np.pi*dates.dt.dayofweek / 7
        gaps = dates.diff().dt.days.fillna(1)
        x = np.column_stack([price.diff(), price.diff(3), price-median, scale, volume.diff(), volume.diff(7),
             gaps, np.sin(phase), np.cos(phase), np.sin(week), np.cos(week),
             *(np.full(len(frame), float(crop == name)) for name in c.ITEMS)])
        for index in range(WINDOW-1, len(frame)):
            if pd.isna(band.iat[index]):
                continue
            origin = day[index]
            known = np.isfinite(peak[index]) and origin + np.timedelta64(9, 'D') <= day[-1]
            inside = p[index] <= band.iat[index]
            features.append(np.c_[x[index+1-WINDOW:index+1], np.linspace(-1., 0., WINDOW)])
            records.append(dict(item=crop, **{DATE: pd.Timestamp(origin)}, verified_through=pd.Timestamp(origin) + pd.Timedelta(days=9),
                available=known, upper_band=float(np.exp(band.iat[index])), inside=inside,
                interval_spike=int(peak[index]-p[index] >= np.log(1.20)) if known else np.nan,
                upper_excursion=int(peak[index] > band.iat[index]) if known and inside else np.nan,
                distance=(p[index]-band.iat[index])/scale.iat[index]))
    return pd.DataFrame(records).assign(feature_index=np.arange(len(records))), np.stack(features)


def flatten(x):
    return np.concatenate([x[:, -1], x[:, -3:].mean(axis=1), x[:, -7:].mean(axis=1), x.mean(axis=1)], axis=1)


def fit_nn(kind, x, ys, available, test):
    training_x, test_x = torch.tensor(x, dtype=torch.float32), torch.tensor(test, dtype=torch.float32)
    labels = torch.tensor(np.nan_to_num(ys), dtype=torch.float32)
    mask = torch.tensor(available, dtype=torch.bool)
    outcomes = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = WindowNetwork(x.shape[-1], kind)
        opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
        model.train()
        for _ in range(EPOCHS):
            for i in torch.randperm(len(labels)).split(128):
                logits = model(training_x[i])
                loss = F.binary_cross_entropy_with_logits(logits, labels[i], reduction='none')[mask[i]].mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            outcomes.append(torch.sigmoid(model(test_x)).numpy())
    return np.mean(outcomes, axis=0)


def scores(past, input_past, current, input_current, origins, cutoff):
    known = past[past.available & past.verified_through.lt(cutoff)]
    issue = origins[KEYS].merge(current, on=KEYS, validate='one_to_one')
    if len(issue) != len(origins) or known.verified_through.max() >= issue[DATE].min():
        raise ValueError('Mismatch of forecast dates or use of an unresolved training outcome')
    observed = input_past[known.feature_index]
    tested = input_current[issue.feature_index]
    mean = np.nanmean(observed, axis=(0, 1))
    scale = np.maximum(np.nanstd(observed, axis=(0, 1)), 1e-6)
    train = np.nan_to_num(((observed-mean)/scale).clip(-8, 8))
    test = np.nan_to_num(((tested-mean)/scale).clip(-8, 8))
    labels = known[['interval_spike', 'upper_excursion']].to_numpy(dtype=float)
    available = np.isfinite(labels)
    risk = issue[KEYS + ['inside', 'upper_excursion', 'interval_spike', 'distance']].copy()
    for name in FORECASTERS:
        if name == 'logistic':
            pred = np.column_stack([make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1000)).fit(
                flatten(train)[available[:, i]], labels[available[:, i], i]).predict_proba(flatten(test))[:, 1] for i in (0, 1)])
        else:
            pred = fit_nn(name, train, labels, available, test)
        risk[f'{name}_spike'], risk[f'{name}_anomaly'] = pred[:, 0], np.where(risk.inside, pred[:, 1], np.nan)
    out = origins.merge(risk, on=KEYS, validate='one_to_one')
    if not out.interval_spike.eq(out.spike_label).all():
        raise ValueError('The original interval labels changed')
    print(f'{cutoff.date()} trained on {len(known)} resolved origins, scored {len(out)}', flush=True)
    return out


def classification(past, test):
    output = []
    for model in MODEL_NAMES:
        score = model + '_anomaly' if model != 'distance' else model
        known = past[past.inside].dropna(subset=['upper_excursion', score])
        evaluated = test[test.inside].dropna(subset=['upper_excursion', score])
        p, r, thresholds = precision_recall_curve(known.upper_excursion, known[score])
        f1 = 2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1], 1e-12)
        cut = thresholds[np.flatnonzero(np.isclose(f1, f1.max()))[-1]]
        pred = evaluated[score].ge(cut)
        y = evaluated.upper_excursion.eq(1)
        tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
        output.append(dict(model=model, past_cutoff=cut, past_ap=average_precision_score(known.upper_excursion, known[score]),
            test_ap=average_precision_score(y, evaluated[score]), n=len(y), positives=int(y.sum()),
            prevalence=float(y.mean()), tp=tp, fp=fp, precision=tp/max(1,tp+fp), recall=tp/max(1,y.sum())))
    return pd.DataFrame(output)


def selection(past):
    out, grid = {}, []
    prepared = past.assign(anchor_74=past.anchor_73)
    for model in FORECASTERS:
        options = [dict(model=model, spec=None, **audit.audit(past, past.anchor_73)[0])]
        for head, mode, scope in product(('spike', 'anomaly'), ('pooled', 'crop'), ('all', 'additional')):
            signal = f'{model}_{head}'
            bounds = audit.previous.cutoff_table(prepared, signal, mode, margin=.025, scope=scope)
            spec = dict(score=signal, mode=mode, scope=scope, cuts=bounds)
            sent = audit.previous.issue(prepared, spec)
            summary, _ = audit.audit(past, sent)
            if summary['removed_tp'] != 0:
                raise ValueError('Calibration removed a known true warning')
            options.append(dict(model=model, spec=spec, **summary))
        out[model] = max(options, key=lambda x: x['removed_fp'])
        grid.extend(options)
    return out, pd.DataFrame(grid)


@threadpool_limits.wrap(limits=2)
def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('data', 'source', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    raw = veto.read(a.data)
    archive = veto.read(a.source / 'past_features.csv')
    past, x = sample(raw[raw[DATE].lt(veto.START)])
    historic = pd.concat([scores(past, x, past, x, group, pd.Timestamp(fold))
                          for fold, group in archive.groupby('fold')], ignore_index=True)
    rules, scans = selection(historic)
    historic.to_csv(a.out / 'past_predictions.csv', index=False)
    scans.to_csv(a.out / 'past_warning_rules.csv', index=False)
    c.writejson(a.out / 'protocol_before_test.json', dict(window=[5, 9], price_gain=.2, historical_only=rules,
        band='log price median of previous 28 trades plus 3 scaled MAD, with .03 log-scale floor',
        epochs=EPOCHS, seeds=SEEDS, data_hash=c.sha(a.data), archive_hash=c.sha(a.source / 'past_features.csv')))
    template = veto.read(a.source / 'test_decisions.csv')
    archived, z = sample(raw)
    trial = scores(past, x, archived, z, template, veto.START)
    baseline, _ = audit.audit(trial, trial.anchor_73)
    if [baseline[k] for k in ('n', 'detected', 'early', 'fp', 'tp')] != [476, 36, 6, 73, 72]:
        raise ValueError('The 73-warning reference no longer reproduces')
    warned = trial.assign(anchor_74=trial.anchor_73)
    reports = [dict(model='reference', **baseline)]
    starts = []
    for model, r in rules.items():
        active = audit.previous.issue(warned, r['spec'])
        value, paired = audit.audit(trial, active)
        reports.append(dict(model=model, past_fp_removed=r['removed_fp'], **value))
        starts.append(paired.assign(model=model))
        trial[f'alert_{model}'] = active
    warnings = pd.DataFrame(reports)
    anomalies = classification(historic, trial)
    warnings.to_csv(a.out / 'test_warning_filter.csv', index=False)
    anomalies.to_csv(a.out / 'test_new_anomaly_forecast.csv', index=False)
    trial.to_csv(a.out / 'test_predictions.csv', index=False)
    pd.concat(starts).to_csv(a.out / 'test_first_alerts.csv', index=False)
    print(anomalies.to_string(index=False), flush=True)
    print(warnings.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
