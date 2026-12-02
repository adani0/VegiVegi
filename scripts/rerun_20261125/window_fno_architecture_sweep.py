"""Compare four FNO design choices and the effect of adding market inputs."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

import window_anomaly_fixed_fpr as budget
import window_fno_tail_forecast as ref
import window_market_diffusion_alerts as diffuse


DATE, KEYS, c, veto = ref.DATE, ref.KEYS, ref.c, ref.veto
WINDOW = 28
QUANTILES = np.array([.10, .25, .50, .75, .90])
MARKET_SIGNALS = ('within_market_price_1', 'mix_1', 'fraction_up_1', 'persistent_up', 'active_market_concentration')


@dataclass(frozen=True)
class Arm:
    grid: str = 'trades'
    modes: int = 6
    local: bool = False
    loss: str = 'laplace'


ARMS = {'modes3': Arm(modes=3), 'modes10': Arm(modes=10), 'hybrid': Arm(local=True),
        'calendar': Arm(grid='calendar'), 'quantiles': Arm(loss='quantiles'), 'market': Arm(grid='market')}
REFERENCES = ('logistic', 'fno', 'fno_14', 'fno_28', 'cnn_28')


class Operator(nn.Module):
    def __init__(self, features, arm, outputs=None):
        super().__init__()
        width = 16
        self.lift = nn.Conv1d(features, width, 1)
        self.spectral = nn.ModuleList([ref.previous.Fourier1D(width, modes=arm.modes) for _ in range(2)])
        self.local = nn.ModuleList([nn.Conv1d(width, width, 3, padding=d, dilation=d) for d in (1, 2)]) if arm.local else None
        if outputs is None:
            outputs = len(QUANTILES) if arm.loss == 'quantiles' else 2
        self.readout = nn.Sequential(nn.Linear(2*width, width), nn.GELU(), nn.Linear(width, outputs))

    def forward(self, x):
        z = self.lift(x.transpose(1, 2).contiguous())
        for i, layer in enumerate(self.spectral):
            residual = layer(z)
            if self.local is not None:
                residual = residual + self.local[i](z)
            z = F.gelu(z + residual)
        return self.readout(torch.cat((z[..., -1], z.mean(dim=-1)), dim=-1))


def grids(raw, markets):
    targets, x = ref.sample(raw)
    calendar = np.full((len(x), WINDOW, x.shape[-1]+1), np.nan, dtype=np.float32)
    by_market = np.full((len(x), WINDOW, len(MARKET_SIGNALS)), np.nan, dtype=np.float32)
    market_features = diffuse.features(raw, markets)
    for item, history in raw.sort_values(KEYS).groupby('item'):
        dates = pd.DatetimeIndex(history[DATE])
        dates64 = dates.to_numpy(dtype='datetime64[D]')
        observed_markets = market_features[market_features.item.eq(item)].set_index(DATE).reindex(dates)[list(MARKET_SIGNALS)].to_numpy()
        issue = targets[targets.item.eq(item)]
        ix = issue.feature_index.to_numpy()
        position = dates.get_indexer(issue[DATE])
        lags = np.arange(1-WINDOW,1)
        position = position[:,None] + lags
        if position.min() < 0 or not (dates64[position[:,-1]] == issue[DATE].to_numpy(dtype='datetime64[D]')).all():
            raise ValueError('Input sequences do not end on the forecast origin')
        offsets = (dates64[position]-dates64[position[:,-1,None]]).astype(int)+WINDOW-1
        present = offsets >= 0
        calendar[ix[:,None],:, -1] = 0.
        rows = np.broadcast_to(ix[:,None], position.shape)[present]
        calendar[rows, offsets[present], :-1] = x[ix][present]
        calendar[rows, offsets[present], -1] = 1.
        calendar[ix,:, -2] = np.linspace(-1., 0., WINDOW)
        by_market[ix] = observed_markets[position]
    return targets, dict(trades=x, calendar=calendar, market=np.concatenate([x, by_market],axis=-1))


def ordered(values):
    center = values[:,2]
    distances = F.softplus(values[:,[0,1,3,4]]) + .02
    return torch.stack([center-distances[:,0]-distances[:,1], center-distances[:,1], center,
                        center+distances[:,2], center+distances[:,2]+distances[:,3]],dim=1)


def survival_quantiles(quantile, threshold):
    predictions = []
    for q, limit in zip(quantile,threshold,strict=True):
        if limit < q[0]:
            scale = max((q[1]-q[0])/np.log(2.5),.001)
            p = 1 - .10*np.exp((limit-q[0])/scale)
        elif limit > q[-1]:
            scale = max((q[-1]-q[-2])/np.log(2.5),.001)
            p = .10*np.exp((q[-1]-limit)/scale)
        else:
            p = 1-np.interp(limit,q,QUANTILES)
        predictions.append(p)
    return np.asarray(predictions)


def fit(arm, raw_train, outcome, raw_test, anomaly_limit):
    loc = np.nanmean(raw_train,axis=(0,1))
    scale = np.maximum(np.nanstd(raw_train,axis=(0,1)), 1e-6)
    train = torch.tensor(np.nan_to_num(((raw_train-loc)/scale).clip(-8,8)),dtype=torch.float32)
    test = torch.tensor(np.nan_to_num(((raw_test-loc)/scale).clip(-8,8)),dtype=torch.float32)
    y_scale = max(float(outcome.std()),.05)
    y = torch.tensor(outcome/y_scale,dtype=torch.float32)
    probabilities = torch.tensor(QUANTILES,dtype=torch.float32)
    gain = np.full(len(test),ref.PEAK_CUT)
    outputs = []
    for seed in ref.previous.SEEDS:
        torch.manual_seed(seed)
        net = Operator(train.shape[-1],arm)
        opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
        for _ in range(ref.EPOCHS):
            for batch in torch.randperm(len(y)).split(128):
                fitted = net(train[batch])
                if arm.loss == 'quantiles':
                    err = y[batch,None]-ordered(fitted)
                    loss = torch.maximum(probabilities*err,(probabilities-1)*err).mean()
                else:
                    peak, spread = fitted.unbind(dim=1)
                    width = F.softplus(spread)+.05
                    loss = (width.log()+(y[batch]-peak).abs()/width).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                opt.step()
        net.eval()
        with torch.no_grad():
            predicted = net(test)
            if arm.loss == 'quantiles':
                q = ordered(predicted).numpy().astype(float)*y_scale
                outputs.append(np.column_stack([survival_quantiles(q,gain),survival_quantiles(q,anomaly_limit)]))
            else:
                center, spread = predicted.unbind(dim=1)
                peak, width = center.numpy()*y_scale,(F.softplus(spread).numpy()+.05)*y_scale
                outputs.append(np.column_stack([ref.tail((gain-peak)/width),ref.tail((anomaly_limit-peak)/width)]))
    return np.mean(outputs,axis=0)


def predict(training, matrices, current, features, origins, cutoff):
    hist = training[training.available & training.verified_through.lt(cutoff)]
    issue = origins[KEYS].merge(current,on=KEYS,validate='one_to_one')
    if len(issue) != len(origins) or hist.verified_through.max() >= issue[DATE].min():
        raise ValueError('The forecast origin or chronological training cutoff changed')
    score = issue[KEYS].copy()
    for name, arm in ARMS.items():
        out = fit(arm,matrices[arm.grid][hist.feature_index],hist.continuous_target.to_numpy(),
                   features[arm.grid][issue.feature_index],issue.band_distance_log.to_numpy())
        score[f'{name}_spike'] = out[:,0]
        score[f'{name}_anomaly'] = np.where(issue.inside,out[:,1],np.nan)
    print(f'{cutoff.date()}: {len(hist)} train and {len(issue)} evaluation origins',flush=True)
    return origins.merge(score,on=KEYS,validate='one_to_one')


def select_operating_points(past):
    score_map = {name: f'{name}_anomaly' for name in (*REFERENCES,*ARMS)}
    results=[]
    for model, column in score_map.items():
        known = past[past.inside].dropna(subset=[column,'upper_excursion'])
        negatives = known.loc[known.upper_excursion.eq(0),column].to_numpy()
        ap = average_precision_score(known.upper_excursion,known[column])
        for q in (.05,.10,.15):
            threshold,fp=budget.cutoff(negatives,q)
            results.append(dict(model=model,column=column,budget=q,cut=threshold,past_fp=fp,past_negatives=len(negatives),past_ap=ap))
    return pd.DataFrame(results)


def strict_selection(past):
    base = past.assign(anchor_74=past.anchor_72)
    folds = sorted(base.fold.unique())[1:]
    history = [(base[base.future_date.lt(fold)],base[base.fold.eq(fold)]) for fold in folds]
    records = [dict(spec=None,fit_fp=0,replay_fp=0,replay_tp=0)]
    calibrator = ref.previous.audit.previous
    for name, head, mode, scope in product(ARMS,('spike','anomaly'),('crop','pooled'),('all','additional')):
        def make(data):
            score=f'{name}_{head}'
            cut=calibrator.cutoff_table(data,score,mode,margin=.025,scope=scope)
            return dict(score=score,mode=mode,scope=scope,cuts=cut)
        def losses(data,rule):
            y=data.loc[data.anchor_72 & ~calibrator.issue(data,rule),'spike_label']
            return int(y.eq(0).sum()), int(y.eq(1).sum())
        spec=make(base)
        a,b=losses(base,spec)
        if b:
            raise ValueError('A fitted rule removed a known true alert')
        trials=[losses(valid,make(train)) for train,valid in history]
        records.append(dict(spec=spec,fit_fp=a,replay_fp=sum(x[0] for x in trials),replay_tp=sum(x[1] for x in trials)))
    eligible = [r for r in records if not r['replay_tp'] and (r['replay_fp']>0 or r['spec'] is None)]
    best=max(eligible,key=lambda r:(r['replay_fp'],r['fit_fp']))
    return dict(past_fit=max(records,key=lambda r:r['fit_fp']),protected=best),pd.DataFrame(records)


@threadpool_limits.wrap(limits=2)
def main():
    torch.set_num_threads(2)
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','markets','market-update','source','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    raw,markets=ref.read(a.data),ref.read(a.markets)
    held=ref.read(a.source/'past_predictions.csv',('future_date',))
    training,matrices=grids(raw[raw[DATE].lt(veto.START)],markets[markets[DATE].lt(veto.START)])
    past=pd.concat([predict(training,matrices,training,matrices,grp,pd.Timestamp(fold))
                    for fold,grp in held.groupby('fold')],ignore_index=True)
    if len(past)!=832 or not past.future_date.lt(veto.START).all():
        raise ValueError('The earlier data coverage changed')
    operating=select_operating_points(past)
    gates,sweep=strict_selection(past)
    operating.to_csv(a.out/'past_operating_points.csv',index=False)
    sweep.to_csv(a.out/'past_gates.csv',index=False)
    past.to_csv(a.out/'past_predictions.csv',index=False)
    c.writejson(a.out/'protocol_before_test.json',dict(arms={k:asdict(v) for k,v in ARMS.items()},window=[5,9],rise=.2,
        selected_for_ranking=operating[operating.budget.eq(.10)].sort_values('past_ap',ascending=False).iloc[0].model,
        gates=gates,latest_calibration_outcome=past.future_date.max(),epochs=ref.EPOCHS,seeds=ref.previous.SEEDS,
        past_hash=c.sha(a.source/'past_predictions.csv'),script_hash=c.sha(Path(__file__))))

    fresh=ref.read(a.market_update)
    extended=pd.concat([markets[markets[DATE].lt(fresh[DATE].min())],fresh],ignore_index=True)
    issue=ref.read(a.source/'test_predictions.csv')
    targets,features=grids(raw[raw[DATE].le(issue[DATE].max())],extended)
    test=predict(training,matrices,targets,features,issue,veto.START)
    outcomes=[]
    for rule in operating.to_dict('records'):
        subset=test[test.inside].dropna(subset=[rule['column'],'upper_excursion'])
        y=subset.upper_excursion.eq(1)
        sent=subset[rule['column']].ge(rule['cut'])
        tp,fp=int((sent&y).sum()),int((sent&~y).sum())
        outcomes.append(dict(**rule,ap_test=average_precision_score(y,subset[rule['column']]),positives=int(y.sum()),
                             negatives=int((~y).sum()),tp=tp,fp=fp,precision=tp/max(tp+fp,1)))
    table=pd.DataFrame(outcomes)
    table.to_csv(a.out/'test_anomaly_budget.csv',index=False)
    wrapped=test.assign(anchor_74=test.anchor_72)
    original=ref.previous.audit.audit(test.assign(anchor_73=test.anchor_72),test.anchor_72)[0]
    if [original[k] for k in ('n','fp','tp','detected','early')]!=[476,72,72,36,6]:
        raise ValueError('The 72-warning baseline changed')
    records=[dict(rule='reference',**original)]
    firsts=[]
    for name,rule in gates.items():
        sent=ref.previous.audit.previous.issue(wrapped,rule['spec'])
        metrics,dates=ref.previous.audit.audit(test.assign(anchor_73=test.anchor_72),sent)
        records.append(dict(rule=name,fit_fp=rule['fit_fp'],prior_forward_tp=rule['replay_tp'],**metrics))
        firsts.append(dates.assign(rule=name))
        test[f'sent_{name}']=sent
    pd.DataFrame(records).to_csv(a.out/'test_existing_warning_filter.csv',index=False)
    pd.concat(firsts,ignore_index=True).to_csv(a.out/'test_first_alerts.csv',index=False)
    test.to_csv(a.out/'test_predictions.csv',index=False)
    print(table[table.budget.eq(.10)][['model','past_ap','ap_test','tp','fp','precision']].to_string(index=False),flush=True)
    print(pd.DataFrame(records).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
