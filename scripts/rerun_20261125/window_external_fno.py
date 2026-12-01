"""Retrain the three-mode FNO on expanded history and compare matched IFS inputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import window_fno_architecture_sweep as previous
from window_external_cohort import DATE, KEYS, TEST_START, add_endpoint, load_groups, origins, read_panel


ARM = previous.Arm(modes=3)
EPOCHS = previous.ref.EPOCHS
SEEDS = previous.ref.previous.SEEDS


def matrices(panel, groups):
    labels, price = previous.ref.sample(panel)
    values = [*groups['observed'], *groups['monthly_reports'], 'report_age_days']
    observed = np.empty((*price.shape[:2],len(values)),dtype='float32')
    forecast = np.empty((len(price),len(groups['forecast'])),dtype='float32')
    has_ifs = np.empty(len(price),dtype=bool)
    lags = np.arange(1-previous.WINDOW,1)
    for item, rows in labels.groupby('item'):
        src=panel[panel.item.eq(item)].set_index(DATE)
        idx=src.index.get_indexer(rows[DATE])
        if idx.min()<previous.WINDOW-1:
            raise ValueError('FNO sequence must use 28 prices ending at its origin')
        k=rows.feature_index.to_numpy()
        observed[k] = src[values].to_numpy(dtype=float)[idx[:,None]+lags]
        forecast[k] = src[groups['forecast']].to_numpy(dtype=float)[idx]
        has_ifs[k] = src.ifs_available.to_numpy(dtype=bool)[idx]
    flags = np.asarray([col.endswith('_yoy') for col in values])
    daily = np.concatenate([price,observed,np.isnan(observed[:,:,flags])],axis=-1)
    ifs=np.broadcast_to(forecast[:,None,:],(*price.shape[:2],forecast.shape[-1]))
    return labels, price.astype('float32'),daily.astype('float32'),np.concatenate([daily,ifs],axis=-1).astype('float32'),has_ifs


def fit(data, train, test, y, *, arm=ARM, binary=False):
    x,y = data[train],y.astype('float32')
    center=np.nanmean(x,axis=(0,1))
    spread=np.maximum(np.nanstd(x,axis=(0,1)),1e-6)
    if not np.isfinite(center).all():
        raise ValueError('An entire FNO training feature was missing')
    batch_x=torch.tensor(np.nan_to_num(((x-center)/spread).clip(-8,8)))
    test_x=torch.tensor(np.nan_to_num(((data[test]-center)/spread).clip(-8,8)))
    unit=1.0 if binary else max(float(y.std()),.05)
    batch_y=torch.tensor(y/unit)
    result=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=previous.Operator(batch_x.shape[-1], arm)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        for _ in range(EPOCHS):
            for subset in torch.randperm(len(train)).split(128):
                loc, log_width = model(batch_x[subset]).unbind(dim=1)
                if binary:
                    loss=F.binary_cross_entropy_with_logits(loc,batch_y[subset])
                else:
                    width=F.softplus(log_width)+.05
                    loss=(width.log()+(batch_y[subset]-loc).abs()/width).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                optimizer.step()
        with torch.inference_mode():
            loc,log_width=model.eval()(test_x).unbind(dim=1)
            if binary:
                result.append(torch.sigmoid(loc).numpy())
            else:
                z=(previous.ref.PEAK_CUT-loc.numpy()*unit)/((F.softplus(log_width).numpy()+.05)*unit)
                result.append(previous.ref.tail(z))
    return np.mean(result,axis=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','archive','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--endpoint-days',type=int,choices=[7])
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    panel=read_panel(args.data)
    cohort=origins(args.archive,panel,args.endpoint_days)
    labels, prices, external, forecasts, has_ifs=matrices(panel,load_groups(args.data))
    if args.endpoint_days is not None:
        labels=add_endpoint(labels,panel,args.endpoint_days)
        labels['available']=labels.endpoint_price.notna()
        labels['continuous_target']=np.log(labels.endpoint_price/labels.origin_price)
        labels['interval_spike']=labels.endpoint_spike
        labels['verified_through']=labels[DATE]+pd.Timedelta(days=args.endpoint_days)
    all_records=[]
    for fold, rows in cohort.groupby('fold',sort=True):
        cut=TEST_START if fold=='test' else pd.Timestamp(fold)
        issue=rows[KEYS+['spike_label','ifs_available']].merge(labels,on=KEYS,validate='one_to_one')
        if len(issue)!=len(rows) or not issue.interval_spike.eq(issue.spike_label).all():
            raise ValueError(f'FNO target mismatch: {fold}')
        ix=issue.feature_index.to_numpy()
        valid=issue.ifs_available.to_numpy(dtype=bool)
        known=labels.available & labels.verified_through.lt(cut)
        if cut>issue[DATE].min() or not np.array_equal(has_ifs[ix],valid):
            raise ValueError(f'FNO origins or IFS cohort changed: {fold}')
        specs=[('fno_price',prices,known,np.ones(len(ix),dtype=bool)),
               ('fno_reports_weather',external,known,np.ones(len(ix),dtype=bool)),
               ('fno_overlap_control',external,known&has_ifs,valid),
               ('fno_overlap_ifs',forecasts,known&has_ifs,valid)]
        base=issue[KEYS].copy()
        counts={}
        for name, features,tr,te in specs:
            train_ids=labels.loc[tr,'feature_index'].to_numpy()
            print(f'{fold} {name}, {len(train_ids)} training examples and {te.sum()} forecasts',flush=True)
            counts[name]=len(train_ids)
            base[name]=np.nan
            base.loc[te,name]=fit(features,train_ids,ix[te],labels.loc[tr,'continuous_target'].to_numpy())
            print(f'{fold} {name} completed',flush=True)
        base=base.merge(rows,on=KEYS,validate='one_to_one')
        base.to_csv(args.out/f'fold_{fold}.csv',index=False,encoding='utf-8-sig')
        all_records.append(base)
        previous.c.writejson(args.out/f'training_{fold}.json', counts)
    pd.concat(all_records,ignore_index=True).to_csv(args.out/'fno_predictions.csv',index=False,encoding='utf-8-sig')
    previous.c.writejson(args.out/'fno_run.json',dict(modes=ARM.modes,input_observations=previous.WINDOW,
                                epochs=EPOCHS,seeds=SEEDS,endpoint_days=args.endpoint_days,data_hash=previous.c.sha(args.data),device='cpu'))


if __name__=='__main__':
    main()




