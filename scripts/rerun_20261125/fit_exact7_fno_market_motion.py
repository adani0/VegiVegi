"""Train three exact-day FNOs with observed market movements and transaction composition."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import compare_exact7_fno_high as fno
import exact7_market_motion as market
from combine_exact7_fno_lightgbm import FNO, LGB, SOURCE, verify
from core import sha, writejson
from evaluate_window_external_fno_qwen import model_cuts
from window_external_cohort import DATE, KEYS, TEST_START


GROUPS = dict(motion_fno=market.MOTION, volume_fno=market.VOLUME_MIX,
              joint_fno=(*market.MOTION,*market.VOLUME_MIX))
SCORES = [LGB,FNO,*GROUPS]


def history_matrix(labels, observed):
    cols = list(GROUPS['joint_fno'])
    matrix = np.empty((len(labels),fno.WINDOW,len(cols)),dtype=np.float32)
    lags = np.arange(1-fno.WINDOW,1)
    for item, group in labels.groupby('item'):
        hist = observed[observed.item.eq(item)].sort_values(DATE).set_index(DATE)
        idx = hist.index.get_indexer(group[DATE])
        if (idx < fno.WINDOW-1).any():
            raise ValueError('Added market features do not align with the FNO windows')
        matrix[group.feature_index] = hist[cols].to_numpy()[idx[:,None]+lags]
    return {key:matrix[:,:,[cols.index(col) for col in fields]] for key,fields in GROUPS.items()}


def forecast(labels, inputs, rows, cutoff):
    train = labels.loc[labels.current_value.notna()&labels.prior_high.notna()&labels.resolved_at.lt(cutoff)]
    fields = [*KEYS,'feature_index','resolved_at','endpoint_spike','current_cut']
    test = rows[KEYS].merge(labels[fields],on=KEYS,validate='one_to_one')
    if (len(test)!=len(rows) or not test[KEYS].equals(rows[KEYS].reset_index(drop=True))
            or not np.array_equal(test.endpoint_spike,rows.spike_label)
            or not np.array_equal(test.resolved_at,rows.resolved_at)
            or not train.resolved_at.max()<test[DATE].min()):
        raise ValueError('A date, label or chronological cutoff did not reproduce')
    result=rows.copy()
    for key, matrix in inputs.items():
        train_x,test_x = fno.normalized(matrix,train.feature_index,test.feature_index)
        result[key] = fno.fit(train_x,test_x,train.current_value.to_numpy(),
                              test.current_cut.to_numpy(),'quantile')
        if not np.isfinite(result[key]).all():
            raise ValueError(f'Missing risk estimate for {key}')
        print(cutoff.date(),key,len(train),len(test),'finished',flush=True)
    return result


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=3)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads)
    observed,_,_=market.load()
    observed.to_csv(args.out/'origin_market_features.csv',index=False,encoding='utf-8-sig')
    labels, baseline = fno.dataset(market.NATIONAL,market=True)
    extra = history_matrix(labels,observed)
    inputs = {key:np.concatenate([baseline,array],axis=-1) for key,array in extra.items()}
    read = lambda path:pd.read_csv(path,parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    past_path = SOURCE/'past_predictions.csv'
    past0 = read(past_path)
    verify(past0,811,72)
    if not past0.resolved_at.lt(TEST_START).all():
        raise ValueError('The earlier calibration set includes a later outcome')
    past=pd.concat([forecast(labels,inputs,rows,pd.Timestamp(fold))
                    for fold,rows in past0.groupby('fold')],ignore_index=True)
    cuts=model_cuts(past,SCORES)
    past_metrics,_=fno.evaluate(past,cuts,'past')
    past.to_csv(args.out/'past_predictions.csv',index=False,encoding='utf-8-sig')
    writejson(args.out/'protocol_before_test.json',dict(
        exact_day=7,threshold_gain=.20,market_groups=GROUPS,window=fno.WINDOW,modes=fno.ARM.modes,
        distribution='11 quantiles of log return from current price',
        standardization_and_missing='fit on earlier rows only; fill with training mean',
        seeds=fno.SEEDS,epochs=fno.EPOCHS,past_fpr_per_item=.10,thresholds=cuts,
        latest_calibration_date=past.resolved_at.max(),historical_predictions_sha=sha(past_path),
        national_sha=sha(market.NATIONAL),market_sha=sha(market.TRADES),reconciliation_sha=sha(market.RECONCILIATION),
        feature_script_sha=sha(Path(market.__file__)),script_sha=sha(Path(__file__))))
    print('Past thresholds frozen',flush=True)
    test0=read(SOURCE/'test_predictions.csv')
    verify(test0,464,68)
    test=forecast(labels,inputs,test0,TEST_START)
    test_metrics,episodes=fno.evaluate(test,cuts,'test')
    for name,table in [('test_predictions',test),('model_metrics',pd.concat([past_metrics,test_metrics])),
                       ('first_alerts',pd.concat(episodes,ignore_index=True))]:
        table.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(test_metrics.query("item=='ALL'").to_string(index=False),flush=True)


if __name__=='__main__':
    main()
