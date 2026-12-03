"""Add known Korean calendar events to the archived cabbage market + KMA experiment."""
import argparse
from datetime import date, timedelta
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import compare_cabbage_kma_weather as kma
from compare_cabbage_kma_weather import base, fno, DATE, KEYS, ROOT
from core import writejson, sha
from evaluate_window_external_fno_qwen import paired_ranges


REFERENCE = ROOT / 'model_results/cabbage_exact7_history_weather_v02_kma_verified'
# Exceptional holidays become available the day AFTER the government decision.
DECISIONS = {date.fromisoformat(event): date.fromisoformat(approved) for event, approved in [
    ('2020-08-17', '2020-07-21'), ('2023-10-02', '2023-09-05'),
    ('2024-10-01', '2024-09-03'), ('2025-01-27', '2025-01-14'),
    ('2025-06-03', '2025-04-08'), ('2026-05-01', '2026-04-06'),
    ('2026-07-17', '2026-02-03')]}
DAY = timedelta(days=1)


def calendar_frame(dates):
    public = holidays.KR(years=range(dates.min().year-1, dates.max().year+2), language='en_US')
    anchors = {name: sorted(d for d in public if label in public.get_list(d))
               for name, label in [('seollal', 'Korean New Year'), ('chuseok', 'Chuseok')]}
    def kimjang(d):
        return (11, 11) <= (d.month, d.day) <= (12, 10)

    def closed(d, origin):
        return d.weekday() >= 5 or (d in public and DECISIONS.get(d, date.min) < origin)

    rows = []
    for stamp in dates:
        origin = stamp.date()
        target = origin + 7*DAY
        row = {DATE: stamp}
        for name, centers in anchors.items():
            center = min(centers, key=lambda d: abs((origin-d).days))
            offset = (origin-center).days
            row[name+'_before'] = int(-7 <= offset <= -2)
            row[name+'_during'] = int(abs(offset) <= 1)
            row[name+'_after'] = int(2 <= offset <= 7)
            row[name+'_at_target'] = int(abs(offset+7) <= 1)
        # Count the full weekend/public-holiday spell touching the forecast window,
        # including a spell that starts before today or ends after the target.
        longest = 0
        for i in range(1,8):
            d = origin + i*DAY
            if closed(d, origin):
                left, right = d, d
                while closed(left-DAY, origin):
                    left -= DAY
                while closed(right+DAY, origin):
                    right += DAY
                longest = max(longest, (right-left).days+1)
        row['long_break_length'] = longest if longest >= 3 else 0
        row['target_day_off'] = int(closed(target, origin))
        row['kimjang_now'] = int(kimjang(origin))
        row['kimjang_at_target'] = int(kimjang(target))
        rows.append(row)
    return pd.DataFrame(rows).set_index(DATE)


@threadpool_limits.wrap(limits=2)
def run(out):
    torch.set_num_threads(3)
    eligible, cohort, variants, _ = kma.prepare(kma.KMA, kma.BASE)
    matrix, cols = variants['long_kma']
    del variants
    trading = pd.read_csv(fno.SOURCE, usecols=KEYS, parse_dates=[DATE])
    dates = pd.DatetimeIndex(trading.loc[trading.item.eq(base.CROP),DATE].sort_values())
    events = calendar_frame(pd.date_range(dates.min(),dates.max()))
    fields = list(events)
    for col in fields:
        eligible[col] = eligible[DATE].map(events[col])
        cohort[col] = cohort[DATE].map(events[col])
    pos = dates.get_indexer(eligible[DATE])
    if (pos < fno.WINDOW-1).any() or eligible.row_id.duplicated().any():
        raise ValueError('Trading history mismatch')
    event_seq = np.zeros((*matrix.shape[:2], len(fields)), dtype=np.float32)
    event_seq[eligible.row_id] = events.reindex(dates).to_numpy()[pos[:,None]+np.arange(1-fno.WINDOW,1)]
    combined = np.concatenate([matrix,event_seq],axis=-1)
    # Official 2026 dates and an announced 2025 bridge holiday.
    assert events.loc['2026-02-11','long_break_length']==5
    assert events.loc['2026-09-20','long_break_length']==4
    assert events.loc['2025-01-23','long_break_length']==6
    assert events.loc['2026-11-04','kimjang_at_target']==1
    out.mkdir(parents=True, exist_ok=False)
    events.to_csv(out/'calendar_features.csv',encoding='utf-8-sig')
    writejson(out/'design.json',dict(comparison='long_kma vs same arm plus all calendar features',
              fields=fields,kimjang='11-11 through 12-10 inclusive',library=holidays.__version__,
              decision_dates={str(d):str(v) for d,v in DECISIONS.items()},source_cohort_sha=sha(kma.BASE/'cohort.csv'),
              threshold='2025 non-event FPR <= 0.10', model_settings='archived long_kma'))
    all_metrics, subsets, training = [], [], []
    for split in ['calibration','evaluation']:
        layer=cohort[cohort.window.eq(split)].copy()
        layer['fold']=layer[DATE].dt.to_period('Q').dt.start_time
        parts=[]
        for fold, query in layer.groupby('fold'):
            known=eligible[eligible.resolved_at.lt(fold)]
            assert known.resolved_at.max()<query[DATE].min()
            x,test=fno.normalized(combined,known.row_id,query.row_id)
            part=query[KEYS+['spike_label','resolved_at','run_id','fold']+fields].copy()
            part['fno_events']=fno.fit(x,test,known.y_current.to_numpy(),query.current_cut.to_numpy(),'quantile')
            part['lightgbm_events']=base.fit_lgb(known,query,cols+fields)
            parts.append(part)
            training.append(dict(fold=fold,n_train=len(known),n_test=len(query),last_train_label=known.resolved_at.max()))
            print(fold.date(),len(known),len(query),flush=True)
        frame=pd.concat(parts,ignore_index=True)
        keys=KEYS+['spike_label','resolved_at','run_id','fold']
        control=pd.read_csv(REFERENCE/f'{split}_predictions.csv',parse_dates=[DATE,'resolved_at','fold'],
                            usecols=keys+['fno_long_kma','lightgbm_long_kma'],float_precision='round_trip')
        frame=frame.merge(control,on=keys,validate='one_to_one')
        assert len(frame)==len(layer)==len(control)
        if split=='calibration':
            assert frame.resolved_at.max()<base.START_EVALUATION
            cuts=base.cut_table(frame)
            writejson(out/'cutoffs_before_evaluation.json',cuts)
        all_metrics.append(kma.summarize(frame,cuts,split))
        frame.to_csv(out/f'{split}_predictions.csv',index=False,encoding='utf-8-sig')
        if split=='evaluation':
            for model in ['fno','lightgbm']:
                before,after=model+'_long_kma',model+'_events'
                delta,low,high=paired_ranges(frame,before,after,np.random.default_rng(61))
                print(model,'paired AP',delta,low,high,flush=True)
                for group,mask in {'festival':frame[fields[:8]].any(axis=1),
                                   'long_break':frame.long_break_length.gt(0),
                                   'kimjang':frame[['kimjang_now','kimjang_at_target']].any(axis=1),
                                   'all':frame[DATE].notna()}.items():
                    for rule in [before,after]:
                        g=frame[mask]
                        subsets.append(dict(group=group,**base.metric(g,rule,g[rule])))
    pd.DataFrame(training).to_csv(out/'fit_cutoffs.csv',index=False)
    pd.concat(all_metrics).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(subsets).to_csv(out/'event_subgroups.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    run(parser.parse_args().out)
