"""Calculate causal weekly and yearly STL components for wholesale price histories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stl_baselines import endpoint
from window_external_cohort import DATE, KEYS, PRICE, read_panel


LIMITS = {7: 182, 365: 1095}
PARTS = ('trend','seasonal','remainder','ready')


def vintage(values, pos, period):
    start = max(0, pos + 1 - LIMITS[period])
    return endpoint(values[start:pos+1],period)


def components(job):
    item, frame, period = job
    dates=pd.DatetimeIndex(frame[DATE])
    logp=np.log(frame[PRICE].to_numpy())
    daily=pd.Series(logp,index=dates).asfreq('D').ffill()
    values=daily.to_numpy()
    positions=daily.index.get_indexer(dates)
    arrays=np.empty((len(positions),4),dtype=float)
    for i,pos in enumerate(positions):
        parts,ready=vintage(values,int(pos),period)
        arrays[i,:3]=parts
        arrays[i,3]=ready
    if not np.allclose(arrays[:,:3].sum(axis=1),logp,rtol=0,atol=1e-10):
        raise ValueError('Components did not reconstruct the actual log price')
    origin_checks=[]
    for i in (100,500,1500,len(positions)-40):
        prefix=frame.iloc[:i+1]
        p=pd.Series(np.log(prefix[PRICE].to_numpy()),index=pd.DatetimeIndex(prefix[DATE])).asfreq('D').ffill()
        truncated,_=vintage(p.to_numpy(),len(p)-1,period)
        modified=values.copy()
        pos=positions[i]
        modified[pos+1:]+=3.
        perturbation,_=vintage(modified,pos,period)
        if not (np.allclose(truncated,arrays[i,:3],atol=1e-12,rtol=0) and
                np.allclose(perturbation,arrays[i,:3],atol=1e-12,rtol=0)):
            raise ValueError('Later dates affected the STL input')
        origin_checks.append(str(dates[i].date()))
    out=frame[KEYS].reset_index(drop=True).join(pd.DataFrame(arrays,columns=[f'stl_{period}_{s}' for s in PARTS]))
    return item,period,out,origin_checks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    source=read_panel(args.data)
    tasks=[(item,panel[KEYS+[PRICE]],period) for period in LIMITS for item,panel in source.groupby('item')]
    values={}
    checks=[]
    with ProcessPoolExecutor(max_workers=4) as workers:
        for item,period,frame,dates in workers.map(components,tasks):
            values[item,period]=frame
            checks.append(dict(item=item,period=period,rows=len(frame),
                               ready=int(frame[f'stl_{period}_ready'].sum()),prefix_checks=dates))
            print(item,period,len(frame),'STL dates validated',flush=True)
    crops=[values[item,7].merge(values[item,365],on=KEYS,validate='one_to_one')
             for item in sorted(source.item.unique())]
    combined=pd.concat(crops,ignore_index=True).sort_values(KEYS)
    if len(combined)!=len(source):
        raise ValueError('An original trade row was lost during STL preprocessing')
    combined.to_csv(args.out/'stl_inputs.csv',index=False,encoding='utf-8-sig')
    (args.out/'stl_preprocess.json').write_text(json.dumps(dict(
        source_sha=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        periods_in_calendar_days=list(LIMITS),max_history_in_calendar_days=LIMITS,checked=checks
    ),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()

