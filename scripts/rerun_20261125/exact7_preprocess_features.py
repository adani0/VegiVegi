"""Make one-sided price and volume decompositions for a matched FNO comparison."""
import numpy as np
import pandas as pd

from window_external_cohort import DATE, KEYS, PRICE, VOLUME
from window_preserve_true_alerts import seasonal_median


def rolling_scale(x, size=28):
    window=x.shift(1).rolling(size,min_periods=14)
    mad=window.apply(lambda values:np.median(np.abs(values-np.median(values))),raw=True)
    return (1.4826*mad).clip(lower=.015)


def lag_regression(x):
    """Historical one-step innovations from a rolling lagged projection."""
    values=x.to_numpy()
    lags=np.column_stack([x.shift(7+i).to_numpy() for i in range(4)])
    design=np.column_stack([np.ones(len(x)),lags])
    clean=np.nan_to_num(design)
    valid=np.isfinite(lags).all(axis=1)
    clean[~valid]=0
    xx=np.cumsum(clean[:,:,None]*clean[:,None,:],axis=0)
    xy=np.cumsum(clean*values[:,None],axis=0)
    expected=np.full(len(x),np.nan)
    penalty=np.diag([0.,.001,.001,.001,.001])
    for k in range(120,len(x)):
        start=max(10,k-730)
        matrix=xx[k-1]-xx[start-1]+penalty
        vector=xy[k-1]-xy[start-1]
        coef=np.linalg.solve(matrix,vector)
        expected[k]=design[k]@coef
    return x-pd.Series(expected,index=x.index)


def cusum(z):
    values=np.nan_to_num(z.to_numpy()).clip(-8,8)
    path=np.empty((len(values),2),dtype=float)
    positive=negative=0.
    for i,value in enumerate(values):
        positive=max(0.,positive+value-.5)
        negative=max(0.,negative-value-.5)
        path[i]=min(positive,12.),min(negative,12.)
    return path


def price_volume_groups(panel):
    p,q=np.log(panel[PRICE]),np.log(panel[VOLUME])
    xs={'price':p,'volume':q}
    haar={}
    for name,x in xs.items():
        for width in (2,4,8,16):
            recent=x.rolling(width).mean()
            haar[f'{name}_haar_{width}']=recent-recent.shift(width)
    ema={}
    regression={}
    shock={}
    for name,x in xs.items():
        fast=x.ewm(span=5,adjust=False).mean()
        slow=x.ewm(span=26,adjust=False).mean()
        ema[f'{name}_short_long']=fast-slow
        ema[f'{name}_past_level_deviation']=x-slow.shift(1)
        ema[f'{name}_long_slope']=slow.diff(7)
        scale=rolling_scale(x.diff())
        innovation=lag_regression(x)
        regression[f'{name}_innovation']=innovation
        regression[f'{name}_innovation_diff']=innovation.diff(3)
        delta=x.diff()
        z=(delta-delta.shift(1).rolling(28,min_periods=14).median())/scale
        shock[f'{name}_shock_z']=z.clip(-8,8)
        shock[f'{name}_rise_cusum'],shock[f'{name}_fall_cusum']=cusum(z).T
    ranks={}
    for name,x in xs.items():
        normal=x.shift(1).rolling(28,min_periods=14)
        ranks[f'{name}_level_mad']=(x-normal.median())/rolling_scale(x)
        ranks[f'{name}_relative_to_high']=x-x.shift(1).rolling(28,min_periods=14).max()
        ranks[f'{name}_return_7']=x.diff(7)
        ranks[f'{name}_return_14']=x.diff(14)
    dates=panel[DATE]
    doy=dates.dt.dayofyear.to_numpy()
    season={}
    for name,x in xs.items():
        reference=pd.Series(seasonal_median(x,doy,dates),index=x.index)
        season[f'{name}_calendar_residual']=x-reference
        season[f'{name}_calendar_level_slope']=reference.diff(7)
        season[f'{name}_calendar_ready']=reference.notna().astype(float)
        seasonal_weekday=x.groupby(dates.dt.dayofweek,sort=False).transform(
            lambda s:s.shift(1).rolling(12,min_periods=5).median())
        season[f'{name}_weekday_residual']=x-seasonal_weekday
    return {name:pd.DataFrame(values,index=panel.index) for name,values in dict(
        haar=haar,ewma=ema,lag_projection=regression,robust_gap=ranks,dynamic_shock=shock,
        calendar_normal=season).items()}


def stl_groups(panel):
    results={}
    for period in (7,365):
        z=panel[f'stl_{period}_remainder']
        trend=panel[f'stl_{period}_trend']
        seasonal=panel[f'stl_{period}_seasonal']
        ready=panel[f'stl_{period}_ready']
        results[f'stl_{period}']=pd.DataFrame(dict(remainder=z,trend_move=trend.diff(7),
            season=seasonal,remainder_move=z.diff(3),ready=ready))
    results['stl_combined']=pd.concat([results['stl_7'].add_suffix('_week'),
                                      results['stl_365'].add_suffix('_year')],axis=1)
    r=panel['stl_7_remainder']
    rolling=r.shift(1).rolling(28,min_periods=14)
    stl_scale=(1.4826*rolling.apply(lambda values:np.median(np.abs(values-np.median(values))),raw=True)).clip(lower=.03)
    results['stl_replace']=pd.DataFrame(dict(delta=r.diff(),delta3=r.diff(3),
                    gap=r-rolling.median(),scale=stl_scale))
    return results


def asof_check(one_item, variants):
    points=(500,len(one_item)-40)
    for i in points:
        prefix=price_volume_groups(one_item.iloc[:i+1])
        for name,frame in variants.items():
            earlier=prefix[name].to_numpy()
            original=frame.iloc[:i+1].to_numpy()
            if not np.allclose(earlier,original,equal_nan=True,rtol=0,atol=1e-10):
                raise ValueError(f'Future data changed {name} before row {i}')


def feature_windows(panel, labels, original, stl):
    universe=panel.merge(stl,on=KEYS,validate='one_to_one')
    stacks={}
    for item,frame in universe.groupby('item'):
        frame=frame.reset_index(drop=True)
        local=price_volume_groups(frame)
        asof_check(frame,local)
        local.update(stl_groups(frame))
        marks=labels[labels.item.eq(item)]
        i=pd.Index(frame[DATE]).get_indexer(marks[DATE])
        if i.min()<27:
            raise ValueError('An input history is shorter than 28 trade observations')
        path=i[:,None]+np.arange(-27,1)
        rows=marks.feature_index.to_numpy()
        for name,values in local.items():
            sequence=values.to_numpy(dtype='float32')[path]
            if name not in stacks:
                stacks[name]=np.empty((len(original),28,sequence.shape[-1]),dtype='float32')
            stacks[name][rows]=sequence
    for name,sequence in stacks.items():
        # These four columns are the original price changes, rolling price gap and scale.
        base=original[:,:,4:] if name=='stl_replace' else original
        stacks[name]=np.concatenate([base,sequence],axis=2).astype('float32',copy=False)
    return stacks
