"""Compare original and later models under the saved M2 seven-observation protocol."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing

import numpy as np
import pandas as pd
import torch

import core as c
from compare_cabbage_history_weather import fit_lgb
import compare_exact7_fno_high as fno
from paired_origin_weather_release import WEATHER
from test_origin_weather_lags import REFERENCE as ORIGIN, OUT as LAGS

ROOT = c.ROOT / 'model_results'
SOURCE = ROOT / 'rerun_20261125_v01'
STL = ROOT / 'stl_baselines_20261125_v01'
MATCHED = ROOT / 'paper_tables_20261126_v01'
OUT = ROOT / 'milestone_model_recheck_v01'
DATE, PRICE = '경매일자', '가격_원kg'
ID = [DATE, 'future_date', 'spike_label']
TAGS = ['price_only', 'price_volume', 'm1_full', 'origin_weather', 'ifs', 'imports', 'reports', 'combined']
FORECAST_ARMS = ['FNO', 'LightGBM_quantile', 'FNO_LightGBM']
NEW_TAGS = ['price_only', 'm1_full', 'm1_full_origin_lag1_3']


def load_csv(path):
    return pd.read_csv(path, float_precision='round_trip')


def samples(frame):
    return {fold: (train, valid) for fold, train, valid in c.slices(frame)} | {
        'test': (frame.loc[frame.future_date.lt('2026-01-01') & frame.spike_label.notna()],
                 frame.loc[frame[DATE].ge('2026-01-01') & frame.spike_label.notna()])}


def align(saved, reference):
    pd.testing.assert_frame_equal(saved[ID].reset_index(drop=True), reference[ID].reset_index(drop=True), check_dtype=False)


def metrics(item, model, tag, oof, test, source):
    cut = c.threshold(oof.spike_label, oof.score)
    result = dict(item=item, model=model, tag=tag, source=source,
                  oof_ap=c.metrics(oof.spike_label, oof.score, cut)['average_precision'],
                  **c.metrics(test.spike_label, test.score, cut))
    if 'predicted_price' in test:
        diff = test.predicted_price - test.future_price
        result.update(price_mae=np.abs(diff).mean(), price_rmse=np.sqrt(np.mean(diff**2)),
                      oof_price_mae=np.abs(oof.predicted_price - oof.future_price).mean())
    return result


def historical(item, frame):
    sets = samples(frame)
    reference = pd.concat([valid[ID] for fold, (_, valid) in sets.items() if fold != 'test'])
    test_ref = sets['test'][1]
    assert len(test_ref) == 148
    rows = []
    matrix = load_csv(MATCHED / 'all_matched_per_crop_metrics.csv')
    table = matrix.loc[matrix.item.eq(item)]
    # Exact duplicates of the fixed matrix are identified by model, input and variant.
    for r in table.itertuples():
        path = c.ROOT / r.artifact_path
        oof, test = [pd.read_csv(path / f'{part}.csv', parse_dates=ID[:2], float_precision='round_trip') for part in ['oof','test']]
        align(oof, reference)
        align(test, test_ref)
        result = metrics(item, r.model, r.tag, oof, test, 'M2 archived predictions')
        np.testing.assert_allclose(result['average_precision'], r.average_precision)
        rows.append(result | {'variant': r.variant})
    # Additional fixed M2/follow-up models. Select input per model by OOF later.
    extras = ['ConditionalLogistic', 'CatBoost', 'CatBoostQuantile', 'QuantileForest', 'LightGBM', 'XGBoost', 'TabPFN']
    summary = load_csv(SOURCE / 'all_metrics.csv')
    subset = summary.loc[summary.item.eq(item) & summary.model.isin(extras) & summary.h.eq(7) &
                         summary.tau.eq(.2) & summary.tag.isin(TAGS) & summary.scope.eq('national') &
                         summary.n.eq(148) & summary.variant.eq(0)]
    for name, group in subset.groupby('model', sort=False):
        for tag, grp in group.groupby('tag', sort=False):
            row = grp.iloc[-1].to_dict()
            rows.append(row | {'source': 'M2 follow-up metrics archive'})
    # STL comparisons use the identical national price file, dates and labels.
    allstl = load_csv(STL / 'all_metrics.csv')
    chosen = allstl.loc[allstl.item.eq(item)&allstl.status.eq('ok')]
    for r in chosen.itertuples():
        path = STL / 'experiments' / r.key
        oof, test = [pd.read_csv(path / f'{part}.csv', parse_dates=ID[:2], float_precision='round_trip') for part in ['oof','test']]
        align(oof, reference)
        align(test, test_ref)
        rows.append(metrics(item, r.family, f'period={r.period}; width={r.width}', oof, test, 'STL forecast archive'))
    for tag in ['price_only','price_ifs']:
        path = SOURCE / 'neuralprophet'
        blocks = [load_csv(path/f'{item}_{tag}_oof_{fold}.csv') for fold in sets if fold!='test']
        test = load_csv(path/f'{item}_{tag}_test.csv')
        rename = {'date': DATE, 'target_date': 'future_date', 'actual': 'spike_label'}
        oof = pd.concat(blocks,ignore_index=True).rename(columns=rename)
        test = test.rename(columns=rename)
        for df in [oof,test]:
            for col in ID[:2]:
                df[col] = pd.to_datetime(df[col])
        align(oof,reference)
        align(test,test_ref)
        rows.append(metrics(item, 'NeuralProphet', tag, oof, test, 'M2 forecast archive'))
    for name, col in [('가격 유지', None), ('직전 7관측 수익률 규칙', 'price_return_7')]:
        recent = test_ref[col].to_numpy() if col else np.zeros(len(test_ref))
        out = c.metrics(test_ref.spike_label, recent, .2)
        row = dict(item=item, model=name, source='M2 baseline replay', tag='fixed', **out)
        if col is None:
            diff = test_ref[PRICE] - test_ref.future_price
            row.update(price_mae=np.abs(diff).mean(), price_rmse=np.sqrt(np.mean(diff**2)))
        rows.append(row)
    return rows


def calendar_weather(frame, item, root):
    file = root / item / 'release.csv.gz'
    weather = load_csv(file).set_index(DATE)
    return weather[WEATHER].reindex(frame[DATE].dt.strftime('%Y-%m-%d')).to_numpy(dtype=np.float32)


def refit(item):
    torch.set_num_threads(1)
    frame = pd.read_csv(SOURCE / 'national_ifs.csv', parse_dates=ID[:2], float_precision='round_trip')
    frame = frame.loc[frame.item.eq(item)].sort_values(DATE).reset_index(drop=True)
    groups = json.loads((SOURCE / 'groups.json').read_text(encoding='utf-8-sig'))[item]
    assert frame.future_date.equals(frame[DATE].shift(-7))
    valid = frame.spike_label.notna()
    np.testing.assert_array_equal(frame.loc[valid, 'spike_label'], frame.future_price[valid].ge(1.2*frame.loc[valid, PRICE]))
    frame['y_current'] = np.log(frame.future_price / frame[PRICE])
    frame['prior_high'] = frame[PRICE].shift().rolling(28, min_periods=1).max().fillna(frame[PRICE])
    frame['y_high'] = np.log(frame.future_price / frame.prior_high)
    frame['current_cut'] = np.log(1.2)
    frame['high_cut'] = np.log(1.2 * frame[PRICE] / frame.prior_high)
    one = calendar_weather(frame,item,ORIGIN)
    frame[WEATHER] = calendar_weather(frame,item,LAGS/'lag3')
    sets = samples(frame)
    rows = []
    for tag in NEW_TAGS:
        advanced = tag == 'm1_full_origin_lag1_3'
        cols = groups['m1_full' if advanced else tag]
        assert not any(name.startswith(('future','target','spike')) for name in cols)
        raw = frame[cols].to_numpy(dtype=np.float32)
        if advanced:
            raw = np.column_stack([raw,one])
        # Left-pad the short startup history, keeping all M2 training dates.
        padded = np.pad(raw, ((27, 0), (0, 0)), constant_values=np.nan)
        sequence = padded[np.arange(len(frame))[:, None] + np.arange(28)]
        path = OUT/f'{item}_{tag}_predictions.csv'
        blocks = []
        for fold, (train, query) in ([] if path.exists() else sets.items()):
            assert train.future_date.max() < query[DATE].min()
            x,z = fno.normalized(sequence, train.index, query.index)
            fr,fq = fno.fit(x,z,train.y_current.to_numpy(),query.current_cut.to_numpy(),'quantile',return_quantiles=True)
            lr,lq = fit_lgb(train,query,cols+(WEATHER if advanced else []),return_quantiles=True)
            predictions = query[ID+['future_price']].copy()
            q50 = np.flatnonzero(np.isclose(fno.QUANTILES,.5)).item()
            predictions['FNO_score'] = fr
            predictions['LightGBM_quantile_score'] = lr
            predictions['FNO_LightGBM_score'] = (fr + lr) / 2
            predictions['FNO_price'] = query[PRICE].to_numpy()*np.exp(fq[:,q50])
            predictions['LightGBM_quantile_price'] = query.prior_high.to_numpy()*np.exp(lq[:,q50])
            predictions['FNO_LightGBM_price'] = (predictions.FNO_price+predictions.LightGBM_quantile_price)/2
            predictions['fold'] = fold
            blocks.append(predictions)
        if blocks:
            data = pd.concat(blocks,ignore_index=True)
            data.to_csv(path,index=False)
        else:
            data = pd.read_csv(path,parse_dates=ID[:2],float_precision='round_trip')
        for name in FORECAST_ARMS:
            selected = data[ID+['future_price','fold',name+'_score',name+'_price']].rename(
                columns={name+'_score':'score',name+'_price':'predicted_price'})
            rows.append(metrics(item,name,tag,selected.loc[selected.fold.ne('test')],selected.loc[selected.fold.eq('test')],'new M2 refit'))
        print(item,tag,'completed',flush=True)
    return rows, frame


def main():
    OUT.mkdir(exist_ok=True)
    c.writejson(OUT/'protocol.json', dict(input=c.sha(SOURCE/'national_ifs.csv'),groups=c.sha(SOURCE/'groups.json'),
        folds=c.FOLDS,test='2026 first half original 148 resolved observations per vegetable',
        target='seven subsequent observed trading prices and +20%',threshold='maximum pooled OOF F1, ties highest',
        score_ensemble='arithmetic mean of the two risk scores; arithmetic mean of price medians separately',
        comments=['New FNO processes 28 observed days of M2 features with causal left padding.',
                  'New LightGBM fits price quantiles relative to the recent high.',
                  'Weather uses same origin/target prices, appending revised shipment weather from lag 1 for FNO and lag 3 for LightGBM.']))
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
        result = list(pool.map(refit,c.ITEMS))
    rows = []
    for item,(new,frame) in zip(c.ITEMS,result,strict=True):
        rows.extend(new)
        rows.extend(historical(item,frame))
    all_rows = pd.DataFrame(rows)
    price = all_rows.dropna(subset=['oof_price_mae']).sort_values(['oof_price_mae','tag'])
    price = pd.concat([price.drop_duplicates(['model','item']),all_rows.loc[all_rows.model.eq('가격 유지')]],ignore_index=True)
    price.to_csv(OUT/'selected_by_oof_price_mae.csv',index=False)
    price.groupby('model')[['price_mae','price_rmse']].mean().to_csv(OUT/'price_comparison.csv')
    llm = load_csv(SOURCE/'llm_predictions.csv')
    llm = llm.loc[llm.role.eq('test') & llm.evidence_status.eq('ok') & llm.common_complete].copy()
    assert len(llm)==86 and llm.actual.sum()==11
    for tag in NEW_TAGS:
        files = [load_csv(OUT/f'{item}_{tag}_predictions.csv').assign(item=item) for item in c.ITEMS]
        model_scores = pd.concat(files,ignore_index=True)
        model_scores = model_scores.loc[model_scores.fold.eq('test')].rename(columns={DATE:'date','future_date':'target_date'})
        llm=llm.merge(model_scores[['item','date','target_date','spike_label'] + [n+'_score' for n in FORECAST_ARMS]],
                      on=['item','date','target_date'],validate='one_to_one')
        assert np.array_equal(llm.pop('spike_label'),llm.actual)
        llm=llm.rename(columns={n+'_score':n+'_'+tag for n in FORECAST_ARMS})
    assert len(llm)==86
    tested_scores=['numerical_probability','standalone','retrieval','hybrid']+[n+'_'+tag for n in FORECAST_ARMS for tag in NEW_TAGS]
    pd.DataFrame([dict(model=score,n=len(llm),positives=int(llm.actual.sum()),
                       ap=c.metrics(llm.actual,llm[score],.2)['average_precision']) for score in tested_scores]).to_csv(OUT/'qwen_common_subset_ap.csv',index=False)
    all_rows.to_csv(OUT/'all_per_crop.csv',index=False)
    comparable = all_rows.dropna(subset=['oof_ap']).sort_values(['oof_ap','tag','source'],ascending=[False,True,True])
    selected = comparable.drop_duplicates(['model','item'])
    selected.to_csv(OUT/'selected_by_oof.csv',index=False)
    cols=['average_precision','f1','precision','recall','accuracy','alerts','false_alerts','price_mae','price_rmse']
    summary=selected.groupby('model').agg(crops=('item','nunique'),**{col:(col,'mean') for col in cols})
    summary.to_csv(OUT/'model_comparison.csv')
    print(summary.round(4).to_string(),flush=True)


if __name__=='__main__':
    main()
