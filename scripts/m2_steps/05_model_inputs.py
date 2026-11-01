"""05: transform fixed features/targets into model-specific data contracts.

No imputers, scalers, estimators or NeuralProphet models are fitted here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from workflow_common import OUT, stage_dir, require, write_csv, write_json, write_text

N_LAGS = 28
HORIZON = 7
PARTITIONS = ['in_train', 'in_validation_quarter', 'in_final_training', 'in_test']
TARGET_FIELDS = {'future_price', 'future_date', 'future_return', 'spike_label',
                 'future_low_markets', 'future_low_volume'}
IDENTIFIERS = {'sample_id', 'item', '품목명', '경매일자', 'observation_index'}


def flag(series: pd.Series) -> np.ndarray:
    """Read booleans without turning the string 'False' into True."""
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    values = series.astype(str).str.lower()
    if not values.isin(['true', 'false', '1', '0']).all():
        raise ValueError(f'Unexpected partition values in {series.name}')
    return values.isin(['true', '1']).to_numpy()


def validate_and_transform(panel: pd.DataFrame, national: pd.DataFrame, manifest: dict):
    """Create aligned in-memory tables, checking the complete observation map."""
    panel = panel.copy()
    national = national.copy()
    panel['경매일자'] = pd.to_datetime(panel['경매일자'])
    panel['future_date'] = pd.to_datetime(panel['future_date'])
    national['경매일자'] = pd.to_datetime(national['경매일자'])
    needed = {'sample_id', 'item', 'observation_index', '경매일자', 'future_date',
              'spike_label', '가격_원kg', 'future_price', *PARTITIONS}
    missing = needed.difference(panel.columns)
    if missing:
        raise ValueError(f'Stage04 feature panel lacks {sorted(missing)}')
    if panel.sample_id.isna().any() or panel.sample_id.duplicated().any():
        raise ValueError('sample_id must identify exactly one commodity/origin')
    if panel.duplicated(['item', '경매일자']).any():
        raise ValueError('Duplicate commodity/origin rows')
    if set(panel.item) != set(manifest):
        raise ValueError('Feature manifest commodities and panel differ')

    union = list(dict.fromkeys(col for groups in manifest.values()
                               for cols in groups.values() for col in cols))
    if not union:
        raise ValueError('No predictor columns')
    forbidden = set(union) & (TARGET_FIELDS | IDENTIFIERS | set(PARTITIONS))
    forbidden |= {c for c in union if c.startswith('future_') or c.startswith('in_')}
    if forbidden:
        raise ValueError(f'Future/target/identifier/partition metadata in X: {sorted(forbidden)}')
    if set(union).difference(panel.columns):
        raise ValueError('Manifest predictor column missing from panel')
    numeric = panel[union].apply(pd.to_numeric, errors='raise')
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError('Infinite predictor found; stage04 must encode missing as NaN')

    series_rows = []
    for item, item_panel in panel.groupby('item', sort=False):
        part = national[national['품목명'].eq(item)].sort_values('경매일자').reset_index(drop=True)
        item_panel = item_panel.sort_values('observation_index').reset_index(drop=True)
        expected_index = np.arange(len(part), dtype=np.int64)
        if len(item_panel) != len(part):
            raise ValueError(f'Incomplete feature/national observation map for {item}')
        if not np.array_equal(item_panel.observation_index.to_numpy(), expected_index):
            raise ValueError(f'Observation indices must be complete and contiguous for {item}')
        if not np.array_equal(item_panel['경매일자'].to_numpy(), part['경매일자'].to_numpy()):
            raise ValueError(f'Feature and national dates differ for {item}')
        if not np.allclose(item_panel['가격_원kg'], part['가격_원kg']):
            raise ValueError(f'Feature and national current prices differ for {item}')
        target_date = part['경매일자'].shift(-HORIZON)
        target_price = part['가격_원kg'].shift(-HORIZON)
        if not item_panel.future_date.equals(target_date):
            # Series names differ, but .equals intentionally ignores names.
            raise ValueError(f'Target dates are not exactly +7 observations for {item}')
        if not np.allclose(item_panel.future_price, target_price, equal_nan=True):
            raise ValueError(f'Target price does not map to the target date for {item}')
        labelled = target_price.notna()
        if not np.array_equal(item_panel.spike_label.notna(), labelled):
            raise ValueError(f'Unavailable future labels must remain missing for {item}')
        expected_y = (target_price[labelled] / part.loc[labelled, '가격_원kg'] - 1 >= .20).astype(int)
        actual_y = item_panel.loc[labelled, 'spike_label'].astype(int)
        if not np.array_equal(expected_y, actual_y):
            raise ValueError(f'Event labels disagree with +7/+20% for {item}')
        series_rows.append(pd.DataFrame({
            'ID': item,
            'item': item,
            'observation_index': expected_index,
            'ds': pd.Timestamp('2000-01-01') + pd.to_timedelta(expected_index, unit='D'),
            'real_date': part['경매일자'].to_numpy(),
            'y': part['가격_원kg'].to_numpy(dtype=float),
        }))

    labelled = panel.spike_label.notna()
    origin = panel.loc[labelled, ['sample_id', 'item', 'observation_index',
                                 '경매일자', 'future_date', 'spike_label',
                                 '가격_원kg', 'future_price', *PARTITIONS]].copy()
    origin = origin.rename(columns={'경매일자': 'origin_date', 'future_date': 'target_date',
                                    '가격_원kg': 'current_price'})
    origin['spike_label'] = origin.spike_label.astype(np.int8)
    origin['observation_index'] = origin.observation_index.astype(np.int64)
    for col in PARTITIONS:
        origin[col] = flag(origin[col])
    origin['np_history_available'] = origin.observation_index >= N_LAGS - 1
    origin = origin.reset_index(drop=True)
    predictors = panel.loc[labelled, ['sample_id', 'item']].reset_index(drop=True)
    predictors[union] = numeric.loc[labelled].to_numpy(dtype=float)
    if not origin.sample_id.equals(predictors.sample_id):
        raise ValueError('X and y sample order differs')
    series = pd.concat(series_rows, ignore_index=True)
    if not origin.loc[origin.in_test, 'np_history_available'].all():
        raise ValueError('Test origins lack the NeuralProphet context; comparison rows would differ')
    return origin, predictors, series, union


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    source = OUT / '04_features_targets'
    clean = OUT / '03_cleaning' / '01_national_daily.csv'
    for path, step in [(source/'feature_panel.csv', '04'),
                       (source/'feature_manifest.json', '04'), (clean, '03')]:
        require(path, step)
    panel = pd.read_csv(source/'feature_panel.csv', parse_dates=['경매일자', 'future_date'])
    national = pd.read_csv(clean, parse_dates=['경매일자'])
    manifest = json.loads((source/'feature_manifest.json').read_text(encoding='utf-8'))
    origin, predictors, series, union = validate_and_transform(panel, national, manifest)
    out = stage_dir('05_model_inputs')
    write_csv(out/'origins.csv', origin)
    write_csv(out/'tabular_features.csv', predictors)
    write_csv(out/'neuralprophet_series.csv', series)
    write_json(out/'feature_manifest.json', manifest)
    arrays = out/'arrays';arrays.mkdir(exist_ok=True)
    counts = []
    array_manifest = []
    for item in manifest:
        mask = origin.item.eq(item).to_numpy()
        o = origin.loc[mask].reset_index(drop=True)
        x = predictors.loc[mask].reset_index(drop=True)
        cols = list(dict.fromkeys(c for selected in manifest[item].values() for c in selected))
        matrix = x[cols].to_numpy(dtype=np.float64)
        y = o.spike_label.to_numpy(dtype=np.int8)
        ids = o.sample_id.astype(str).to_numpy(dtype=str)
        np.savez_compressed(arrays/f'{item}_tabular.npz', X=matrix, y=y,
                            sample_ids=ids, feature_names=np.asarray(cols, dtype=str),
                            **{c: o[c].to_numpy(dtype=bool) for c in PARTITIONS})
        prices = series[series.item.eq(item)].sort_values('observation_index').y.to_numpy(dtype=float)
        eligible = o.np_history_available.to_numpy(dtype=bool)
        indices = o.loc[eligible, 'observation_index'].to_numpy(dtype=int)
        histories = np.stack([prices[i-N_LAGS+1:i+1] for i in indices])[:, :, None]
        assert histories.shape == (len(indices), N_LAGS, 1)
        assert np.allclose(histories[:, -1, 0], o.loc[eligible, 'current_price'])
        np.savez_compressed(arrays/f'{item}_price_history28.npz',
                            X_price_history=histories,
                            y=o.loc[eligible, 'spike_label'].to_numpy(dtype=np.int8),
                            sample_ids=o.loc[eligible, 'sample_id'].astype(str).to_numpy(dtype=str),
                            observation_indices=indices,
                            **{c: o.loc[eligible, c].to_numpy(dtype=bool) for c in PARTITIONS})
        array_manifest.append(dict(item=item,tabular_path=f'arrays/{item}_tabular.npz',
                                   tabular_shape=list(matrix.shape),target_shape=list(y.shape),
                                   history_path=f'arrays/{item}_price_history28.npz',
                                   history_shape=list(histories.shape),features=cols,
                                   missing_predictor_cells=int(np.isnan(matrix).sum())))
        for role in [*PARTITIONS, 'np_history_available']:
            selection = o[role].to_numpy(dtype=bool)
            counts.append(dict(item=item,role=role,n=int(selection.sum()),
                               positive=int(o.loc[selection, 'spike_label'].sum())))
    write_csv(out/'input_counts.csv', pd.DataFrame(counts))
    write_json(out/'array_manifest.json', array_manifest)
    write_json(out/'input_contract.json', dict(
        task='exact +7 national observed dates / +20% event',
        sample_id='item plus origin date, stable mapping across model inputs',
        input_source_sha256={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in [source/'feature_panel.csv', source/'feature_manifest.json', clean]},
        labelled_rows=len(origin),unavailable_target_tail_rows_excluded=int(panel.spike_label.isna().sum()),
        tabular=dict(X='float64 [samples, predictors]',y='int8 [samples]',
                     columns=union,identifiers_not_predictors=['sample_id','item'],
                     missing='NaN retained; fit imputer and any scaler separately on each training fold',
                     fit_performed=False),
        neuralprophet=dict(columns=series.columns.tolist(),
                          context_observations=N_LAGS,forecast_observations=HORIZON,
                          ds='2000-01-01 + per-item observation_index; one synthetic day equals one observed national date',
                          real_date='actual transaction date retained for availability and evaluation only',
                          seasonality='calendar/yearly/weekly/daily seasonalities disabled on synthetic ds',
                          information='price-only autoregressive comparator; different input information/objective from full tabular classifier',
                          series_contains_future_truth=True,
                          prediction_guard='fit only through cutoff; predict one origin using its past28 prices and seven future ds with y missing',
                          score='predicted target price / origin current price - 1; ranking score, not calibrated probability'),
        observed_sequence=dict(shape='[eligible origins,28,1]',
                               content='only actual prices at or before the origin',
                               purpose='inspect autoregression alignment; no LSTM model is claimed'),
        no_training_no_imputation_no_scaling=True,
        tests=dict(unique_samples=True,exact_national_observation_map=True,exact_target_dates_prices_labels=True,
                   predictor_metadata_excluded=True,tabular_target_rows_aligned=True,test_origins_all_have_history=True)))
    write_text(out/'report.md', f'''# 05 모델별 입력 변환

정제·피처 생성과 분리해서 모델이 읽을 입력 형식을 만든다. 이 단계에서는 모델·결측 대체·표준화를 적합하지 않는다.

- 정답이 확정된 {len(origin):,}개 기준일만 X/y에 연결했다. 미래 가격이 없는 마지막 구간을 0으로 채우지 않는다.
- origins.csv는 날짜·품목·정답·분할·가격의 평가용 메타데이터다. 미래 가격은 평가에만 사용한다.
- tabular_features.csv는 sample_id/item 식별자와 허용된 피처 열이다. 식별자·정답·미래 값·분할 표시는 모델 X에 포함하지 않는다.
- arrays의 표형 X는 [표본, 피처], y는 [표본]이다. NaN은 유지하며 학습 단계의 각 OOF 학습 구간 안에서만 대체·표준화한다.
- NeuralProphet의 ds는 실제 달력일을 보간한 날짜가 아니라 품목별 관측 인덱스다. 실제 날짜는 real_date로 따로 보존한다.
- neuralprophet_series.csv 전체에는 평가용 실제 미래 가격도 있다. 학습은 cutoff까지, 예측은 기준일까지의 28가격과 이후 y가 비어 있는 7행으로 제한해야 한다.
- 신경망에 넣기 전 확인할 28가격 창도 [표본,28,1]로 저장했다. 마지막 가격은 현재 가격과 일치한다. 이 파일 생성이 LSTM 학습을 뜻하지는 않는다.
- NeuralProphet은 가격 예측 후 변화율을 경보로 바꾸는 비교 모델이다. 출력 score를 사건 확률로 취급하거나 Brier 지표에 넣지 않는다.
- 모델별·분할별 크기는 input_counts.csv와 array_manifest.json, 시간 매핑·누수 방지 계약은 input_contract.json에서 확인한다.
''')
    print(f'05 model inputs: {len(origin):,} labelled origins; {len(union)} tabular columns; {out}', flush=True)


if __name__ == '__main__':
    main()
