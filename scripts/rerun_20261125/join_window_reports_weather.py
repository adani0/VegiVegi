"""Attach published monthly reports and time-aligned weather to national trade days."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from fetch_origin_weather_history import FIELDS, obtain


DATE = '경매일자'
KEYS = ['item', DATE]
REPORT_MAX_AGE = 100
WEATHER_LAG = 8
IFS_START = pd.Timestamp('2024-03-14')


def national_price(paths):
    frames = [pd.read_csv(path, parse_dates=[DATE], float_precision='round_trip') for path in paths]
    data = pd.concat(frames, ignore_index=True)
    if data.isna().any().any():
        raise ValueError('Missing values in official trade totals')
    unique = data.drop_duplicates()
    if unique.duplicated(KEYS).any():
        raise ValueError('Official price snapshots disagree on overlapping rows')
    return unique.sort_values(KEYS).reset_index(drop=True)


def observation_rows(path, extensions, regions):
    old = pd.read_csv(path, parse_dates=['date'], float_precision='round_trip')
    records = [old]
    for folder in extensions:
        for source in sorted(folder.glob('*.json')):
            name = source.stem
            if name not in regions:
                continue
            payload = json.loads(source.read_bytes())
            dates = payload['daily']['time']
            args = SimpleNamespace(start=dates[0],end=dates[-1],model='era5',out=folder)
            records.append(obtain((name,regions[name],args)))
    data = pd.concat(records, ignore_index=True)
    overlapping = data[data.duplicated(['region','date'], keep=False)]
    changed = (overlapping.groupby(['region','date'])[list(FIELDS)].nunique(dropna=False).gt(1).any(axis=1))
    data = data.drop_duplicates(['region','date'], keep='first')
    crops = []
    for name, grp in data.groupby('region'):
        agg = grp.set_index('date').sort_index().asfreq('D')
        last_date = agg.index + pd.Timedelta(days=WEATHER_LAG)
        rain = agg.precipitation_sum
        result = pd.DataFrame({
            'origin_tmin_c_3d': agg.temperature_2m_min.rolling(3).mean(),
            'origin_tmax_c_3d': agg.temperature_2m_max.rolling(3).mean(),
            'origin_rain_mm_3d': rain.rolling(3).sum(),
            'origin_soil_moisture_3d': agg.soil_moisture_0_to_7cm_mean.rolling(3).mean(),
            'origin_rain_mm_7d': rain.rolling(7).sum(),
            'origin_rain_mm_28d': rain.rolling(28).sum(),
            'origin_hot30_degree_days_7d': (agg.temperature_2m_max-30).clip(lower=0).rolling(7).sum(),
            'origin_wet_days_7d': rain.ge(1).where(rain.notna()).rolling(7).sum(),
        }).assign(region=name, origin_observation_date=agg.index, **{DATE:last_date})
        crops.append(result)
    return pd.concat(crops, ignore_index=True), int(changed.sum())


def forecasts(paths):
    data = pd.concat([pd.read_csv(path, parse_dates=['origin_date','run_utc','forecast_date'])
                      for path in paths], ignore_index=True)
    data = data.rename(columns={'origin_date':DATE}).drop_duplicates()
    valid = data.forecast_date.eq(data[DATE] + pd.to_timedelta(data.lead, unit='D'))
    if not valid.all() or not data.run_utc.eq(data[DATE]).all() or not data[DATE].ge(IFS_START).all():
        raise ValueError('IFS initialization and validity times disagree')
    fields = ['rain_mm', 'temp_c']
    with_data = data.hours.eq(24) & data[fields].notna().any(axis=1)
    grouped = data.loc[with_data].groupby(['region', DATE, 'lead'], as_index=False)
    span = grouped[fields].max()[fields] - grouped[fields].min()[fields]
    if span.gt(1e-8).any().any():
        raise ValueError('Conflicting values for an identical IFS run, region and day')
    return grouped[fields].first()


def complete_region_average(frame, names, group, features):
    selection = frame[frame.region.isin(names)]
    groups = selection.groupby(group)
    means = groups[features].mean()
    counts = groups[features].count()
    return means.where(counts.eq(len(names)))


def join(prices, obs, ifs, report, mapping):
    reports = [c for c in report if c.startswith('report_') and c.endswith(('_mentions','_yoy'))]
    weather = [c for c in obs if c.startswith('origin_') and c != 'origin_observation_date']
    forecast = [f'ifs_{field}_d{lead}' for field in ['rain_mm','temp_c'] for lead in (1,2,3)]
    frames = []
    for item, trade_rows in prices.groupby('item'):
        names = mapping[item]
        ob = complete_region_average(obs, names, [DATE], weather).reset_index()
        threat = complete_region_average(ifs, names, [DATE,'lead'], ['rain_mm','temp_c']).unstack('lead')
        threat.columns = [f'ifs_{field}_d{lead}' for field,lead in threat.columns]
        f = trade_rows.merge(ob,on=DATE,how='left',validate='one_to_one')
        f = f.merge(threat.reindex(columns=forecast).reset_index(),on=DATE,how='left',validate='one_to_one')
        r = report[report.item.eq(item)].rename(columns={'document':'report_document','source':'report_source_url',
            'published_date':'report_published_date','feature_source':'report_extraction'})
        trace = ['report_available_date','report_published_date','report_issue','report_document','report_source_url',
                 'report_extraction']
        if r.empty or r.report_available_date.duplicated().any():
            raise ValueError(f'Missing or ambiguous report availability dates for {item}')
        f = pd.merge_asof(f.sort_values(DATE), r[trace+reports].sort_values('report_available_date'),
                          left_on=DATE, right_on='report_available_date', direction='backward',
                          tolerance=pd.Timedelta(days=REPORT_MAX_AGE))
        f['report_available'] = f.report_available_date.notna().astype(int)
        f['report_age_days'] = (f[DATE] - f.report_available_date).dt.days.astype('Int64')
        f['origin_weather_available'] = f[weather[:3]].notna().all(axis=1).astype(int)
        f['origin_observation_date'] = (f[DATE] - pd.Timedelta(days=WEATHER_LAG)).where(f.origin_weather_available.eq(1))
        f['ifs_available'] = f[forecast].notna().all(axis=1).astype(int)
        f['ifs_run_utc'] = (f[DATE].dt.strftime('%Y-%m-%dT00:00:00Z')).where(f[forecast].notna().any(axis=1))
        frames.append(f)
    data = pd.concat(frames, ignore_index=True)
    if not data[prices.columns].equals(prices):
        raise ValueError('The joins changed the source price rows or their order')
    if not data.loc[data.report_available.eq(1),'report_age_days'].between(0,REPORT_MAX_AGE).all():
        raise ValueError('Report information was joined before availability')
    data['all_external_available'] = data[['origin_weather_available','ifs_available','report_available']].eq(1).all(axis=1).astype(int)
    groups = dict(observed=weather, forecast=forecast, monthly_reports=reports)
    return data, groups


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('out','mapping','observed','reports'):
        cli.add_argument('--'+name,type=Path,required=True)
    for name in ('trade','ifs'):
        cli.add_argument('--'+name,type=Path,action='append',required=True)
    cli.add_argument('--era5-extension',type=Path,action='append',default=[])
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    mapping = json.loads(args.mapping.read_text(encoding='utf-8'))
    prices = national_price(args.trade)
    observed, weather_changes = observation_rows(args.observed,args.era5_extension,mapping['regions'])
    report = pd.read_csv(args.reports,parse_dates=['report_available_date','published_date'])
    data, groups = join(prices,observed,forecasts(args.ifs),report,mapping['item_regions'])
    flags = ['report_available','origin_weather_available','ifs_available','all_external_available']
    grouped = data.groupby([data[DATE].dt.year.rename('year'),'item'])
    counts = grouped[flags].sum().join(grouped.size().rename('trading_days'))
    counts.to_csv(args.out/'coverage_by_year_item.csv',encoding='utf-8-sig')
    data.to_csv(args.out/'national_daily_with_reports_weather.csv',index=False,encoding='utf-8-sig')
    inputs = [*args.trade,args.observed,args.mapping,*args.ifs,args.reports]
    manifest = dict(n=len(data), start=str(data[DATE].min().date()), end=str(data[DATE].max().date()),
                    inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                    era5_extension_inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                           for d in args.era5_extension for p in sorted(d.glob('*.json'))},
                    weather_overlap_differences=weather_changes, weather_lag_days=WEATHER_LAG,
                    report_age_limit=REPORT_MAX_AGE, forecast_archive_start=str(IFS_START.date()),
                    feature_groups=groups, n_by_source={col:int(data[col].sum()) for col in flags})
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(manifest['n'],manifest['start'],manifest['end'],manifest['n_by_source'],flush=True)
    print(counts.groupby(level='year').sum().to_string(),flush=True)


if __name__ == '__main__':
    main()


