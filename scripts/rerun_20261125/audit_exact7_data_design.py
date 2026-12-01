"""Audit source joins, exact-day labels and data-engineering sensitivities."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from join_window_reports_weather import national_price
from window_external_cohort import DATE, KEYS, PRICE, ROOT, VOLUME, read_panel


AMOUNT='거래금액_원'
FUTURE='target_date'
END='target_price'
STATUS='target_status'
TARGET='spike20'
D7=pd.Timedelta(days=7)
PANEL=ROOT/'data/at_daily_external_2018_2026_v01/national_daily_with_reports_weather.csv'
SOURCES=[ROOT/'data'/name/'at_daily.csv' for name in (
    'at_public_daily_2018_2023_v01','at_public_daily_2024_2026_v01','at_public_followup_20261129_v02')]
MARKETS=[
    ('2024_to_2026H1',ROOT/'data/processed/target_items_daily_market.csv'),
    ('2026H2_archive',ROOT/'data/at_market_daily_2026h2_v01/at_market_daily.csv'),
]


def era(dates):
    stops=pd.to_datetime(['2022-01-01','2024-01-01','2026-01-01','2026-07-01'])
    bins=np.searchsorted(stops,dates,side='right')
    return np.take(['2018–21','2022–23','2024–25','2026 H1','2026 H2'],bins)


def targets(panel):
    blocks=[]
    for _,g in panel.groupby('item'):
        g=g.sort_values(DATE).reset_index(drop=True)
        idx=pd.DatetimeIndex(g[DATE])
        future=idx+D7
        target=g.set_index(DATE)[PRICE].reindex(future).to_numpy()
        known=np.isfinite(target)
        status=np.select([known,future>idx.max()],['observed','pending_after_extract'],default='no_matching_trade_date')
        d=idx.to_numpy(dtype='datetime64[D]')
        starts=np.searchsorted(d,d+np.timedelta64(5,'D'))
        ends=np.searchsorted(d,d+np.timedelta64(9,'D'),side='right')
        p=g[PRICE].to_numpy()
        max_window=np.array([p[a:b].max() if a<b else np.nan for a,b in zip(starts,ends,strict=True)])
        max_window[d+np.timedelta64(9,'D')>d[-1]]=np.nan
        out=g[KEYS+[PRICE,VOLUME,AMOUNT]].assign(**{FUTURE:future,END:target,STATUS:status})
        out['return7']=target/p-1
        out['return7_observations']=g[PRICE].shift(-7)/g[PRICE]-1
        out['return_max_5_9']=max_window/p-1
        out[TARGET]=pd.Series(target>=p*1.20).where(known).astype('Int64')
        out['volume_vs_past28']=out[VOLUME]/out[VOLUME].shift(1).rolling(28,min_periods=14).median()
        out['target_volume_vs_its_past28']=pd.Series(out.volume_vs_past28.to_numpy(),index=idx).reindex(future).to_numpy()
        weekday_reference=g.groupby(idx.dayofweek)[VOLUME].transform(
            lambda values: values.shift(1).rolling(8,min_periods=4).median())
        out['volume_vs_same_weekday']=out[VOLUME]/weekday_reference
        out['target_volume_vs_same_weekday']=pd.Series(out.volume_vs_same_weekday.to_numpy(),index=idx).reindex(future).to_numpy()
        out['price_vs_past28']=out[PRICE]/out[PRICE].shift(1).rolling(28,min_periods=14).median()
        positives=out[TARGET].eq(1).fillna(False)
        out['new_spike_episode']=positives & ~positives.shift(1,fill_value=False)
        blocks.append(out)
    a=pd.concat(blocks,ignore_index=True)
    a['year']=a[DATE].dt.year
    a['month']=a[DATE].dt.month
    a['quarter']=a[DATE].dt.to_period('Q').astype(str)
    a['era']=era(a[DATE].to_numpy())
    return a


def group_stats(z, keys):
    a=z.groupby(keys,dropna=False).agg(origins=(DATE,'size'),valid_exact7=(TARGET,'count'),
           spikes=(TARGET,'sum'),episode_starts=('new_spike_episode','sum'),
           no_matched_date=(STATUS,lambda x:int(x.eq('no_matching_trade_date').sum())),
           pending=(STATUS,lambda x:int(x.eq('pending_after_extract').sum())))
    a['spike_rate']=a.spikes/a.valid_exact7
    a['missing_target_rate']=a.no_matched_date/(a.origins-a.pending)
    return a.reset_index()


def horizon_sensitivity(data):
    rows=[]
    cols=['return7','return7_observations','return_max_5_9']
    comparable=data.dropna(subset=cols)
    for item,g in [('ALL',comparable),*comparable.groupby('item')]:
        baseline=g[TARGET].eq(1)
        for key in cols:
            for level in (.10,.15,.20,.25,.30):
                condition=g[key].ge(level)
                rows.append(dict(item=item,definition=key,threshold=level,n=len(g),
                    positives=int(condition.sum()),rate=condition.mean(),
                    shared_with_exact7_20=int((condition&baseline).sum()),
                    only_exact7_20=int((~condition&baseline).sum()),
                    only_this_definition=int((condition&~baseline).sum())))
    return pd.DataFrame(rows)


def volume_sensitivity(data):
    complete=data[data[TARGET].notna()]
    rows=[]
    for item,g in [('ALL',complete),*complete.groupby('item')]:
        spike=g[TARGET].eq(1)
        near20=g.return7.between(.18,.22)
        for factor in (.1,.25,.5):
            origin=g.volume_vs_past28.lt(factor)
            target=g.target_volume_vs_its_past28.lt(factor)
            hazard=origin|target
            rows.append(dict(item=item,volume_fraction=factor,n=len(g),spikes=int(spike.sum()),
                             flagged_origin=int(origin.sum()),flagged_target=int(target.sum()),
                             flagged_either=int(hazard.sum()),spikes_flagged=int((hazard&spike).sum()),
                             near_threshold=int(near20.sum()),spikes_after_flag_exclusion=int((spike&~hazard).sum()),
                             observed_after_flag_exclusion=int((~hazard).sum())))
    return pd.DataFrame(rows)


def weekday_volume_sensitivity(data):
    columns=['volume_vs_past28','target_volume_vs_its_past28',
             'volume_vs_same_weekday','target_volume_vs_same_weekday']
    complete=data.dropna(subset=[TARGET,*columns])
    rows=[]
    for item,g in [('ALL',complete),*complete.groupby('item')]:
        for fraction in (.10,.25,.50):
            recent=g[columns[:2]].lt(fraction).any(axis=1)
            weekday=g[columns[2:]].lt(fraction).any(axis=1)
            spike=g[TARGET].eq(1)
            rows.append(dict(item=item,volume_fraction=fraction,observed=len(g),
                recent_flag=int(recent.sum()),same_weekday_flag=int(weekday.sum()),
                only_recent=int((recent&~weekday).sum()),only_same_weekday=int((weekday&~recent).sum()),
                spikes_recent=int((spike&recent).sum()),spikes_same_weekday=int((spike&weekday).sum())))
    return pd.DataFrame(rows)


def external(panel):
    source=ROOT/'data/at_daily_external_2018_2026_v01'
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    krei=pd.read_csv(source/'krei/crop_report_features_with_ocr.csv',
                     parse_dates=['published_date','report_available_date'])
    match=panel.merge(krei[['item','document','published_date','report_available_date']],
                     left_on=['item','report_document','report_published_date','report_available_date'],
                     right_on=['item','document','published_date','report_available_date'],how='left',validate='many_to_one')
    lag=(panel[DATE]-panel.origin_observation_date).dt.days
    local_end=pd.to_datetime(panel[DATE].dt.strftime('%Y-%m-%d')+'T14:59:59Z',utc=True)
    start=pd.to_datetime(panel.ifs_run_utc,utc=True,errors='coerce')
    fields=manifest['feature_groups']
    forecasts_full=panel[fields['forecast']].notna().all(axis=1)
    counts=dict(matched_monthly_document=int(match.document.notna().sum()),
                unique_report_files=int(krei.document.nunique()),
                documents_by_extraction=krei.groupby('feature_source').size().to_dict(),
                unavailable_monthly=int(panel.report_available_date.gt(panel[DATE]).sum()),
                same_day_release_join=int(panel.report_available_date.le(panel.report_published_date).sum()),
                outside_report_age_limit=int(panel.report_age_days.gt(100).sum()),
                weather_lag_days=lag.value_counts().to_dict(),
                ifs_available_before_archive=int((forecasts_full&panel[DATE].lt('2024-03-14')).sum()),
                ifs_complete_mask_disagreement=int(forecasts_full.ne(panel.ifs_available.eq(1)).sum()),
                ifs_run_after_close=int(start.gt(local_end).sum()))
    details=[]
    for kind,cols in fields.items():
        for name in cols:
            def metric(crop,rows):
                return dict(kind=kind,item=crop,variable=name,n=len(rows),
                            nonmissing=int(rows[name].notna().sum()),zeros=int(rows[name].eq(0).sum()))
            details.extend([metric('ALL',panel),*(metric(c,g) for c,g in panel.groupby('item'))])
    numerical_report=[col for col in fields['monthly_reports'] if col.endswith('_yoy')]
    counts['rows_with_any_numeric_report']=int(panel[numerical_report].notna().any(axis=1).sum())
    counts['rows_from_ocr_extraction']=int(panel.report_extraction.eq('windows_ocr_crop_heading').sum())
    counts['freshness_days_median']=float(panel.report_age_days.median())
    import_data=pd.read_csv(ROOT/'data/imports/vegetable_import_features_monthly.csv',
                             parse_dates=['수입통계_가용일']).rename(columns={'품목명':'item'})
    joined=pd.merge_asof(panel[KEYS].sort_values(DATE),
        import_data[['item','수입통계_가용일']].sort_values('수입통계_가용일'),by='item',
        left_on=DATE,right_on='수입통계_가용일',direction='backward')
    age=(joined[DATE]-joined['수입통계_가용일']).dt.days
    counts['kati_join_ever']=int(age.notna().sum())
    counts['kati_join_within_60d']=int(age.between(0,60).sum())
    counts['kati_join_stale_gt60d']=int(age.gt(60).sum())
    counts['kati_latest_assumed_available_date']=str(import_data['수입통계_가용일'].max().date())
    return counts,pd.DataFrame(details)


def benchmark(panel):
    root=ROOT/'model_results'
    prior=pd.read_csv(root/'exact7_joint_weekday_confirmation_v01/past_predictions.csv',parse_dates=[DATE])
    test=pd.read_csv(root/'exact7_dapa_recovery_guard_v02/test_predictions.csv',parse_dates=[DATE])
    drops=pd.read_csv(root/'exact7_rebound_followthrough_v01/removed_alerts.csv',parse_dates=[DATE])
    filtered=drops[drops.method.eq('recovered_share_q65_pooled')][KEYS].assign(denied=True)
    connected=test.merge(filtered,on=KEYS,how='left',validate='one_to_one')
    connected['frozen_alert']=connected.sent_dapa_positive_history_day_median & ~connected.denied.eq(True)
    checks=[]
    for name,g in [('past',prior),('test',connected)]:
        compared=g.merge(panel[KEYS+[FUTURE,TARGET,'return7']],on=KEYS,validate='one_to_one')
        if len(compared)!=len(g) or not compared[TARGET].eq(compared.spike_label).all():
            raise ValueError('Archived targets disagree with independently rebuilt labels')
        if not pd.to_datetime(compared.resolved_at).eq(compared[FUTURE]).all():
            raise ValueError('Archive used inconsistent actual dates')
        checks.extend(dict(split=name,item=item,origins=len(b),spikes=int(b[TARGET].sum()),
            tp=int((b.frozen_alert&b[TARGET].eq(1)).sum()) if name=='test' else None,
            fp=int((b.frozen_alert&b[TARGET].eq(0)).sum()) if name=='test' else None)
              for item,b in [('ALL',compared),*compared.groupby('item')])
    if (int((connected.frozen_alert&connected.spike_label.eq(1)).sum()),
        int((connected.frozen_alert&connected.spike_label.eq(0)).sum()))!=(37,84):
        raise ValueError('Latest fixed alarm dates no longer reproduce')
    past_quarters=prior.groupby('fold').agg(n=(DATE,'size'),spikes=('spike_label','sum'),
            last_resolved=('resolved_at','max')).reset_index()
    overlap=pd.DatetimeIndex(connected[DATE])
    last_used=connected[DATE].max()+D7
    no_overlap=panel[panel[DATE].gt(last_used)]
    meta=dict(last_benchmark_origin=str(overlap.max().date()), last_benchmark_outcome=str(last_used.date()),
              cleanly_disjoint_origins=len(no_overlap),disjoint_completed=int(no_overlap[TARGET].notna().sum()))
    return pd.DataFrame(checks),past_quarters,meta


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    full=read_panel(PANEL)
    full['report_published_date']=pd.to_datetime(full.report_published_date,errors='raise')
    raw=national_price(SOURCES)
    core=raw.columns.tolist()
    if not raw.reset_index(drop=True).equals(full[core].reset_index(drop=True)):
        raise ValueError('The extended data changed an official trade total')
    ratio=raw[AMOUNT]/raw[VOLUME]
    quality=dict(trade_rows=len(raw),first_trade=str(raw[DATE].min().date()),last_trade=str(raw[DATE].max().date()),
                 item_trade_keys_duplicate=int(raw.duplicated(KEYS).sum()),
                 nonpositive_raw_rows=int(raw[[PRICE,VOLUME,AMOUNT]].le(0).any(axis=1).sum()),
                 max_price_arithmetic_relative_error=float((raw[PRICE]/ratio-1).abs().max()),
                 exact_raw_reconciliation=True)
    if quality['nonpositive_raw_rows'] or quality['max_price_arithmetic_relative_error']>1e-12:
        raise ValueError('Invalid price or volume source value')
    data=targets(raw)
    ext,fields=external(full)
    checks,past,seal=benchmark(data)
    data.to_csv(args.out/'exact7_audited_panel.csv',index=False,encoding='utf-8-sig')
    for name,table in [
            ('labels_by_year',group_stats(data,['year','item'])),('labels_by_era',group_stats(data,['era','item'])),
            ('labels_by_quarter',group_stats(data,['quarter','item'])),
            ('labels_by_month',group_stats(data,['month','item'])),
            ('labels_by_trade_weekday',group_stats(data.assign(weekday=data[DATE].dt.dayofweek),['weekday','item'])),
            ('target_definition_sensitivity',horizon_sensitivity(data)),
            ('low_volume_sensitivity',volume_sensitivity(data)),
            ('weekday_volume_sensitivity',weekday_volume_sensitivity(data)),
            ('external_feature_coverage',fields),
            ('archived_eval_reconciliation',checks),('archived_past_quarters',past)]:
        table.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    (args.out/'reconciliation.json').write_text(json.dumps(dict(quality=quality,external=ext,benchmark=seal),
        ensure_ascii=False,indent=2,default=lambda k:int(k))+'\n',encoding='utf-8')
    print(quality,ext,seal,sep='\n',flush=True)
    summary=group_stats(data,['item'])
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    main()

