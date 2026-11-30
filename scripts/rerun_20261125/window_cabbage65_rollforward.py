"""Publish immutable snapshots of the frozen 65th-percentile evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import pandas as pd
from threadpoolctl import threadpool_limits

import fetch_at_public_daily_stats as public
import window_cabbage65_independent as frozen


c = frozen.c
DATE, KEYS = frozen.DATE, frozen.KEYS
DATA = c.ROOT / 'data'
BASE = DATA / 'at_public_daily_2024_2026_v01/at_daily.csv'
INITIAL = frozen.ROOT / 'window_cabbage65_seal_20261129_v01'
RESULTS = frozen.ROOT / 'window_cabbage65_cumulative_v01'
CHECKPOINT = Path.home() / '.cache/tabpfn/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt'
UPDATES = [DATA / f'at_public_followup_20261129_{v}/at_daily.csv' for v in ('v01', 'v02')]
KST = ZoneInfo('Asia/Seoul')
PRICE = '가격_원kg'
TRADE = ['거래물량_kg', '거래금액_원']
TAPE = 'sealed_forecasts.csv'
INPUT = 'forecast_input_asof.csv'
ACTUALS = 'official_outcome_prices.csv'
MANIFEST = 'verification.json'
PROVENANCE = ['seal_date_kst', 'official_prices_through_at_seal', 'seal_stage']
SCORES = KEYS + ['observation_index', 'fold', *frozen.SCORE_COLS]


def read(path, dates=()):
    return pd.read_csv(path, parse_dates=[DATE, *dates], float_precision='round_trip')


def fetch(start, end, raw):
    raw.mkdir()
    jobs = [(item, a, b) for a, b in public.pages(start.date(), end.date()) for item in public.CODES]

    def scrape(job):
        item, a, b = job
        path = raw / f'{a}_{b}_{item}.html'
        html = public.get_page(item, a, b, path)
        data = list(public.rows(item, a, b, html))
        if not data and 'table_type_sub' not in html:
            raise ValueError(f'Unexpected official response for {item} on {a} to {b}')
        path.write_text(html, encoding='utf-8')
        return data

    with ThreadPoolExecutor(max_workers=2) as pool:
        return pd.DataFrame([row for batch in pool.map(scrape, jobs) for row in batch], columns=[*KEYS, *TRADE, PRICE])


def updated_prices(previous, update, through):
    update = update.assign(**{DATE: pd.to_datetime(update[DATE])})
    update = update[update[DATE].le(through)]
    if update.duplicated(KEYS).any() or not set(update.item).issubset(public.CODES):
        raise ValueError('The official update has duplicate keys or unexpected crops')
    overlap = previous.merge(update, on=KEYS, suffixes=('_prior', '_latest'), validate='one_to_one')
    revisions = overlap.loc[(overlap[[col + '_prior' for col in TRADE]].to_numpy() !=
                             overlap[[col + '_latest' for col in TRADE]].to_numpy()).any(axis=1)]
    prices = pd.concat([previous, update]).drop_duplicates(KEYS, keep='last').sort_values(KEYS).reset_index(drop=True)
    completed = prices.groupby('item')[DATE].max().min()
    return prices[prices[DATE].le(completed)].copy(), revisions, completed


def window_targets(origins, inputs, actuals, completed):
    """Use the original calendar window and the trading price frozen at issuance."""
    known = origins[(origins[DATE] + pd.Timedelta(days=9)).le(completed)].merge(
        inputs[KEYS + [PRICE]], on=KEYS, validate='one_to_one')
    records = []
    for item, crop in known.groupby('item'):
        series = actuals[actuals.item.eq(item)].set_index(DATE)[PRICE]
        for origin, price in zip(crop[DATE], crop[PRICE], strict=True):
            window = series.loc[origin + pd.Timedelta(days=5):origin + pd.Timedelta(days=9)]
            if not window.empty:
                change = window.max() / price - 1.
                records.append((item, origin, int(change >= .20), change, window.idxmax(), window.index[-1]))
    labels = pd.DataFrame(records, columns=KEYS + ['spike_label', 'future_return', 'peak_price_date', 'last_trade_in_window'])
    labels[DATE] = pd.to_datetime(labels[DATE])
    return known.merge(labels, on=KEYS, validate='one_to_one')


def verify_historic_target(old):
    raw = read(BASE)
    rederived = window_targets(old[KEYS], raw, raw, raw[DATE].max())
    paired = old[KEYS + ['spike_label']].merge(rederived[KEYS + ['spike_label']], on=KEYS,
                                             suffixes=('_old', '_same'), validate='one_to_one')
    if len(paired) != len(old) or not paired.spike_label_old.eq(paired.spike_label_same).all():
        raise ValueError('The calendar-window calculation did not reproduce all archived labels')


def append_tape(previous, previous_inputs, actuals, through, now, old, workers, path):
    # Keep the inputs of all previously issued forecasts, even if aT revises those prices.
    last_input = previous_inputs[DATE].max()
    inputs = pd.concat([previous_inputs, actuals[actuals[DATE].gt(last_input)]], ignore_index=True)
    inputs = inputs.sort_values(KEYS).reset_index(drop=True)
    if len(actuals[actuals[DATE].le(last_input)][KEYS].merge(previous_inputs[KEYS], on=KEYS, how='left',
           validate='one_to_one', indicator=True).query("_merge == 'left_only'")):
        raise ValueError('aT added an earlier trading day. Existing observation indices are frozen.')
    inputs.to_csv(path, index=False)
    new = inputs.assign(observation_index=inputs.groupby('item').cumcount())
    new = new[new[DATE].gt(last_input)][KEYS + ['observation_index']]
    if new.empty:
        return previous, inputs, 0
    scoring = frozen.score_origins(BASE, path, new, old, CHECKPOINT, workers)
    rules = frozen.followup.archived_policies(BASE, CHECKPOINT)
    actions = frozen.frozen_decisions(BASE, path, old, pd.concat([previous[SCORES], scoring]), rules)
    key_dates = actions.merge(previous[KEYS], on=KEYS, validate='one_to_one').sort_values(KEYS)
    check = KEYS + ['observation_index', *frozen.METHODS, *frozen.SCORE_COLS]
    pd.testing.assert_frame_equal(key_dates[check].reset_index(drop=True),
                                  previous.sort_values(KEYS)[check].reset_index(drop=True),
                                  check_exact=True)
    fresh = actions.merge(new[KEYS], on=KEYS, validate='one_to_one')
    day = pd.Timestamp(now.date())
    fresh['seal_date_kst'] = day
    fresh['official_prices_through_at_seal'] = through
    fresh['seal_stage'] = 'during_window'
    fresh.loc[day < fresh[DATE] + pd.Timedelta(days=5), 'seal_stage'] = 'before_window'
    fresh.loc[day >= fresh[DATE] + pd.Timedelta(days=9), 'seal_stage'] = 'after_or_on_day9'
    return pd.concat([previous, fresh], ignore_index=True).sort_values(KEYS), inputs, len(fresh)


def compare(old, tape, inputs, actuals, completed, output):
    new = window_targets(tape, inputs, actuals, completed)
    old_labels = old[KEYS + ['spike_label', 'fold', 'observation_index']]
    outcomes = pd.concat([old_labels, new], ignore_index=True).sort_values(KEYS)
    outcomes['run_id'] = 0
    for _, crop in outcomes.groupby('item'):
        outcomes.loc[crop.index, 'run_id'] = frozen.episode.episodes(crop)
    outcomes['whole_window_after_old_labels'] = (outcomes[DATE] + pd.Timedelta(days=5)).gt(old.future_date.max())
    outcomes['new_origin'] = outcomes.seal_stage.isin(['before_window', 'during_window'])
    snapshot = {}
    for suffix, eligible in (('', outcomes.new_origin), ('_before_window', outcomes.seal_stage.eq('before_window'))):
        disjoint, firsts, summary = frozen.compare_windows(outcomes.assign(new_origin=eligible))
        if not firsts.empty:
            for ref in (frozen.screen.BASE, frozen.screen.OVERLAY):
                firsts[f'days_vs_{ref}'] = (firsts[frozen.FINAL] - firsts[ref]).dt.days.astype('Int64')
            continuation = outcomes[(outcomes.run_id.ge(0)) & outcomes[DATE].le(completed - pd.Timedelta(days=9))]
            last = continuation.groupby(['item', 'run_id'])[DATE].max()
            firsts['last_positive_observed'] = [last.loc[(item, run)] for item, run in zip(firsts.item, firsts.run_id, strict=True)]
        if disjoint.empty:
            firsts = pd.DataFrame(columns=['item', 'run_id', 'first_positive', 'early_with_82_policy', *frozen.METHODS])
            summary = pd.DataFrame(columns=['method', 'origins', 'positive_origins', 'episodes', 'new_episodes',
                                             'detected', 'fp', 'tp', 'reference_episodes_lost', 'reference_new_episodes',
                                             'reference_first_dates_kept', 'reference_early_episodes', 'reference_early_kept'])
        disjoint.to_csv(output / f'independent_outcomes_and_alerts{suffix}.csv', index=False)
        firsts.to_csv(output / f'independent_first_alerts{suffix}.csv', index=False)
        summary.to_csv(output / f'independent_summary{suffix}.csv', index=False)
        if not disjoint.empty:
            print(f'{suffix or "all eligible"}:\n{summary.to_string(index=False)}', flush=True)
        snapshot[suffix or 'all'] = dict(n=len(disjoint), counts=summary.to_dict('records'),
            first_origin=disjoint[DATE].min(), last_origin=disjoint[DATE].max())
    return snapshot


def run(args, now, completed_by):
    initial = frozen.json_read(INITIAL / 'seal_manifest.json')
    original_signatures = {str(c.ROOT / name): sha for name, sha in initial['frozen_sources'].items()}
    if original_signatures != frozen.signatures(BASE, CHECKPOINT):
        raise ValueError('The original model or policy fingerprint changed')
    for filename, field in [(TAPE, 'sealed_sha256'), (INPUT, 'forecast_input_sha256')]:
        if c.sha(INITIAL / filename) != initial[field]:
            raise ValueError(f'Original sealed file changed: {filename}')
    old = frozen.archived_scores()
    verify_historic_target(old)
    prior = next(iter(sorted(RESULTS.glob('run_*'), reverse=True)), None)
    if prior:
        manifest = frozen.json_read(prior / MANIFEST)
        for filename, sha in manifest['sha256'].items():
            if c.sha(prior / filename) != sha:
                raise ValueError(f'Snapshot changed: {prior / filename}')
        raw = read(prior / ACTUALS)
        tape = read(prior / TAPE, PROVENANCE[:2])
        previous_inputs = read(prior / INPUT)
    else:
        raw, _, _ = frozen.followup.combine_sources(BASE, UPDATES, pd.Timestamp(initial['completed_price_date_at_seal']))
        tape = read(INITIAL / TAPE).assign(seal_date_kst=pd.Timestamp('2026-11-29'),
            official_prices_through_at_seal=pd.Timestamp(initial['completed_price_date_at_seal']), seal_stage='during_window')
        previous_inputs = read(INITIAL / INPUT)

    with TemporaryDirectory(dir=RESULTS, prefix='.staging-') as temp:
        stage = Path(temp) / 'snapshot'
        stage.mkdir()
        start = raw[DATE].max() - pd.Timedelta(days=4)
        if args.updates:
            update = pd.concat([read(path) for path in args.updates], ignore_index=True)
        elif start <= completed_by:
            update = fetch(start, completed_by, stage / 'official_html')
        else:
            update = raw.iloc[:0]
        latest, revisions, completed = updated_prices(raw, update, completed_by)
        if prior and latest.equals(raw):
            print(f'No new or revised official rows. Latest verified date: {completed.date()}. Snapshot: {prior}', flush=True)
            return
        authoritative = stage / ACTUALS
        latest.to_csv(authoritative, index=False)
        predictions, inputs, n_added = append_tape(tape, previous_inputs, latest, completed, now, old, args.workers, stage / INPUT)
        predictions.to_csv(stage / TAPE, index=False)
        revisions.to_csv(stage / 'official_revisions.csv', index=False)
        summary = compare(old, predictions, inputs, latest, completed, stage)
        pending = int((predictions[DATE].ge(frozen.FIRST_DISJOINT) &
                       (predictions[DATE] + pd.Timedelta(days=9)).gt(completed)).sum())
        destination = RESULTS / now.strftime('run_%Y%m%d_%H%M%S_%f')
        c.writejson(stage / MANIFEST, dict(recorded_at_kst=now.isoformat(), completed_through=completed,
            prior_snapshot=str(prior) if prior else None, official_revised_rows=len(revisions), forecasts_sealed=n_added,
            forecasts_waiting_for_outcome=pending, rules=dict(votes=2, percentile=65, window=[5, 9], rise=.20),
            previous_target_through=old.future_date.max(), archived_labels_verified=len(old), scopes=summary,
            input_sources={str(path): c.sha(path) for path in [*UPDATES, *args.updates]},
            sha256={str(path.relative_to(stage)): c.sha(path) for path in stage.rglob('*') if path.is_file()}))
        stage.rename(destination)
        print(f'Official prices through {completed.date()}; {n_added} new forecasts sealed; '
              f'{pending} pending; {len(revisions)} revised official rows. Snapshot: {destination}', flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--updates', nargs='+', type=Path, default=[], help='Use these previously archived public CSVs')
    parser.add_argument('--through', type=pd.Timestamp, help='Limit the final outcome date')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    now = datetime.now(KST)
    yesterday = pd.Timestamp(now.date() - timedelta(days=1))
    completed_by = min(args.through, yesterday) if args.through is not None else yesterday
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args, now, completed_by)


if __name__ == '__main__':
    main()
