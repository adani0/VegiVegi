"""Replay two user-specified, fixed thresholds for the two-of-three rescue rule."""

import argparse
from pathlib import Path

import pandas as pd

import core as c
import window_breakout_cabbage_consensus as consensus
import window_breakout_extra_filter as screen
import window_cabbage_two_model_rescue as rule
import window_episode_alerts as ep
import window_required_rise_ablation as ablation


DATE, BASE, OVERLAY, SCREENED = rule.DATE, rule.BASE, rule.OVERLAY, rule.SCREENED
THRESHOLDS = {'percentile_60': .60, 'percentile_65': .65}


def historical_audit(raw, config):
    reference, past = screen.historic_inputs(raw)
    records = []
    for fold, part in past.groupby('fold', sort=True):
        ranks = screen.cross_rank(part, reference[reference.future_date.lt(fold)])
        ranked = screen.designate_early_or_new(consensus.before_rescue(ranks, config))
        records.extend(dict(method=name, fold=fold, threshold=threshold, **rule.evaluate_fold(ranked, config, threshold))
                       for name, threshold in THRESHOLDS.items())
    return pd.DataFrame(records)


def evaluate(rows, out):
    marked = screen.designate_early_or_new(rows)
    counts, paired = [], []
    for item, item_rows in marked.groupby('item'):
        run = ep.episodes(item_rows)
        original_runs = ep.covered(item_rows[OVERLAY].to_numpy(dtype=bool), run)
        for method in (OVERLAY, SCREENED, *THRESHOLDS):
            sent = item_rows[method]
            recovered = sent & ~item_rows[SCREENED]
            counts.append(dict(method=method, item=item, exact_same_episode_set=ep.covered(sent.to_numpy(dtype=bool), run) == original_runs,
                               restored_fp=int((recovered & item_rows.spike_label.eq(0)).sum()),
                               restored_tp=int((recovered & item_rows.spike_label.eq(1)).sum()),
                               **screen.results(item_rows, sent.to_numpy(dtype=bool))))
            timing = ablation.leading_rows(item_rows.assign(alert_base=item_rows[OVERLAY], alert_required=sent), run)
            paired.extend(dict(row, method=method) for row in timing)
    details = pd.DataFrame(counts)
    summary = details.drop(columns='exact_same_episode_set').groupby('method').sum(numeric_only=True)
    summary['exact_same_episode_set'] = details.groupby('method').exact_same_episode_set.all()
    if summary.loc[OVERLAY, ['n', 'episodes', 'old_detected', 'same_early_candidates', 'old_fp']].tolist() != [476, 40, 36, 6, 82]:
        raise ValueError('The original matched cohort changed')
    details.to_csv(out / 'test_per_crop.csv', index=False)
    summary.to_csv(out / 'test_summary.csv')
    pd.DataFrame(paired).to_csv(out / 'first_alerts_by_episode.csv', index=False)
    focal = marked[marked.item.eq(consensus.CABBAGE) & marked[OVERLAY] & ~marked[SCREENED]]
    keys = screen.CROP_DATE + ['spike_label', 'protected', *rule.PREDICTORS] + [f'{name}_votes' for name in THRESHOLDS]
    focal[keys + list(THRESHOLDS)].to_csv(out / 'restoration_audit.csv', index=False)
    print(summary.to_string(), flush=True)
    print('The two cutoffs have identical test alert dates:', bool(marked.percentile_60.eq(marked.percentile_65).all()), flush=True)
    print(focal[keys + list(THRESHOLDS)].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('out', type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    config = consensus.screening_config(a.prior / 'frozen_extra_filter.json')
    history = historical_audit(a.raw, config)
    history.to_csv(a.out / 'past_per_fold.csv', index=False)
    old_totals = history.drop(columns=['fold', 'threshold']).groupby('method', as_index=False).sum(numeric_only=True)
    old_totals.to_csv(a.out / 'past_summary.csv', index=False)
    print(old_totals.to_string(index=False), flush=True)
    locked = a.out / 'specified_cutoffs.json'
    expected = consensus.sources(a.raw, a.prior)
    c.writejson(locked, dict(days=[5, 9], increase=.20, required_votes=2, thresholds=THRESHOLDS,
        predictors=rule.PREDICTORS, selection='Use both exact user-specified cutoffs. Report both on all matched dates. '
                     'No selection from historical or test outcomes between these fixed comparisons.',
        input_sha256=expected, script_sha256=c.sha(Path(__file__))))
    digest = c.sha(locked)

    reference, _ = screen.historic_inputs(a.raw)
    test = screen.enrich(screen.load_prior('test'), a.raw, 'test')
    rows = consensus.before_rescue(screen.cross_rank(test, reference), config)
    for name, threshold in THRESHOLDS.items():
        rows[name] = rule.restore(rows, threshold)
        rows[name + '_votes'] = rows[rule.PREDICTORS].ge(threshold).sum(axis=1)
    rows[screen.CROP_DATE + [BASE, OVERLAY, SCREENED, *THRESHOLDS]].to_csv(a.out / 'test_decisions_before_audit.csv', index=False)
    prior_flags = pd.read_csv(a.prior / 'test_decisions_before_audit.csv', usecols=screen.CROP_DATE + [SCREENED], parse_dates=[DATE])
    identity = rows.merge(prior_flags, on=screen.CROP_DATE, suffixes=('_current', '_prior'), validate='one_to_one')
    if len(identity) != 476 or not identity.screened_overlay_current.eq(identity.screened_overlay_prior).all():
        raise ValueError('The archived screened-alert reference changed')
    if digest != c.sha(locked) or expected != consensus.sources(a.raw, a.prior):
        raise ValueError('The fixed cutoffs or inputs changed during evaluation')
    evaluate(rows, a.out)


if __name__ == '__main__':
    main()
