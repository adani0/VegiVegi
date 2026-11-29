"""Restore a filtered cabbage alert when at least two of three models agree."""

import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

import core as c
import window_breakout_cabbage_consensus as consensus
import window_breakout_extra_filter as screen
import window_episode_alerts as ep
import window_required_rise_ablation as ablation


DATE, BASE, OVERLAY, SCREENED = consensus.DATE, consensus.BASE, consensus.OVERLAY, consensus.SCREENED
RESTORED = 'two_of_three_rescue'
PREDICTORS = ['rank_base_hgb', 'rank_week_catboost', 'rank_extra_trees']
THRESHOLDS = consensus.FIXED


def restore(rows, threshold):
    if threshold is None:
        return rows[SCREENED].copy()
    votes = rows[PREDICTORS].ge(threshold).sum(axis=1)
    eligible = rows.item.eq(consensus.CABBAGE) & rows[OVERLAY] & ~rows[SCREENED]
    return rows[SCREENED] | (eligible & votes.ge(2))


def evaluate_fold(rows, config, threshold):
    sent = restore(rows, threshold)
    gained = sent & ~rows[SCREENED]
    analogous = consensus.proxy_firsts(rows, config['cutoff'])
    supported = int(analogous[PREDICTORS].ge(threshold).sum(axis=1).ge(2).sum()) if threshold is not None else 0
    records = [screen.results(part, part.sent.to_numpy(dtype=bool)) for _, part in rows.assign(sent=sent).groupby('item')]
    result = pd.DataFrame(records).sum().to_dict()
    return dict(proxy_n=len(analogous), proxy_supported=supported, restored_tp=int((gained & rows.spike_label.eq(1)).sum()),
                restored_fp=int((gained & rows.spike_label.eq(0)).sum()), **result)


def choose(sums):
    allowed = sums[sums.threshold.notna() & sums.new_fp.lt(sums.old_fp) & sums.protected_removed.eq(0)
                   & sums.new_detected.eq(sums.old_detected)]
    if allowed.empty:
        raise ValueError('No historical two-model threshold qualified')
    return allowed.sort_values(['proxy_supported', 'restored_tp', 'restored_fp', 'threshold'],
                               ascending=[False, False, True, False]).iloc[0]


def freeze(raw, prior, out):
    config = consensus.screening_config(prior / 'frozen_extra_filter.json')
    out.mkdir(parents=True, exist_ok=False)
    norm, past = screen.historic_inputs(raw)
    blocks, traces = [], []
    for fold in sorted(past.fold.unique()):
        block = past[past.fold.eq(fold)].copy().reset_index(drop=True)
        ranked = screen.cross_rank(block, norm[norm.future_date.lt(fold)])
        rows = screen.designate_early_or_new(consensus.before_rescue(ranked, config))
        candidate_metrics = [dict(fold=fold, threshold=threshold, **evaluate_fold(rows, config, threshold))
                             for threshold in (None, *THRESHOLDS)]
        if blocks:
            older = totals(pd.concat(blocks))
            threshold = float(choose(older).threshold)
        else:
            threshold = None
        traces.append(dict(fold=fold, threshold=threshold, **evaluate_fold(rows, config, threshold)))
        blocks.append(pd.DataFrame(candidate_metrics))
    folds = pd.concat(blocks, ignore_index=True)
    summary = totals(folds)
    baseline = summary[summary.threshold.isna()].iloc[0]
    if baseline[['n', 'old_detected', 'old_fp', 'new_fp', 'protected_removed']].tolist() != [1116, 64, 218, 210, 0]:
        raise ValueError('The earlier screening-only comparison did not reproduce')
    selected = choose(summary)
    summary.to_csv(out / 'past_threshold_comparison.csv', index=False)
    folds.to_csv(out / 'past_per_fold.csv', index=False)
    pd.DataFrame(traces).to_csv(out / 'past_sequential_validation.csv', index=False)
    c.writejson(out / 'frozen_two_model_rescue.json', dict(days=[5, 9], increase=.20, required_votes=2,
        predictors=PREDICTORS, threshold=float(selected.threshold), historical=selected.to_dict(),
        selection='Earlier-fold cuts only. Keep the same episodes and protected first alerts with fewer false alerts than '
                  'the 82-policy. Maximize support of observed high-hurdle positive cabbage episodes, '
                  'then maximize restored true alerts, minimize restored false alerts and prefer a stricter tied cutoff.',
        inputs=consensus.sources(raw, prior), script_sha256=c.sha(Path(__file__))))
    print(summary.to_string(index=False), flush=True)
    print(f'Saved cutoff: {selected.threshold}', flush=True)


def totals(rows):
    return rows.drop(columns='fold').groupby('threshold', as_index=False, dropna=False).sum()


def replay(raw, prior, out):
    path = out / 'frozen_two_model_rescue.json'
    signature = c.sha(path)
    policy = json.loads(path.read_text(encoding='utf-8'))
    if policy['inputs'] != consensus.sources(raw, prior) or policy['script_sha256'] != c.sha(Path(__file__)):
        raise ValueError('A frozen input or the script changed')
    config = consensus.screening_config(prior / 'frozen_extra_filter.json')
    norm, _ = screen.historic_inputs(raw)
    all_test = screen.enrich(screen.load_prior('test'), raw, 'test')
    rows = consensus.before_rescue(screen.cross_rank(all_test, norm), config)
    threshold = policy['threshold']
    rows[RESTORED] = restore(rows, threshold)
    rows['votes'] = rows[PREDICTORS].ge(threshold).sum(axis=1)
    rows[screen.CROP_DATE + [BASE, OVERLAY, SCREENED, RESTORED, 'votes']].to_csv(out / 'test_decisions_before_audit.csv', index=False)
    earlier = pd.read_csv(prior / 'test_decisions_before_audit.csv', usecols=screen.CROP_DATE + [SCREENED], parse_dates=[DATE])
    identity = rows.merge(earlier, on=screen.CROP_DATE, suffixes=('_now', '_old'), validate='one_to_one')
    if len(identity) != 476 or not identity.screened_overlay_now.eq(identity.screened_overlay_old).all() or c.sha(path) != signature:
        raise ValueError('The original 74-alert regime or frozen thresholds changed')
    rows = screen.designate_early_or_new(rows)
    totals_by_crop, dates = [], []
    for method in (OVERLAY, SCREENED, RESTORED):
        for crop, part in rows.groupby('item'):
            totals_by_crop.append(dict(method=method, item=crop, **screen.results(part, part[method].to_numpy(dtype=bool))))
            dates.extend(dict(row, method=method) for row in
                         ablation.leading_rows(part.assign(alert_base=part[OVERLAY], alert_required=part[method]), ep.episodes(part)))
    detail = pd.DataFrame(totals_by_crop)
    summary = detail.groupby('method').sum(numeric_only=True)
    if summary.loc[OVERLAY, ['n', 'episodes', 'old_detected', 'same_early_candidates', 'old_fp']].tolist() != [476, 40, 36, 6, 82]:
        raise ValueError('The original pre-screen cohort did not reproduce')
    restored = rows[rows[RESTORED] & ~rows[SCREENED]]
    if not restored.item.eq(consensus.CABBAGE).all() or not restored.votes.ge(2).all():
        raise ValueError('A restored alert did not have two eligible votes')
    summary.to_csv(out / 'test_summary.csv')
    detail.to_csv(out / 'test_per_crop.csv', index=False)
    pd.DataFrame(dates).to_csv(out / 'first_alerts_by_episode.csv', index=False)
    focus = rows[rows.item.eq(consensus.CABBAGE) & rows[OVERLAY] & ~rows[SCREENED]]
    focus.to_csv(out / 'cabbage_restoration_audit.csv', index=False)
    print(summary.to_string(), flush=True)
    print(focus[[DATE, 'spike_label', 'protected', *PREDICTORS, 'votes', RESTORED]].to_string(index=False), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'replay'))
    parser.add_argument('raw', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    (freeze if args.stage == 'freeze' else replay)(args.raw, args.prior, args.out)


if __name__ == '__main__':
    main()
