"""Reinstate high-hurdle cabbage alerts only when independent scores corroborate."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import core as c
import window_breakout_extra_filter as screening
import window_episode_alerts as ep
import window_required_rise_ablation as ablation


DATE, BASE, OVERLAY = screening.DATE, screening.BASE, screening.OVERLAY
SCREENED, RESTORED = screening.NEW, 'cabbage_corrob'
CABBAGE = '배추'
SINGLE = ('week_catboost', 'base_hgb', 'extra_trees', 'point_max')
SIGNALS = (*SINGLE, 'any_other', 'two_other', 'average_other')
FIXED = (.60, .65, .75, .85, .90)
SAFETY_MARGIN = (0., .05)
BASELINE = ('off', 'off', 0.)
RULES = [BASELINE, *product(SIGNALS, ('fixed',), FIXED), *product(SIGNALS, ('past_floor',), SAFETY_MARGIN)]


def ranks(data, past):
    result = screening.cross_rank(data, past)
    # Window and point versions of HGB count as just one family when voting.
    hgb = result[['rank_base_hgb', 'rank_point_max']].max(axis=1).to_numpy()
    families = np.column_stack((result.rank_week_catboost, result.rank_extra_trees, hgb))
    ordered = np.sort(families, axis=1)
    return result.assign(rank_any_other=ordered[:, -1], rank_two_other=ordered[:, -2], rank_average_other=families.mean(axis=1))


def screening_config(path):
    config = json.loads(path.read_text(encoding='utf-8'))
    if (config['days'], config['increase'], config['rule'][0]) != ([5, 9], .20, 'hurdle_support'):
        raise ValueError('The previous hurdle filter or event definition changed')
    return config


def before_rescue(rows, config):
    return rows.assign(screened_overlay=screening.flags(rows, config['rule'], config['cutoff']))


def proxy_firsts(rows, screen_limit):
    cabbage = rows[rows.item.eq(CABBAGE)]
    episode_ids = ep.episodes(cabbage)
    close = cabbage[ablation.REQUIRED].gt(0) & cabbage.rank_hurdle_support.lt(screen_limit)
    # These true dates show support for a hard-to-reach high, even when the 82-rule did not issue on that date.
    return cabbage.assign(proxy_run=episode_ids).loc[close & (episode_ids >= 0)].drop_duplicates('proxy_run')


def threshold(previous_proxy, rule):
    score, scheme, value = rule
    if scheme == 'off':
        return None
    if scheme == 'fixed':
        return value
    points = previous_proxy['rank_' + score].dropna()
    return max(.60, float(points.min() - value)) if len(points) >= 3 else None


def issue(part, rule, limit):
    if limit is None:
        return part[SCREENED].to_numpy(dtype=bool)
    may_restore = part.item.eq(CABBAGE) & part[OVERLAY] & ~part[SCREENED]
    return (part[SCREENED] | (may_restore & part['rank_' + rule[0]].ge(limit))).to_numpy(dtype=bool)


def sources(raw, using):
    baseline = (using / 'frozen_extra_filter.json', using / 'test_decisions_before_audit.csv')
    return {**screening.source_hashes(raw), **{str(path): c.sha(path) for path in baseline}}


def freeze(raw, using, out):
    out.mkdir(parents=True, exist_ok=False)
    preceding = screening_config(using / 'frozen_extra_filter.json')
    prior_norm, raw_past = screening.historic_inputs(raw)
    records, earlier_proxies = [], []
    for fold in sorted(raw_past.fold.unique()):
        current = raw_past[raw_past.fold.eq(fold)].copy().reset_index(drop=True)
        current = screening.designate_early_or_new(before_rescue(ranks(current, prior_norm[prior_norm.future_date.lt(fold)]), preceding))
        analogues = proxy_firsts(current, preceding['cutoff'])
        past = pd.concat(earlier_proxies) if earlier_proxies else current.iloc[:0]
        past = past[past.future_date.lt(fold)]
        for idx, rule in enumerate(RULES):
            limit = threshold(past, rule)
            sent = issue(current, rule, limit)
            support = int(analogues['rank_' + rule[0]].ge(limit).sum()) if limit is not None else 0
            for item, part in current.assign(sent=sent).groupby('item'):
                restored = part.sent & ~part[SCREENED]
                row = screening.results(part, part.sent.to_numpy(dtype=bool))
                records.append(dict(rule=idx, fold=fold, item=item, cutoff=limit, restored_tp=int((restored & part.spike_label.eq(1)).sum()),
                                    restored_fp=int((restored & part.spike_label.eq(0)).sum()),
                                    proxy_supported=support if item == CABBAGE else 0,
                                    proxy_n=len(analogues) if item == CABBAGE else 0, **row))
        earlier_proxies.append(analogues)
    detail = pd.DataFrame(records)
    totals = detail.drop(columns=['fold', 'item', 'cutoff']).groupby('rule', as_index=False).sum()
    base = totals.iloc[0]
    if base[['n', 'old_detected', 'new_detected', 'old_fp', 'new_fp', 'protected_removed']].tolist() != [1116, 64, 64, 218, 210, 0]:
        raise ValueError('The preceding past screening did not reproduce')
    eligible = totals[totals.new_fp.lt(totals.old_fp) & totals.protected_removed.eq(0) & totals.new_detected.eq(totals.old_detected)]
    chosen = eligible.sort_values(['proxy_supported', 'restored_tp', 'restored_fp', 'rule'], ascending=[False, False, True, True]).iloc[0]
    rule = RULES[int(chosen.rule)]
    cutoff = threshold(pd.concat(earlier_proxies), rule)
    c.writejson(out / 'frozen_cabbage_corrob.json', dict(rule=rule, rule_id=int(chosen.rule), cutoff=cutoff,
        candidates=len(RULES) - 1, qualifying=len(eligible[eligible.rule.ne(0)]), past=chosen.to_dict(),
        previous_screen=base.to_dict(), source_sha256=sources(raw, using), script_sha256=c.sha(Path(__file__)),
        selection='Use earlier, resolved folds only. Among rules saving false alarms and preserving earlier detected episodes and first alerts, '
                  'maximize corroboration of the first positive high-hurdle origin in each cabbage episode, '
                  'then restore more true alerts and fewer false alerts. Restore only filtered cabbage alerts from the original 82-rule.'))
    totals.join(pd.DataFrame(RULES, columns=['signal', 'calibration', 'parameter'])).to_csv(out / 'past_summary.csv', index=False)
    detail.to_csv(out / 'past_per_fold.csv', index=False)
    print(f'Rule {rule}; cutoff {cutoff}; historical choices {len(eligible) - 1}.', flush=True)
    print(chosen.to_string(), flush=True)


def replay(raw, using, out):
    frozen = out / 'frozen_cabbage_corrob.json'
    digest = c.sha(frozen)
    config = json.loads(frozen.read_text(encoding='utf-8'))
    if config['source_sha256'] != sources(raw, using) or config['script_sha256'] != c.sha(Path(__file__)):
        raise ValueError('Frozen files changed')
    prior_norm, _ = screening.historic_inputs(raw)
    previous = screening_config(using / 'frozen_extra_filter.json')
    rows = ranks(screening.enrich(screening.load_prior('test'), raw, 'test'), prior_norm)
    rows = before_rescue(rows, previous)
    rows[RESTORED] = issue(rows, config['rule'], config['cutoff'])
    rows[screening.CROP_DATE + [BASE, OVERLAY, SCREENED, RESTORED]].to_csv(out / 'test_decisions_before_audit.csv', index=False)
    archived = pd.read_csv(using / 'test_decisions_before_audit.csv', parse_dates=[DATE], usecols=screening.CROP_DATE + [SCREENED])
    joined = rows.merge(archived, on=screening.CROP_DATE, validate='one_to_one', suffixes=('_run', '_stored'))
    if len(joined) != 476 or not joined.screened_overlay_run.eq(joined.screened_overlay_stored).all():
        raise ValueError('The original 74-false-alert decisions did not reproduce')
    restored = rows[rows[RESTORED] & ~rows[SCREENED]]
    if not restored.item.eq(CABBAGE).all() or not restored[OVERLAY].all() or c.sha(frozen) != digest:
        raise ValueError('The supplement restored an unrelated alert or the policy changed')
    rows = screening.designate_early_or_new(rows)
    summary, paired = [], []
    for method in (OVERLAY, SCREENED, RESTORED):
        for item, part in rows.groupby('item'):
            summary.append(dict(item=item, method=method, **screening.results(part, part[method].to_numpy(dtype=bool))))
            episodes = ep.episodes(part)
            first = ablation.leading_rows(part.assign(alert_base=part[OVERLAY], alert_required=part[method]), episodes)
            paired.extend(dict(entry, method=method) for entry in first)
    detail = pd.DataFrame(summary)
    totals = detail.groupby('method').sum(numeric_only=True)
    if totals.loc[OVERLAY, ['n', 'old_detected', 'same_early_candidates', 'old_fp']].tolist() != [476, 36, 6, 82]:
        raise ValueError('The original 82-false-alert experiment did not reproduce')
    totals.to_csv(out / 'test_summary.csv')
    detail.to_csv(out / 'test_per_crop.csv', index=False)
    pd.DataFrame(paired).to_csv(out / 'first_alerts_by_episode.csv', index=False)
    focus = rows[rows[OVERLAY] & ~rows[SCREENED] & rows.item.eq(CABBAGE)]
    focus.to_csv(out / 'cabbage_restoration_audit.csv', index=False)
    print(totals.to_string(), flush=True)
    print(focus[[DATE, 'spike_label', 'protected', RESTORED, 'rank_week_catboost', 'rank_base_hgb',
                 'rank_extra_trees', 'rank_point_max', 'rank_any_other', 'rank_two_other']].to_string(index=False), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'replay'))
    parser.add_argument('raw', type=Path)
    parser.add_argument('using', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    (freeze if args.stage == 'freeze' else replay)(args.raw, args.using, args.out)


if __name__ == '__main__':
    main()
