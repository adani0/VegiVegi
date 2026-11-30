"""Re-select the market veto using exactly the requested episode constraints."""

import argparse
import json
from pathlib import Path

import pandas as pd

import window_market_composition_veto as veto


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--markets', type=Path, required=True)
    parser.add_argument('--market-update', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    existing = json.loads((args.calibration / 'frozen_market_rule.json').read_text(encoding='utf-8'))
    past = pd.read_csv(args.calibration / 'past_candidates.csv')
    eligible = past[past.lost.eq(0) & past.early.eq(past.early_kept)]
    chosen = eligible.sort_values(['fp', 'later', 'index']).iloc[0]
    index = int(chosen['index'])
    args.out.mkdir(parents=True, exist_ok=False)
    veto.c.writejson(args.out / 'frozen_market_rule.json', dict(existing, rule=[None, *veto.CANDIDATES][index],
        candidate=index, past_fp=int(chosen.fp), past_later=int(chosen.later),
        selection='Keep all originally detected episodes and all earlier-than-base first alerts. Allow changes to other first dates.',
        past_file_sha256=veto.c.sha(args.calibration / 'past_candidates.csv'), script_selector_sha256=veto.c.sha(Path(__file__))))
    veto.run_test(args)


if __name__ == '__main__':
    main()
