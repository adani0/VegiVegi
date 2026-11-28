"""Count consecutive positive forecast origins in each evaluated crop and split."""
from pathlib import Path

import pandas as pd


def main(directory):
    origins = pd.read_csv(directory / 'evaluation_origins.csv')
    events = [f'{kind}_{pct}' for kind in ('endpoint', 'within') for pct in (10, 15, 20)]
    results = []
    for (item, role), group in origins.sort_values('date').groupby(['item', 'role']):
        for event in events:
            positive = group[event].astype(bool)
            start = positive & ~positive.shift(fill_value=False)
            results.append(dict(item=item, role=role, definition=event, positive_origins=int(positive.sum()),
                                consecutive_positive_runs=int(start.sum())))
    pd.DataFrame(results).to_csv(directory / 'positive_runs.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    main(root / 'model_results/four_crop_event_data_v01')
