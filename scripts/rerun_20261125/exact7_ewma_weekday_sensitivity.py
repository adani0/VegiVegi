"""Check whether the EWMA protection survives adjustment for trading weekdays."""
import argparse
import json
from pathlib import Path

import pandas as pd

import window_exact7_ewma_protection as run
from window_external_cohort import DATE, KEYS, VOLUME, read_panel


def weekday_factors(panel):
    frames=[]
    for _, data in panel.groupby('item'):
        volume=data[VOLUME]
        dow=data[DATE].dt.dayofweek
        transition=dow.shift(1)*7+dow
        change=volume/volume.shift(1)
        prior_jump=change.groupby(transition).transform(lambda series:series.shift(1).rolling(12,min_periods=5).median())
        same_weekday_jump=change.groupby(dow).transform(lambda series:series.shift(1).rolling(12,min_periods=5).median())
        prior_jump=prior_jump.combine_first(same_weekday_jump)
        prior_level=volume.groupby(dow).transform(lambda series:series.shift(1).rolling(12,min_periods=5).median())
        frames.append(data[KEYS].assign(actual_jump=change-1,usual_transition=prior_jump-1,
                                        adjusted_jump=change/prior_jump-1,adjusted_level=volume/prior_level-1))
    return pd.concat(frames,ignore_index=True)


def rebase(data_side, features):
    data=data_side.merge(features,on=KEYS,validate='one_to_one')
    assert len(data)==len(data_side)
    if data[['adjusted_jump','adjusted_level']].isna().any().any():
        raise ValueError('A matched date lacks a historical weekday comparison')
    return data.assign(volume1=data.adjusted_jump,volume7_relative=data.adjusted_level)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('data','results'):
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args()
    measures=weekday_factors(read_panel(a.data))
    def read(file):
        df=run.prev.prior.read_predictions(a.results/file)
        df[list(run.SCORES)]=df[list(run.SCORES)].astype('float32')
        return df
    past=rebase(read('past_predictions.csv'),measures)
    previous=json.loads((a.results/'protocol_before_test.json').read_text(encoding='utf-8'))
    selected,_=run.candidates(past,previous['legacy_ewma'])
    subset={k:selected[k] for k in ('simple_price_down_volume_up','volume_prior_selected','combined_prior_selected')}
    run.warning.c.writejson(a.results/'weekday_sensitivity_protocol.json',subset)

    test=rebase(read('test_predictions.csv'),measures)
    summary,_,_=run.assess(test,subset)
    inquiry=test.loc[test.anchor_90 & ~test.sent_ewma_control,KEYS+
        ['spike_label','actual_jump','usual_transition','adjusted_jump','adjusted_level']]
    summary.to_csv(a.results/'weekday_sensitivity.csv',index=False,encoding='utf-8-sig')
    inquiry.to_csv(a.results/'weekday_case_diagnostic.csv',index=False,encoding='utf-8-sig')
    print(inquiry.to_string(index=False),flush=True)
    print(summary[['method','same_true_dates','same_first_dates','fp','tp']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()

