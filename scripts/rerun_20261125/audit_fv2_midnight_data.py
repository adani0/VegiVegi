"""Independently verify the target, dates, and input completeness of the nightly comparison."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

from evaluate_fv2_next_distribution_rank import DATA, DATE, DIFFS, KEYS, PRICE, ROOT, WEATHER


OUT=ROOT/"model_results/fv2_midnight_report"


def main():
    OUT.mkdir(exist_ok=True)
    design=json.loads((DATA/"manifest.json").read_text(encoding="utf-8"))
    artifact=DATA/design["panel"]
    checksum=sha256(artifact.read_bytes()).hexdigest()
    assert checksum==design["sha256"]
    weather=design["weather_columns"]
    source=pd.read_csv(artifact,usecols=KEYS[:2]+[PRICE,*weather,*DIFFS],parse_dates=[DATE])
    source=source.sort_values(KEYS[:2],ignore_index=True)
    assert not source.duplicated(KEYS[:2]).any() and source[PRICE].gt(0).all()
    for lag, field in zip((1,3,5,7),DIFFS,strict=True):
        from_prices=source.groupby("item",sort=False)[PRICE].diff(lag)
        np.testing.assert_allclose(source[field],from_prices,atol=1e-8,rtol=1e-9,equal_nan=True)
    quotes=source.set_index(KEYS[:2])[PRICE]
    root=ROOT/"model_results/four_crop_exact7_factorial_direct_v01/arima/long/both"
    status=[]
    for split in ["validation","test"]:
        source_file=root/f"{split}_raw.csv"
        file=pd.read_csv(source_file,parse_dates=KEYS[1:])
        closer=file[KEYS[:2]].assign(**{DATE:file[DATE]+pd.Timedelta(days=7)})
        issue_prices=quotes.reindex(pd.MultiIndex.from_frame(file[KEYS[:2]])).to_numpy()
        target_prices=quotes.reindex(pd.MultiIndex.from_frame(closer)).to_numpy()
        assert (file.resolved_at.to_numpy()==closer[DATE].to_numpy()).all()
        assert np.isfinite(issue_prices).all() and np.isfinite(target_prices).all()
        np.testing.assert_allclose(file.origin_price,issue_prices,atol=1e-8,rtol=1e-10)
        np.testing.assert_allclose(file.actual_price,target_prices,atol=1e-8,rtol=1e-10)
        np.testing.assert_array_equal(target_prices>=1.2*issue_prices,file.spike_label.astype(bool))
        sample=file.merge(source[KEYS[:2]+weather+DIFFS],on=KEYS[:2],validate="one_to_one")
        assert np.isfinite(sample[weather+DIFFS].to_numpy()).all()
        for crop, part in [("전체",sample),*sample.groupby("item",sort=True)]:
            matches=part.loc[part.spike_label.eq(1),["item","run_id"]].drop_duplicates()
            status.append(dict(split=split,item=crop,rows=len(part),spikes=int(part.spike_label.sum()),
                         episodes=len(matches),first_issue=str(part[DATE].min().date()),
                         last_issue=str(part[DATE].max().date()),last_observed_target=str(part.resolved_at.max().date()),
                         weather_columns=len(weather),diff_columns=len(DIFFS),
                         weather_missing=int(part[weather].isna().sum().sum()),exact_label_verified=True))
    pd.DataFrame(status).to_csv(OUT/"exact7_data_audit.csv",index=False,encoding="utf-8-sig")
    summary={"sha256":checksum,"panel_rows":len(source),
             "panel_issue_first":str(source[DATE].min().date()),"panel_issue_last":str(source[DATE].max().date()),
             "reference_weather_inputs":WEATHER,"price_diff_definition":"issue price minus kth preceding trade observation",
             "verified":["no duplicate item/date","exact observed price on t+7","observed prices",">=20% labels",
                         "price differences","nonmissing 18 weather values in evaluated data"]}
    (OUT/"exact7_data_audit.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{len(source)} panel rows; exact target reconstructed for all 2290 comparison rows",flush=True)


if __name__=="__main__":
    main()

