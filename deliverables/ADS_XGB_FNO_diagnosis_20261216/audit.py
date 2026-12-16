"""Final calculations, independent checks for reported differences."""
from replay import *
def main():
    raw=read(D/'paired_scores.csv')
    d=raw[raw.yr==2026]
    a=read(D/'paired_summary.csv')
    z=a[(a.yr==2026)&(a.item=='전체')]
    c=read(D/'controls_results.csv')
    assert len(z)==16 and (z.interval_low<=0).all() and (z.interval_high>=0).all()
    assert (read(D/'reproduction.csv').changed_top29==0).all()
    assert c.standard.eq(c.archived).all()
    episode=z.assign(repeat_s=z.tp_s-z.episodes_s,repeat_l=z.tp_l-z.episodes_l)
    report=episode.groupby('model')[['tp_s','tp_l','delta','episodes_s','episodes_l','delta_episodes','repeat_s','repeat_l','day_gain_in_episodes','ap_s','ap_l']].mean().reset_index()
    assert np.allclose(report.delta,report.delta_episodes+report.day_gain_in_episodes)
    save(report,'day_vs_episode')
    saved=read(M/'four_crop_exact7_matched_alert_budget_v01/matched_budget_pairs.csv')
    arr=[]
    for (model,route,arm),f in d.groupby(['model','route','arm']):
        for q in [14,29,44,59]:
            l=f.rank_long<=q;s=f.rank_short<=q
            v=saved[(saved.model==model)&(saved.route==route)&(saved.arm==arm)&(saved.item=='전체')&(saved.quota==4*q)].iloc[0]
            assert v.tp_short==(s*f.y).sum() and v.tp_long==(l*f.y).sum()
            arr.append(dict(model=model,route=route,arm=arm,quota=4*q,delta_tp=int(v.delta_tp),delta_groups=int(v.delta_detected_episodes)))
    save(pd.DataFrame(arr),'quota_check')
    print(report.to_string(index=False))
    print(pd.DataFrame(arr).groupby(['model','quota']).delta_tp.agg(['mean',lambda g:(g>0).sum(),lambda g:(g<0).sum()]))
    print('Original files verified. No forecast dates changed on reproduction.')
if __name__=='__main__':main()
