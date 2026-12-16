"""Replay saved scores, pair on crop + date, check model diagnostics and moving ranks."""
from pathlib import Path
import numpy as np, pandas as pd, hashlib, itertools, json
from sklearn.metrics import average_precision_score as ap
D=Path(__file__).resolve().parent
R=D.parents[1]
M=R/'model_results'
P=R/'data/at_four_crop_exact7_weather_diffs_v01/national_exact7_weather_diffs_2016_2026.csv.gz'
S=hashlib.sha256(P.read_bytes()).hexdigest()
DT='경매일자'
I=['item',DT]
A=['base','weather','diff','both']
MOD=['xgboost','fno']
F=['price','direct']
def save(df,name): df.to_csv(D/(name+'.csv'),encoding='utf-8-sig',index=False)
def read(f):return pd.read_csv(f,float_precision='round_trip')
def ranks(df,s):return df.groupby('item')[s].rank(ascending=False,method='first')
def hits(d,c):return d.loc[d[c]<=29,'y'].sum()
def changes(d,x,y):return int(hits(d,y)-hits(d,x))
def episodes(d,inc):return len(d.loc[inc & d.y.eq(1),['item','run_id']].drop_duplicates())
def dd(a):return a.dt.strftime('%Y-%m-%d')
def panel():
    data=read(P).sort_values(I)
    data['p']=data['가격_원kg']
    g=data.groupby('item').p
    for k in [1,3,7,27]:data[f'r{k}']=data.p/g.shift(k)-1
    data['prior_high']=g.transform(lambda x:x.shift().rolling(7).max())
    data['below']=data.p/data.prior_high-1
    data['rel']=data.p/g.transform(lambda x:x.shift().rolling(27).median())-1
    data['volume']=data['거래물량_kg']
    data['vrel']=data.volume/data.groupby('item').volume.transform(lambda x:x.shift().rolling(27).median())
    return data[I+['p','prior_high','below','rel','volume','vrel','r1','r3','r7','r27','n_markets']]
def main():
    x=panel()
    saved=read(M/'four_crop_exact7_matched_alert_budget_v01/matched_budget_pairs.csv')
    controls=pd.concat([read(p).assign(arm=p.name.split('_')[0]) for p in sorted((D/'checks').glob('*.csv'))])
    out=[]; summary=[];tests=[];detail=[];base={}
    for r,m,a,yr in itertools.product(F,MOD,A,[2026,2025]):
        root=M/('four_crop_exact7_factorial_v01' if r=='price' else 'four_crop_exact7_factorial_direct_v01')/m
        d=None
        for p in ['short','long']:
            sub=root/p/a
            assert json.loads((sub/'protocol.json').read_text(encoding='utf8'))['source_sha']==S
            q=read(sub/('predictions.csv' if yr==2026 else 'validation_raw.csv')).sort_values(I,ignore_index=True)
            if r=='price' and yr==2025:q['score']=q.forecast/q.origin_price-1
            assert (pd.to_datetime(q.resolved_at)-pd.to_datetime(q[DT])).dt.days.eq(7).all()
            assert (q.actual_price>=q.origin_price*1.2).eq(q.spike_label).all() and not q.duplicated(I).any()
            assert np.isfinite(q.score).all()
            if yr not in base:base[yr]=q[I+['run_id','spike_label','actual_price','origin_price']]
            pd.testing.assert_frame_equal(q[base[yr].columns],base[yr])
            if d is None:d=base[yr].copy().rename(columns={'spike_label':'y'})
            d[p]=q.score
            d['rank_'+p]=ranks(q,'score')
            if yr==2026:d['alert_'+p]=q.alert.astype(int)
        d=d.merge(x,on=I,validate='one_to_one',how='left')
        np.testing.assert_allclose(d.p,d.origin_price)
        d['ret7']=d.actual_price/d.p-1
        d['rebound']=(d.p*1.2<=d.prior_high)
        d['top_s']=d.rank_short.le(29);d['top_l']=d.rank_long.le(29)
        d['switch']=d.top_l.astype(int)-d.top_s.astype(int)
        d['change']=d.switch*d.y
        d['yr']=yr;d['route']=r;d['arm']=a;d['model']=m
        out.append(d)
        for item,z in [('전체',d),*d.groupby('item')]:
            s=z.top_s;l=z.top_l
            one=dict(yr=yr,model=m,route=r,arm=a,item=item,tp_s=z.loc[s,'y'].sum(),tp_l=z.loc[l,'y'].sum(),
                removed=int((s&~l).sum()),lost=int(z.loc[s&~l,'y'].sum()),new=int(z.loc[l&~s,'y'].sum()),
                delta=int(z.change.sum()),episodes_s=episodes(z,s),episodes_l=episodes(z,l),
                delta_episodes=episodes(z,l)-episodes(z,s),
                ap_s=ap(z.y,z.short),ap_l=ap(z.y,z.long),rank_corr=z.rank_short.corr(z.rank_long),
                day_gain_in_episodes=int(z.change.sum()-(episodes(z,l)-episodes(z,s))))
            if yr==2026:
                v=saved[(saved.model==m)&(saved.route==r)&(saved.arm==a)&(saved.rate_pct==10)&(saved.item==item)].iloc[0]
                for k,j in [('tp_s','tp_short'),('tp_l','tp_long'),('delta','delta_tp'),('delta_episodes','delta_detected_episodes')]:
                    assert v[j]==one[k],(v[j],one[k])
                one.update(interval_low=v.delta_f1_lower_95,interval_high=v.delta_f1_upper_95)
            summary.append(one)
        if yr==2025:continue
        c=d.merge(controls.loc[controls.arm==a],on=I,how='left',validate='one_to_one')
        assert c.y.eq(c.spike_label).all()
        variants=['short_standard','long_standard','long_scaled'] if m=='xgboost' else ['short_140','short_336','long_140','long_336']
        for u in variants:
            col=m+'_'+r+'_'+u
            c[u]=ranks(c,col)
            ref={'short_140':'short','long_336':'long','short_standard':'short','long_standard':'long'}.get(u)
            if ref:
                tests.append(dict(model=m,route=r,arm=a,period=ref,max_abs_diff=np.max(np.abs(c[col]-c[ref])),
                    changed_top29=int((c[u].le(29)!=c['rank_'+ref].le(29)).sum()),delta_tp=changes(c,'rank_'+ref,u)))
        for item,z in [('전체',c),*c.groupby('item')]:
            ts={u:hits(z,u) for u in variants}
            rec=dict(model=m,route=r,arm=a,item=item,archived=int(z.change.sum()),**ts)
            if m=='xgboost':
                rec.update(standard=ts['long_standard']-ts['short_standard'],control=ts['long_scaled']-ts['short_standard'])
            else:
                rec.update(standard=ts['long_336']-ts['short_140'],control=ts['long_140']-ts['short_140'],control_336=ts['long_336']-ts['short_336'],
                        extra_updates_long=ts['long_336']-ts['long_140'],extra_updates_short=ts['short_336']-ts['short_140'])
            detail.append(rec)
    save(pd.DataFrame(tests),'reproduction')
    print(pd.DataFrame(tests).groupby('model')[['max_abs_diff','changed_top29','delta_tp']].max())
    t=pd.DataFrame(detail);save(t,'controls_results')
    print(t.loc[t.item=='전체',['model','route','arm','archived','standard','control','control_336','extra_updates_long','extra_updates_short']].to_string(index=False))
    z=pd.DataFrame(summary);save(z,'paired_summary')
    print(z[z.item=='전체'].groupby(['yr','model','route'])[['delta','delta_episodes','tp_s','tp_l','removed','lost','new']].sum())
    print(z[(z.item!='전체')&(z.yr==2026)].groupby(['model','route','item'])[['delta','delta_episodes','tp_s','tp_l','removed','lost','new']].sum().to_string())
    print(z[z.item=='전체'].pivot(index=['model','route','arm'],columns='yr',values='delta'))
    df=pd.concat(out,ignore_index=True)
    save(df,'paired_scores')
    dt=df[(df.yr==2026)&df.switch.ne(0)]
    save(dt,'switched_dates')
    print(dt.groupby(['model','switch'])[['y','p','ret7','rel','r1','r3','r7','below','rebound','n_markets','vrel']].mean().round(3).to_string())
    hitsw=dt[dt.y==1]
    print(hitsw.groupby(['model','rebound']).change.sum())
    print(hitsw.groupby(['model','switch'])[['p','ret7','rel','r1','r3','r7','below','rebound','n_markets','vrel']].median().round(3).to_string())
if __name__=='__main__':main()
