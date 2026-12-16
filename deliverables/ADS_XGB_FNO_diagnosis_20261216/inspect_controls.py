"""Distribution, rank and model response checks. No tuning."""
from replay import *
def main():
    d=read(D/'paired_scores.csv')
    d=d[d.yr==2026].copy()
    keys=['model','route','arm']
    x=pd.concat([read(p).assign(arm=p.name.split('_')[0]) for p in (D/'probes').glob('*.csv')])
    all_d=[];checks=[];shapes=[]
    for (r,a),base in d[d.model=='fno'].groupby(['route','arm']):
        f=base.merge(x[x.arm==a].drop(columns=['arm']),on=I,how='left',validate='one_to_one')
        assert f.spike_label.eq(f.y).all()
        pick=dict(route=r,arm=a)
        var=['base','rep1','rep2','fix_scale']
        for u in var:
            for h in ['short','long']:
                score=h if u=='base' or (u=='fix_scale' and h=='short') else r+'_'+h+'_'+('fix_input_scaler' if u=='fix_scale' else u)
                f[u+'_'+h]=ranks(f,score)
            short=f[u+'_short']<=29;long=f[u+'_long']<=29
            for selector,z in [('all',f),('453',f[(f.item=='대파')&(f.run_id==453)]),('455',f[(f.item=='대파')&(f.run_id==455)])]:
                checks.append(dict(**pick,run=u,segment=selector,tp_s=int((short.loc[z.index]*z.y).sum()),tp_l=int((long.loc[z.index]*z.y).sum()),
                    med_s=z[u+'_short'].median(),med_l=z[u+'_long'].median()))
        for h in ['short','long']:
            margin=r+'_'+h+'_margin'
            ref=d[(d.model=='xgboost')&(d.route==r)&(d.arm==a)].sort_values(I)
            assert (ranks(f,margin).le(29).to_numpy()==ref['rank_'+h].le(29).to_numpy()).all()
            cols=['current','lag1_7','lag8_27','weather','differences']
            g=f.loc[f.item=='대파'].copy()
            for ep in [453,455]:
                seg=g.loc[g.run_id==ep]
                contrib={c:seg[r+'_'+h+'_'+c].mean() for c in cols}
                assert abs(sum(contrib.values())-(seg[margin].mean()-g[margin].mean()))<.0001
                shapes.append(dict(**pick,history=h,episode=ep,centered_margin=sum(contrib.values()),**contrib))
    a=pd.DataFrame(checks)
    a['delta']=a.tp_l-a.tp_s
    save(a,'init_and_scale')
    print(a.groupby(['segment','run']).agg(short=('tp_s','mean'),long=('tp_l','mean'),delta=('delta','mean'),loss=('delta',lambda u:(u<0).sum()),gain=('delta',lambda u:(u>0).sum())).to_string())
    print(a[a.segment=='all'].pivot(index=['route','arm'],columns='run',values='delta').to_string())
    sh=pd.DataFrame(shapes)
    save(sh,'xgb_attribution')
    print(sh.groupby(['episode','route','history']).mean(numeric_only=True).round(4).to_string())
    p=read(P).sort_values(I)
    p['h']=p.groupby('item')[DT].shift(27)
    p=p[p.h.ge('2016-01-01') & (p.target_date<'2026-01-01') & p.target_price.notna()].copy()
    p['y']=(p.target_price>=p['가격_원kg']*1.2)
    p['phase']=np.where(p.h<'2022-01-01','added','short')
    assert len(p)==12052 and (p.phase=='short').sum()==4766
    vals=[]
    for crop,t in p.groupby('item'):
        base=t.loc[t.phase.eq('short'),'가격_원kg']
        for cut in [.05,.10,.25,.50,1.]:
            pt=base.quantile(cut) if cut<1 else np.inf
            for period in ('short','added','long'):
                w=t[t['가격_원kg'].le(pt)&(t.phase.eq(period)|(period=='long'))]
                vals.append(dict(item=crop,phase=period,q=cut,cut=pt,observations=len(w),spikes=w.y.sum(),spike_rate=w.y.mean()))
    dat=pd.DataFrame(vals)
    print(dat[dat.item=='대파'].round(4).to_string(index=False))
    save(dat,'history_price_distribution')
    print('PER ARM')
    for model in ['xgboost','fno']:
        sub=d[(d.model==model)&(d.item=='대파')&d.run_id.isin([453,455])]
        print(model,sub.groupby(['run_id','route','arm']).agg(s=('top_s','sum'),l=('top_l','sum'),rs=('rank_short','median'),rl=('rank_long','median')).to_string())
if __name__=='__main__':main()
