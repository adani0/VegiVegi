"""Score the removal controls at the same within-crop quotas."""
from replay import *
def main():
    rows=[];lags=[]
    z=read(D/'paired_scores.csv')
    z=z[z.yr==2026]
    for p in sorted((D/'influence').glob('*.csv')):
        a,tag=p.stem.split('_')
        g=read(p).sort_values(I,ignore_index=True)
        if tag=='lag':
            for r in F:
                for h in ['short','long']:
                    g[h]=ranks(g,'xgboost_'+r+'_'+h).le(29)*g.spike_label
                for sub,q in [('all',g),('453',g[(g.item=='대파')&(g.run_id==453)]),('455',g[(g.item=='대파')&(g.run_id==455)]),('대파',g[g.item=='대파'])]:
                    lags.append(dict(route=r,arm=a,segment=sub,short=q.short.sum(),long=q.long.sum(),delta=q.long.sum()-q.short.sum()))
        else:
            for r,m in itertools.product(F,MOD):
                g['rank0']=ranks(g,m+'_'+r)
                for sub,q in [('all',g),('453',g[g.run_id==453]),('455',g[g.run_id==455])]:
                    rows.append(dict(model=m,arm=a,route=r,experiment='drop_low' if tag=='low' else tag if tag.startswith('season') else 'random_'+tag,segment=sub,hits=(q.rank0.le(29)*q.spike_label).sum(),median_rank=q.rank0.median()))
    for (m,r,a),g in z[z.item=='대파'].groupby(['model','route','arm']):
        for h in ['short','long']:
            for sub,q in [('all',g),('453',g[g.run_id==453]),('455',g[g.run_id==455])]:
                rows.append(dict(model=m,arm=a,route=r,experiment=h,segment=sub,hits=(q['rank_'+h].le(29)*q.y).sum(),median_rank=q['rank_'+h].median()))
    lag=pd.DataFrame(lags)
    save(lag,'xgb_short_window')
    print(lag.groupby('segment').agg(s=('short','mean'),l=('long','mean'),change=('delta','mean'),gains=('delta',lambda x:(x>0).sum())))
    print(lag[lag.segment=='all'].to_string(index=False))
    t=pd.DataFrame(rows)
    assert len(t)==624
    save(t,'green_onion_controls')
    print(t.groupby(['model','experiment','segment']).hits.mean().unstack().to_string())
    print(t[(t.model=='fno')&(t.segment=='453')].pivot(index=['route','arm'],columns='experiment',values='hits').to_string())
    print(t[(t.model=='fno')&(t.segment=='453')].pivot(index=['route','arm'],columns='experiment',values='median_rank').to_string())
if __name__=='__main__':main()
