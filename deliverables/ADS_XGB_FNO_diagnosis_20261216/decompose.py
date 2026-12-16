"""Event decomposition, influence analysis and joint paired block intervals."""
from replay import *
def main():
    d=read(D/'paired_scores.csv')
    d=d[d.yr==2026].copy()
    k=['model','route','arm']
    g=d.groupby(k)
    sample=d[(d.model=='fno')&(d.route=='price')&(d.arm=='base')].sort_values(I,ignore_index=True)
    assert len(sample)==1099
    blocks=(pd.to_datetime(sample[DT])-pd.to_datetime(sample[DT]).min()).dt.days.to_numpy()//28
    B=int(blocks.max())+1
    weights=np.random.default_rng(20261205).multinomial(B,np.full(B,1/B),size=2000)[:,blocks]
    ix=np.arange(len(weights))
    def draws(u,history):
        z=np.zeros(len(weights))
        for _,x in u.groupby('item'):
            o=x.sort_values('rank_'+history).index
            w=weights[:,o]
            cnt=w.cumsum(axis=1)
            y=x.loc[o,'y'].to_numpy()
            s=np.argmax(cnt>=29,axis=1)
            assert (cnt[:,-1]>=29).all()
            z+=(w*y).cumsum(axis=1)[ix,s]-(cnt[ix,s]-29)*y[s]
        return z
    results={};deletes=[];events=[];groups=[];all_events=[]
    ep=sample[sample.y==1].groupby(['item','run_id'])[DT].agg(['min','max','count']).reset_index()
    assert len(ep)==54
    for key,q in g:
        q=q.sort_values(I,ignore_index=True)
        pd.testing.assert_frame_equal(q[I+['y','run_id']],sample[I+['y','run_id']])
        results[key]=draws(q,'long')-draws(q,'short')
        for item,rid,start,end,n in ep.itertuples(index=False):
            sel=(q.item==item)&(q.run_id==rid)&(q.y==1)
            seg=q[sel]
            other=q[~sel]
            cut=sum(other.loc[ranks(other,h)<=29,'y'].sum()*sgn for h,sgn in [('long',1),('short',-1)])
            events.append(dict(zip(k,key),item=item,episode=rid,first=start,last=end,n=n,delta=q.change.sum(),
                short_hits=seg.top_s.sum(),long_hits=seg.top_l.sum(),net=seg.change.sum(),
                delta_without_episode_reranked=cut,short_rank=seg.rank_short.median(),long_rank=seg.rank_long.median()))
        for crop in q.item.unique():
            deletes.append(dict(zip(k,key),without=crop,delta_tp=int(q.loc[q.item!=crop,'change'].sum())))
        for flag,p in q.groupby('rebound'):
            groups.append(dict(zip(k,key),rebound=flag,alerts_s=int(p.top_s.sum()),alerts_l=int(p.top_l.sum()),tp_s=int((p.top_s*p.y).sum()),tp_l=int((p.top_l*p.y).sum()),delta_tp=p.change.sum()))
    save(pd.DataFrame(deletes),'leave_crop_out')
    ev=pd.DataFrame(events)
    save(ev,'episode_influence')
    save(pd.DataFrame(groups),'price_regime')
    rows=[]
    for r in ['all','price','direct']:
        vals={}
        means={}
        for m in MOD:
            vals[m]=np.mean([v for key,v in results.items() if key[0]==m and (r=='all' or key[1]==r)],axis=0)
            means[m]=d.loc[(d.model==m)&((d.route==r)|(r=='all')),'change'].sum()/(8 if r=='all' else 4)
        vals['XGB-FNO']=vals['xgboost']-vals['fno'];means['XGB-FNO']=means['xgboost']-means['fno']
        for m,v in vals.items():
            lo,hi=np.percentile(v,[2.5,97.5])
            rows.append(dict(route=r,model=m,estimate=means[m],low95=lo,high95=hi))
    save(pd.DataFrame(rows),'paired_block')
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(deletes).groupby(['model','without']).delta_tp.agg(['mean',lambda x:(x>0).sum(),lambda x:(x<0).sum()]))
    per=ev.groupby(['model','item','episode','first','last','n']).agg(short_hits=('short_hits','mean'),long_hits=('long_hits','mean'),mean_change=('net','mean'),drop_delta=('delta_without_episode_reranked','mean'),drop_positive=('delta_without_episode_reranked',lambda x:(x>0).sum()),drop_negative=('delta_without_episode_reranked',lambda x:(x<0).sum())).reset_index()
    save(per,'episode_summary')
    print(per[per.mean_change.abs()>=1].to_string(index=False))
    print(per.groupby('model').drop_delta.agg(['min','max']))
    yz=read(D/'paired_summary.csv')
    print(yz[(yz.item=='전체')&(yz.yr==2026)].groupby('model').delta_episodes.agg(['mean',lambda x:(x>0).sum(),lambda x:(x<0).sum()]))
    a=d[d.y.eq(1)].groupby(['model','item',DT,'run_id','p','ret7','r3','r7','rel','rebound']).agg(short_hits=('top_s','sum'),long_hits=('top_l','sum'),short_median=('rank_short','median'),long_median=('rank_long','median'),delta=('change','sum')).reset_index()
    save(a,'spike_date_ranks')
if __name__=='__main__':main()
