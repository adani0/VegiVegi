"""Separate addendum: share relative return intervals across four vegetables."""
import datetime,json
import pandas as pd
import xgboost
import event_extensions_v04 as d
import core as c

def main():
    models=['CatBoostBinary','CatBoostInterval3','CatBoostInterval7','CatBoostReturn','XGBRankPairwiseAll','XGBRankMAPHessianFixAll']
    specs=[dict(item='ALL',tag=tag,model=model,variant=0) for tag in ['compact_ifs','market_summary'] for model in models]
    path=d.OUT/'pooled_addendum_protocol.json'
    protocol=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),runner_sha256=c.sha(__file__),base_protocol_sha256=c.sha(d.OUT/'frozen_protocol.json'),
        configurations=specs,reason='Test whether sharing scale-free dynamics/return intervals across crops helps with short per-crop histories; keep separate per-crop OOF thresholds',
        reference='Montero-Manso and Hyndman (2021), doi:10.1016/j.ijforecast.2021.03.004; general global/local forecasting rationale, not original-paper reproduction',
        parameters='Same frozen v04 estimators; MAP only min_child_weight=.01 and reg_lambda=1; crop one-hot indicators; no target or sample changes',
        limitations='Separate retrospective addendum after initial v04 inspection; not independent confirmatory evidence')
    if path.exists():assert d.load(path)['runner_sha256']==protocol['runner_sha256']
    else:c.writejson(path,protocol)
    f=pd.read_csv(d.OUT/'features.csv',parse_dates=['경매일자','future_date']);f['commodity']=f.item
    for item in c.ITEMS:f['crop_'+item]=(f.commodity==item).astype(int)
    f['item']='ALL';f=f.sort_values(['경매일자','commodity']).reset_index(drop=True)
    f.to_csv(d.OUT/'pooled_features.csv',index=False)
    bundles=d.load(d.OUT/'feature_groups.json');c.OUT=d.OUT;c.predict=d.predict
    original=xgboost.XGBRanker
    def ranker(**kwargs):
        if kwargs['objective']=='rank:map':kwargs={**kwargs,'min_child_weight':.01,'reg_lambda':1.}
        return original(**kwargs)
    xgboost.XGBRanker=ranker;rows=[];per_crop=[]
    for spec in specs:
        d.CURRENT.clear();d.CURRENT.update(spec)
        cols=list(dict.fromkeys(sum([bundles[item][spec['tag']] for item in c.ITEMS],[])))+['crop_'+item for item in c.ITEMS]
        row=c.experiment(f,cols,spec['model'],spec['tag'],scope='v04_cross_crop');rows.append(row)
        identity={k:row[k] for k in ['tag','model','variant','item','h','tau','scope','ifs_input_sha256']}
        artifact=d.key(identity);folder=d.OUT/'experiments_v2'/artifact
        oof=pd.read_csv(folder/'oof.csv',float_precision='round_trip');test=pd.read_csv(folder/'test.csv',float_precision='round_trip')
        for item in c.ITEMS:
            a=oof[oof.commodity==item];b=test[test.commodity==item].copy();threshold=c.threshold(a.spike_label,a.score)
            b['threshold']=threshold;b['predicted']=(b.score>=threshold).astype(int);b.to_csv(folder/f'test_{item}.csv',index=False)
            per_crop.append(dict(item=item,model='Shared_'+spec['model'],base_model=spec['model'],tag=spec['tag'],variant=0,scope='v04_cross_crop',round='v04_shared',
                artifact=artifact,threshold=threshold,oof_n=len(a),oof_ap=c.metrics(a.spike_label,a.score,threshold)['average_precision'],**c.metrics(b.spike_label,b.score,threshold)))
        pd.DataFrame(rows).to_csv(d.OUT/'pooled_metrics.csv',index=False);pd.DataFrame(per_crop).to_csv(d.OUT/'pooled_per_crop_metrics.csv',index=False)
    c.writejson(d.OUT/'pooled_manifest.json',dict(configurations=len(rows),per_crop_evaluations=len(per_crop),features_sha256=c.sha(d.OUT/'pooled_features.csv')))
    print('SHARED COMPLETE',len(rows),'configurations',len(per_crop),'per-crop evaluations',flush=True)

if __name__=='__main__':main()
