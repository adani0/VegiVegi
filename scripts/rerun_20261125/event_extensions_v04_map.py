"""Separate MAP addendum after confirming zero training splits in first run.

Keep all original runs. Fix minimum Hessian and regularization before any of
these new fits, rather than silently replacing the original MAP configurations.
"""
import datetime,json
import pandas as pd
import joblib
import xgboost
import event_extensions_v04 as d
import core as c

def main():
    diagnostics=[]
    for p in (d.OUT/'fits').glob('*/record.json'):
        r=d.load(p);name=r['config']['model']
        if name not in ['XGBRankMAPAll','XGBRankMAPQuarter']:continue
        est=joblib.load(p.parent/'model.joblib')['estimator']
        trees=est.get_booster().trees_to_dataframe()
        diagnostics.append(dict(fit=p.parent.name,config=r['config'],train_n=r['train_n'],non_leaf_splits=int((trees.Feature!='Leaf').sum())))
    assert len(diagnostics)==144 and all(x['non_leaf_splits']==0 for x in diagnostics)
    specs=[dict(item=item,tag=tag,model=name,variant=0) for item in c.ITEMS for tag in ['compact_ifs','market_summary','market_panel'] for name in ['XGBRankMAPHessianFixAll','XGBRankMAPHessianFixQuarter']]
    protocol=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),runner_sha256=c.sha(__file__),base_protocol_sha256=c.sha(d.OUT/'frozen_protocol.json'),
        reason='Training inspection: all 144 original MAP fit models had zero splits; default minimum Hessian inherited from classifier is too restrictive for AP-scaled gradients',
        parameters=dict(min_child_weight=.01,reg_lambda=1.),planned_configurations=specs,
        rules='Original 24 MAP configurations remain unchanged. Freeze this 24-configuration addendum before fits. All are retrospective, not fresh holdout evidence.')
    path=d.OUT/'map_addendum_protocol.json'
    if path.exists():assert d.load(path)['runner_sha256']==protocol['runner_sha256']
    else:c.writejson(path,protocol)
    c.writejson(d.OUT/'map_training_diagnostics.json',diagnostics)
    original=xgboost.XGBRanker
    def constructor(**kwargs):
        assert kwargs['objective']=='rank:map'
        return original(**{**kwargs,'min_child_weight':.01,'reg_lambda':1.})
    xgboost.XGBRanker=constructor
    d.specs=lambda:specs
    d.run('map_addendum')

if __name__=='__main__':main()
