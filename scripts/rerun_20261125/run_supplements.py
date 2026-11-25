from pathlib import Path
import json
import numpy as np,pandas as pd
import core as c

def main():
    f,groups=c.data(True);rows=[];rules=[]
    annual=pd.read_csv(c.ROOT/'model_results/audit_fixed_data_oof/national_joined.csv',parse_dates=['경매일자'])
    for item in c.ITEMS:
        g=f[f.item==item].sort_values('경매일자').copy();new=[]
        for span in [7,14,28]:
            for prefix,source in [('price','가격_원kg'),('volume','거래물량_kg')]:
                col=f'{prefix}_ewm_deviation_{span}';g[col]=g[source]/g[source].ewm(span=span,adjust=False).mean()-1;new.append(col)
        for name in ['LogisticRegression','ExtraTrees','CatBoost','LightGBM']:rows.append(c.experiment(g,groups[item]['ifs']+new,name,'ewm'))
        a=annual[annual.item==item];ac=['area_thousand_ha','production_thousand_t']
        if all(x in a for x in ac):
            g=g.merge(a[['경매일자']+ac],on='경매일자',how='left',validate='one_to_one')
            for name in ['LogisticRegression','ExtraTrees']:rows.append(c.experiment(g,groups[item]['m1_full']+ac,name,'annual_delayed_assumption'))
        test=g[g.spike_label.notna()&(g['경매일자']>='2026-01-01')]
        for name,score,threshold in [('NoAlarm',np.zeros(len(test)),1.),('Past7ReturnRule',test.price_return_7.fillna(0).to_numpy(),.2)]:
            rules.append(dict(item=item,model=name,h=7,tau=.2,threshold=threshold,**c.metrics(test.spike_label,score,threshold)))
        pd.DataFrame(rows).to_csv(c.OUT/'supplement_metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(rules).to_csv(c.OUT/'rule_baselines.csv',index=False,encoding='utf-8-sig')
if __name__=='__main__':main()
