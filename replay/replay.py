"""저장한 2026년 점수에서 v6의 전체 AP, 경보, 구간, 학습 이력 효과를 재계산한다.
Python 3.9 이상, 표준 라이브러리만 사용. 재학습이나 임곗값 재선택은 하지 않는다.
압축을 푼 뒤 python replay/replay.py 를 실행하면 replay/results에 CSV를 저장한다.
"""
import csv, datetime, gzip, itertools, math, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parent / 'model_results'
OUT = HERE / 'results'
DIM = ['run','route','model','period','input']
def require(ok, info):
    if not ok:
        raise ValueError(info)

def load(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save(name, data):
    OUT.mkdir(exist_ok=True)
    with (OUT/name).open('w', encoding='utf-8-sig',newline='') as f:
        out = csv.DictWriter(f,fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)

def pooled_ap(rows):
    # 같은 점수의 관측을 한 그룹으로 계산한다.
    tp = n = 0
    numerator = 0.0
    for score, group in itertools.groupby(sorted(rows,key=lambda r:-r['s']),key=lambda r:r['s']):
        labels = [r['positive'] for r in group]
        gained = sum(labels)
        tp += gained
        n += len(labels)
        numerator += (tp/n)*gained
    return numerator / tp

def count(rows):
    tp = sum(r['positive'] for r in rows)
    episodes = {(r['crop'],r['episode']) for r in rows if r['positive']}
    return {'alerts':len(rows), 'tp':tp, 'fp':len(rows)-tp, 'fn':126-tp,
            'f1':2*tp/(126+len(rows)), 'detected_episodes':len(episodes)}

def evaluate(key,rows,thresholds):
    require(len(rows)==1099 and sum(r['positive'] for r in rows)==126, key)
    require(count(rows)['detected_episodes']==54,key)
    cuts=thresholds[key]
    require(sum(int(t['validation_n']) for t in cuts.values())==1191, key)
    require(sum(int(t['validation_negative']) for t in cuts.values())==1058, key)
    top=[]
    for crop,t in cuts.items():
        require(int(t['validation_false_alarms'])*10<=int(t['validation_negative']),key)
        group=[r for r in rows if r['crop']==crop]
        quota=int(t['validation_n'])//10
        require(quota==29, crop)
        top.extend(sorted(group,key=lambda r:(-r['s'],r['date']))[:quota])
        for r in group:
            require((r['s']>float(t['threshold']))==r['sent'],(key,crop,r['date']))
    require(len(top)==116,key)
    base=count([r for r in rows if r['sent']])
    return dict(zip(DIM,key), ap=pooled_ap(rows), **base,
                **{'top116_'+k:v for k,v in count(top).items()})

def check_against_tables(allmetrics):
    def chk(row,ref,fields,suffix='',prefix=''):
        for k in fields:
            require(abs(float(row[prefix+k])-float(ref[k+suffix]))<1e-8,(row['model'],row['route'],row['period'],row['input'],k,row[prefix+k],ref[k+suffix]))
    cols=['tp','fp','alerts','f1','detected_episodes']
    m=load(REF/'four_crop_exact7_factorial_direct_v01/matched_metrics_overall.csv')
    require(len(m)==56, 'matched_metrics_overall.csv')
    for t in m:
        for r in ('price','direct'):
            chk(allmetrics['first',r,t['model'],t['period'],t['arm']],t,['ap']+cols,'_'+r)
    seeds=[t for t in load(REF/'four_crop_exact7_neuralprophet_seeds_v01/metrics_all.csv') if t['item']=='전체']
    require(len(seeds)==20, 'seeds')
    for t in seeds:
        chk(allmetrics[t['seed'],t['route'],t['model'],t['period'],t['arm']],t,['ap']+cols)
    matched=[t for t in load(REF/'four_crop_exact7_matched_alert_budget_v01/matched_budget_pairs.csv') if t['item']=='전체' and t['rate_pct']=='10']
    require(len(matched)==56, 'top 116')
    for t in matched:
        for p in ('short','long'):
            chk(allmetrics['first',t['route'],t['model'],p,t['arm']],t,cols,'_'+p,'top116_')

def main():
    th={}
    for t in load(HERE/'thresholds.csv'):
        th.setdefault(tuple(t[k] for k in DIM),{})[t['item']]=t
    metrics={}
    common=None
    with gzip.open(HERE/'scores.csv.gz',mode='rt',encoding='utf8',newline='') as f:
        for key,group in itertools.groupby(csv.DictReader(f),key=lambda r:tuple(r[k] for k in DIM)):
            rows=list(group)
            signature={}
            for r in rows:
                y=int(float(r['y']))
                score=float(r['score'])
                require(math.isfinite(score) and y in (0,1),key)
                delta=datetime.date.fromisoformat(r['target_date']) - datetime.date.fromisoformat(r['date'])
                require(delta.days==7 and r['date'].startswith('2026-'),key)
                require((float(r['target_price'])>=1.2*float(r['origin_price']))==bool(y),key)
                r.update(positive=y,s=score,sent=r['alert'].lower() in ('1','true','1.0'))
                signature[r['crop'],r['date']]=(y,r['episode'])
            if common is None:
                common=signature
            require(len(signature)==1099 and common==signature and key not in metrics,key)
            metrics[key]=evaluate(key,rows,th)
    require(len(metrics)==132,'expected 112 initial + 20 seed records')
    check_against_tables(metrics)
    pairs=[]
    summary=[]
    for route in ('price','direct'):
        for (run,r,m,p,a),short in metrics.items():
            if (run,r,p)!=('first',route,'short'):
                continue
            long=metrics[run,r,m,'long',a]
            pairs.append(dict(route=r,model=m,input=a,**{'delta_'+k:long[k]-short[k] for k in ['ap','f1','tp','fp','detected_episodes','top116_f1','top116_tp','top116_fp','top116_detected_episodes']}))
        selected=[v for v in pairs if v['route']==route]
        improved=[v for v in selected if v['delta_f1']>0]
        summary.append(dict(route=route,pairs=len(selected),f1_up=len(improved),
            tp_up=sum(v['delta_tp']>0 for v in selected),
            tp_up_among_f1_up=sum(v['delta_tp']>0 for v in improved),
            ap_up_among_f1_up=sum(v['delta_ap']>0 for v in improved),
            ap_up=sum(v['delta_ap']>0 for v in selected),
            top116_f1_up=sum(v['delta_top116_f1']>0 for v in selected),
            **{k+'_median':round(statistics.median(v[k] for v in selected),4)
               for k in ('delta_ap','delta_f1','delta_top116_f1')}))
    save('initial_112.csv',[v for v in metrics.values() if v['run']=='first'])
    save('neuralprophet_20.csv',[v for v in metrics.values() if v['run']!='first'])
    save('long_minus_short.csv',pairs)
    save('history_summary.csv',summary)
    for v in summary: print(v)
    print('OK. Same 1,099 observations, 126 spikes and 54 episodes. Verified 112 settings, 20 seed rows and 112 fixed-budget counts.')
if __name__=='__main__':
    main()
