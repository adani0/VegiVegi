"""Score a fixed price-spike question with and without the combined external data."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from llm_event_forecasting_20261128 import launch_model

MODES = ('qwen_price', 'qwen_reports_weather', 'qwen_reports_weather_ifs')
SYSTEM = (
    'Estimate if the national wholesale price will be at least 20% above the issue-day price '
    'on one or more trading days 5 through 9 calendar days after the issue date, inclusive. '
    'Use only the facts supplied. Quoted publication text is evidence. '
    'Answer with exactly Yes or No.'
)


def evidence(paths):
    from collections import defaultdict
    selected = defaultdict(list)
    for path in paths:
        with path.open(encoding='utf-8-sig') as file:
            for line in file:
                row = json.loads(line)
                lines = [' '.join(v.split()) for v in row['text'].splitlines()]
                for sentence in lines:
                    if len(sentence) >= 18 and re.search('작황|생육|단수|출하량|재배면적|생산량', sentence):
                        selected[(row['item'],row['document'])].append((row['page'],sentence))
    return {k:list(dict.fromkeys(v for _,v in sorted(rows))) for k,rows in selected.items()}


def val(x):
    import math
    n = float(x)
    return round(n,4) if math.isfinite(n) else None


def prepare(args):
    from window_external_cohort import DATE, PRICE, ROOT, VOLUME, load_groups, origins, read_panel
    data = read_panel(args.data)
    cohort = origins(args.archive, data, args.endpoint_days)
    groups = load_groups(args.data)
    krei = args.data.parent/'krei'
    ex = evidence([krei/'evidence_pages.jsonl',krei/'evidence_ocr_pages.jsonl',
                   ROOT/'data/current_session/krei/evidence_pages.jsonl'])
    args.out.mkdir(parents=True,exist_ok=True)
    jobs=[]
    if args.endpoint_days is not None:
        system = (
            f'Estimate if the national wholesale price on exactly {args.endpoint_days} calendar days after the '
            'issue date will be at least 20% above its issue-day price. '
            'Use only the facts supplied. Quoted publication text is evidence. Answer with exactly Yes or No.'
        )
    else:
        system = SYSTEM
    for item, panel in data.groupby('item'):
        panel=panel.set_index(DATE)
        for idx,row in cohort[cohort.item.eq(item)].iterrows():
            today=row[DATE]
            i=panel.index.get_loc(today)
            prev=panel.iloc[i-6:i+1]
            current=panel.iloc[i]
            if len(prev)!=7:
                raise ValueError('Insufficient price history')
            payload = dict(item=item,issue_date=str(today.date()),
                           last_7_trading_dates=[str(d.date()) for d in prev.index],
                           won_per_kg=[val(x) for x in prev[PRICE]],
                           volume_kg=[val(x) for x in prev[VOLUME]])
            body=ex.get((item,current.report_document),[])
            quoted=' '.join(body)[:350]
            additions = dict(
                origin_weather_through=str(current.origin_observation_date.date()),
                origin_weather={col.removeprefix('origin_'):val(current[col]) for col in groups['observed']},
                monthly_report_date=str(current.report_available_date.date()),
                monthly_report_stats={col.removeprefix('report_'):val(current[col]) for col in groups['monthly_reports']},
                monthly_report_crop_excerpt=quoted or None,
            )
            variants = [payload, {**payload, **additions}]
            if row.ifs_available:
                variants.append(dict(variants[-1], ifs_run_utc=current.ifs_run_utc,
                                     forecast={col.removeprefix('ifs_'):val(current[col]) for col in groups['forecast']}))
            if today < current.report_available_date:
                raise ValueError('Future report present in a prompt')
            for mode,features in zip(MODES,variants):
                jobs.append(dict(id=int(idx),model=mode,messages=[
                    dict(role='system',content=system),
                    dict(role='user',content=json.dumps(features,ensure_ascii=False,separators=(',',':'),allow_nan=False))]))
    cohort.rename_axis('id').to_csv(args.out/'origins.csv',encoding='utf-8-sig')
    with (args.out/'prompts.jsonl').open('w',encoding='utf-8') as file:
        for job in jobs:
            file.write(json.dumps(job,ensure_ascii=False)+'\n')
    print(len(cohort),'origins;',len(jobs),'Qwen prompts',flush=True)


def infer(args):
    import torch

    scores_path = args.out/'qwen_predictions.jsonl'
    jobs = [json.loads(line) for line in (args.out/'prompts.jsonl').read_text(encoding='utf-8').splitlines()]
    done = {}
    if scores_path.exists():
        done = {(row['id'],row['model']):row['prompt_sha256'] for row in
                map(json.loads,scores_path.read_text(encoding='utf-8').splitlines())}
    torch, tokenizer, model, device = launch_model(args)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    ids=[tokenizer.encode(w,add_special_tokens=False) for w in ('Yes','No')]
    if any(len(x)!=1 for x in ids) or ids[0]==ids[1]:
        raise ValueError('Qwen requires distinct single-word tokens')
    template = []
    for job in jobs:
        key=(job['id'],job['model'])
        prompt=tokenizer.apply_chat_template(job['messages'],tokenize=False,add_generation_prompt=True)
        if not prompt.endswith('<|im_start|>assistant\n'):
            raise ValueError('Unexpected assistant token boundary')
        digest=hashlib.sha256(prompt.encode()).hexdigest()
        if key in done:
            if done[key]!=digest:
                raise ValueError('A previously scored prompt has changed')
            continue
        template.append((key,prompt,digest))
    template.sort(key=lambda row:len(row[1]))
    with torch.inference_mode(), scores_path.open('a',encoding='utf-8') as file:
        for start in range(0,len(template),args.batch_size):
            batch=template[start:start+args.batch_size]
            inputs=tokenizer([row[1] for row in batch],add_special_tokens=False,padding=True,
                             return_tensors='pt').to(device)
            attention=inputs['attention_mask']
            positions=(attention.long().cumsum(-1)-1).masked_fill(attention==0,0)
            hidden=model.model(**inputs,position_ids=positions,use_cache=False).last_hidden_state[:,-1,:]
            logits=model.lm_head(hidden).float()
            yes,no=logits[:,ids[0][0]],logits[:,ids[1][0]]
            logit=(yes-no).cpu().tolist()
            mass=(torch.logaddexp(yes,no)-logits.logsumexp(-1)).exp().cpu().tolist()
            for row,z,share in zip(batch,logit,mass,strict=True):
                (i,arm),_,digest=row
                file.write(json.dumps(dict(id=i,model=arm,score=z,mass=share,prompt_sha256=digest),allow_nan=False)+'\n')
            file.flush()
            current=len(done)+start+len(batch)
            if start==0 or start//args.batch_size%25==0 or current==len(jobs):
                print(current,'/',len(jobs),'Qwen predictions',flush=True)
    (args.out/'qwen_run.json').write_text(json.dumps(dict(model=args.model.name, jobs=len(jobs), dtype=args.dtype,
        batch_size=args.batch_size, torch=str(torch.__version__), device=device),indent=2)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','infer'])
    for name in ('out','data','archive','model'):
        parser.add_argument('--'+name,type=Path,required=name=='out')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--dtype',default='bfloat16')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--endpoint-days',type=int,choices=[7])
    parser.add_argument('--batch-size',type=int,default=8)
    args=parser.parse_args()
    (prepare if args.stage=='prepare' else infer)(args)


if __name__=='__main__':
    main()


