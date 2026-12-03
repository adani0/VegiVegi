"""Update Qwen's final attention adapters with past-only binary supervision."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen_levy_grpo import attach_adapters

SEED=20261203
QUARTERS=[f'{year}-{month:02d}-01' for year in range(2021,2027) for month in (1,4,7,10)]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_examples(path, tokenizer):
    raw=path.read_bytes()
    jobs=[json.loads(line) for line in raw.decode('utf-8').splitlines()]
    texts=[tokenizer.apply_chat_template(job['messages'],tokenize=False,add_generation_prompt=True) for job in jobs]
    ids=tokenizer(texts,add_special_tokens=False)['input_ids']
    assert all(len(seq)>0 for seq in ids)
    for row,seq in zip(jobs,ids,strict=True):
        row['tokens']=seq
        row['prompt_sha256']=digest(json.dumps(seq).encode())
    return jobs,digest(raw),max(map(len,ids))


def score_batch(batch, model, tokenizer, head, padded_length):
    tokens=tokenizer.pad({'input_ids':[row['tokens'] for row in batch]},padding='max_length',
                         max_length=padded_length,return_tensors='pt').to('cuda')
    attention=tokens['attention_mask']
    pos=(attention.long().cumsum(-1)-1).masked_fill(attention==0,0)
    hidden=model.model(**tokens,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
    logits=F.linear(hidden,head).float()
    return logits[:,0]-logits[:,1]


def train_round(model, tokenizer, head, optimizer, train, padded_length, batch_size, epochs, seed, weight, quarter):
    model.train()
    rng=random.Random(seed)
    updates=0
    losses=[]
    for epoch in range(epochs):
        indices=list(range(len(train)))
        rng.shuffle(indices)
        batches=[indices[i:i+batch_size] for i in range(0,len(indices),batch_size)]
        running=0.0
        for step,indices in enumerate(batches):
            batch=[train[i] for i in indices]
            label=torch.tensor([row['label'] for row in batch],device='cuda',dtype=torch.float32)
            logits=score_batch(batch,model,tokenizer,head,padded_length)
            loss=F.binary_cross_entropy_with_logits(logits,label,pos_weight=weight)
            group_length=min(2,len(batches)-(step//2)*2)
            (loss/group_length).backward()
            running+=float(loss.detach())
            if (step+1)%2==0 or step+1==len(batches):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates+=1
            if quarter=='2021-01-01' and (step+1)%32==0:
                print(quarter,'epoch',epoch+1,'batch',step+1,'/',len(batches),flush=True)
        losses.append(running/len(batches))
    return updates,losses


def infer_round(model,tokenizer,head,query,padded_length,batch_size,quarter,last_target):
    model.eval()
    output=[]
    with torch.inference_mode():
        for start in range(0,len(query),batch_size):
            batch=query[start:start+batch_size]
            scores=score_batch(batch,model,tokenizer,head,padded_length).cpu().tolist()
            assert all(torch.isfinite(torch.tensor(scores)))
            for row,score in zip(batch,scores,strict=True):
                output.append(dict(id=row['id'],quarter=quarter,last_trained_target=last_target,
                                   trained_score=score,prompt_sha256=row['prompt_sha256']))
    return output


def temporary_jsonl(path, rows):
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(path)


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this configuration')
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    tokenizer.padding_side='left'
    jobs,example_sha,width=load_examples(args.out/'examples.jsonl',tokenizer)
    padded_length=(width+15)//16*16
    assert padded_length<=576
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.bfloat16,
                                             attn_implementation='sdpa').to('cuda')
    adapters=attach_adapters(torch,model,rank=8,layers=2)
    params={name:value for name,value in model.named_parameters() if value.requires_grad}
    assert len(adapters)==4 and len(params)==8
    optimizer=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=.01)
    yes_no=[tokenizer.encode(token,add_special_tokens=False) for token in ('Yes','No')]
    assert all(len(token)==1 for token in yes_no) and yes_no[0]!=yes_no[1]
    head=model.lm_head.weight.detach()[[yes_no[0][0],yes_no[1][0]]].contiguous()
    initial=[row for row in jobs if row['resolved']<QUARTERS[0]]
    positives=sum(row['label'] for row in initial)
    pos_weight=(len(initial)-positives)/positives
    weight=torch.tensor(pos_weight,device='cuda')
    config=dict(model=args.model.name,seed=SEED,rank=8,adapted_layers=2,train_batch_size=args.train_batch_size,
                eval_batch_size=args.eval_batch_size,padded_length=padded_length,trainable_parameters=sum(p.numel() for p in params.values()),
                initial_training=len(initial),initial_positives=positives,positive_weight=pos_weight,
                qwen_dtype='bfloat16',torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                dataset_sha256=example_sha)
    config_path=args.out/'training_config.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf8'))!=config:
        raise ValueError('The checkpoint configuration differs from the requested experiment')
    config_path.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf8')
    checkpoint=args.out/'checkpoint.pt'
    completed=[]
    all_predictions=[]
    next_index=0
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        with torch.no_grad():
            for name,param in params.items():
                param.copy_(saved['weights'][name])
        optimizer.load_state_dict(saved['optimizer'])
        completed=saved['training_log']
        all_predictions=saved['predictions']
        next_index=len(completed)
    print('trainable parameters:',config['trainable_parameters'],'initial rows:',len(initial),
          'fixed padding:',padded_length,'completed quarters:',next_index,flush=True)
    for index,quarter in enumerate(QUARTERS):
        if index<next_index:
            continue
        start=time.monotonic()
        previous=QUARTERS[index-1] if index else None
        upcoming=QUARTERS[index+1] if index+1<len(QUARTERS) else '2027-01-01'
        available=[row for row in jobs if row['resolved']<quarter]
        fresh=[row for row in available if previous is None or row['resolved']>=previous]
        historical=[row for row in available if previous is not None and row['resolved']<previous]
        replay=random.Random(SEED+index).sample(historical,min(len(historical),len(fresh)))
        batch=fresh+replay
        assert batch and all(row['resolved']<quarter for row in batch)
        epochs=2 if previous is None else 1
        query=[row for row in jobs if row['observed'] and quarter<=row['origin']<upcoming]
        assert min(row['origin'] for row in query)>=quarter
        last_target=max(row['resolved'] for row in batch)
        torch.cuda.empty_cache()
        updates,losses=train_round(model,tokenizer,head,optimizer,batch,padded_length,args.train_batch_size,epochs,SEED+index,weight,quarter)
        torch.cuda.empty_cache()
        predictions=infer_round(model,tokenizer,head,query,padded_length,args.eval_batch_size,quarter,last_target)
        all_predictions.extend(predictions)
        record=dict(quarter=quarter,training_days=len(batch),new_days=len(fresh),replay_days=len(replay),
                    training_positive=sum(row['label'] for row in batch),available_days=len(available),
                    epochs=epochs,updates=updates,last_trained_target=last_target,eval_days=len(query),
                    losses=losses,wall_seconds=round(time.monotonic()-start,2))
        completed.append(record)
        snapshot={name:param.detach().cpu() for name,param in params.items()}
        assert all(torch.isfinite(param).all() for param in snapshot.values())
        assert any(param.abs().max().item()>0 for name,param in snapshot.items() if name.endswith('.up'))
        temp=checkpoint.with_suffix('.tmp')
        torch.save(dict(weights=snapshot,optimizer=optimizer.state_dict(),training_log=completed,predictions=all_predictions),temp)
        temp.replace(checkpoint)
        temporary_jsonl(args.out/'trained_predictions.jsonl',all_predictions)
        temporary_jsonl(args.out/'fit_trace.jsonl',completed)
        print(quarter,'new',len(fresh),'replay',len(replay),'evaluated',len(query),
              'updates',updates,'last loss',round(losses[-1],4),'seconds',record['wall_seconds'],flush=True)
    assert len(completed)==len(QUARTERS)
    assert len({row['id'] for row in all_predictions})==len(all_predictions)
    torch.save({name:param.detach().cpu() for name,param in params.items()},args.out/'adapter.pt')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--train-batch-size',type=int,default=12)
    parser.add_argument('--eval-batch-size',type=int,default=32)
    main(parser.parse_args())
