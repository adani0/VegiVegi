"""Run local Qwen inference on the frozen complete-weather benchmark prompts."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


def read_results(path):
    if not path.exists():
        return {}
    return {(row['id'],row['kind']):row['prompt_sha256']
            for row in map(json.loads,path.read_text(encoding='utf8').splitlines())}


def infer(args):
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    tokenizer.padding_side='left'
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,torch_dtype=torch.bfloat16,
                                             attn_implementation='sdpa').to('cuda').eval()
    category_words=['Yes','No',*map(str,range(10))]
    encodings=[tokenizer.encode(v,add_special_tokens=False) for v in category_words]
    assert all(len(v)==1 for v in encodings) and len({v[0] for v in encodings})==len(encodings)
    yes,no,*digits=[v[0] for v in encodings]
    eot=tokenizer.convert_tokens_to_ids('<|im_end|>')
    pad=tokenizer.pad_token_id
    if pad is None:
        pad=eot
    generation=GenerationConfig(max_new_tokens=5,do_sample=False,eos_token_id=eot,pad_token_id=pad,use_cache=True)
    path=args.out/'predictions.jsonl'
    done=read_results(path)
    reusable={}
    if args.reuse:
        old_protocol=json.loads((args.reuse/'inference_protocol.json').read_text(encoding='utf8'))
        assert old_protocol['model_snapshot']==args.model.name and old_protocol['padded_tokens']==528
        assert old_protocol['batch_size']==args.batch_size and old_protocol['price_batch_size']==args.price_batch_size
        assert old_protocol['torch']==str(torch.__version__) and old_protocol['dtype']=='bfloat16'
        for row in map(json.loads,(args.reuse/'predictions.jsonl').read_text(encoding='utf8').splitlines()):
            reusable[(row['id'],row['kind'])]=row
    reused=[]
    prompts=[json.loads(line) for line in (args.out/'prompts.jsonl').read_text(encoding='utf8').splitlines()]
    blocks={}
    for job in prompts:
        kind=job['kind']
        if args.kind and kind!=args.kind:
            continue
        ids=tokenizer.apply_chat_template(job['messages'],tokenize=True,add_generation_prompt=True)
        digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        key=job['id'],kind
        if key in done:
            assert done[key]==digest
            continue
        prior=reusable.get(key)
        if prior and prior['prompt_sha256']==digest:
            reused.append(prior)
            continue
        group=job['id'].split('/')[0]
        blocks.setdefault((kind,group),[]).append((job['id'],ids,digest))
    if reused:
        with path.open('a',encoding='utf8') as output:
            for row in reused:
                output.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    newly_scored=sum(len(items) for items in blocks.values())
    print(f'{len(done)} existing, {len(reused)} identical prior prompts reused, {newly_scored} new prompts',flush=True)
    for (kind,horizon),items in sorted(blocks.items(),key=lambda entry:(entry[0][0]!='spike',entry[0][1])):
        items.sort(key=lambda row:len(row[1]))
        size=args.batch_size if kind=='spike' else args.price_batch_size
        start_time=time.monotonic()
        padded_length=528
        if max(len(ids) for _,ids,_ in items)>padded_length:
            raise ValueError('Prompt exceeds the fixed padding length')
        torch.cuda.empty_cache()
        with torch.inference_mode(), path.open('a',encoding='utf8') as output:
            for start in range(0,len(items),size):
                batch=items[start:start+size]
                tokens=tokenizer.pad({'input_ids':[row[1] for row in batch]},padding='max_length',
                                     max_length=padded_length,return_tensors='pt').to('cuda')
                attention=tokens['attention_mask']
                if kind=='spike':
                    positions=(attention.long().cumsum(-1)-1).masked_fill(attention==0,0)
                    features=model.model(**tokens,position_ids=positions,use_cache=False).last_hidden_state[:,-1,:]
                    logits=model.lm_head(features).float()
                    difference=(logits[:,yes]-logits[:,no]).cpu().tolist()
                    mass=(torch.logaddexp(logits[:,yes],logits[:,no])-logits.logsumexp(-1)).exp().cpu().tolist()
                    values=[dict(score=k,mass=m) for k,m in zip(difference,mass,strict=True)]
                else:
                    width=tokens.input_ids.shape[1]
                    def allowed(_, ids):
                        return digits[1:] if len(ids)==width else digits+[eot]
                    sequence=model.generate(**tokens,generation_config=generation,prefix_allowed_tokens_fn=allowed)
                    strings=tokenizer.batch_decode(sequence[:,width:],skip_special_tokens=True)
                    if any(not value.isascii() or not value.isdigit() for value in strings):
                        raise ValueError(f'Invalid numeric forecast in {strings[:5]}')
                    values=[dict(price=int(value)) for value in strings]
                for (key,_,digest),value in zip(batch,values,strict=True):
                    output.write(json.dumps(dict(id=key,kind=kind,prompt_sha256=digest,**value),ensure_ascii=False,allow_nan=False)+'\n')
                output.flush()
                if (start//size+1)%8==0:
                    torch.cuda.empty_cache()
                n=start+len(batch)
                if start==0 or (start//size+1)%8==0 or n==len(items):
                    elapsed=time.monotonic()-start_time
                    print(kind,horizon,n,'/',len(items),f'{elapsed:.1f}s',flush=True)
    params=dict(model_snapshot=args.model.name,batch_size=args.batch_size,price_batch_size=args.price_batch_size,
                torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),dtype='bfloat16',padded_tokens=528,input='local only',reused_identical_prompts=len(reused),newly_scored_prompts=newly_scored,
                prior_output=str(args.reuse) if args.reuse else None)
    (args.out/'inference_protocol.json').write_text(json.dumps(params,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--price-batch-size',type=int,default=96)
    p.add_argument('--kind',choices=['spike','price'])
    p.add_argument('--reuse',type=Path)
    infer(p.parse_args())
