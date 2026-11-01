"""Separate robustness probe: unchanged prompts under repeated batch layouts."""
from pathlib import Path
import json,hashlib
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
from run_local_event_forecasting_llm import MODEL,prompt,parse
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'model_results/audit_fixed_data_oof'

def main():
    tasks=json.loads((OUT/'llm_tasks.json').read_text(encoding='utf-8'))
    ids=['test_0_147','test_1_0','test_1_7','test_1_28','test_1_112','test_2_7','test_2_14','test_2_28','test_2_35','test_3_98','test_0_0','test_3_0']
    selected=[next(t for t in tasks if t['task_id']==i) for i in ids]
    set_seed(20261031)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,padding_side='left');tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    rows=[]
    for layout in [1,1,8]:
        replicate=sum(r['batch_size']==layout for r in rows)//len(selected)
        for start in range(0,len(selected),layout):
            batch=selected[start:start+layout]
            texts=[tok.apply_chat_template(prompt(t,'standalone'),tokenize=False,add_generation_prompt=True) for t in batch]
            inputs=tok(texts,return_tensors='pt',padding=True,truncation=False).to('cuda')
            with torch.inference_mode():outputs=model.generate(**inputs,max_new_tokens=32,do_sample=False,pad_token_id=tok.pad_token_id)
            generated=tok.batch_decode(outputs[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
            for task,text,raw in zip(batch,generated,texts):
                rows.append(dict(task_id=task['task_id'],batch_size=layout,replicate=replicate,probability=parse(text),response=text,prompt_sha256=hashlib.sha256(raw.encode()).hexdigest()))
        print('REPRO layout',layout,'replicate',replicate,flush=True)
    (OUT/'llm_batch_reproducibility.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
