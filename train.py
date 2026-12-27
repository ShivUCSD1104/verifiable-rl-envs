"""Optional Apple Silicon reproduction. No downloads or training on import."""
import json
import math
import random
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers

from wallet import ROOT, audit, clean, data, reward

example = json.loads((ROOT / "example.json").read_text())
revision='c000ac2c2057d94be3fa931000c31723aac53282'

model_dir=Path.home()/'.cache/huggingface/hub/models--mlx-community--Qwen3.6-27B-4bit/snapshots'/revision

def prompt(tok,row,demo):
    p=(example if demo else [])+[{'role':'user','content':row['prompt']}]
    return tok.apply_chat_template(p,add_generation_prompt=True,enable_thinking=False,tokenize=False)

def loss(model,x,n,a):
    h=model.language_model.model(x[:,:-1])[:,-n:]
    logits=model.language_model.lm_head(h).astype(mx.float32)/.6
    return a*nn.losses.cross_entropy(logits,x[:,-n:],reduction='mean')

def advantages(values):
    avg=sum(values)/len(values)
    sd=math.sqrt(sum((v-avg)**2 for v in values)/len(values))
    if sd<1e-7: raise RuntimeError('flat group, no update')
    return [(v-avg)/sd for v in values]

ids06=[6,12,39,40,20,25,27,53]

rng=random.Random(606)

order=sum([rng.sample(ids06,8) for _ in range(8)],[])

def save(name,obj):
    with (E/(name+'.json')).open('x') as f:json.dump(obj,f)

def run(arm):
    start=time.monotonic()
    mx.set_cache_limit(1024**3)
    model,tok=load(str(model_dir),trust_remote_code=False)
    model.eval();model.freeze()
    def sample(s,i,seed,training):
        row=data[s][i]
        ids=tok.encode(prompt(tok,row,True),add_special_tokens=False)
        mx.random.seed(seed);tokens=[]
        for t,_ in generate_step(mx.array(ids),model,max_tokens=384,sampler=make_sampler(temp=.6)):
            tokens.append(int(t))
            if t in tok.eos_token_ids:break
        eos=tokens[-1] in tok.eos_token_ids
        text=tok.decode(tokens[:-1] if eos else tokens)
        r=reward(clean(text),row) if eos else 0.
        log=dict(split=s,id=i,seed=seed,n=len(tokens),text=text,eos=eos,reward=r)
        if not training:log['exact']=bool(r==1 and reward(clean(text),audit(s,i))==1)
        return mx.array([ids+tokens]),log
    def evaluate(step):
        for s in data:
            rows=[]
            for i in data[s]:
                rows.extend(sample(s,i,90000+1000*(s=='dev')+i*4+k,False)[1] for k in range(4))
            save(f'{arm}-{step}-{s}',rows)
            print(arm,step,s,sum(x['exact'] for x in rows),round(time.monotonic()-start),flush=True)
    if arm=='base':
        evaluate(0)
        return
    assert arm in ('dense','priority')
    mx.random.seed(44)
    linear_to_lora_layers(model,1,dict(rank=8,dropout=0.,scale=2.,keys=['self_attn.q_proj','self_attn.v_proj','self_attn.o_proj','mlp.down_proj']))
    model.eval()
    params=lambda:dict(tree_flatten(model.trainable_parameters()))
    assert sum(p.size for p in params().values())==458752 and all('lora' in k for k in params())
    mx.eval(model.trainable_parameters())
    mx.save_safetensors(str(E/f'{arm}-0.safetensors'),params())
    opt=optim.AdamW(learning_rate=5e-5,weight_decay=0.)
    vg=nn.value_and_grad(model,loss)
    for j,i in enumerate(order,1):
        begin=time.monotonic()
        batch=[sample('train',i,100000+4*j+k,True) for k in range(4)]
        logs=[y for _,y in batch]
        rs=[y['reward'] for y in logs]
        if arm=='priority' and max(rs)==1:rs=[float(r==1) for r in rs]
        norm=None
        if max(rs)-min(rs)>=1e-7:
            grads=None
            for (x,y),a in zip(batch,advantages(rs)):
                val,g=vg(model,x,y['n'],mx.array(a/4,dtype=mx.float32))
                grads=g if grads is None else tree_map(lambda u,v:u+v,grads,g)
                mx.eval(val,grads)
            grads,norm=optim.clip_grad_norm(grads,1.)
            norm=norm.item()
            assert math.isfinite(norm) and norm>0
            opt.update(model,grads)
            mx.eval(model.trainable_parameters(),opt.state)
        save(f'{arm}-group{j}',dict(rows=logs,scores=rs,norm=norm,seconds=time.monotonic()-begin))
        if j%8==0:print(arm,j,round(time.monotonic()-start),flush=True)
        if j in (32,64):
            mx.save_safetensors(str(E/f'{arm}-{j}.safetensors'),params())
            evaluate(j)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("base", "dense", "priority"):
        raise SystemExit("Usage: python train.py {base,dense,priority}")
    E = ROOT / "runs" / sys.argv[1]
    E.mkdir(parents=True, exist_ok=False)
    run(sys.argv[1])
