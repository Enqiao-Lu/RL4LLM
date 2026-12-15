import argparse
import collections
import json
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from tree_run import BASE, MAX_NEW, PROMPTS, PER_RANK, dataset, fork_indices, attach_rewards, policy_before, update_dir, atomic_status

def rank_worker(step,rank):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import torch
    from score_eval import math_score
    output=update_dir(step)
    out=output / f"rollout-r{rank}.npz"
    info=output / f"rollout-r{rank}.json"
    from interim_math500_v1 import due, generate_loaded, metric_path
    checking = due(step-1) and not metric_path(step-1).exists()
    cached = out.exists() and info.exists()
    if cached:
        with np.load(out,allow_pickle=False) as z:
            assert z['offsets'].size==PER_RANK+1 and int(z['step'])==step
        if not checking:
            return
    rows,order=dataset()
    selected=order[(step-1)*PROMPTS:step*PROMPTS][rank::4]
    assert len(selected)==4
    budget=float(os.environ['GPU_MEMORY_LIMIT_GIB'])*1024**3
    assert torch.cuda.device_count()==1
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1,budget/total),0)
    seed0=42+100000*step+1000*rank
    tok=AutoTokenizer.from_pretrained(str(BASE),local_files_only=True)
    prompt_ids=[tok.apply_chat_template([{'role':'user','content':rows[i]['text']}],add_generation_prompt=True,tokenize=True) for i in selected]
    assert max(map(len,prompt_ids))+MAX_NEW<=24576
    eos=list({tok.eos_token_id,tok.convert_tokens_to_ids('<|im_end|>')})
    llm=LLM(model=str(policy_before(step)),tokenizer=str(BASE),dtype='bfloat16',
            tensor_parallel_size=1,gpu_memory_utilization=min(.78,(budget-4*1024**3)/total),
            max_model_len=24576,max_num_seqs=int(os.environ.get("TREERL_ROLLOUT_MAX_SEQS", "96")),max_num_batched_tokens=8192,
            enable_prefix_caching=True,enforce_eager=True,seed=seed0,disable_log_stats=True,
            logprobs_mode='raw_logprobs')
    if checking:
        generate_loaded(step-1,rank,llm,tok,eos)
    if cached:
        return
    def params(limit,seed,with_probs):
        return SamplingParams(temperature=1.2,top_p=.95,top_k=-1,seed=seed,max_tokens=limit,n=1,
                              stop_token_ids=eos,logprobs=0 if with_probs else None)
    @lru_cache(32768)
    def word(token):
        return tok.decode([token],skip_special_tokens=False)
    seeds=llm.generate([{'prompt_token_ids':p} for p in prompt_ids for _ in range(6)],
                       [params(MAX_NEW,seed0+i,True) for i in range(24)],use_tqdm=False)
    assert len(seeds)==24
    trunks=[]; locations=[]; paths=[]; answers=[]; status=collections.Counter()
    for i,item in enumerate(seeds):
        a=item.outputs[0]; ids=list(a.token_ids)
        logps=[by_id[t].logprob for by_id,t in zip(a.logprobs,ids)]
        trunk=ids; trunks.append(trunk)
        for pos in fork_indices(ids,logps,word):
            for _ in range(2):
                locations.append((i,pos))
                paths.append({'prompt_token_ids':prompt_ids[i//6]+ids[:pos]})
        answers.append(tok.decode(ids,skip_special_tokens=True))
        status['seed_'+str(a.finish_reason)]+=1
    responses=llm.generate(paths,[params(MAX_NEW-p,seed0+100+j,False) for j,(i,p) in enumerate(locations)],use_tqdm=False)
    assert len(responses)==96
    branches=[[] for _ in trunks]
    judge_counts=collections.Counter()
    def grade(text, row):
        ok,reason=math_score(text,rows[selected[row]]['label'])
        judge_counts[reason]+=1
        return int(ok)
    for (i,pos),item in zip(locations,responses):
        a=item.outputs[0]; tail=list(a.token_ids)
        assert tail and len(tail)+pos<=MAX_NEW
        verdict=grade(tok.decode(trunks[i][:pos]+tail,skip_special_tokens=True),i//6)
        branches[i].append((pos,tail,verdict)); status['branch_'+str(a.finish_reason)]+=1
    samples=[]; rates=[]
    for j in range(4):
        trees=[(trunks[i],grade(answers[i],j),branches[i]) for i in range(j*6,j*6+6)]
        block,rate=attach_rewards(trees)
        samples.extend(block); rates.append(rate)
    assert len(samples)==PER_RANK
    offsets=np.cumsum([0]+[len(x[0]) for x in samples],dtype=np.int64)
    p_offsets=np.cumsum([0]+list(map(len,prompt_ids)),dtype=np.int64)
    with tempfile.NamedTemporaryFile('wb',dir=output,delete=False) as f:
        np.savez_compressed(f,step=step,rank=rank,offsets=offsets,p_offsets=p_offsets,
            prompts=np.concatenate([np.asarray(p,dtype=np.int32) for p in prompt_ids]),
            tokens=np.concatenate([np.asarray(x[0],dtype=np.int32) for x in samples]),
            advantages=np.concatenate([np.asarray(x[1],dtype=np.float32) for x in samples]),
            correct=np.array([x[2] for x in samples],dtype=np.uint8),source_indices=selected)
        f.flush();os.fsync(f.fileno()); tmp=f.name
    os.replace(tmp,out)
    report=dict(step=step,rank=rank,source_ids=[rows[i]['_id'] for i in selected],source_indices=selected,
                root_values=rates,judge_reasons=dict(judge_counts),finish_reasons=dict(status),
                samples=len(samples),action_tokens=int(offsets[-1]),sampled_tokens=sum(map(len,trunks))+sum(len(tail) for bb in branches for _,tail,_ in bb))
    atomic_status(info,report)
    print('TREE_ROLLOUT_READY',json.dumps(report),flush=True)

def main():
    import subprocess
    ap=argparse.ArgumentParser()
    ap.add_argument('step',type=int); ap.add_argument('--rank',type=int)
    a=ap.parse_args()
    if a.rank is not None:
        rank_worker(a.step,a.rank)
        return
    out=update_dir(a.step);out.mkdir(exist_ok=True,parents=True)
    cards=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert cards==['0','1','2','3']
    procs=[]
    for rank,card in enumerate(cards):
        env={**os.environ,'CUDA_VISIBLE_DEVICES':card,'VLLM_WORKER_MULTIPROC_METHOD':'spawn',
             'VLLM_NO_USAGE_STATS':'1','DO_NOT_TRACK':'1','HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'3',
             'XDG_CACHE_HOME':str(out.parent.parent/'cache'/f'r{rank}'),'TOKENIZERS_PARALLELISM':'false'}
        procs.append(subprocess.Popen([sys.executable,__file__,str(a.step),'--rank',str(rank)],env=env))
    codes=[p.wait() for p in procs]
    if any(codes):raise RuntimeError(f'rollout ranks returned {codes}')
if __name__=='__main__':main()
