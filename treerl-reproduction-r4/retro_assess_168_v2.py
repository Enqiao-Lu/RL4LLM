"""Retrospective MATH-500 assessment using a frozen model, separate from the stopping rule."""
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import evaluate as ev
import interim_math500_v1 as interim
import run_300_selection_v1 as guard
from retro_snapshot_168_v1 import STEP, TARGET
from tree_run import LIMIT, update_dir

OUT = TARGET/'predictions'
METRIC = TARGET/'retrospective-metric.json'
HERE = Path(__file__).resolve()
read = interim.read

def rank_work(rank):
    import torch
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    from selection_decode_v1 import decode
    assert torch.cuda.device_count()==1
    cap=float(os.environ['GPU_MEMORY_LIMIT_GIB'])*1024**3
    assert cap==128*1024**3
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1,cap/total),0)
    tok=AutoTokenizer.from_pretrained(ev.BASE,local_files_only=True)
    engine=LLM(model=str(TARGET/'policy'),tokenizer=str(ev.BASE),dtype='bfloat16',tensor_parallel_size=1,
               gpu_memory_utilization=min(.78,(cap-4*1024**3)/total),max_model_len=24576,max_num_seqs=96,
               max_num_batched_tokens=8192,enable_prefix_caching=True,enforce_eager=True,
               seed=42+100000*(STEP+1)+1000*rank,disable_log_stats=True,logprobs_mode='raw_logprobs')
    rows=ev.source()
    stops=list({tok.eos_token_id,tok.convert_tokens_to_ids('<|im_end|>')})
    params=SamplingParams(temperature=0,top_p=1,n=1,max_tokens=ev.MAX_NEW,stop_token_ids=stops)
    decode(SimpleNamespace(model=f'retrospective-{STEP}',rank=rank),rows,interim.work(rows)[rank::4],OUT,engine,tok,params)

def grade():
    from score_eval import evaluate_one
    rows=ev.source()
    inputs=[r for f in sorted(OUT.glob('r*-b*.json')) for r in read(f)]
    assert len(inputs)==1500 and {(r['row'],r['rep']) for r in inputs}==set(interim.work(rows))
    assert all(r['id']==rows[r['row']]['id'] and r['benchmark']=='math500' for r in inputs)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
        scores=list(pool.map(evaluate_one,[(r,rows[r['row']]['gold']) for r in inputs],chunksize=8))
    assert all(r['correct'] in (0,1) and r['judge']!='missing_gold' for r in scores)
    interim.stable(TARGET/'scores.json',scores)
    result={'step':STEP,'correct':sum(r['correct'] for r in scores),'responses':1500,'questions':500}
    result['accuracy_pct']=100*result['correct']/result['responses']
    interim.stable(METRIC,result)

def launch():
    assert interim.DECISION.is_file() and (interim.AREA/'final.json').is_file()
    assert read(TARGET/'state.json')['step']==STEP
    ev.validate_weights(TARGET/'policy','rl')
    guard.assert_four_idle()
    uuids={int(i):u for i,u in guard.query('gpu','index,uuid')}
    cards=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    actual=[uuids[int(c)] if c.isdigit() else c for c in cards]
    assert actual==[uuids[i] for i in range(4)]
    env=dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2,3', CUDA_DEVICE_ORDER='PCI_BUS_ID')
    probe="import json,torch; assert torch.cuda.device_count()==4; print(json.dumps([str(torch.cuda.get_device_properties(i).uuid) for i in range(4)]))"
    observed=json.loads(subprocess.check_output([sys.executable,'-c',probe],env=env,text=True).splitlines()[-1])
    assert [guard.normalize(u) for u in observed]==[guard.normalize(u) for u in actual]
    print('RETRO_PHYSICAL_CARDS_VERIFIED',actual,flush=True)
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    if not METRIC.exists():
        children=[]
        for rank in range(4):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),CUDA_DEVICE_ORDER='PCI_BUS_ID',HF_HUB_OFFLINE='1',
                     HF_HUB_DISABLE_TELEMETRY='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',VLLM_NO_USAGE_STATS='1',
                     DO_NOT_TRACK='1',OMP_NUM_THREADS='3',TOKENIZERS_PARALLELISM='false',
                     XDG_CACHE_HOME=str(ev.ROOT/'cache'/f'r{rank}'),PYTHONUNBUFFERED='1')
            children.append(subprocess.Popen([sys.executable,str(HERE),'rank',str(rank)],env=env))
        codes=[c.wait() for c in children]
        if any(codes):raise RuntimeError(f'Retrospective workers exited {codes}')
        grade()
    print('RETRO_MATH500_COMPLETE',json.dumps(read(METRIC)),flush=True)

def trend():
    rows=ev.source()
    plan=set(interim.work(rows))
    ordered=sorted({i for i,_ in plan})
    assert len(ordered)==500
    def by_question(path):
        scores=[r for r in read(path) if r['benchmark']=='math500']
        assert len(scores)==1500 and {(r['row'],r['rep']) for r in scores}==plan
        assert all(r['id']==rows[r['row']]['id'] and r['correct'] in (0,1) for r in scores)
        totals={i:0 for i in ordered}
        for r in scores:totals[r['row']]+=r['correct']
        return np.array([totals[i] for i in ordered],dtype=int)
    current=interim.points()
    tests=[(m['step'],interim.pred(m['step']).parent/'scores.json',m['correct'],'scheduled') for m in current]
    if METRIC.exists():
        tests.append((STEP,TARGET/'scores.json',read(METRIC)['correct'],'retrospective'))
    samples={0:by_question(ev.ROOT/'predictions/sft/scores.json')}
    assert samples[0].sum()==read(ev.ROOT/'predictions/sft/summary.json')['benchmarks']['math500']['correct']
    metrics=[]
    def compare(a,b):
        delta=b-a
        rng=np.random.default_rng(42)
        boot=np.empty(10000)
        for j in range(0,10000,250):
            boot[j:j+250]=delta[rng.integers(0,500,size=(250,500))].mean(axis=1)*100/3
        return dict(delta_pp=float(delta.mean()*100/3),ci95_pp=np.quantile(boot,[.025,.975]).tolist(),
                    improved=int((delta>0).sum()),worse=int((delta<0).sum()),unchanged=int((delta==0).sum()))
    previous=0
    for step,path,expected,mode in sorted(tests):
        arr=by_question(path)
        assert arr.sum()==expected
        samples[step]=arr
        metrics.append(dict(step=step,kind=mode,correct=expected,accuracy_pct=expected/15,
                            relative_to_sft=compare(samples[0],arr),previous=previous,
                            relative_to_previous=compare(samples[previous],arr)))
        previous=step
    completed=max(i for i in range(1,LIMIT+1) if (update_dir(i)/'complete.json').exists())
    # Each online batch uses different prompts. The fractions are descriptive only.
    windows=[]
    for metric in current:
        end=metric['step']
        values=[read(update_dir(i)/'complete.json') for i in range(end-9,end+1)]
        windows.append(dict(begin=end-9,end=end,train_correct_pct=float(np.mean([x['training_correct_fraction'] for x in values])*100),
                            average_kl=float(np.mean([x['kl_to_sft'] for x in values]))))
    final=interim.AREA/'final.json'
    summary=dict(completed=completed,metrics=metrics,training_windows=windows,baseline_correct=int(samples[0].sum()),
                 decision=read(interim.DECISION) if interim.DECISION.is_file() else None,
                 final_six=read(final)['benchmarks_pct'] if final.is_file() else None,
                 retrospective_pending=not METRIC.is_file())
    print('RETRO_TREND',json.dumps(summary),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['launch']:launch()
    elif sys.argv[1:]==['trend']:trend()
    elif len(sys.argv)==3 and sys.argv[1]=='rank':rank_work(int(sys.argv[2]))
    elif len(sys.argv)==5 and sys.argv[1]=='inspect':
        print('FOUR_CARD_CHECK',json.dumps(guard.occupancy((int(sys.argv[2]),sys.argv[3],sys.argv[4]))),flush=True)
    else:raise ValueError('Unexpected arguments')

