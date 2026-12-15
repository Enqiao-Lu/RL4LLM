"""Evaluate one checkpoint across all six tasks before selecting its next training domain."""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from adaptive_data_v2 import DATA, build, write
from compare_stages import audited, ORDER, PAPER_SFT
from evaluate import ROOT, validate_weights
from run_300_selection_v1 import assert_four_idle, normalize, occupancy

HERE=Path(__file__).resolve().parent
TRAIN=HERE.parent/'treerl-sft-qwen14b-r1/.venv/bin/python'
EVAL=HERE/'.eval-venv/bin/python'
VENDOR=HERE/'adaptive-trl024-r1'
LABEL='adaptive-q14-r1'
TARGET={k:Fraction(str(p))-1 for k,p in zip(ORDER,PAPER_SFT)}


def launch(args,env=None):
    subprocess.run(list(map(str,args)),check=True,cwd=HERE,env=env)


def hardware():
    assert_four_idle()
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    physical={int(i):normalize(u) for i,u in csv.reader(raw.splitlines())}
    actual=[normalize(v) if v.startswith('GPU-') else physical[int(v)] for v in os.environ['CUDA_VISIBLE_DEVICES'].split(',')]
    expected=[physical[i] for i in range(4)]
    assert actual==expected
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0,1,2,3')
    cmd='import json,torch;print(json.dumps([str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())]))'
    seen=json.loads(subprocess.check_output([str(TRAIN),'-c',cmd],text=True).splitlines()[-1])
    assert [normalize(u) for u in seen]==expected
    assert 0<float(os.environ['GPU_MEMORY_LIMIT_GIB'])<=128


def incoming(label):
    report,config=audited(label)
    return dict(label=label,model=config['model'],counts={k:[v['correct'],v['responses']] for k,v in report['benchmarks'].items()},
                scores={k:v['accuracy_pct'] for k,v in report['benchmarks'].items()})


def gaps(record):
    return {k:max(Fraction(0),t-Fraction(100*record['counts'][k][0],record['counts'][k][1])) for k,t in TARGET.items()}


def quality(record):
    values=gaps(record).values()
    return max(values),sum(values)


def choose(parent,history):
    deficits=gaps(parent)
    ranked=sorted((k for k,v in deficits.items() if v>0),key=lambda k:-deficits[k])
    if not ranked: return None
    # Give another lagging subject one round when the same best parent has twice
    # failed to advance on the dominant subject. Ties keep the earlier checkpoint.
    if len(ranked)>1 and len(history)>=2 and all(r['parent']==parent['model'] and r['domain']==ranked[0]
                                                for r in history[-2:]):
        return ranked[1]
    return ranked[0]


def prepare_framework():
    wheel=HERE/'trl-0.24.0-py3-none-any.whl'
    assert hashlib.sha256(wheel.read_bytes()).hexdigest()=='a9145b7d4a4a33778de117bda48530f0cf5b2ac25acc07db80ad04836f490dfc'
    if not VENDOR.is_dir():
        import zipfile
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            candidate=Path(tmp)/'trl-vendor'
            with zipfile.ZipFile(wheel) as f: f.extractall(candidate)
            os.rename(candidate,VENDOR)
    env=train_env()
    launch([TRAIN,'-c',"from trl import GRPOConfig,GRPOTrainer;import trl;assert trl.__version__=='0.24.0';print('GRPO_IMPORT_VERIFIED')"],env)


def train_env():
    return dict(os.environ,PYTHONPATH=str(VENDOR),HF_HUB_OFFLINE='1',HF_HOME=str(DATA/'hf-cache'),
                HF_DATASETS_CACHE=str(DATA/'datasets-cache'),PYTHONNOUSERSITE='1',TOKENIZERS_PARALLELISM='false',
                OMP_NUM_THREADS='3',TORCH_EXTENSIONS_DIR=str(HERE.parent/'treerl-sft-qwen14b-r1/.torch_extensions'))


def evaluate(label,model):
    loc=ROOT/'predictions'/label
    if not (loc/'summary.json').is_file():
        assert_four_idle()
        env=dict(os.environ,TREERL_SELECTION_LABEL=label)
        env.pop('TREERL_TERMINAL_MATH',None)
        launch([EVAL,'selection_evaluate_v1.py','--model','rl','--rl-model-path',model],env)
        launch([EVAL,'score_eval.py',label])
    record=incoming(label)
    assert Path(record['model'])==model
    print('SIX_SCORES',label,json.dumps(record['scores']),flush=True)
    return record


def checkpoints(folder,mode,parent):
    completed=[]
    for marker in folder.glob('attempt-*/checkpoint-*/adaptive-complete.json'):
        ck=marker.parent
        meta=json.loads(marker.read_text())
        assert meta['mode']==mode and meta['parent']==str(parent)
        validate_weights(ck,'rl')
        completed.append((int(meta['step']),str(ck)))
    return sorted(completed)


def train(mode,parent,folder,domain,seed,target,resume=None):
    pool=build(domain)
    folder.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='attempt-',dir=folder))
    assert_four_idle()
    argv=[TRAIN,'-m','torch.distributed.run','--standalone','--nproc-per-node=4','adaptive_train.py',
          mode,'--model',parent,'--pool',pool['path'],'--out',out,'--domain',domain,'--seed',seed,'--boundary',target]
    if resume: argv+=['--resume',resume]
    launch(argv,train_env())
    ck=out/f'checkpoint-{target}'
    assert (ck/'adaptive-complete.json').is_file()
    return ck


def sft():
    base=incoming('sft')
    validate_weights(Path(base['model']),'sft')
    history=[]
    best=base
    index=1
    while True:
        domain=choose(best,history)
        if domain is None:
            write(DATA/'accepted-sft.json',best)
            print('ALL_SIX_SFT_THRESHOLDS_MET',best['model'],flush=True)
            return Path(best['model'])
        folder=DATA/'sft'/f'round-{index:04}'
        folder.mkdir(parents=True,exist_ok=True)
        receipt=folder/'round.json'
        if receipt.is_file():
            row=json.loads(receipt.read_text())
            assert row['parent']==best['model'] and row['domain']==domain
        else:
            status=dict(phase='SFT',round=index,domain=domain,parent=best['model'],scores=best['scores'],updates=16)
            write(DATA/'status.json',status)
            print('SFT_ROUND',json.dumps(status),flush=True)
            done=checkpoints(folder,'sft',best['model'])
            ck=Path(done[-1][1]) if done else train('sft',best['model'],folder,domain,61+index,16)
            row=dict(parent=best['model'],domain=domain,**evaluate(f'{LABEL}-sft-{index:04}',ck))
            write(receipt,row)
        if quality(row)<quality(best): best=row
        history.append(row)
        index+=1


def grpo(anchor):
    prepare_framework()
    folder=DATA/'grpo'
    for target in range(200,2001,200):
        receipt=folder/f'six-{target:04}.json'
        if receipt.is_file():
            saved=json.loads(receipt.read_text())
            assert saved['anchor']==str(anchor) and saved['step']==target
            continue
        completed=checkpoints(folder,'grpo',anchor)
        previous=completed[-1] if completed else (0,None)
        if previous[0]>target: raise RuntimeError('Missing earlier benchmark result')
        write(DATA/'status.json',dict(phase='GRPO',target=target,previous_checkpoint=previous[0],anchor=str(anchor)))
        ck=Path(previous[1]) if previous[0]==target else train('grpo',anchor,folder,'grpo',42,target,previous[1])
        row=evaluate(f'{LABEL}-grpo-{target:04}',ck)
        write(receipt,dict(anchor=str(anchor),step=target,**row))
    write(DATA/'complete.json',dict(anchor=str(anchor),updates=2000,benchmarks=json.loads(receipt.read_text())))
    print('GRPO_2000_SIX_VERIFIED',flush=True)


if __name__=='__main__':
    os.umask(0o077)
    if len(sys.argv)==5 and sys.argv[1]=='inspect':
        print('FOUR_CARD_CHECK',json.dumps(occupancy((int(sys.argv[2]),sys.argv[3],sys.argv[4]))))
    elif sys.argv[1:]==['launch']:
        hardware()
        DATA.mkdir(exist_ok=True)
        os.environ.update(HF_HUB_DISABLE_TELEMETRY='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='3')
        grpo(sft())
    elif sys.argv[1:]==['preflight']:
        DATA.mkdir(exist_ok=True)
        prepare_framework()
        record=incoming('sft')
        print('BASELINE_VERIFIED',record['model'],choose(record,[]),record['scores'])
    else: raise ValueError(sys.argv)
