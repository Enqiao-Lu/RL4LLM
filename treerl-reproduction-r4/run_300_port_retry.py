import datetime
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from evaluate import ROOT, SFT, BASE, validate_weights
from tree_run import RUN,LIMIT,DATA_SHA,slot,update_dir,atomic_status

HERE=Path(__file__).resolve().parent
EVAL=HERE/'.eval-venv/bin/python'
TRAIN=HERE.parent/'treerl-sft-qwen14b-r1/.venv/bin/python'
def call(py,*args):
    subprocess.run([str(py),*map(str,args)],check=True,cwd=HERE)

BATCH_SIZES = (1, 2, 4, 8, 12, 20, 24)

def rollout_update(step):
    # The rank workers reuse previously committed .npz/.json pairs for this step.
    args = [str(EVAL), 'rollout_tree_batched.py', str(step)]
    parallel = 96
    port_retries = 0
    while True:
        env = dict(os.environ, TREERL_ROLLOUT_MAX_SEQS=str(parallel))
        print('TREE_ROLLOUT_BATCH', step, parallel, flush=True)
        with subprocess.Popen(args, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors='replace') as proc:
            oom = port_busy = False
            for line in proc.stdout:
                print(line, end='', flush=True)
                if 'out of memory' in line.lower() or 'KV cache blocks' in line and 'memory' in line:
                    oom = True
                if 'DistNetworkError' in line and 'EADDRINUSE' in line:
                    port_busy = True
            rc = proc.wait()
        if rc == 0:
            return
        if oom and parallel == 96:
            parallel = 64
        elif port_busy and not oom and port_retries < 2:
            port_retries += 1
            print('TREE_ROLLOUT_PORT_RETRY', step, port_retries, flush=True)
            time.sleep(3 * port_retries)
        else:
            raise subprocess.CalledProcessError(rc, args)


def train_update(step):
    previous = json.loads((update_dir(step-1)/'complete.json').read_text()) if step > 1 else {}
    cap = previous.get('max_micro_batch', BATCH_SIZES[-1])
    batch = previous.get('micro_batch_per_gpu', 4)
    budget = float(os.environ['GPU_MEMORY_LIMIT_GIB'])
    if 'peak_torch_reserved_gib' in previous and previous['peak_torch_reserved_gib'] < 0.84 * budget and batch < cap:
        batch = BATCH_SIZES[BATCH_SIZES.index(batch)+1]
    while True:
        env = dict(os.environ, TREERL_MICRO_BATCH=str(batch), TREERL_BATCH_CAP=str(cap))
        args = [str(TRAIN), '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=4',
                'train_tree_batched.py', str(step)]
        oom = False
        with subprocess.Popen(args, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors='replace') as proc:
            for line in proc.stdout:
                print(line, end='', flush=True)
                if 'OutOfMemoryError:' in line and 'CUDA' in line:
                    oom = True
            rc = proc.wait()
        if rc == 0:
            return
        if not oom or batch == 1 or (update_dir(step)/'complete.json').exists():
            raise subprocess.CalledProcessError(rc, args)
        # Preserve the sampled trajectories and the previous committed optimizer state.
        # A fresh worker group is required after an allocator failure.
        raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
        available = {int(i):int(m) for i,m in (row.split(',') for row in raw.strip().splitlines())}
        if min(available[i] for i in range(4)) < budget*1024:
            print('WAITING_FOR_ASSIGNED_GPU_MEMORY', step, flush=True)
            time.sleep(90)
            while True:
                raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
                free = {int(i):int(m) for i,m in (row.split(',') for row in raw.strip().splitlines())}
                if min(free[i] for i in range(4)) >= budget*1024:
                    break
                time.sleep(90)
        else:
            batch = cap = BATCH_SIZES[BATCH_SIZES.index(batch)-1]
            print('TREE_BATCH_RETRY', step, batch, flush=True)


def compare(final=False):
    call(EVAL,'compare_stages.py',*(['final'] if final else []))

def main():
    os.umask(0o077)
    validate_weights(SFT,'sft')
    compare()
    RUN.mkdir(exist_ok=True)
    config={'tree':[6,2,1,2],'max_updates':300,'prompts_per_update':16,'leaves_per_prompt':30,
            'learning_rate':1.5e-6,'kl_beta':1e-4,'temperature':1.2,'top_p':.95,'max_generated_tokens':8192,
            'reference':str(SFT),'dataset_sha256':DATA_SHA,'seed':42,
            'checkpoint_retention':'two rolling recovery slots; permanent policy and optimizer at 300'}
    if (RUN/'config.json').exists():assert json.loads((RUN/'config.json').read_text())==config
    else:atomic_status(RUN/'config.json',config)
    call(EVAL,'tree_run.py')
    call(TRAIN,'train_tree_batched.py','test')
    for step in range(1,LIMIT+1):
        update=update_dir(step)
        if (update/'complete.json').exists():
            assert json.loads((update/'complete.json').read_text())['step']==step
            continue
        print('TREE_STEP_START',step,datetime.datetime.now(datetime.timezone.utc).isoformat(),flush=True)
        t=time.monotonic()
        rollout_update(step)
        train_update(step)
        if json.loads((update/'complete.json').read_text())['step']!=step:
            raise RuntimeError('Missing optimizer record')
        print('TREE_STEP_ELAPSED_SECONDS',step,round(time.monotonic()-t,1),flush=True)
    ck=slot(LIMIT)
    validate_weights(ck/'policy','rl')
    assert all(json.loads((update_dir(step)/'complete.json').read_text())['step']==step for step in range(1,LIMIT+1))
    assert json.loads((ck/'state.json').read_text())['step']==LIMIT
    print('TREE_RL_TRAINING_FINISHED',LIMIT,flush=True)
    call(EVAL,'evaluate.py','--model','rl','--rl-model-path',ck/'policy')
    call(EVAL,'score_eval.py','rl')
    compare(final=True)
    print('TREE_RL_FINAL_EVALUATION_FINISHED',LIMIT,flush=True)
    call(EVAL,'score_unseen.py','final')
    print('TREE_RL_ALL_COMPARISONS_DONE',LIMIT,flush=True)
if __name__=='__main__':
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',
                      PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',
                      TORCH_EXTENSIONS_DIR=str(HERE.parent/'treerl-sft-qwen14b-r1/.torch_extensions'))
    main()
