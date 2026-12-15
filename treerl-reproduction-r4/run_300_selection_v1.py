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
    args = [str(EVAL), 'rollout_selection_v1.py', str(step)]
    parallel = 96
    port_retries = 0
    while True:
        env = dict(os.environ, TREERL_ROLLOUT_MAX_SEQS=str(parallel))
        print('TREE_ROLLOUT_BATCH', step, parallel, flush=True)
        assert_four_idle()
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
        assert_four_idle()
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
    import interim_math500_v1 as assessment
    assessment.initialize()
    if assessment.DECISION.exists():
        assessment.finalize(assert_four_idle)
        return
    for step in range(1,LIMIT+1):
        update=update_dir(step)
        if (update/'complete.json').exists():
            assert json.loads((update/'complete.json').read_text())['step']==step
            continue
        print('TREE_STEP_START',step,datetime.datetime.now(datetime.timezone.utc).isoformat(),flush=True)
        t=time.monotonic()
        rollout_update(step)
        if assessment.due(step-1) and assessment.commit(step-1):
            assessment.finalize(assert_four_idle)
            return
        train_update(step)
        if json.loads((update/'complete.json').read_text())['step']!=step:
            raise RuntimeError('Missing optimizer record')
        print('TREE_STEP_ELAPSED_SECONDS',step,round(time.monotonic()-t,1),flush=True)
    ck=assessment.checked_slot(LIMIT)
    assert_four_idle()
    env=dict(os.environ,TREERL_SELECTION_LABEL='terminal',TREERL_TERMINAL_MATH='1')
    subprocess.run([str(EVAL),'selection_evaluate_v1.py','--model','rl','--rl-model-path',str(ck/'policy')],
                   cwd=HERE,env=env,check=True)
    assert assessment.commit(LIMIT)
    assessment.finalize(assert_four_idle)

import io
"""Read-only GPU admission and process ownership checks for the assigned four cards."""
import csv
import json
import os
from pathlib import Path
import subprocess


def query(kind, fields):
    out = subprocess.check_output(['nvidia-smi', f'--query-{kind}={fields}',
                                   '--format=csv,noheader,nounits'], text=True, timeout=20)
    return list(csv.reader(out.splitlines(), skipinitialspace=True))


def owned_descendants(pid, ticks, boot):
    # Walk only this managed worker's descendants. NVML can report host-namespace PIDs.
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != boot:
        raise RuntimeError('Managed job boot identity changed')
    stat = Path(f'/proc/{pid}/stat').read_text()
    if stat[stat.rfind(')')+2:].split()[19] != ticks:
        raise RuntimeError('Managed job PID identity changed')
    pending = [pid]
    seen, aliases = set(), set()
    while pending:
        member = pending.pop()
        if member in seen:
            continue
        seen.add(member)
        path = Path('/proc')/str(member)
        try:
            for line in (path/'status').read_text().splitlines():
                if line.startswith('NSpid:'):
                    aliases.update(map(int, line.split()[1:]))
                    break
            for file in (path/'task').glob('*/children'):
                try:
                    pending.extend(map(int, file.read_text().split()))
                except (FileNotFoundError, ProcessLookupError):
                    pass
        except (FileNotFoundError, ProcessLookupError):
            continue
    return seen | aliases


def occupancy(owner=None):
    allowed_pids = owned_descendants(*owner) if owner else set()
    rows = {int(i): (uuid.strip(), int(free), int(used))
            for i, uuid, free, used in query('gpu','index,uuid,memory.free,memory.used') if int(i) in range(4)}
    if set(rows) != set(range(4)):
        raise RuntimeError('Incomplete physical GPU list')
    apps = {row[0]: set() for row in rows.values()}
    for uuid, pid in query('compute-apps','gpu_uuid,pid'):
        if uuid in apps:
            apps[uuid].add(int(pid))
    if owner:
        allowed_pids |= owned_descendants(*owner)
    blocked = []
    for idx, (uuid, free, used) in sorted(rows.items()):
        pids = apps[uuid]
        if (pids - allowed_pids or (not pids and used > 8) or (not owner and free < 128 * 1024)):
            blocked.append(idx)
    return blocked


def assert_four_idle():
    blocked = occupancy()
    if blocked:
        print('FOUR_GPU_ADMISSION_WAIT', json.dumps(blocked), flush=True)
        raise SystemExit(75)

def normalize(x):
    return str(x).strip().lower().removeprefix('gpu-')
def launch_four_cards():
    assert_four_idle()
    inherited=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(inherited)==4 and len(set(inherited))==4
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id','--format=csv,noheader'],text=True)
    table={int(i):(normalize(u),bus.strip()) for i,u,bus in csv.reader(io.StringIO(raw))}
    allowed=[table[i][0] for i in range(4)]
    actual=[normalize(item) if item.startswith('GPU-') else table[int(item)][0] for item in inherited]
    assert actual==allowed,'Job UUID allocation must exactly match physical devices 0-3'
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0,1,2,3',DEEPSPEED_TIMEOUT='720')
    check="""import json, torch
assert torch.cuda.device_count()==4
print(json.dumps([str(torch.cuda.get_device_properties(i).uuid) for i in range(4)]))"""
    observed=json.loads(subprocess.check_output([sys.executable,'-c',check],env=env,text=True).splitlines()[-1])
    if [normalize(u) for u in observed]!=allowed:
        raise RuntimeError('The numeric CUDA mask would change the physical allocation')
    # Check the actual architecture import on the same mask each worker will use.
    one={**env,'CUDA_VISIBLE_DEVICES':'0'}
    subprocess.run([sys.executable,'-c','from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM'],env=one,check=True)
    print('GPU_IDENTITIES_AND_QWEN_VERIFIED',json.dumps(allowed),flush=True)
    os.execve(sys.executable,[sys.executable,'-u',__file__],env)

if __name__ == '__main__' and len(sys.argv) > 1:
    if sys.argv[1:] == ['launch']:
        launch_four_cards()
    elif sys.argv[1:] == ['idle']:
        print('FOUR_CARD_CHECK', json.dumps(occupancy()), flush=True)
    elif len(sys.argv) == 5 and sys.argv[1] == 'inspect':
        print('FOUR_CARD_CHECK', json.dumps(occupancy((int(sys.argv[2]),sys.argv[3],sys.argv[4]))), flush=True)
    else:
        raise ValueError('Unexpected arguments')
elif __name__ == '__main__':
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',
                      PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',
                      TORCH_EXTENSIONS_DIR=str(HERE.parent/'treerl-sft-qwen14b-r1/.torch_extensions'))
    main()
