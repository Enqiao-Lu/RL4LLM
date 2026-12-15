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
    call(TRAIN,'train_tree.py','test')
    for step in range(1,LIMIT+1):
        update=update_dir(step)
        if (update/'complete.json').exists():
            assert json.loads((update/'complete.json').read_text())['step']==step
            continue
        print('TREE_STEP_START',step,datetime.datetime.now(datetime.timezone.utc).isoformat(),flush=True)
        t=time.monotonic()
        call(EVAL,'rollout_tree.py',step)
        call(TRAIN,'-m','torch.distributed.run','--standalone','--nproc-per-node=4','train_tree.py',step)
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
if __name__=='__main__':
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',
                      PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',
                      TORCH_EXTENSIONS_DIR=str(HERE.parent/'treerl-sft-qwen14b-r1/.torch_extensions'))
    main()
