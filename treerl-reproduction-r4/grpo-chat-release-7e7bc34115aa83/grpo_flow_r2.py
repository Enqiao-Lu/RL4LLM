"""Run the corrected GRPO series independently of the invalid rollout series."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import shutil

RELEASE=Path(__file__).resolve().parent
sys.path.append(str(RELEASE.parent))

from adaptive_flow_v2 import DATA, HERE, TRAIN, EVAL, assert_four_idle, evaluate, gaps, hardware, incoming, launch, occupancy, train_env
from adaptive_data_v2 import build, write
from evaluate import validate_weights

RUN=DATA/'grpo-chat-r2'
FILES=('grpo_chat_r2.py','grpo_review_r2.py','grpo_flow_r2.py')


def fingerprint():
    return {s:hashlib.sha256((RELEASE/s).read_bytes()).hexdigest() for s in FILES}


def environment():
    env=train_env()
    env['PYTHONPATH']=str(HERE)+os.pathsep+env['PYTHONPATH']
    return env


def inputs():
    saved=json.loads((DATA/'accepted-sft.json').read_text())
    verified=incoming(saved['label'])
    assert not any(gaps(verified).values()) and saved['counts']==verified['counts']
    anchor=Path(verified['model'])
    assert anchor==Path(saved['model']) and anchor.is_relative_to(DATA/'sft')
    validate_weights(anchor,'rl')
    pool=build('grpo')
    with Path(pool['path']).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==pool['sha256']
    return anchor,pool


def checkpoints(anchor):
    found=[]
    for m in RUN.glob('attempt-*/checkpoint-*/verified.json'):
        meta=json.loads(m.read_text())
        step=meta['step']
        assert meta['anchor']==str(anchor) and meta['protocol']=='chat-eos-r2' and m.parent.name==f'checkpoint-{step}'
        validate_weights(m.parent,'rl')
        assert json.loads((m.parent/'trainer_state.json').read_text())['global_step']==step
        assert all((m.parent/name).stat().st_size==size and size>0 for name,size in meta['files'].items())
        found.append((step,m.parent))
    return sorted(found)


def review():
    RUN.mkdir(parents=True,exist_ok=True)
    anchor,pool=inputs()
    launch([TRAIN,RELEASE/'grpo_review_r2.py',anchor,RUN],dict(environment(),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2'))
    print('AVAILABLE_FILESYSTEM_TIB',round(shutil.disk_usage(RUN).free/1024**4,2),flush=True)
    write(RUN/'review.json',dict(code=fingerprint(),anchor=str(anchor),pool=pool['sha256']))
    print('REVIEW_PASSED',anchor,'eligible prompts',pool['examples'],flush=True)


def main():
    anchor,pool=inputs()
    assert json.loads((RUN/'review.json').read_text())==dict(code=fingerprint(),anchor=str(anchor),pool=pool['sha256'])
    hardware()
    tiny=Path(json.loads((RUN/'cpu-review.json').read_text())['out'])
    proof=RUN/'four-card-review.json'
    if not proof.exists() or json.loads(proof.read_text())['code']!=fingerprint():
        start=None
        for boundary in (1,2):
            smoke=Path(tempfile.mkdtemp(prefix='four-card-review-',dir=RUN))
            assert_four_idle()
            args=[TRAIN,'-m','torch.distributed.run','--standalone','--nproc-per-node=4',RELEASE/'grpo_chat_r2.py',
                  '--smoke','--anchor',tiny/'tiny-anchor','--pool',tiny/'tiny-pool.jsonl','--out',smoke,'--boundary',boundary]
            if start: args+=['--resume',start]
            launch(args,environment())
            start=smoke/f'checkpoint-{boundary}'
            assert (start/'verified.json').is_file()
            assert json.loads((start/'trainer_state.json').read_text())['global_step']==boundary
            if boundary==2:
                values=[json.loads(l)['step'] for l in (smoke/'metrics.jsonl').read_text().splitlines()]
                assert 1 not in values and 2 in values
        write(proof,dict(code=fingerprint(),smoke_step=2,checkpoint=str(start)))
        print('FOUR_CARD_ZERO3_SAVE_RESUME_VERIFIED',flush=True)
    for target in range(200,2001,200):
        receipt=RUN/f'six-{target:04}.json'
        if receipt.exists():
            row=json.loads(receipt.read_text())
            label=f'adaptive-q14-chat-r2-grpo-{target:04}'
            verified=incoming(label)
            assert row['step']==target and row['anchor']==str(anchor) and row['label']==label
            assert row['counts']==verified['counts'] and row['scores']==verified['scores'] and row['model']==verified['model']
            assert any(n==target and str(ck)==row['model'] for n,ck in checkpoints(anchor))
            continue
        done=checkpoints(anchor)
        step,ck=done[-1] if done else (0,None)
        assert step<=target
        write(RUN/'status.json',dict(phase='GRPO',target=target,previous_checkpoint=step,anchor=str(anchor),protocol='chat-eos-r2'))
        if step<target:
            out=Path(tempfile.mkdtemp(dir=RUN,prefix='attempt-'))
            assert_four_idle()
            args=[TRAIN,'-m','torch.distributed.run','--standalone','--nproc-per-node=4',RELEASE/'grpo_chat_r2.py',
                  '--anchor',anchor,'--pool',pool['path'],'--out',out,'--boundary',target]
            if ck is not None: args+=['--resume',ck]
            launch(args,environment())
            ck=out/f'checkpoint-{target}'
            assert (ck/'verified.json').exists()
        result=evaluate(f'adaptive-q14-chat-r2-grpo-{target:04}',ck)
        write(receipt,dict(anchor=str(anchor),step=target,**result))
    write(RUN/'complete.json',dict(updates=2000,anchor=str(anchor),benchmarks=json.loads(receipt.read_text())))
    print('GRPO_2000_SIX_VERIFIED',flush=True)


if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['review']:
        review()
    elif sys.argv[1:]==['launch']:
        main()
    elif len(sys.argv)==5 and sys.argv[1]=='inspect':
        print('FOUR_CARD_CHECK',json.dumps(occupancy((int(sys.argv[2]),sys.argv[3],sys.argv[4]))))
    else:
        raise ValueError(sys.argv)
