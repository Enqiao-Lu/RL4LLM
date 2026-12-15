import json
import struct
import sys
from pathlib import Path
from evaluate import SFT

original=Path('/data/EnqiaoLu/treerl-sft/runs/treerl-q14-sft-01')
def verify(directory,step):
    state=json.loads((directory/'trainer_state.json').read_text())
    assert state['global_step']==step and state['max_steps']==626
    weights=json.loads((directory/'model.safetensors.index.json').read_text())['weight_map']
    observed=set()
    for name in sorted(set(weights.values())):
        p=directory/name
        with p.open('rb') as f:
            size=struct.unpack('<Q',f.read(8))[0]
            assert size<50_000_000
            hdr=json.loads(f.read(size))
        mapped={k:v for k,v in hdr.items() if k!='__metadata__'}
        assert set(mapped)=={k for k,file in weights.items() if file==name}
        assert not observed.intersection(mapped)
        observed.update(mapped)
        assert p.stat().st_size==8+size+max(meta['data_offsets'][1] for meta in mapped.values())
    assert observed==set(weights)
    op=list((directory/f'global_step{step}').glob('*optim_states.pt'))
    assert len(op)==4 and all(p.stat().st_size>20*1024**3 for p in op)
    for rank in range(4):assert (directory/f'rng_state_{rank}.pth').is_file()
    assert (directory/'scheduler.pt').is_file()
    logs=[r for r in state['log_history'] if 'loss' in r]
    assert [r['step'] for r in logs]==list(range(1,step+1))
    print('SFT_SHARDS_AND_STATE_VERIFIED',step,'weight_shards',len(set(weights.values())),'optimization_shards',len(op),flush=True)
    if step==626:
        before={r['step']:r['metrics']['train/loss'] for x in (original/'metrics.jsonl').read_text().splitlines() if 'train/loss' in (r:=json.loads(x))['metrics']}
        diffs=[abs(before[r['step']]-r['loss']) for r in logs if r['step']>500]
        outcome={'resume_checkpoint':500,'final_step':626,'restored_from':str(original/'checkpoint-500'),
                 'final_checkpoint':str(SFT),'replayed_optimization_steps':len(diffs),
                 'max_abs_difference_logged_loss_vs_first_pass':max(diffs),'exactly_matching_logged_loss_steps':sum(d==0 for d in diffs)}
        file=SFT.parent/'recovery-verification.json'
        if file.exists():assert json.loads(file.read_text())==outcome
        else:
            with file.open('x') as f:json.dump(outcome,f)
        print('SFT_RECOVERY_VERIFIED',json.dumps(outcome),flush=True)
if __name__=='__main__':
    verify(original/'checkpoint-500',500) if sys.argv[1]=='500' else verify(SFT,626)
