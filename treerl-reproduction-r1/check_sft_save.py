import json
import sys
from pathlib import Path
from evaluate import validate_weights
step=int(sys.argv[1])
root=Path('/data/EnqiaoLu/treerl-sft/runs/treerl-q14-sft-01')
p=root/f'checkpoint-{step}'
state=p/'trainer_state.json'
if state.exists():
    assert json.loads(state.read_text())['global_step']==step
    validate_weights(p,'sft' if step==626 else 'partial')
    idx=json.loads((p/'model.safetensors.index.json').read_text())
    names=set(idx['weight_map'].values())
    optimizer=list(p.glob('global_step*/*optim_states.pt'))
    assert len(optimizer)==4
    print('SFT_CHECKPOINT_VERIFIED',step,'weight_shards',len(names),'optimizer_shards',len(optimizer),'weight_GiB',round(sum((p/k).stat().st_size for k in names)/1024**3,2))
else:
    print('CHECKPOINT_PENDING',step)
last=json.loads((root/'metrics.jsonl').read_text().splitlines()[-1])
print('LATEST_SFT',json.dumps(last))
url=root/'wandb-url.txt'
if url.exists():
    from urllib.parse import urlsplit
    u=urlsplit(url.read_text().strip())
    if u.scheme=='https' and u.hostname in ('wandb.ai','api.wandb.ai') and not u.query and not u.username:
        print('WANDB_PANEL',u.geturl())
