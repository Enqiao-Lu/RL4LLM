from pathlib import Path
import hashlib
import os
from textwrap import dedent

here=Path(__file__).resolve().parent
old=here.parent/'treerl-reproduction-r1'
orig=here.parent/'treerl-sft-qwen14b-r1'/'train.py'
recovery=Path('/data/EnqiaoLu/treerl-sft/runs/treerl-q14-sft-resume500-r1')
previous=Path('/data/EnqiaoLu/treerl-sft/runs/treerl-q14-sft-01')
def put(name,content):
    dst=here/name
    if dst.exists():
        assert dst.read_bytes()==content,name
    else:
        with dst.open('xb') as f:f.write(content)
def replace1(text,old,new):
    if text.count(old)!=1:raise ValueError(old)
    return text.replace(old,new)
for n in ['evaluate.py','score_eval.py','compare_stages.py','audit_prompts.py','score_unseen.py','tree_run.py',
          'rollout_tree.py','train_tree.py','run_300.py','code_grader.py','lcb_testing_28fef95.py','verify_pair.py',
          'run_pair.sh','run_paired_then_rl300_v2.sh']:
    data=(old/n).read_bytes()
    if n=='evaluate.py':
        data=replace1(data.decode(),str(previous/'checkpoint-626'),str(recovery/'checkpoint-626')).encode()
    if n=='train_tree.py':
        data=replace1(data.decode(),'datetime.timedelta(hours=2)','datetime.timedelta(hours=12)').encode()
    put(n,data)
env=here/'.eval-venv'
if not env.exists():env.symlink_to(old/'.eval-venv',target_is_directory=True)
assert env.resolve()==(old/'.eval-venv').resolve()
assert hashlib.sha256(orig.read_bytes()).hexdigest()=='389f0a4300ee201efaba72b05fb165816defb578d20558603e31019d30acd539'
script=orig.read_text()
script=replace1(script,'ddp_timeout=1800','ddp_timeout=43200')
callback=dedent("""
class CheckpointTimeout(TrainerCallback):
    def on_train_begin(self,args,state,control,**kwargs):
        import datetime
        import torch.distributed as dist
        from torch.distributed import distributed_c10d as c10d
        timeout=datetime.timedelta(hours=12)
        for group in list(c10d._world.pg_map):
            c10d._set_pg_timeout(timeout,group)
        assert dist.get_backend()=='nccl' and state.global_step==500
        if state.is_world_process_zero:
            print('SFT_RESUMED_AT',state.global_step,'PG_TIMEOUT_SECONDS',timeout.total_seconds(),flush=True)
""")
script=replace1(script,'ds_config={',callback+'\nds_config={')
script=replace1(script,'callbacks=[Curves()]','callbacks=[Curves(),CheckpointTimeout()]')
script=replace1(script,'trainer.train()',f'trainer.train(resume_from_checkpoint={str(previous/"checkpoint-500")!r})')
script=replace1(script,'trainer.save_state()',"""assert trainer.state.global_step==626
trainer.save_state()""")
put('resume_sft_500.py',script.encode())
print('RECOVERY_CODE_READY',here,recovery)
