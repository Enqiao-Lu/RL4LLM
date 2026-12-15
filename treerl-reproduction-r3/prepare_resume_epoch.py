from pathlib import Path
here=Path(__file__).resolve().parent
old=here.parent/'treerl-reproduction-r2'
sources=['evaluate.py','score_eval.py','compare_stages.py','audit_prompts.py','score_unseen.py','tree_run.py',
         'rollout_tree.py','train_tree.py','run_300.py','code_grader.py','lcb_testing_28fef95.py','verify_pair.py',
         'run_pair.sh','run_paired_then_rl300_v2.sh','resume_sft_500.py','recover_then_reproduce.sh','verify_resume_artifact.py']
insert="""# Accelerate 1.12 creates a new DataLoaderShard with iteration zero when skipping.
# Carry the original epoch to the replacement before consuming any examples.
import transformers.trainer as hf_trainer
before_skip=hf_trainer.skip_first_batches
def skip_restoring_epoch(loader, count, *args, **kwargs):
    epoch=loader.iteration
    assert epoch==1 and count==(500-313)*8, (epoch,count)
    subset=before_skip(loader, count, *args, **kwargs)
    subset.set_epoch(epoch)
    if rank==0:
        print('SFT_SAMPLER_RESTORED',epoch,count,flush=True)
    return subset
hf_trainer.skip_first_batches=skip_restoring_epoch
"""
for n in sources:
    data=(old/n).read_bytes()
    if n in ['evaluate.py','recover_then_reproduce.sh']:
        assert data.count(b'treerl-q14-sft-resume500-r1')==1
        data=data.replace(b'treerl-q14-sft-resume500-r1',b'treerl-q14-sft-resume500-r2')
    if n=='resume_sft_500.py':
        assert data.count(b'ds_config={')==1
        data=data.replace(b'ds_config={',insert.encode()+b'\nds_config={')
    p=here/n
    if p.exists():assert p.read_bytes()==data
    else:
        with p.open('xb') as f:f.write(data)
env=here/'.eval-venv'
if not env.exists():env.symlink_to((old/'.eval-venv').resolve(),target_is_directory=True)
print('RECOVERY_WITH_MATCHED_EPOCH_READY')
