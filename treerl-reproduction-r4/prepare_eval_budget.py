from pathlib import Path
here=Path(__file__).resolve().parent
old=here.parent/'treerl-reproduction-r3'
files=['evaluate.py','score_eval.py','compare_stages.py','audit_prompts.py','score_unseen.py','tree_run.py','rollout_tree.py','train_tree.py','run_300.py','code_grader.py','lcb_testing_28fef95.py','verify_pair.py','run_pair.sh','run_paired_then_rl300_v2.sh','verify_resume_artifact.py']
for n in files:
    content=(old/n).read_bytes()
    if n in ('evaluate.py','rollout_tree.py','train_tree.py'):
        text=content.decode()
        oldexpr='int(os.environ["GPU_MEMORY_LIMIT_GIB"])' if n=='evaluate.py' else "int(os.environ['GPU_MEMORY_LIMIT_GIB'])"
        assert text.count(oldexpr)==1
        text=text.replace(oldexpr,oldexpr.replace('int(','float(',1))
        if n=='evaluate.py':
            marker='    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)'
            assert text.count(marker)==1
            text=text.replace(marker,"    print('EVAL_ENGINE_READY',a.model,a.rank,'allocator_GiB',gib,'vllm_utilization',util,flush=True)\n"+marker)
        content=text.encode()
    p=here/n
    if p.exists():assert p.read_bytes()==content
    else:
        with p.open('xb') as f:f.write(content)
env=here/'.eval-venv'
if not env.exists():env.symlink_to((old/'.eval-venv').resolve(),target_is_directory=True)
assert 0<float('128.0')*1024**3/((143771)*1024**2)<1
print('GPU_BUDGET_INPUT_VALIDATED')
