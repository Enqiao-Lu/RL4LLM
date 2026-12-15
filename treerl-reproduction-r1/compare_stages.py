import json
import sys
from pathlib import Path
from evaluate import ROOT, REPEATS, source, schedule, validate_weights, write_new
from tree_run import RUN, LIMIT, update_dir, slot

ORDER=['math500','omni500_public','aime2024','amc','olympiad','livecodebench']
PAPER_SFT=[76.6,29.5,10.6,48.0,36.9,14.5]
PAPER_RL=[81.7,36.7,28.0,55.9,44.6,20.8]
NOTES=[
    "Public reliable-agents/Omni-MATH-500 substitutes for the authors' unverified item list.",
    "Public symbolic mathematical answer grader replaces the internal extraction and judging services. Training labels are the published labels.",
    "LiveCodeBench code_generation_lite, July–November 2024 inclusive, with its public judge in a restricted environment.",
    "Greedy decoding, 8192 generated tokens. MATH and Omni repeated three times, AIME 32. AMC, Olympiad and LCB use one response per question because the paper did not specify their counts.",
    "Original Qwen2.5-14B and all trained checkpoints use the identical question order, Qwen prompt format, decoding and grader.",
    "SFT ran with Transformers and DeepSpeed on four H200 GPUs. Online TreeRL uses separate vLLM rollout and DeepSpeed update phases on the same four GPUs.",
    "TreeRL stops after 300 optimizer updates with 16 prompts and 30 leaves per prompt, following the figure's range. Table 1 does not identify a checkpoint number.",
    "Twelve of 30000 training records lack a usable question or target. Sorted source indices are permuted using Python seed 42 after exclusion; no sampling with replacement.",
    "Paper Algorithm 1 binary correctness, token-segment rewards, 1.2 temperature, .95 top-p, and 1e-4 KL to frozen SFT. One epoch over each on-policy batch, per-trajectory masked mean.",
]

def audited(label):
    d=ROOT/'predictions'/label
    cfg=json.loads((d/'config.json').read_text())
    result=json.loads((d/'summary.json').read_text())
    scores=json.loads((d/'scores.json').read_text())
    rows=source()
    keys={(r['row'],r['rep']) for r in scores}
    assert len(scores)==len(keys)==4984 and keys==set(schedule(rows))
    assert cfg['repeats']==REPEATS and cfg['decoding']=='greedy' and cfg['max_new_tokens']==8192
    assert set(result['benchmarks'])==set(ORDER)
    for name in ORDER:
        chosen=[r for r in scores if r['benchmark']==name]
        summary=result['benchmarks'][name]
        assert all(r['correct'] in [0,1] and rows[r['row']]['id']==r['id'] for r in chosen)
        # Keep signalled resource exhaustion/timeouts as failed answers. Other judge
        # failures need investigation before using scores as an experiment gate.
        if any(r['judge'] in ('missing_gold', 'no_verdict_1') for r in chosen):
            raise RuntimeError(f'{label} {name}: grading infrastructure requires review')
        assert len(chosen)==summary['responses'] and sum(x['correct'] for x in chosen)==summary['correct']
    return result,cfg

def compare(final=False):
    labels=['base','sft']+(['rl'] if final else [])
    audits={m:audited(m) for m in labels}
    shared=[{k:v for k,v in cfg.items() if k!='model'} for _,cfg in audits.values()]
    assert all(s==shared[0] for s in shared)
    if final:
        assert json.loads((update_dir(LIMIT)/'complete.json').read_text())['step']==LIMIT
        validate_weights(slot(LIMIT)/'policy','rl')
    table={}
    for i,b in enumerate(ORDER):
        line={m:audits[m][0]['benchmarks'][b]['accuracy_pct'] for m in labels}
        line['sft_minus_base_pp']=line['sft']-line['base']
        line.update(paper_sft=PAPER_SFT[i],paper_treerl=PAPER_RL[i])
        if final:line.update(rl_minus_sft_pp=line['rl']-line['sft'],rl_minus_paper_pp=line['rl']-PAPER_RL[i])
        table[b]=line
    avg={m:sum(r[m] for r in table.values())/len(table) for m in labels}
    avg.update(sft_minus_base_pp=avg['sft']-avg['base'],paper_sft=36.,paper_treerl=44.5,paper_gain_pp=8.5)
    if final:avg.update(rl_minus_sft_pp=avg['rl']-avg['sft'],rl_minus_paper_pp=avg['rl']-44.5)
    record={'stage':'rl300' if final else 'base_sft','benchmarks_pct':table,'six_benchmark_macro_average':avg,
            'differences_and_protocol':NOTES,'paper_url':'https://aclanthology.org/2025.acl-long.604/'}
    path=ROOT/('comparison-rl300.json' if final else 'comparison-base-sft.json')
    if path.exists():assert json.loads(path.read_text())==record
    else:write_new(path,record)
    print('SIX_BENCHMARK_COMPARISON',json.dumps(avg),flush=True)
if __name__=='__main__':compare(len(sys.argv)>1 and sys.argv[1]=='final')
