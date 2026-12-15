"""Paired six-benchmark sensitivity analysis on questions unseen by exact-text match."""
import collections
import json
import re
import sys
from pathlib import Path
from evaluate import ROOT, source, schedule, write_new
from tree_run import dataset,PROMPTS,LIMIT
from compare_stages import ORDER,audited
from audit_prompts import norm

def exclusions(rows):
    sft=Path('/data/EnqiaoLu/treerl-sft/T1/sft.jsonl')
    sfts={norm(json.loads(l)['prompt']) for l in sft.open()}
    corpus,order=dataset()
    rls={norm(corpus[i]['text']) for i in order[:PROMPTS*LIMIT]}
    matched={}
    for i,row in enumerate(rows):
        question=norm(row['question'])
        stages=[name for name,pool in [('sft',sfts),('rl300',rls)] if question in pool]
        if stages: matched[i]={'benchmark':row['benchmark'],'id':row['id'],'matched_training_stages':stages}
    return matched

def clean(final=False,prepare=False):
    rows=source();excluded=exclusions(rows)
    matches=ROOT/'train-test-exact-matches.json'
    manifest={'normalization':'Unicode casefold + whitespace collapse; de-duplicates by row identity within each benchmark. Detects exact question matches only.',
        'excluded':{str(i):v for i,v in excluded.items()},
        'retained_questions':{b:sum(r['benchmark']==b and i not in excluded for i,r in enumerate(rows)) for b in ORDER}}
    if matches.exists():assert json.loads(matches.read_text())==manifest
    else:write_new(matches,manifest)
    print('EXACT_OVERLAP_AUDITED',len(excluded),json.dumps(manifest['retained_questions']),flush=True)
    if prepare:return
    labels=['base','sft']+(['rl'] if final else [])
    totals={b:{} for b in ORDER}
    for model in labels:
        audited(model)
        scores=json.loads((ROOT/'predictions'/model/'scores.json').read_text())
        assert {(x['row'],x['rep']) for x in scores}==set(schedule(rows))
        for b in ORDER:
            subset=[x for x in scores if x['row'] not in excluded and x['benchmark']==b]
            n=len(subset)
            assert n and len({x['row'] for x in subset})==manifest['retained_questions'][b]
            totals[b]['retained_questions']=manifest['retained_questions'][b]
            totals[b]['responses_per_model']=n
            totals[b][model]=100*sum(x['correct'] for x in subset)/n
    avg={k:sum(t[k] for t in totals.values())/len(ORDER) for k in labels}
    for t in [*totals.values(),avg]:
        t['sft_minus_base_pp']=t['sft']-t['base']
        if final:t['rl_minus_sft_pp']=t['rl']-t['sft']
    result={'stage':('rl300' if final else 'base_sft'),'filter':'exclude union of exact train-question matches from both stages, same subset for every evaluated model',
            'excluded_questions':len(excluded),'retained_questions':len(rows)-len(excluded),'benchmarks_pct':totals,'six_benchmark_macro_average':avg}
    path=ROOT/('comparison-rl300-exact-unseen.json' if final else 'comparison-base-sft-exact-unseen.json')
    if path.exists():assert json.loads(path.read_text())==result
    else:write_new(path,result)
    print('EXACT_UNSEEN_SCORES',json.dumps(avg),flush=True)
if __name__=='__main__':clean(final='final' in sys.argv,prepare='prepare' in sys.argv)
