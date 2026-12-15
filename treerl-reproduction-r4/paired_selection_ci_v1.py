"""Question-level paired bootstrap; each greedy repeat stays with its question."""
import argparse
import json
from pathlib import Path
import numpy as np

def group(path):
    rows=json.loads(path.read_text(encoding='utf-8'))
    scores={}
    for r in rows:
        assert r['correct'] in (0,1)
        k=(r['benchmark'],r['row'])
        reps=scores.setdefault(k,{})
        assert r['rep'] not in reps
        reps[r['rep']]=r['correct']
    return scores

def estimate(a,b,exclude,seed=42,reps=10000):
    assert a.keys()==b.keys()
    rng=np.random.default_rng(seed)
    groups={}
    for key,preds in a.items():
        assert preds.keys()==b[key].keys()
        if key[1] in exclude:continue
        delta=100*sum(b[key][r]-x for r,x in preds.items())/len(preds)
        groups.setdefault(key[0],[]).append(delta)
    assert len(groups)==6
    table={};mean_samples=np.zeros(reps)
    for name,values in sorted(groups.items()):
        vals=np.array(values,dtype=np.float64); boots=np.empty(reps)
        for i in range(0,reps,250):
            n=min(250,reps-i)
            boots[i:i+n]=vals[rng.integers(0,len(vals),size=(n,len(vals)))].mean(axis=1)
        table[name]={'questions':len(vals),'delta_pp':float(vals.mean()),
                     'ci95_pp':np.quantile(boots,[.025,.975]).tolist()}
        mean_samples+=boots/len(groups)
    return {'by_benchmark':table,'macro_delta_pp':sum(r['delta_pp'] for r in table.values())/len(groups),
            'macro_ci95_pp':np.quantile(mean_samples,[.025,.975]).tolist()}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('older',type=Path);ap.add_argument('newer',type=Path)
    ap.add_argument('exclusions',type=Path);ap.add_argument('output',type=Path);args=ap.parse_args()
    a=group(args.older);b=group(args.newer)
    skip=set(map(int,json.loads(args.exclusions.read_text(encoding='utf-8'))['excluded']))
    result={'method':'paired question bootstrap, stratified by benchmark, equal benchmark weight; 10000 draws, seed 42',
            'older':args.older.name,'newer':args.newer.name,'full':estimate(a,b,set()),'exact_unseen':estimate(a,b,skip)}
    with args.output.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2)
    print(args.output, result['full']['macro_delta_pp'],result['full']['macro_ci95_pp'])
