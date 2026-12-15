from pathlib import Path
import collections
import json
from score_eval import ROOT, source, math_score
from code_grader import judge
rows=source()
counts=collections.defaultdict(collections.Counter)
for p in sorted((ROOT/'predictions'/'base').glob('r*-b*.json')):
    for rec in json.loads(p.read_text()):
        m=rec['benchmark']
        if m=='livecodebench' or sum(counts[m].values())>=6:continue
        verdict,why=math_score(rec['completion'],rows[rec['row']]['gold'])
        counts[m][why]+=1
    if len(counts)==5 and all(sum(x.values())==6 for x in counts.values()):break
print('REAL_RESPONSE_GRADER_PATHS',json.dumps(counts),flush=True)
f={'inputs':['[1,2,3]\n','[-1,2]\n'],'outputs':['6','1'],'fn_name':'total'}
positive=judge('class Solution:\n    def total(self, values):\n        return sum(values)',f)
negative=judge('class Solution:\n    def total(self, values):\n        return 1000000',f)
assert positive==(True,'pass') and negative==(False,'wrong_or_runtime'),(positive,negative)
print('FUNCTION_GRADING_VERIFIED',positive,negative)
