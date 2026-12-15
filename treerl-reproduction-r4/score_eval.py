import base64
import collections
import concurrent.futures
import glob
import io
import json
import pickle
import re
import sys
import zlib
from functools import lru_cache
from pathlib import Path

from evaluate import ROOT, REPEATS, source, schedule, write_new
from math_verify import parse, verify, ExprExtractionConfig, LatexExtractionConfig

def last_box(s):
    starts=list(re.finditer(r"\\(?:boxed|fbox)\s*\{",s))
    for m in reversed(starts):
        depth=1
        for j in range(m.end(),len(s)):
            if s[j]=="{":depth+=1
            if s[j]=="}":depth-=1
            if not depth:return s[m.end():j].strip()
    return None
def final_text(s):
    s=s.rsplit("</think>",1)[-1].strip()
    b=last_box(s)
    if b:return b
    lines=[l.strip() for l in s.splitlines() if l.strip()]
    if not lines:return ""
    chosen=lines[-1]
    marker=re.search(r"(?:final answer|answer is|answer:)\s*[:=]?\s*(.+)$",chosen,re.I)
    if marker: chosen=marker.group(1)
    return chosen.strip().strip('*').rstrip('.').strip()
def norm(s):
    return re.sub(r"\s+","",s.strip().strip('$').replace(r"\left","").replace(r"\right","").replace(r"\,","").replace("−","-")).rstrip(".")
@lru_cache(8192)
def symbolic(s):
    s=s.strip().strip("$")
    return parse("$"+s+"$",extraction_config=[LatexExtractionConfig(),ExprExtractionConfig()],fallback_mode="no_fallback",parsing_timeout=2)
def math_score(text,gold):
    candidate=final_text(text)
    if not candidate:return False,"no_answer"
    if isinstance(gold,list):
        if len(gold)==1: gold=gold[0]
        elif gold: gold="("+",".join(str(x) for x in gold)+")"
        else:return False,"missing_gold"
    gold=str(gold).strip()
    if norm(candidate)==norm(gold):return True,"exact"
    try:
        a,b=symbolic(gold),symbolic(candidate)
        if a and b: return bool(verify(a,b,timeout_seconds=2)), "symbolic"
    except (ValueError,TypeError,ArithmeticError,TimeoutError):pass
    return False,"unparsed"
class SafeUnpickler(pickle.Unpickler):
    def find_class(self,module,name):raise ValueError("Unexpected object in public test dataset")
def unpack(text):
    if isinstance(text,list):return text
    try:return json.loads(text)
    except json.JSONDecodeError:
        raw=zlib.decompress(base64.b64decode(text))
        obj=SafeUnpickler(io.BytesIO(raw)).load()
        if not isinstance(obj,(str,bytes)):raise ValueError("Unexpected code testcase type")
        return json.loads(obj)
@lru_cache(1)
def code_cases():
    p=ROOT/'benchmarks/code-tests.jsonl'
    return {x['id']:x for x in map(json.loads,p.read_text().splitlines())}
def code_score(text,idx):
    from code_grader import judge
    blocks=re.findall(r"```(?:python3?|py)?[ \t]*\n(.*?)```",text.rsplit("</think>",1)[-1],re.I|re.S)
    if blocks: code=blocks[-1].strip()
    else:
        import ast
        code=text.rsplit("</think>",1)[-1].strip()
        try:ast.parse(code)
        except SyntaxError:return False,"no_code"
    row=code_cases()[idx]
    tests=unpack(row['public_test_cases'])+unpack(row['private_test_cases'])
    assert tests and all('input' in t and 'output' in t for t in tests)
    meta=json.loads(row['metadata']) if isinstance(row['metadata'],str) else row['metadata']
    return judge(code,{'inputs':[t['input'] for t in tests],'outputs':[t['output'] for t in tests],'fn_name':(meta or {}).get('func_name')})
def evaluate_one(item):
    p,gold=item
    if p['benchmark']=='livecodebench':ok,reason=code_score(p['completion'],p['id'])
    else:ok,reason=math_score(p['completion'],gold)
    return {'row':p['row'],'rep':p['rep'],'benchmark':p['benchmark'],'id':p['id'],'correct':int(ok),'judge':reason,'finish':p['finish']}
def main(model):
    d=ROOT/'predictions'/model
    rows=source()
    if (d/'summary.json').exists():
        print((d/'summary.json').read_text());return
    expected=set(schedule(rows)); observed=set();work=[]
    for file in sorted(d.glob("r*-b*.json")):
        for p in json.loads(file.read_text()):
            k=(p['row'],p['rep'])
            assert k in expected and k not in observed
            observed.add(k);gold=rows[p['row']]
            assert p['id']==gold['id'] and p['benchmark']==gold['benchmark']
            work.append((p,gold.get('gold')))
    if expected!=observed:raise ValueError(f"Incomplete predictions: {len(observed)}/{len(expected)}")
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        scored=list(pool.map(evaluate_one,work,chunksize=4))
    test_infra=[x for x in scored if x['judge'] in ('no_verdict_1','missing_gold')]
    # Surface abnormal runner exits and ambiguous answer extraction in the report.
    totals={}
    for b in REPEATS:
        selected=[x for x in scored if x['benchmark']==b]; counts=collections.Counter(x['judge'] for x in selected)
        totals[b]={'questions':sum(x['rep']==0 for x in selected),'repeats':REPEATS[b],'correct':sum(x['correct'] for x in selected),'responses':len(selected),'accuracy_pct':100*sum(x['correct'] for x in selected)/len(selected),'judge_reasons':dict(counts),'output_length_terminations':sum(x['finish']=='length' for x in selected)}
    summary={'model':model,'benchmarks':totals,'macro_average_pct':sum(t['accuracy_pct'] for t in totals.values())/len(totals),'abnormal_grader_rows':len(test_infra),'comparable_on_this_protocol':True,'paper_exact':False}
    if not (d/'scores.json').exists():write_new(d/'scores.json',scored)
    write_new(d/'summary.json',summary)
    print('SCORES_VERIFIED',json.dumps(summary),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='test':
        assert math_score(r"The result is $\boxed{\frac{1}{2}}$.","0.5")[0]
        assert not math_score(r"The result is $\boxed{2}$.","3")[0]
        assert math_score(r"\boxed{42}",42)[0]
        print('MATH_GRADER_VALIDATED',len(code_cases()))
    else:main(sys.argv[1])
