from pathlib import Path
import hashlib, json, os, sys, tempfile, requests
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
root = Path('/data/EnqiaoLu/treerl-reproduction-r1')
code = Path(__file__).resolve().parent
repo = Path('/workspace/fudan/EnqiaoLu/TreeRL')
os.umask(0o077)
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120'
files = root/'sources'
files.mkdir(exist_ok=True)
def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def get(repo_id,rev,path):
    return Path(hf_hub_download(repo_id=repo_id,repo_type='dataset',revision=rev,filename=path,token=False,cache_dir=str(files/'hf')))
# An immutable output directory is published only after all checks pass.
out = Path(tempfile.mkdtemp(prefix='building-eval-',dir=root))
qrows=[]
provenance={}
def add(name, items, info):
    assert len({i['id'] for i in items})==len(items)
    assert items and all(isinstance(i['question'],str) and i['question'].strip() for i in items)
    qrows.extend(dict(benchmark=name,**i) for i in items)
    provenance[name]=dict(count=len(items),**info)
    print(name,len(items),flush=True)
def json_rows(p):
    with open(p,encoding='utf8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)
for name,file,q,a,idx in [('math500','MATH500.jsonl','Question','Answer','unique_id'),('amc','aimo-validation-amc.jsonl','question','answer','id'),('olympiad','olympiad_bench.jsonl','question','final_answer','id')]:
    p=repo/'datasets'/'eval'/file
    items=[{'id':f"{line}:{x[idx]}",'source_id':str(x[idx]),'question':((x.get('context')+'\n') if x.get('context') else '')+x[q], 'gold':x[a],'unit':x.get('unit'), 'multiple':x.get('is_multiple_answer',False), 'answer_type':x.get('answer_type')} for line,x in enumerate(json_rows(p))]
    add(name,items,{'source':str(p),'sha256':digest(p),'tree_rl_revision':'63ea99e0253cc320e53b2b47eb1bcfa8adafd666'})
for name,repo_id,rev,pfile,q in [('aime2024','HuggingFaceH4/aime_2024','2fe88a2f1091d5048c0f36abc874fb997b3dd99a','data/train-00000-of-00001.parquet','problem'),('omni500_public','reliable-agents/Omni-MATH-500','abbd9967a394a4832d438202ba4496d21f664b19','data/test-00000-of-00001.parquet','problem')]:
    p=get(repo_id,rev,pfile)
    raw=pq.read_table(p).to_pylist()
    assert len(raw)==(30 if name=='aime2024' else 500)
    items=[{'id':str(i),'question':x[q],'gold':x['answer']} for i,x in enumerate(raw)]
    add(name,items,{'repo':repo_id,'revision':rev,'file':pfile,'sha256':digest(p),'original_omni_ids_unverified':name=='omni500_public'})
lcb='livecodebench/code_generation_lite'
rev='0fe84c3912ea0c4d4a78037083943e8f0c4dd505'
items=[]; hashes={}
with (out/'code-tests.jsonl').open('x',encoding='utf8') as cases:
    for file in ['test.jsonl','test2.jsonl','test3.jsonl','test4.jsonl','test5.jsonl']:
        p=get(lcb,rev,file); hashes[file]=digest(p)
        for row in json_rows(p):
            if not '2024-07-01' <= row['contest_date'][:10] < '2024-12-01':continue
            case_id=row['platform']+':'+str(row['question_id'])
            items.append({'id':case_id,'question':row['question_content'],'starter_code':row['starter_code'] or '', 'date':row['contest_date'][:10]})
            cases.write(json.dumps({k:row[k] for k in ('metadata','public_test_cases','private_test_cases')}|{'id':case_id})+'\n')
add('livecodebench',items,{'repo':lcb,'revision':rev,'sha256_by_file':hashes,'date_range':'2024-07-01 inclusive to 2024-12-01 exclusive','test_suite':'code_generation_lite'})
with (out/'tasks.jsonl').open('x',encoding='utf8') as f:
    for x in qrows:f.write(json.dumps(x,ensure_ascii=False)+'\n')
provenance['tasks_sha256']=digest(out/'tasks.jsonl')
provenance['tests_sha256']=digest(out/'code-tests.jsonl')
(out/'manifest.json').write_text(json.dumps(provenance,indent=2))
grade_url='https://raw.githubusercontent.com/LiveCodeBench/LiveCodeBench/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/lcb_runner/evaluation/testing_util.py'
response=requests.get(grade_url,timeout=30);response.raise_for_status()
p=code/'lcb_testing_28fef95.py'
if p.exists(): assert p.read_bytes()==response.content
else:
    with p.open('xb') as f:f.write(response.content)
assert not (root/'benchmarks').exists()
out.rename(root/'benchmarks')
print('BENCHMARK_INPUTS_VERIFIED',len(qrows),provenance['tasks_sha256'],flush=True)