from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, requests
root = Path('/workspace/fudan/EnqiaoLu/TreeRL')
for file in sorted((root/'datasets/eval').glob('*.jsonl'))+[root/'datasets/train/train_30k.jsonl']:
    with file.open() as f:
        obj = json.loads(next(f))
    print(file.name, {k:type(v).__name__ for k,v in obj.items()})
    print('answer schema', {k:str(obj[k])[:120] for k in ('answer','Answer','final_answer','answer_type','data_type','source_key','label') if k in obj})
def meta(id):
    base='https://huggingface.co/api/datasets/'+id
    resp=requests.get(base,timeout=12);resp.raise_for_status();j=resp.json()
    paths=[x['rfilename'] for x in j['siblings']]
    print(id,j['sha'],[p for p in paths if not p.startswith('.') and ('release_v5' in p or id.split('/')[0]!='livecodebench' or p in ('README.md','test4.jsonl','test5.jsonl'))][:20],flush=True)
with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(meta,['HuggingFaceH4/aime_2024','livecodebench/code_generation_lite','reliable-agents/Omni-MATH-500']))
