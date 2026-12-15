from pathlib import Path
import json, hashlib, collections, shutil
p=Path('/workspace/fudan/EnqiaoLu/TreeRL/datasets/train/train_30k.jsonl')
rows=[json.loads(l) for l in p.open()]
print('rows',len(rows),'types',collections.Counter((str(r.get('data_type')),type(r.get('label')).__name__) for r in rows))
print('blank',sum(not r.get('text') or r.get('label') in [None,''] for r in rows))
print('sha256',hashlib.sha256(p.read_bytes()).hexdigest(),'free_GiB',int(shutil.disk_usage('/data/EnqiaoLu').free/1024**3))
for t in sorted(set(r['data_type'] for r in rows)):
    s=next(r for r in rows if r['data_type']==t)
    print(t,sorted(s),str(s['label'])[:100])
