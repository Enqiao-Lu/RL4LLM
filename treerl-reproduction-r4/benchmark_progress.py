from pathlib import Path
import json
from collections import Counter
from evaluate import ROOT,CHUNK

for name in ('base','sft','rl'):
    d=ROOT/'predictions'/name
    if not d.exists():continue
    cfg=json.loads((d/'config.json').read_text())
    total=cfg['generations']; seen=0;latest=[]
    for rank in range(4):
        files=sorted(d.glob(f'r{rank}-b*.json'))
        if not files:continue
        last=files[-1]
        before=int(last.stem.split('-b')[1])
        assert len(files)==before+1
        block=json.loads(last.read_text());assert 0<len(block)<=CHUNK
        seen+=before*CHUNK+len(block)
        latest.extend(block)
    status=Counter(x['finish'] for x in latest)
    print('BENCHMARK_PROGRESS',name,seen,total,'latest_completed_batches',len(latest),'end_reasons',dict(status))
    if (d/'summary.json').is_file():
        s=json.loads((d/'summary.json').read_text())
        print('SCORED',name,s['macro_average_pct'])
