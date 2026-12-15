import json
from pathlib import Path
from evaluate import ROOT,SFT
run=ROOT/'rl-300'
if (SFT.parent/'recovery-verification.json').is_file():print('SFT_VERIFIED')
if (ROOT/'comparison-base-sft-exact-unseen.json').is_file():print('PAIRED_VERIFIED')
if (ROOT/'comparison-rl300-exact-unseen.json').is_file():print('FINAL_VERIFIED')
points=[]
for file in sorted(run.glob('update-*/complete.json')):
    item=json.loads(file.read_text())
    points.append([item['step'],round(100*item['training_correct_fraction'],5),item['kl_to_sft'],item['loss'],item['grad_norm'],int(file.stat().st_mtime)])
if points:print(str(run/f'update-{points[-1][0]:03d}'/'complete.json'))
print('CURVE_JSON',json.dumps(points,separators=(',',':')))
