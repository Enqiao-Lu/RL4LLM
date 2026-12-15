"""Freeze an immutable named copy of the completed step-168 inference weights."""
import os
import subprocess
import tempfile
from pathlib import Path
from interim_math500_v1 import AREA, checked_slot, read, stable
from evaluate import validate_weights

STEP = 168
TARGET = AREA/'retrospective-168-v1'

def versions(src):
    return {p.name:(s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            for p in src.iterdir() if p.is_file() for s in (p.stat(),)}

def freeze():
    if not TARGET.exists():
        ck = checked_slot(STEP)
        state = read(ck/'state.json')
        # Only a fully committed model can be frozen. Detect even in-place shard writes.
        old = versions(ck/'policy')
        staging = Path(tempfile.mkdtemp(prefix='.retro168-',dir=AREA))
        subprocess.run(['cp','-a','--reflink=auto',str(ck/'policy'),str(staging/'policy')],check=True,timeout=95)
        validate_weights(staging/'policy','rl')
        assert old == versions(ck/'policy') and state == read(checked_slot(STEP)/'state.json')
        assert {f:v[1] for f,v in old.items()} == {f:v[1] for f,v in versions(staging/'policy').items()}
        stable(staging/'state.json',state)
        os.rename(staging,TARGET)
    validate_weights(TARGET/'policy','rl')
    assert read(TARGET/'state.json')['step']==STEP
    print('RETRO_CHECKPOINT_VERIFIED',STEP,len(list((TARGET/'policy').glob('*.safetensors'))),flush=True)

if __name__=='__main__':freeze()

