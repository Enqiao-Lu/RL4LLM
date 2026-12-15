"""Provide vLLM numeric CUDA ordinals after verifying the assigned UUIDs twice."""
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

def normalize(x):
    return str(x).strip().lower().removeprefix('gpu-')
def main():
    inherited=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(inherited)==4 and len(set(inherited))==4
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id','--format=csv,noheader'],text=True)
    table={int(i):(normalize(u),bus.strip()) for i,u,bus in csv.reader(io.StringIO(raw))}
    allowed=[table[i][0] for i in range(4)]
    actual=[normalize(item) if item.startswith('GPU-') else table[int(item)][0] for item in inherited]
    assert actual==allowed,'Job UUID allocation must exactly match physical devices 0-3'
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0,1,2,3',DEEPSPEED_TIMEOUT='720')
    check="""import json, torch
assert torch.cuda.device_count()==4
print(json.dumps([str(torch.cuda.get_device_properties(i).uuid) for i in range(4)]))"""
    observed=json.loads(subprocess.check_output([sys.executable,'-c',check],env=env,text=True).splitlines()[-1])
    if [normalize(u) for u in observed]!=allowed:
        raise RuntimeError('The numeric CUDA mask would change the physical allocation')
    # Check the actual architecture import on the same mask each worker will use.
    one={**env,'CUDA_VISIBLE_DEVICES':'0'}
    subprocess.run([sys.executable,'-c','from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM'],env=one,check=True)
    print('GPU_IDENTITIES_AND_QWEN_VERIFIED',json.dumps(allowed),flush=True)
    os.execve(sys.executable,[sys.executable,'-u','run_300_port_retry.py'],env)
if __name__=='__main__':main()
