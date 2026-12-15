from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

DATA = Path("/data/EnqiaoLu/treerl-sft")
CODE = Path(__file__).resolve().parent
DS_REV = "137595d2bcb16ef9791d67f3a6753acfe6ab30cd"
MODEL_REV = "97e1e76335b7017d8f67c08a19d103c0504298c9"
os.umask(0o077)
for key, sub in (("HF_HOME","hf"),("UV_CACHE_DIR","uv-cache"),("PIP_CACHE_DIR","pip-cache")):
    os.environ[key] = str(DATA / sub)
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "90"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
DATA.mkdir(parents=True,exist_ok=True)
(DATA/"wandb-home").mkdir(mode=0o700,exist_ok=True)

def assets():
    from huggingface_hub import hf_hub_download, snapshot_download
    t1 = hf_hub_download(repo_id="zai-org/T1", repo_type="dataset", filename="sft.jsonl", revision=DS_REV, token=False, local_dir=DATA/"T1")
    with open(t1,"rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()=="46c23cfeac977b4b1f2206b162502f80e68929f97ada5a1a10d8392544b239cc","T1 checksum mismatch"
    with open(t1,encoding="utf8") as f:
        count=0
        for line in f:
            row=json.loads(line)
            assert all(isinstance(row.get(k),str) and row[k].strip() for k in ("prompt","response")), ("invalid SFT row",count)
            count+=1
    print("T1 verified samples",count,flush=True)
    model=Path(snapshot_download("Qwen/Qwen2.5-14B",revision=MODEL_REV,token=False,local_dir=DATA/"Qwen2.5-14B",allow_patterns=["*.json","*.safetensors","merges.txt","vocab.json","LICENSE"],max_workers=4))
    shards=set(json.loads((model/"model.safetensors.index.json").read_text())["weight_map"].values())
    from huggingface_hub import HfApi
    files=HfApi().model_info("Qwen/Qwen2.5-14B",revision=MODEL_REV,files_metadata=True,token=False).siblings
    matches={f.rfilename:f for f in files if f.rfilename in shards}
    assert len(matches)==len(shards)==8
    for name,meta in sorted(matches.items()):
        path=model/name
        assert path.stat().st_size==meta.size
        with path.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==meta.lfs.sha256, name
    print("Qwen2.5-14B verified all model shards",len(shards),flush=True)
def environment():
    venv=CODE/".venv"
    if not (venv/"bin/python").is_file():
        subprocess.run(["uv","venv","--system-site-packages","--python",sys.executable,str(venv)],check=True)
    # Keep the container-specific NVIDIA build of PyTorch.
    import importlib.metadata as im
    constraint=DATA/'torch-version.txt'
    required='torch=='+im.version('torch')+'\n'
    if constraint.exists():
        assert constraint.read_text()==required
    else:
        with constraint.open("x") as f:f.write(required)
    packages=["transformers==4.57.6","accelerate==1.12.0","deepspeed==0.18.5","wandb==0.23.1"]
    # pip's resolver recognizes inherited packages in a system-site-packages venv.
    env={**os.environ,"DS_BUILD_OPS":"0","PIP_DISABLE_PIP_VERSION_CHECK":"1"}
    subprocess.run([str(venv/"bin/python"),"-m","pip","install","--no-build-isolation","--constraint",str(constraint),*packages],env=env,check=True)
    subprocess.run([str(venv/"bin/python"),"-c","import torch, wandb, accelerate, deepspeed; from transformers import Trainer, AutoModelForCausalLM; print('SFT environment ready',torch.__version__,wandb.__version__)"],env=env,check=True)
with ThreadPoolExecutor(max_workers=2) as pool:
    jobs=[pool.submit(f) for f in (assets,environment)]
    for j in jobs:j.result()
print("SFT_PREP_READY",flush=True)

