import os,subprocess,sys
from pathlib import Path
os.umask(0o077)
code=Path(__file__).resolve().parent
data=Path('/data/EnqiaoLu/treerl-reproduction-r1')
data.mkdir(exist_ok=True,parents=True)
os.environ.update(CUDA_VISIBLE_DEVICES='',UV_CACHE_DIR=str(data/'uv-cache'),PIP_CACHE_DIR=str(data/'pip-cache'),UV_HTTP_TIMEOUT='180',UV_CONCURRENT_DOWNLOADS='4',UV_LINK_MODE='copy')
venv=code/'.eval-venv'
if not (venv/'bin/python').exists():
    subprocess.run(['uv','venv','--python',sys.executable,str(venv)],check=True)
subprocess.run(['uv','pip','install','--python',str(venv/'bin/python'),'vllm==0.11.2','math-verify[antlr4_13_2]==0.8.0','pyarrow==19.0.1','requests'],check=True)
subprocess.run([str(venv/'bin/python'),'-c','from importlib.metadata import version; from math_verify import parse,verify; import vllm; print("EVAL_ENV_VERIFIED",version("vllm"),version("math-verify"), flush=True)'],check=True)
