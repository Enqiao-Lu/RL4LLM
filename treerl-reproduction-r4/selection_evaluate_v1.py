import argparse
from pathlib import Path
import hashlib, json, os, random, subprocess, sys, tempfile
ROOT=Path("/data/EnqiaoLu/treerl-reproduction-r1")
BASE=Path("/data/EnqiaoLu/treerl-sft/Qwen2.5-14B")
SFT=Path("/data/EnqiaoLu/treerl-sft/runs/treerl-q14-sft-resume500-r2/checkpoint-626")
REPEATS={"math500":3,"omni500_public":3,"aime2024":32,"amc":1,"olympiad":1,"livecodebench":1}
MAX_NEW=8192
CHUNK=48
def write_new(path,obj):
    with tempfile.NamedTemporaryFile("w",dir=path.parent,encoding="utf8",delete=False) as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False)
        f.flush();os.fsync(f.fileno())
        src=f.name
    if path.exists():raise FileExistsError(path)
    os.rename(src,path)
def source():
    p=ROOT/"benchmarks"/"tasks.jsonl"
    with p.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()=="6595d6c32d092ebef5e82aee539cc850d0075ee0b85b60ac3053aa2540f23f5f"
    return [json.loads(x) for x in p.read_text().splitlines()]
def schedule(rows):
    work=[(i,rep) for i,r in enumerate(rows) for rep in range(REPEATS[r["benchmark"]])]
    random.Random(42).shuffle(work)
    return work
def messages(row):
    q=row["question"]
    if row["benchmark"]=="livecodebench":
        starter=row.get("starter_code")
        interface=("Use this starter interface:\n```python\n"+starter+"\n```" if starter else "Read standard input and write the requested output to standard output.")
        q=q+"\n\n"+interface+"\nReturn your complete Python 3 solution in a single Python code block."
    else:
        q=q+"\n\nPlease reason step by step and put your final answer in \\boxed{}."
    return [{"role":"user","content":q}]
def validate_weights(path,kind):
    if not (path/"config.json").is_file(): raise FileNotFoundError(path/'config.json')
    index=path/"model.safetensors.index.json"
    if index.exists():
        files=set(json.loads(index.read_text())["weight_map"].values())
        assert files and all((path/f).is_file() and (path/f).stat().st_size>0 for f in files)
    else: assert (path/"model.safetensors").stat().st_size>0
    if kind=="sft":assert json.loads((path/"trainer_state.json").read_text())["global_step"]==626
def run_worker(a,rows,jobs,model,out):
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    import torch
    assert torch.cuda.device_count()==1
    gib=float(os.environ["GPU_MEMORY_LIMIT_GIB"])
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(gib*1024**3/total,0)
    util=min(0.78,(gib-4)*1024**3/total)
    llm=LLM(model=str(model),tokenizer=str(BASE),dtype="bfloat16",tensor_parallel_size=1,gpu_memory_utilization=util,max_model_len=24576,max_num_seqs=64,max_num_batched_tokens=8192,enable_prefix_caching=False,enforce_eager=True,seed=42,disable_log_stats=True)
    print('EVAL_ENGINE_READY',a.model,a.rank,'allocator_GiB',gib,'vllm_utilization',util,flush=True)
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    stop=list({tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")})
    sampling=SamplingParams(temperature=0,top_p=1.0,n=1,max_tokens=MAX_NEW,stop_token_ids=stop)
    for chunk,begin in enumerate(range(0,len(jobs),CHUNK)):
        batch=jobs[begin:begin+CHUNK]
        path=out/f"r{a.rank}-b{chunk:03d}.json"
        if path.exists():
            cached=json.loads(path.read_text())
            assert [(x['row'],x['rep']) for x in cached]==batch
            continue
        prompts=[{"prompt_token_ids":tok.apply_chat_template(messages(rows[i]),add_generation_prompt=True,tokenize=True)} for i,rep in batch]
        if max(len(p["prompt_token_ids"]) for p in prompts)+MAX_NEW>24576:raise ValueError("Context exceeds configured evaluation limit")
        generations=llm.generate(prompts,sampling,use_tqdm=False)
        assert len(generations)==len(batch)
        block=[]
        for (idx,rep),gen in zip(batch,generations):
            answer=gen.outputs[0]
            block.append({"row":idx,"rep":rep,"id":rows[idx]['id'],"benchmark":rows[idx]['benchmark'],"completion":answer.text,"tokens":len(answer.token_ids),"finish":answer.finish_reason})
        write_new(path,block)
        print("EVAL_BATCH",a.model,a.rank,chunk,len(block),flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",choices=["base","sft","rl"],required=True)
    ap.add_argument("--rl-model-path",type=Path)
    ap.add_argument("--rank",type=int)
    a=ap.parse_args()
    model={"base":BASE,"sft":SFT,"rl":a.rl_model_path}[a.model]
    if model is None:raise ValueError("Missing model directory")
    validate_weights(model,a.model)
    rows=source();plan=schedule(rows)
    if os.environ.get('TREERL_TERMINAL_MATH') == '1':
        from interim_math500_v1 import work,pred,LIMIT
        plan=work(rows)
    out=ROOT/"predictions"/os.environ["TREERL_SELECTION_LABEL"]
    if os.environ.get('TREERL_TERMINAL_MATH') == '1':
        out=pred(LIMIT)
    out.mkdir(parents=True,exist_ok=True)
    if a.rank is not None:
        run_worker(a,rows,plan[a.rank::4],model,out)
        return
    devices=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(devices)==4
    manifest={"schema":1,"model":str(model),"prompts":"identical Qwen chat template; no few-shot examples","decoding":"greedy","max_new_tokens":MAX_NEW,"repeats":REPEATS,"cases":len(rows),"generations":len(plan),"batch":CHUNK,"expected_shards":4,"vllm":"0.11.2","benchmarks_manifest":str(ROOT/"benchmarks"/"manifest.json")}
    if not (out/"config.json").exists():write_new(out/"config.json",manifest)
    else:assert json.loads((out/"config.json").read_text())==manifest
    procs=[]
    for rank,device in enumerate(devices):
        env={**os.environ,"CUDA_VISIBLE_DEVICES":device,"VLLM_WORKER_MULTIPROC_METHOD":"spawn","VLLM_NO_USAGE_STATS":"1","DO_NOT_TRACK":"1","OMP_NUM_THREADS":"3","HF_HUB_OFFLINE":"1","HF_HOME":str(ROOT/"eval-hf-cache"),"XDG_CACHE_HOME":str(ROOT/"cache"/f"r{rank}"),"TOKENIZERS_PARALLELISM":"false","PYTHONUNBUFFERED":"1"}
        p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],"--rank",str(rank)],env=env)
        procs.append(p)
    results=[p.wait() for p in procs]
    if any(results): raise RuntimeError(f"Evaluation workers exited {results}")
    print("ALL_PREDICTIONS_READY",a.model,len(plan),flush=True)
if __name__=="__main__":main()
