import argparse
import json
import os
import time
from pathlib import Path
import torch

rank = int(os.environ["LOCAL_RANK"])
if int(os.environ["WORLD_SIZE"]) != 4:
    raise RuntimeError("Expected four distributed processes.")
torch.cuda.set_device(rank)
budget = float(os.environ["GPU_MEMORY_LIMIT_GIB"])
total = torch.cuda.get_device_properties(rank).total_memory
if not 0 < budget * 1024**3 <= total:
    raise RuntimeError("The assigned GPU memory budget exceeds physical capacity.")
torch.cuda.set_per_process_memory_fraction(budget * 1024**3 / total, rank)

from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
import wandb

root = Path("/data/EnqiaoLu/treerl-sft")
parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
out = args.output
model_dir = root / "Qwen2.5-14B"
set_seed(42)
tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
dataset = load_from_disk(str(root/"t1-qwen14b-tokens-r1"))
assert len(dataset) == 10005
def collate(items):
    sequences = [torch.tensor(x["input_ids"], dtype=torch.long) for x in items]
    ids = torch.nn.utils.rnn.pad_sequence(sequences,batch_first=True,padding_value=tokenizer.pad_token_id)
    labels = ids.clone()
    mask = torch.zeros_like(ids)
    for i,(item,seq) in enumerate(zip(items,sequences)):
        mask[i,:len(seq)] = 1
        labels[i,:item["prompt_length"]] = -100
        labels[i,len(seq):] = -100
    return {"input_ids":ids, "attention_mask":mask, "labels":labels}

recipe = {"base":"Qwen/Qwen2.5-14B","dataset":"zai-org/T1:sft.jsonl","examples":10005,"epochs":2,"global_batch":32,"micro_batch":1,"accumulation":8,"learning_rate":1e-5,"warmup_ratio":0.03,"scheduler":"cosine","save_optimizer_steps":500,"memory_limit_gib":budget}
class Curves(TrainerCallback):
    def __init__(self):
        self.run = None
        self.last_try = 0.
        self.history = out/"metrics.jsonl"
        self.sent = 0
    def connect(self):
        if self.run or time.monotonic() - self.last_try < 30:
            return
        if not (os.getenv("WANDB_API_KEY") or Path(os.environ["NETRC"]).is_file() or (Path(os.environ["HOME"])/".config/wandb/credentials.json").is_file()):
            return
        self.last_try = time.monotonic()
        try:
            self.run = wandb.init(project="treerl-sft", name=out.name, dir=str(out), config=recipe, save_code=False, mode="online",settings=wandb.Settings(init_timeout=25,disable_git=True))
            if not self.run.url:
                raise RuntimeError("Missing run URL")
            (out/"wandb-url.txt").write_text(self.run.url+"\n")
            print("WANDB_RUN",self.run.url,flush=True)
        except Exception as e:
            print("WANDB_ONLINE_PENDING",type(e).__name__,flush=True)
            self.run = None
    def flush(self):
        if self.run and self.history.exists():
            with self.history.open() as f:
                f.seek(self.sent)
                for line in f:
                    row=json.loads(line)
                    self.run.log(row["metrics"],step=row["step"])
                self.sent=f.tell()
    def on_train_begin(self,args,state,control,**kwargs):
        if state.is_world_process_zero:
            print("SFT_STARTED",json.dumps(recipe), "planned_optimizer_steps",state.max_steps,flush=True)
            self.connect()
    def on_log(self,args,state,control,logs=None,**kwargs):
        if not state.is_world_process_zero or not logs: return
        metrics={"train/"+k:v for k,v in logs.items() if isinstance(v,(int,float))}
        if not metrics: return
        with self.history.open("a") as f:
            f.write(json.dumps({"step":state.global_step,"metrics":metrics})+"\n")
        self.connect()
        self.flush()
    def on_train_end(self,args,state,control,**kwargs):
        if state.is_world_process_zero and self.run:
            self.flush()
            self.run.finish()


class CheckpointTimeout(TrainerCallback):
    def on_train_begin(self,args,state,control,**kwargs):
        import datetime
        import torch.distributed as dist
        from torch.distributed import distributed_c10d as c10d
        timeout=datetime.timedelta(hours=12)
        for group in list(c10d._world.pg_map):
            c10d._set_pg_timeout(timeout,group)
        assert dist.get_backend()=='nccl' and state.global_step==500
        if state.is_world_process_zero:
            print('SFT_RESUMED_AT',state.global_step,'PG_TIMEOUT_SECONDS',timeout.total_seconds(),flush=True)

# Accelerate 1.12 creates a new DataLoaderShard with iteration zero when skipping.
# Carry the original epoch to the replacement before consuming any examples.
import transformers.trainer as hf_trainer
before_skip=hf_trainer.skip_first_batches
def skip_restoring_epoch(loader, count, *args, **kwargs):
    epoch=loader.iteration
    assert epoch==1 and count==(500-313)*8, (epoch,count)
    subset=before_skip(loader, count, *args, **kwargs)
    subset.set_epoch(epoch)
    if rank==0:
        print('SFT_SAMPLER_RESTORED',epoch,count,flush=True)
    return subset
hf_trainer.skip_first_batches=skip_restoring_epoch

ds_config={"bf16":{"enabled":True},"zero_optimization":{"stage":2,"overlap_comm":False,"reduce_scatter":True,"reduce_bucket_size":50000000,"allgather_bucket_size":50000000,"contiguous_gradients":True},"gradient_accumulation_steps":"auto","gradient_clipping":"auto","train_batch_size":"auto","train_micro_batch_size_per_gpu":"auto","zero_allow_untested_optimizer":True}
config=TrainingArguments(output_dir=str(out), num_train_epochs=2, per_device_train_batch_size=1, gradient_accumulation_steps=8, learning_rate=1e-5, lr_scheduler_type="cosine", warmup_ratio=0.03, adam_beta1=0.9, adam_beta2=0.95, weight_decay=0., max_grad_norm=1., optim="adamw_torch_fused", bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant":False}, deepspeed=ds_config, logging_steps=1, logging_first_step=True, logging_nan_inf_filter=False, save_strategy="steps", save_steps=500, save_total_limit=None, save_only_model=False, save_safetensors=True, report_to="none", disable_tqdm=True, remove_unused_columns=False, seed=42, data_seed=42, ddp_timeout=43200)
model=AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
model.config.use_cache=False
trainer=Trainer(model=model,args=config,train_dataset=dataset,data_collator=collate,processing_class=tokenizer,callbacks=[Curves(),CheckpointTimeout()])
trainer.train(resume_from_checkpoint='/data/EnqiaoLu/treerl-sft/runs/treerl-q14-sft-01/checkpoint-500')
assert trainer.state.global_step==626
trainer.save_state()
if trainer.is_world_process_zero():
    print("SFT_FINISHED",trainer.state.global_step,flush=True)

