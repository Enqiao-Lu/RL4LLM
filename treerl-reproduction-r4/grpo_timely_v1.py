"""Four-card GRPO with bounded feedback on excessively long correct answers."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import torch
from datasets import Dataset
from transformers import AutoTokenizer, TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer, __version__ as trl_version

from adaptive_data_v2 import MATH_INSTRUCTION, write
from adaptive_train import grade
from evaluate import validate_weights


def configure_tokenizer(anchor):
    tok = AutoTokenizer.from_pretrained(anchor, local_files_only=True)
    chat, doc = (tok.convert_tokens_to_ids(s) for s in ('<|im_end|>', '<|endoftext|>'))
    if (chat, doc, tok.pad_token_id) != (151645, 151643, 151643):
        raise ValueError('Unexpected Qwen chat vocabulary or padding token')
    user = [{'role': 'user', 'content': '1+1?'}]
    prefix = tok.apply_chat_template(user, tokenize=True, add_generation_prompt=True)
    full = tok.apply_chat_template(user+[{'role':'assistant','content':'2'}], tokenize=True)
    if full[:len(prefix)] != prefix or full[len(prefix):] != tok.encode('2<|im_end|>\n', add_special_tokens=False):
        raise ValueError('Generation prefix or supervised turn terminator changed')
    tok.eos_token = '<|im_end|>'
    tok.padding_side = 'left'
    tok.truncation_side = 'left'
    return tok


def trim_generated(ids, chat, doc, limit):
    for i, token in enumerate(ids):
        if token == chat or token == doc:
            return ids[:i+1]
    if len(ids) != limit:
        raise ValueError('Short generation without a terminal token')
    return ids


def prompt_order(size, count):
    # Materialize the entire seeded 2,000-step draw schedule. TRL's unshuffled
    # repeat sampler can then skip to any optimizer checkpoint without RNG replay.
    if size<16 or count%16: raise ValueError('Expected complete 16-prompt groups')
    generator=torch.Generator().manual_seed(42)
    indices=[]
    while len(indices)<count:
        permutation=torch.randperm(size,generator=generator).tolist()
        indices.extend(permutation[:size//16*16])
    return indices[:count]


class ChatGRPOTrainer(GRPOTrainer):
    def _generate_single_turn(self, prompts, images):
        prompt_ids, rows, logprobs, kwargs = super()._generate_single_turn(prompts, images)
        if self.use_vllm or self.use_transformers_paged or logprobs is not None:
            raise RuntimeError('Expected native Transformers sampling')
        chat, doc = self.eos_token_id, self.pad_token_id
        kept = [trim_generated(ids, chat, doc, self.max_completion_length) for ids in rows]
        stats = [len(kept), sum(x[-1]==chat for x in kept), sum(x[-1]==doc for x in kept),
                 sum(x[-1] not in (chat,doc) for x in kept), sum(map(len,kept))]
        totals = self.accelerator.gather(torch.tensor([stats], device=self.accelerator.device)).sum(0).tolist()
        if self.accelerator.is_main_process and self.model.training:
            event = dict(after_step=self.state.global_step, responses=totals[0], chat_end=totals[1],
                         document_end=totals[2], length_limit=totals[3], generated_tokens=totals[4])
            with (Path(self.args.output_dir)/'rollouts.jsonl').open('a') as f:
                print(json.dumps(event), file=f)
            print('ROLLOUT_TERMINATION', json.dumps(event), flush=True)
        return prompt_ids, kept, logprobs, kwargs


def answers_with_eos(completions, completion_ids, answer, **kwargs):
    # Only grade text from a completed assistant turn. Length-limited answers get zero.
    out = [0.] * len(completions)
    selected = [(i, c, a) for i, (c, ids, a) in enumerate(zip(completions, completion_ids, answer, strict=True))
                if ids and ids[-1] in (151645, 151643)]
    if selected:
        scores = grade([c for _,c,_ in selected], [a for _,_,a in selected])
        for (i,_,_), score in zip(selected, scores, strict=True):
            out[i] = score
    return out


SOFT_START = 2048
TOKEN_LIMIT = 8192
MAX_CORRECT_COST = 0.20
CUTOFF_COST = 0.25


def length_cost(completion_ids, **kwargs):
    costs = []
    for ids in completion_ids:
        if not ids or ids[-1] not in (151645, 151643):
            costs.append(-CUTOFF_COST)
        else:
            tail = min(1., max(0., (len(ids) - SOFT_START) / (TOKEN_LIMIT - SOFT_START)))
            costs.append(-MAX_CORRECT_COST * tail)
    return costs


def reward_components(raw, group_size):
    # TRL has gathered all ranks. Reproduce the original standardized correctness
    # advantage; add a separately bounded cost after that normalization.
    correct = raw[:, 0].reshape(-1, group_size)
    mean = correct.mean(dim=1, keepdim=True)
    base = (correct - mean) / (correct.std(dim=1, keepdim=True) + 1e-4) + mean
    cost = raw[:, 1]
    applied = torch.where(cost == -CUTOFF_COST, cost, cost * raw[:, 0])
    return torch.stack((base.flatten(), applied), dim=1)


class TimelyGRPOTrainer(ChatGRPOTrainer):
    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        raw = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        if self.scale_rewards != 'none' or len(self.reward_funcs) != 2:
            raise RuntimeError('Expected centered-only TRL advantages and two reward components')
        result = reward_components(raw, self.num_generations)
        metrics = self._metrics['train' if self.model.training else 'eval']
        metrics['outcome/accuracy'].append(raw[:, 0].mean().item())
        metrics['timeliness/penalized_fraction'].append((result[:, 1] < 0).float().mean().item())
        metrics['timeliness/cutoff_fraction'].append((raw[:, 1] == -CUTOFF_COST).float().mean().item())
        return result


def verify_trainer(trainer):
    tok = trainer.processing_class
    if (trl_version != '0.24.0' or trainer.eos_token_id != 151645 or trainer.pad_token_id != 151643
            or tok.eos_token_id != trainer.eos_token_id or tok.pad_token_id != trainer.pad_token_id
            or list(trainer.generation_config.eos_token_id) != [151645,151643]
            or not trainer.generation_config.use_cache):
        raise RuntimeError('Generation stopping, masking, tokenizer or library mismatch')


def recovery_files(ck, step):
    parts=ck/f'global_step{step}'
    model_files=list(parts.glob('*model_states.pt'))
    optim_files=list(parts.glob('*optim_states.pt'))
    rng=list(ck.glob('rng_state_*.pth'))
    if not model_files or len(optim_files)!=4 or len(rng)!=4:
        raise ValueError('Missing distributed model, optimizer or RNG state')
    files=model_files+optim_files+rng+[ck/'latest',ck/'trainer_state.json']
    state=torch.load(model_files[0],map_location='cpu',mmap=True,weights_only=False)
    if int(state['global_steps'])!=step:
        raise ValueError('DeepSpeed optimizer and Trainer step counters differ')
    scheduler=ck/'scheduler.pt'
    if scheduler.is_file():
        files.append(scheduler)
    else:
        if not state.get('lr_scheduler'):
            raise ValueError('Missing optimizer schedule')
    sizes={str(p.relative_to(ck)):p.stat().st_size for p in files}
    if not all(sizes.values()):
        raise ValueError('Empty recovery artifact')
    return sizes


def checked_checkpoint(ck, step, anchor):
    validate_weights(ck, 'rl')
    state = json.loads((ck/'trainer_state.json').read_text())
    if state['global_step'] != step or (ck/'latest').read_text().strip() != f'global_step{step}':
        raise ValueError('Inconsistent trainer/DeepSpeed checkpoint')
    sizes=recovery_files(ck,step)
    if json.loads((ck/'generation_config.json').read_text())['eos_token_id'] != [151645,151643]:
        raise ValueError('Exported model has incompatible stop tokens')
    if AutoTokenizer.from_pretrained(ck, local_files_only=True).eos_token_id != 151645:
        raise ValueError('Exported tokenizer has incompatible EOS')
    return dict(step=step, anchor=str(anchor), protocol='timely-v1',files=sizes)


class Progress(TrainerCallback):
    def __init__(self, out, anchor, boundary):
        self.out, self.anchor, self.boundary = out, anchor, boundary

    def on_train_begin(self, args, state, control, model, **kwargs):
        engine=self.trainer.model_wrapped
        if (engine.gradient_accumulation_steps()!=args.gradient_accumulation_steps
                or engine.train_batch_size()!=args.gradient_accumulation_steps*4):
            raise RuntimeError('DeepSpeed engine batch size differs from the planned four-rank batch')
        # HF can align the model's stop tokens with the single EOS on the tokenizer.
        model.generation_config.eos_token_id = [151645,151643]
        model.generation_config.pad_token_id = 151643
        model.generation_config.use_cache = True

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.boundary:
            control.should_training_stop = True
            control.should_save = True

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs:
            if any(not math.isfinite(float(v)) for v in logs.values() if isinstance(v,(int,float))):
                raise ValueError('Nonfinite GRPO metric')
            with (self.out/'metrics.jsonl').open('a') as f:
                print(json.dumps(dict(step=state.global_step,metrics=logs)), file=f)

    def on_save(self, args, state, control, **kwargs):
        torch.distributed.barrier()
        if state.is_world_process_zero:
            ck = self.out/f'checkpoint-{state.global_step}'
            write(ck/'verified.json', checked_checkpoint(ck,state.global_step,self.anchor))
            print('VERIFIED_CHECKPOINT', ck, flush=True)
        torch.distributed.barrier()


def train(args):
    rank = int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 4:
        raise RuntimeError('Exactly four ranks required')
    torch.cuda.set_device(rank)
    budget = float(os.environ['GPU_MEMORY_LIMIT_GIB'])
    total = torch.cuda.get_device_properties(rank).total_memory
    if not 3 < budget <= 128 or budget*1024**3 > total:
        raise ValueError('Invalid per-card memory limit')
    torch.cuda.set_per_process_memory_fraction((budget-3)*1024**3/total, rank)
    set_seed(42)
    tokenizer = configure_tokenizer(args.anchor)
    with args.pool.open() as f:
        rows = [json.loads(line) for line in f]
    prepared=[dict(prompt=[dict(role='user',content=r['q']+MATH_INSTRUCTION)],answer=r['a']) for r in rows]
    eligible=[]
    for i in range(0,len(prepared),128):
        chunk=prepared[i:i+128]
        ids=tokenizer.apply_chat_template([r['prompt'] for r in chunk],tokenize=True,add_generation_prompt=True)
        eligible.extend(r for r,seq in zip(chunk,ids,strict=True) if len(seq)<=2048)
    indices=prompt_order(len(eligible),32 if args.smoke else 32000)
    data=Dataset.from_list(eligible).select(indices)
    ds = dict(bf16={'enabled':True},zero_optimization=dict(stage=3,overlap_comm=False,reduce_scatter=True,
              reduce_bucket_size=50000000,contiguous_gradients=True,stage3_gather_16bit_weights_on_model_save=True),
              gradient_accumulation_steps='auto',gradient_clipping='auto',train_batch_size='auto',
              train_micro_batch_size_per_gpu='auto',zero_allow_untested_optimizer=True)
    generation={'eos_token_id':[151645,151643],'use_cache':True}
    if args.smoke:
        generation['forced_eos_token_id']=151645
    config = GRPOConfig(output_dir=str(args.out),max_steps=2 if args.smoke else 2000,per_device_train_batch_size=1,
             gradient_accumulation_steps=4 if args.smoke else 32,learning_rate=1e-6,lr_scheduler_type='constant_with_warmup',warmup_steps=0 if args.smoke else 20,
             adam_beta2=.95,max_grad_norm=1.,optim='adamw_torch_fused',bf16=True,gradient_checkpointing=True,
             gradient_checkpointing_kwargs={'use_reentrant':False},deepspeed=ds,logging_steps=1,logging_first_step=True,
             logging_nan_inf_filter=False,save_steps=1 if args.smoke else 50,save_strategy='steps',save_total_limit=None,save_only_model=False,
             save_safetensors=True,report_to='none',disable_tqdm=True,remove_unused_columns=False,seed=42,data_seed=42,
             ddp_timeout=1800,loss_type='grpo',num_generations=8,num_iterations=1,steps_per_generation=4,
             scale_rewards='none',epsilon=.2,beta=.0001,max_prompt_length=2048,max_completion_length=4 if args.smoke else TOKEN_LIMIT,
             temperature=1.,top_p=.95,use_vllm=False,shuffle_dataset=False,generation_kwargs=generation,
             model_init_kwargs={'dtype':'bfloat16','attn_implementation':'sdpa','local_files_only':True})
    if args.resume:
        step=int(args.resume.name.split('-')[-1])
        if checked_checkpoint(args.resume,step,args.anchor)!=json.loads((args.resume/'verified.json').read_text()):
            raise ValueError('Resume checkpoint contents changed')
    progress=Progress(args.out,args.anchor,args.boundary)
    trainer = TimelyGRPOTrainer(model=str(args.anchor), args=config,reward_funcs=[answers_with_eos, length_cost],train_dataset=data,
                              processing_class=tokenizer,callbacks=[progress])
    progress.trainer=trainer
    verify_trainer(trainer)
    if config.generation_batch_size != 16 or config.gradient_accumulation_steps * 4 != (16 if args.smoke else 128):
        raise ValueError('Unexpected generation / optimizer batch')
    if rank==0:
        print('VERIFIED_GRPO_START', args.anchor, 'eligible',len(eligible),'overlength_excluded',len(rows)-len(eligible),'draws',len(data),
              'boundary', args.boundary, 'resume', args.resume, flush=True)
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    if trainer.state.global_step != args.boundary:
        raise RuntimeError('Incomplete GRPO segment')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('anchor','out','pool'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--boundary',type=int,required=True)
    ap.add_argument('--resume',type=Path)
    ap.add_argument('--smoke',action='store_true')
    train(ap.parse_args())
