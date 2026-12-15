"""Four-rank SFT or full-parameter TRL GRPO; each launch writes to a fresh attempt."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys

from adaptive_data import CODE_INSTRUCTION, MATH_INSTRUCTION, write
from evaluate import BASE, validate_weights

HERE=Path(__file__).resolve().parent
EVAL=HERE/'.eval-venv/bin/python'


def sft_tokens(tokenizer,rows,domain,seed):
    random.Random(seed).shuffle(rows)
    result=[]
    for r in rows:
        instruction=CODE_INSTRUCTION if domain=='livecodebench' else MATH_INSTRUCTION
        user=[dict(role='user',content=r['q']+instruction)]
        prefix=tokenizer.apply_chat_template(user,tokenize=True,add_generation_prompt=True)
        complete=tokenizer.apply_chat_template(user+[dict(role='assistant',content=r['a'])],tokenize=True)
        if len(complete)>8192 or len(complete)<=len(prefix):
            continue
        if complete[:len(prefix)]!=prefix:
            raise ValueError('Incompatible assistant prefix')
        result.append(dict(input_ids=complete,prompt_len=len(prefix),source_id=r['source_id']))
        if len(result)==512: break
    if len(result)<32: raise RuntimeError('Too few complete supervised targets')
    return result


def inputs(args):
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    rows=[json.loads(l) for l in args.pool.read_text().splitlines()]
    if args.mode=='grpo':
        prepared=[dict(prompt=[dict(role='user',content=r['q']+MATH_INSTRUCTION)],answer=r['a']) for r in rows]
        return tok, Dataset.from_list(prepared), None
    items=sft_tokens(tok,rows,args.domain,args.seed)
    if int(os.environ['RANK'])==0:
        write(args.out/'sft-examples.json',dict(seed=args.seed,selected=[r['source_id'] for r in items]))
    def collate(items):
        data=[torch.tensor(x['input_ids']) for x in items]
        ids=torch.nn.utils.rnn.pad_sequence(data,batch_first=True,padding_value=tok.pad_token_id)
        labels=ids.clone()
        mask=torch.zeros_like(ids)
        for i,(entry,seq) in enumerate(zip(items,data)):
            mask[i,:len(seq)]=1
            labels[i,:entry['prompt_len']]=-100
            labels[i,len(seq):]=-100
        return dict(input_ids=ids,labels=labels,attention_mask=mask)
    return tok,Dataset.from_list(items),collate


def grade(completions,answer,**kwargs):
    payload=[(x[0]['content'] if isinstance(x,list) else x,g) for x,g in zip(completions,answer,strict=True)]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    env.pop('PYTHONPATH',None)
    resp=subprocess.run([str(EVAL),str(HERE/'adaptive_train.py'),'grade'],input=json.dumps(payload),
                        capture_output=True,text=True,env=env,check=True,timeout=160)
    scores=json.loads(resp.stdout.strip().splitlines()[-1])
    assert len(scores)==len(payload) and all(x in (0.,1.) for x in scores)
    return scores


def main():
    import torch
    import torch.distributed as dist
    rank=int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE'])!=4: raise RuntimeError('Four ranks required')
    torch.cuda.set_device(rank)
    total=torch.cuda.get_device_properties(rank).total_memory
    gib=float(os.environ['GPU_MEMORY_LIMIT_GIB'])
    assert 0<gib<=128 and gib*1024**3<=total
    torch.cuda.set_per_process_memory_fraction((gib-3)*1024**3/total,rank)
    from transformers import AutoModelForCausalLM,Trainer,TrainerCallback,TrainingArguments,set_seed
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['sft','grpo'])
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--pool',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--domain',default='grpo')
    parser.add_argument('--boundary',type=int)
    parser.add_argument('--resume',type=Path)
    a=parser.parse_args()
    rl=a.mode=='grpo'
    set_seed(a.seed)
    class Record(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kwargs):
            if state.is_world_process_zero and logs:
                with (a.out/'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(dict(step=state.global_step,metrics=logs),default=str)+'\n')
        def on_step_end(self,args,state,control,**kwargs):
            if rl and state.global_step==a.boundary:
                control.should_save=True
                control.should_training_stop=True
        def on_save(self,args,state,control,**kwargs):
            if dist.is_initialized(): dist.barrier()
            if state.is_world_process_zero:
                ck=a.out/f'checkpoint-{state.global_step}'
                validate_weights(ck,'rl')
                assert json.loads((ck/'trainer_state.json').read_text())['global_step']==state.global_step
                if rl and not list(ck.glob('global_step*/*optim_states.pt')):
                    raise RuntimeError('GRPO optimizer checkpoint missing')
                write(ck/'adaptive-complete.json',dict(step=state.global_step,mode=a.mode,parent=str(a.model)))
                print('CHECKPOINT_VERIFIED',ck,flush=True)
            if dist.is_initialized(): dist.barrier()
    zero=dict(stage=3 if rl else 2,overlap_comm=False,reduce_scatter=True,reduce_bucket_size=50000000,contiguous_gradients=True)
    if rl: zero['stage3_gather_16bit_weights_on_model_save']=True
    ds=dict(bf16={'enabled':True},zero_optimization=zero,gradient_accumulation_steps='auto',
            gradient_clipping='auto',train_batch_size='auto',train_micro_batch_size_per_gpu='auto',zero_allow_untested_optimizer=True)
    shared=dict(output_dir=str(a.out),max_steps=2000 if rl else 16,per_device_train_batch_size=1,
                gradient_accumulation_steps=32 if rl else 8,learning_rate=1e-6 if rl else 2e-6,
                lr_scheduler_type='constant_with_warmup' if rl else 'constant',warmup_steps=20 if rl else 0,
                adam_beta2=.95,max_grad_norm=1.,optim='adamw_torch_fused',bf16=True,gradient_checkpointing=True,
                gradient_checkpointing_kwargs={'use_reentrant':False},deepspeed=ds,logging_steps=1,logging_first_step=True,
                logging_nan_inf_filter=False,save_steps=50 if rl else 16,save_strategy='steps',save_total_limit=None,
                save_only_model=not rl,save_safetensors=True,report_to='none',disable_tqdm=True,
                remove_unused_columns=False,seed=a.seed,data_seed=a.seed,ddp_timeout=1800)
    tok,data,collate=inputs(a)
    if rl:
        from trl import GRPOTrainer,GRPOConfig
        tok.padding_side='left'
        cfg=GRPOConfig(**shared,loss_type='grpo',num_generations=8,num_iterations=1,steps_per_generation=4,
                       scale_rewards='group',epsilon=.2,beta=.0001,max_prompt_length=2048,max_completion_length=8192,
                       temperature=1.,top_p=.95,use_vllm=False,
                       model_init_kwargs={'dtype':'bfloat16','attn_implementation':'sdpa','local_files_only':True})
        trainer=GRPOTrainer(model=str(a.model),args=cfg,reward_funcs=grade,train_dataset=data,processing_class=tok,callbacks=[Record()])
    else:
        cfg=TrainingArguments(**shared)
        model=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)
        model.config.use_cache=False
        trainer=Trainer(model=model,args=cfg,train_dataset=data,data_collator=collate,processing_class=tok,callbacks=[Record()])
    if rank==0:
        print('TRAIN_START',a.mode,a.domain,'examples',len(data),'parent',a.model,'until',a.boundary or 16,flush=True)
    trainer.train(resume_from_checkpoint=str(a.resume) if a.resume else None)
    assert trainer.state.global_step==(a.boundary if rl else 16)

if __name__=='__main__':
    if sys.argv[1:] == ['grade']:
        from score_eval import math_score
        print(json.dumps([float(math_score(s,g)[0]) for s,g in json.load(sys.stdin)]))
    else:
        main()
