"""Single synchronized TreeRL optimizer update. One rollout policy, one update."""
import datetime
import gc
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from tree_run import BASE, SFT, PER_RANK, LEAVES, slot, update_dir, policy_before, atomic_status

BETA = 1e-4
LR = 1.5e-6

def selected_logp(model, ids, prompt_len):
    h=model.model(input_ids=ids, use_cache=False).last_hidden_state[0,prompt_len-1:-1]
    actions=ids[0,prompt_len:]
    assert len(h) == len(actions) > 0
    def project(states, labels):
        return -F.cross_entropy(model.lm_head(states).float(), labels, reduction="none")
    blocks=[]
    for i in range(0,len(h),256):
        args=(h[i:i+256],actions[i:i+256])
        blocks.append(checkpoint(project,*args,use_reentrant=False) if torch.is_grad_enabled() else project(*args))
    return torch.cat(blocks)

class Actor(torch.nn.Module):
    def __init__(self,policy):
        super().__init__()
        self.policy=policy
    def forward(self,ids,prompt_len):
        return selected_logp(self.policy,ids,prompt_len)

def objective(logp, ref, adv):
    # All 480 leaves were sampled before this single optimizer update.
    # This is the on-policy score-function gradient at the rollout weights.
    delta=(ref-logp).float()
    kl=torch.expm1(delta)-delta
    loss=-(adv*logp).mean()+BETA*kl.mean()
    return loss,kl.detach().mean()

def inputs(npz,i,device):
    a,b=npz['offsets'][i:i+2]
    p,q=npz['p_offsets'][i//LEAVES:i//LEAVES+2]
    sequence=np.concatenate((npz['prompts'][p:q],npz['tokens'][a:b]))
    return torch.as_tensor(sequence,device=device,dtype=torch.long)[None,:],int(q-p),slice(a,b)

def read_policy(path):
    return AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)

def train(step):
    import deepspeed
    import torch.distributed as dist
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==4 and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==['0','1','2','3']
    torch.cuda.set_device(rank)
    device=torch.device('cuda',rank)
    budget=float(os.environ['GPU_MEMORY_LIMIT_GIB'])*1024**3
    total=torch.cuda.get_device_properties(rank).total_memory
    assert 0<budget<=total
    torch.cuda.set_per_process_memory_fraction(budget/total,rank)
    deepspeed.init_distributed(dist_backend='nccl',timeout=datetime.timedelta(hours=12))
    torch.manual_seed(42+step)
    work=update_dir(step)
    with np.load(work/f'rollout-r{rank}.npz',allow_pickle=False) as archive:
        data={k:archive[k] for k in archive.files}
    assert int(data['step'])==step and int(data['rank'])==rank
    assert len(data['correct'])==PER_RANK and len(data['offsets'])==PER_RANK+1
    ref=read_policy(SFT).eval().to(device)
    ref.requires_grad_(False)
    fixed=np.empty(len(data['tokens']),dtype=np.float32)
    with torch.inference_mode():
        for i in range(PER_RANK):
            ids,p,s=inputs(data,i,device)
            fixed[s]=selected_logp(ref,ids,p).float().cpu().numpy()
    assert np.isfinite(fixed).all()
    del ref, ids
    gc.collect();torch.cuda.empty_cache()
    dist.barrier()
    policy=read_policy(policy_before(step))
    assert getattr(policy.config,'attention_dropout',0)==0
    policy.config.use_cache=False
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    actor=Actor(policy)
    opt=torch.optim.AdamW(actor.parameters(),lr=LR,betas=(.9,.95),weight_decay=0.,fused=True)
    config={'bf16':{'enabled':True},'train_batch_size':480,'train_micro_batch_size_per_gpu':1,
            'gradient_accumulation_steps':PER_RANK,'gradient_clipping':1.,
            'zero_allow_untested_optimizer':True,'steps_per_print':100000,
            'zero_optimization':{'stage':2,'overlap_comm':False,'reduce_scatter':True,
                                 'reduce_bucket_size':50000000,'allgather_bucket_size':50000000,'contiguous_gradients':True}}
    engine,_,_,_=deepspeed.initialize(model=actor,optimizer=opt,config=config)
    if step>1:
        loaded,client=engine.load_checkpoint(str(slot(step-1)/'optimizer'),tag='state')
        if loaded is None or client['step']!=step-1:
            raise ValueError('Cannot restore prior optimizer state')
    assert engine.global_steps==step-1
    engine.train()
    order=list(range(PER_RANK));random.Random(42+rank+step*4).shuffle(order)
    metrics=torch.zeros(4,dtype=torch.float64,device=device)
    for i in order:
        ids,p,s=inputs(data,i,device)
        current=engine(ids,p)
        adv=torch.from_numpy(data['advantages'][s]).to(device)
        reference=torch.from_numpy(fixed[s]).to(device)
        loss,kl=objective(current,reference,adv)
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite TreeRL loss')
        engine.backward(loss)
        engine.step()
        metrics[0]+=loss.detach()
        metrics[1]+=kl
        metrics[2]+=float(data['correct'][i])
        metrics[3]+=current.numel()
    assert int(engine.global_steps)==step
    norm=float(engine.get_global_grad_norm())
    if not math.isfinite(norm) or norm<=0:raise FloatingPointError(f'Invalid gradient norm {norm}')
    dist.all_reduce(metrics)
    dest=slot(step); dest.mkdir(exist_ok=True,parents=True)
    # Reuse only this run's two scratch slots; the final checkpoint has its own directory.
    ok=engine.save_checkpoint(str(dest/'optimizer'),tag='state',client_state={'step':step},save_latest=False)
    if ok is False:raise IOError('DeepSpeed checkpoint failed')
    dist.barrier()
    if rank==0:
        policy.config.use_cache=True
        policy.save_pretrained(dest/'policy',safe_serialization=True,max_shard_size='5GB')
        tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
        if not (dest/'policy'/'tokenizer_config.json').exists():tok.save_pretrained(dest/'policy')
        from evaluate import validate_weights
        validate_weights(dest/'policy','rl')
        if len(list((dest/'optimizer'/'state').glob('*optim_states.pt')))!=4:
            raise IOError('Expected four optimizer state shards')
        m=metrics.cpu().tolist()
        stats=dict(step=step,loss=m[0]/480,kl_to_sft=m[1]/480,training_correct_fraction=m[2]/480,
                   action_tokens=int(m[3]),grad_norm=norm,learning_rate=LR,kl_beta=BETA,trajectories=480)
        atomic_status(dest/'state.json',stats)
        atomic_status(work/'complete.json',stats)
        print('TREE_OPTIMIZER_UPDATE',json.dumps(stats),flush=True)
    dist.barrier()
    dist.destroy_process_group()

def selftest():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(42)
    cfg=Qwen2Config(vocab_size=64,hidden_size=24,intermediate_size=48,num_attention_heads=4,
                    num_key_value_heads=2,num_hidden_layers=2,attention_dropout=0.)
    m=Qwen2ForCausalLM(cfg)
    seq=torch.tensor([[2,5,7,12,19]])
    p=selected_logp(m,seq,2)
    logits=m(seq,use_cache=False).logits[0,1:-1]
    assert torch.allclose(p,logits.log_softmax(-1).gather(1,seq[0,2:,None])[:,0],atol=1e-6)
    adv=torch.tensor([-.2,.4,.4])
    loss,kl=objective(p,p.detach(),adv)
    assert kl.item()==0
    before=m.lm_head.weight.detach().clone()
    loss.backward();assert torch.isfinite(m.lm_head.weight.grad).all()
    torch.optim.SGD(m.parameters(),lr=.1).step()
    assert not torch.equal(before,m.lm_head.weight)
    print('TREE_GRADIENT_TESTED',len(p),'actions; identical policy/reference KL=0; weights changed')
if __name__=='__main__':
    if sys.argv[1]=='test': selftest()
    else: train(int(sys.argv[1]))
