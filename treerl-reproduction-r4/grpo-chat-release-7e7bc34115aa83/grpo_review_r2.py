"""CPU integration regression for the exact Qwen tokenizer, TRL generation and math grader."""
import json
from pathlib import Path
import tempfile

import torch
from datasets import Dataset
from transformers import LogitsProcessor, LogitsProcessorList, Qwen2Config, Qwen2ForCausalLM
from trl import GRPOConfig
from grpo_chat_r2 import ChatGRPOTrainer, answers_with_eos, configure_tokenizer, verify_trainer, prompt_order


def test(anchor, root):
    tok=configure_tokenizer(anchor)
    source=tok.apply_chat_template([{'role':'user','content':' alpha'*3000}],tokenize=False,add_generation_prompt=True)
    whole=tok.encode(source,add_special_tokens=False)
    assert len(whole)>2048 and tok(source,add_special_tokens=False,truncation=True,max_length=2048)['input_ids']==whole[-2048:]
    order=prompt_order(37,32000)
    assert len(order)==32000 and order[200*16:]==prompt_order(37,32000)[200*16:]
    assert all(len(set(order[i:i+16]))==16 for i in range(0,len(order),16))
    chat, doc=tok.eos_token_id,tok.pad_token_id
    two, three=tok.encode('2',add_special_tokens=False)[0],tok.encode('3',add_special_tokens=False)[0]
    plan=[[two,chat],[three,doc],[two,two,two,two],[three,two,two,chat]]
    class Scripted(LogitsProcessor):
        def __init__(self):
            self.prefix=None
        def __call__(self, ids, logits):
            if self.prefix is None: self.prefix=ids.shape[1]
            n=ids.shape[1]-self.prefix
            logits.fill_(-float('inf'))
            for i,row in enumerate(plan):
                logits[i,row[n] if n<len(row) else doc]=0.
            return logits
    tiny=Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok),hidden_size=16,intermediate_size=32,
             num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=512,
             eos_token_id=doc,pad_token_id=doc,tie_word_embeddings=True))
    generate=tiny.generate
    out=Path(tempfile.mkdtemp(prefix='cpu-review-',dir=root))
    tiny.save_pretrained(out/'tiny-anchor')
    tok.save_pretrained(out/'tiny-anchor')
    with (out/'tiny-pool.jsonl').open('w') as f:
        for i in range(32):
            print(json.dumps(dict(q=f'What is {i} plus 2?',a=str(i+2))),file=f)
    def scripted_generate(*args,**kwargs):
        return generate(*args,logits_processor=LogitsProcessorList([Scripted()]),**kwargs)
    tiny.generate=scripted_generate
    config=GRPOConfig(output_dir=str(out),use_cpu=True,bf16=False,fp16=False,per_device_train_batch_size=4,
             num_generations=2,steps_per_generation=1,max_completion_length=4,max_prompt_length=128,beta=0.,
             loss_type='grpo',gradient_checkpointing=False,report_to='none',disable_tqdm=True,
             generation_kwargs={'eos_token_id':[chat,doc],'use_cache':True},max_steps=1)
    questions=[dict(prompt=[dict(role='user',content=q)],answer=a) for q,a in
               [('1+1?','2'),('1+1?','2'),('Compute 321+1.','322'),('Compute 321+1.','322')]]
    trainer=ChatGRPOTrainer(model=tiny,processing_class=tok,args=config,train_dataset=Dataset.from_list(questions),
                            reward_funcs=answers_with_eos)
    verify_trainer(trainer)
    tiny.train()
    batch=trainer._generate_and_score_completions(questions)
    ids=batch['completion_ids']
    mask=batch['completion_mask'].bool()
    assert [r[m].tolist() for r,m in zip(ids,mask)]==plan
    assert mask.sum(dim=1).tolist()==[2,2,4,4]
    assert trainer._metrics['train']['completions/clipped_ratio'][-1]==.25
    adv=batch['advantages'].tolist()
    assert adv[0]>0 and adv[1]<0 and adv[2]<0 and adv[3]>0
    # A correct-looking intermediate answer cut off at the limit must get zero.
    scores=answers_with_eos(['2','2','3','2'],[[two,chat],[two,doc],[three,chat],[two]*4],['2']*4)
    assert scores==[1.,1.,0.,0.]
    trainer.current_gradient_accumulation_steps=1
    loss=trainer.compute_loss(tiny,batch)
    assert torch.isfinite(loss)
    loss.backward()
    gradients=[p for p in tiny.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(p.grad).all() for p in gradients)
    p=next(p for p in gradients if p.grad.abs().max()>0)
    before=p.detach().clone()
    torch.optim.SGD(tiny.parameters(),lr=.001).step()
    assert not torch.equal(before,p)
    result=dict(chat=chat,doc=doc,kept_lengths=[2,2,4,4],rewards=scores,clipped=.25,
                gradient_update_verified=True)
    print('NATIVE_GRPO_REGRESSION_PASSED',json.dumps(result),flush=True)
    from adaptive_data_v2 import write
    write(root/'cpu-review.json',dict(out=str(out),result=result))


if __name__=='__main__':
    import sys
    test(Path(sys.argv[1]),Path(sys.argv[2]))
