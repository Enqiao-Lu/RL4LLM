from evaluate import CHUNK, MAX_NEW, messages, write_new
import json

def decode(a,rows,jobs,out,llm,tok,sampling):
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
