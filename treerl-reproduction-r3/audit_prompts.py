import collections
import json
import re
from pathlib import Path
from evaluate import ROOT, BASE, MAX_NEW, messages, source, write_new
from tree_run import dataset, PROMPTS, LIMIT
from transformers import AutoTokenizer

tokenizer=AutoTokenizer.from_pretrained(str(BASE),local_files_only=True)
def norm(text):
    return re.sub(r'\s+',' ',text.strip()).casefold()

def main():
    target=ROOT/'protocol-audit.json'
    if target.exists():
        print('PROTOCOL_AUDITED',target.read_text());return
    rows=source()
    corpus,order=dataset()
    selected=[corpus[i]['text'] for i in order[:PROMPTS*LIMIT]]
    sft=Path('/data/EnqiaoLu/treerl-sft/T1/sft.jsonl')
    sft_prompts={norm(json.loads(l)['prompt']) for l in sft.open()}
    rl_prompts={norm(x) for x in selected}
    count=collections.Counter()
    eval_max=0
    for row in rows:
        ids=tokenizer.apply_chat_template(messages(row),tokenize=True,add_generation_prompt=True)
        eval_max=max(eval_max,len(ids))
        key=norm(row['question'])
        for tag,pool in [('sft',sft_prompts),('rl300',rl_prompts)]:
            if key in pool:count[(tag,row['benchmark'])]+=1
    rl_max=max(len(tokenizer.apply_chat_template([{'role':'user','content':x}],tokenize=True,add_generation_prompt=True)) for x in selected)
    assert max(eval_max,rl_max)+MAX_NEW<=24576
    report={'eval_max_prompt_tokens':eval_max,'rl300_max_prompt_tokens':rl_max,'response_cap':MAX_NEW,
            'engine_context':24576,'rl300_selected_rows':len(selected),'rl300_distinct_normalized_prompts':len(rl_prompts),
            'exact_normalized_question_matches':{tag:{b:count[(tag,b)] for b in sorted({r['benchmark'] for r in rows})} for tag in ['sft','rl300']},
            'normalization':'Unicode casefold and collapse whitespace. Does not detect reworded items. Dataset and scores unaltered.'}
    write_new(target,report)
    print('PROTOCOL_AUDITED',json.dumps(report),flush=True)
if __name__=='__main__':main()
