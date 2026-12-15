import json
import os
from pathlib import Path
from datasets import Dataset
from transformers import AutoTokenizer, AutoConfig

root = Path("/data/EnqiaoLu/treerl-sft")
src = root / "T1" / "sft.jsonl"
model = root / "Qwen2.5-14B"
target = root / "t1-qwen14b-tokens-r1"
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
limit = AutoConfig.from_pretrained(model, local_files_only=True).max_position_embeddings

def examples():
    with src.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            user = [{"role": "user", "content": row["prompt"]}]
            prompt = tokenizer.apply_chat_template(user, tokenize=True, add_generation_prompt=True)
            ids = tokenizer.apply_chat_template(user + [{"role": "assistant", "content": row["response"]}], tokenize=True)
            if ids[:len(prompt)] != prompt or not len(prompt) < len(ids) <= limit:
                raise ValueError("Tokenized prompt boundary or model context invalid")
            yield {"input_ids": ids, "prompt_length": len(prompt)}

if target.exists():
    from datasets import load_from_disk
    result = load_from_disk(str(target))
else:
    result = Dataset.from_generator(examples, cache_dir=str(root / "arrow-build"))
    if len(result) != 10005:
        raise ValueError(f"Unexpected dataset size: {len(result)}")
    import tempfile
    temp_dir = tempfile.mkdtemp(prefix="tokens-r1-", dir=str(root))
    result.save_to_disk(temp_dir)
    os.rename(temp_dir, target)
assert len(result) == 10005
lengths = sorted(len(item["input_ids"]) for item in result)
print("SFT_TOKENS_READY", len(result), "p50/p99/max", lengths[len(lengths)//2],lengths[int(0.99*len(lengths))],lengths[-1],flush=True)

