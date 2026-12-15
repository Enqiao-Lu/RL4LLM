from pathlib import Path
import json
from evaluate import SFT,BASE,ROOT,source,schedule,validate_weights
from vllm import LLM,SamplingParams
from score_eval import math_score
validate_weights(BASE,"base");validate_weights(SFT,"sft")
rows=source();plan=schedule(rows);assert len(rows)==2054 and len(plan)==4984
assert math_score(r"\\boxed{3}",3)[0]
assert (ROOT/"code-grader-root"/"READY").exists()
print("PAIR_INPUTS_READY",len(rows),len(plan))
