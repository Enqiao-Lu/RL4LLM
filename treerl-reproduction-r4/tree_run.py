"""Four-GPU TreeRL experiment, using Algorithm 1 and independently graded leaves."""
import hashlib
import json
import math
import os
import random
from pathlib import Path

from evaluate import BASE, SFT, ROOT

RUN = ROOT / "rl-300"
DATA = Path("/workspace/fudan/EnqiaoLu/TreeRL/datasets/train/train_30k.jsonl")
DATA_SHA = "9b6d64dfc0a4c1f80e1fdbcee414edb83103ec5cf41ce25b12066d863620bacc"
LIMIT = 300
MAX_NEW = 8192
PROMPTS = 16
LEAVES = 30
PER_RANK = PROMPTS // 4 * LEAVES

def dataset():
    with DATA.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == DATA_SHA
    rows = [json.loads(line) for line in DATA.read_text().splitlines()]
    assert len(rows) == 30000 and all(r["data_type"] == "stem" for r in rows)
    valid = [i for i,r in enumerate(rows) if r["text"].strip() and r["label"].strip()]
    random.Random(42).shuffle(valid)
    return rows, valid

def update_dir(step):
    assert 1 <= step <= LIMIT
    return RUN / f"update-{step:03d}"

def slot(step):
    assert 1 <= step <= LIMIT
    return RUN / ("checkpoint-300" if step == LIMIT else f"rolling-{step % 2}")

def policy_before(step):
    if step == 1:
        return SFT
    if json.loads((update_dir(step-1)/"complete.json").read_text())["step"] != step-1:
        raise RuntimeError("Prior optimizer update was not committed")
    if json.loads((slot(step-1)/"state.json").read_text())["step"] != step-1:
        raise RuntimeError("Previous checkpoint does not match the rollout policy")
    return slot(step-1)/"policy"

def fork_indices(ids, raw_logps, decode):
    assert ids and len(ids) == len(raw_logps)
    end = len(ids)
    for i, token in enumerate(ids):
        word = decode(token).lower()
        if "answer" in word or "conclusion" in word:
            end = i + 1
            break
    positions = sorted(range(end), key=lambda i: (raw_logps[i], i))[:2]
    return sorted((positions + positions)[:2])

def attach_rewards(trees):
    """Within each sampled tree the first leaf is its original sampled response.
    Forks contain (split position, continuation tokens, binary correctness)."""
    assert len(trees) == 6 and all(len(t[2]) == 4 for t in trees)
    root = sum(t[1] + sum(x[2] for x in t[2]) for t in trees) / LEAVES
    samples = []
    for trunk, correct, forks in trees:
        leaves = [(trunk, correct)] + [(trunk[:p]+suffix, y) for p,suffix,y in forks]
        rewards = [[] for _ in leaves]
        active = list(range(len(leaves)))
        last = 0
        parent = root
        def segment(indices, start, stop, value, parent_value):
            weighted = (2*value-root-parent_value) / math.sqrt(len(indices))
            for i in indices:
                end = len(leaves[i][0]) if stop is None else stop
                assert len(rewards[i]) == start and end >= start
                rewards[i].extend([weighted] * (end-start))
        for p in sorted({f[0] for f in forks}):
            value = sum(leaves[i][1] for i in active) / len(active)
            if p > last:
                segment(active, last, p, value, parent)
                parent = value
            children = [i for i in active if i and forks[i-1][0] == p]
            for i in children:
                segment([i], p, None, leaves[i][1], parent)
            active = [i for i in active if i not in children]
            last = p
        assert active == [0]
        segment([0], last, None, correct, parent)
        for (tokens,y),adv in zip(leaves,rewards):
            assert y in (0,1) and tokens and len(tokens) == len(adv) and all(math.isfinite(a) for a in adv)
            samples.append((tokens,adv,y))
    assert len(samples) == LEAVES
    return samples, root

def atomic_status(path, value):
    # Only this job owns the two rolling checkpoint slots.
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value,f,allow_nan=False); f.flush(); os.fsync(f.fileno())
        tmp = f.name
    os.replace(tmp, path)

def selftest():
    a = ([10,11,12],1,[(1,[21,22],0),(1,[23],0),(2,[24],1),(2,[25],1)])
    out,root = attach_rewards([a]*6)
    assert abs(root-.6)<1e-12 and abs(out[0][1][0])<1e-12
    assert abs(out[0][1][1] - .8/math.sqrt(3))<1e-12
    assert abs(out[1][1][1] + 1.2)<1e-12
    assert abs(out[0][1][2] - .4)<1e-12
    allright=([4],1,[(0,[2],1)]*4)
    out,root=attach_rewards([allright]*6)
    assert root==1 and all(all(a==0 for a in row[1]) for row in out)
    assert fork_indices([1],[-1],lambda _: "answer")==[0,0]
    print("TREE_REWARD_TESTED", LEAVES, flush=True)

if __name__=="__main__":
    selftest()
    rows, order=dataset()
    print("RL_INPUTS",len(rows),len(order),len(set(order[:PROMPTS*LIMIT])),DATA_SHA)
