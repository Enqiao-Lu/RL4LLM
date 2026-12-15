"""Variable-length TreeRL microbatches, with equal weighting per trajectory."""
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from train_tree import objective, selected_logp


def make_groups(data, batch_size, rng):
    count = len(data['correct'])
    assert count % batch_size == 0
    prompt_lengths = np.diff(data['p_offsets'])
    lengths = np.repeat(prompt_lengths, count // len(prompt_lengths)) + np.diff(data['offsets'])
    indices = list(range(count))
    rng.shuffle(indices)
    indices.sort(key=lambda i: lengths[i])
    groups = [indices[i:i + batch_size] for i in range(0, count, batch_size)]
    rng.shuffle(groups)
    return groups


def batch_inputs(data, indices, device):
    rows, starts, ends, spans = [], [], [], []
    leaves = len(data['correct']) // (len(data['p_offsets']) - 1)
    for i in indices:
        p, q = map(int, data['p_offsets'][i // leaves:i // leaves + 2])
        a, b = map(int, data['offsets'][i:i + 2])
        row = np.concatenate((data['prompts'][p:q], data['tokens'][a:b]))
        rows.append(torch.from_numpy(row))
        starts.append(q - p)
        ends.append(len(row))
        spans.append(slice(a, b))
    ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True).to(device=device, dtype=torch.long)
    return ids, starts, ends, spans


def batch_logp(model, ids, starts, ends):
    # Right-padding is always in the causal future of every scored token.
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state
    states = torch.cat([h[i, p-1:n-1] for i, (p, n) in enumerate(zip(starts, ends))])
    labels = torch.cat([ids[i, p:n] for i, (p, n) in enumerate(zip(starts, ends))])

    def project(x, y):
        return -F.cross_entropy(model.lm_head(x).float(), y, reduction='none')

    chunks = []
    for x, y in zip(states.split(256), labels.split(256)):
        value = checkpoint(project, x, y, use_reentrant=False) if torch.is_grad_enabled() else project(x, y)
        chunks.append(value)
    return torch.cat(chunks).split([n - p for p, n in zip(starts, ends)])


class BatchedActor(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        # Matches the saved actor's state_dict keys and optimizer parameter order.
        self.policy = policy

    def forward(self, ids, starts, ends):
        return batch_logp(self.policy, ids, starts, ends)


def gradient_test():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(42)
    cfg = Qwen2Config(vocab_size=64, hidden_size=24, intermediate_size=48, num_attention_heads=4,
                      num_key_value_heads=2, num_hidden_layers=2, attention_dropout=0.)
    cfg._attn_implementation = 'sdpa'
    model = Qwen2ForCausalLM(cfg)
    ids = torch.tensor([[1,2,3,4,5,6,7], [8,9,10,0,0,0,0], [2,4,6,8,10,0,0], [1,3,5,7,9,2,0]])
    starts, ends = [2,2,1,4], [7,3,5,6]
    solo = [selected_logp(model, ids[i:i+1,:n], p) for i,(p,n) in enumerate(zip(starts,ends))]
    refs = [x.detach() + torch.linspace(-.1,.2,len(x)) for x in solo]
    advs = [torch.linspace(-.25,.45,len(x)) for x in solo]
    def loss(items):
        return torch.stack([objective(x,r,a)[0] for x,r,a in zip(items,refs,advs)]).mean()
    loss(solo).backward()
    grads = {n:p.grad.clone() for n,p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    grouped = batch_logp(model, ids, starts, ends)
    for a,b in zip(solo,grouped): torch.testing.assert_close(a,b,atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(loss(solo),loss(grouped),atol=2e-6,rtol=1e-5)
    loss(grouped).backward()
    for n,p in model.named_parameters():
        torch.testing.assert_close(p.grad,grads[n],atol=2e-6,rtol=1e-4)
    print('MICROBATCH_GRADIENT_EQUIVALENCE_OK 4 uneven trajectories, all parameters', flush=True)
