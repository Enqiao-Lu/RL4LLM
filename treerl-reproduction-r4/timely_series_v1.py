"""Run the timely-answer ablation against the frozen six-benchmark protocol."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'grpo-chat-release-7e7bc34115aa83'))
import grpo_flow_r2 as old
import checkpoint_six_e744930a52bc as six
from evaluate import ROOT, validate_weights

RUN = old.DATA / 'grpo-timely-v1'
TRAINER = HERE / 'grpo_timely_v1.py'


def read(path):
    return json.loads(path.read_text())


def cpu_test():
    import torch
    from grpo_timely_v1 import answers_with_eos, length_cost, reward_components

    chat, doc = 151645, 151643
    ids = [[2, chat], [2] * 2047 + [doc], [2] * 5119 + [chat],
           [2] * 8191 + [chat], [2] * 8192, [3, chat], [3] * 8191 + [doc], [doc]]
    scores = answers_with_eos(['2', '2', '2', '2', '2', '3', '3', ''], ids, ['2'] * 8)
    assert scores == [1., 1., 1., 1., 0., 0., 0., 0.]
    cost = length_cost(ids)
    assert cost == [0., 0., -.1, -.2, -.25, 0., -.2, 0.]
    raw = torch.tensor(list(zip(scores, cost)))
    out = reward_components(raw, 8)
    assert torch.allclose(out[:, 1], torch.tensor([0., 0., -.1, -.2, -.25, 0., 0., 0.]))
    def centered(values):
        return values - values.mean()
    advantage = centered(out.sum(dim=1))
    original = centered(raw[:, 0]) / (raw[:, 0].std() + 1e-4)
    assert torch.allclose(advantage, original + centered(out[:, 1]))
    assert advantage[3] > advantage[5] > advantage[4]
    for correct in (0., 1.):
        same = raw.clone()
        same[:, 0] = correct
        adv = centered(reward_components(same, 8).sum(dim=1))
        assert torch.isfinite(adv).all() and adv.abs().max() <= .25
    print('TIMELY_REWARD_REGRESSION_PASSED', flush=True)


def plan(anchor, pool):
    return dict(anchor=str(anchor), pool_sha256=pool['sha256'], version='timely-v1',
                files={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (TRAINER, Path(__file__))},
                steps=list(six.STEPS), early_stop=six.POLICY)


def saved_models(anchor):
    saved = {}
    for marker in RUN.glob('attempt-*/checkpoint-*/verified.json'):
        m, ck = read(marker), marker.parent
        step = m['step']
        if (step in saved or step not in six.STEPS or ck.name != f'checkpoint-{step}'
                or m['protocol'] != 'timely-v1' or m['anchor'] != str(anchor)
                or read(ck / 'trainer_state.json')['global_step'] != step
                or any((ck / name).stat().st_size != size or size <= 0 for name, size in m['files'].items())):
            raise ValueError(f'Inconsistent saved checkpoint: {ck}')
        validate_weights(ck, 'rl')
        saved[step] = ck
    return saved


def train(anchor, pool, target, previous=None, smoke=False):
    old.assert_four_idle()
    folder = Path(tempfile.mkdtemp(dir=RUN, prefix='smoke-' if smoke else 'attempt-'))
    args = [old.TRAIN, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=4',
            TRAINER, '--anchor', anchor, '--pool', pool, '--boundary', target, '--out', folder]
    if previous:
        args.extend(['--resume', previous])
    if smoke:
        args.append('--smoke')
    old.launch(args, old.environment())
    ck = folder / f'checkpoint-{target}'
    mark = read(ck / 'verified.json')
    if (mark['protocol'], mark['step'], mark['anchor']) != ('timely-v1', target, str(anchor)):
        raise ValueError('Checkpoint validation failed')
    return ck


def measurements(label, model):
    result = old.incoming(label)
    assert result['model'] == str(model)
    avg = float(six.macro(result))
    folder = ROOT / 'predictions' / label
    config = read(folder / 'config.json')
    assert config['max_new_tokens'] == 8192 and config['decoding'] == 'greedy'
    counts = {b: [0, 0] for b in six.SUITE}
    for row in read(folder / 'scores.json'):
        cells = counts[row['benchmark']]
        cells[0] += int(row['finish'] == 'length')
        cells[1] += 1
    assert {b: n for b, (_, n) in counts.items()} == six.RESPONSES
    return dict(**result, macro_pct=avg, truncated_by_benchmark=counts,
                truncated_pct=100*sum(x[0] for x in counts.values())/sum(six.RESPONSES.values()))


def run():
    anchor, pool = six.verified_inputs(old)
    expected = plan(anchor, pool)
    if read(RUN / 'plan.json') != expected:
        raise RuntimeError('Reward implementation differs from the reviewed plan')
    old.hardware()
    smoke = RUN / 'four-card-review.json'
    if not smoke.exists():
        tiny = Path(read(old.RUN / 'cpu-review.json')['out'])
        ck1 = train(tiny / 'tiny-anchor', tiny / 'tiny-pool.jsonl', 1, smoke=True)
        ck2 = train(tiny / 'tiny-anchor', tiny / 'tiny-pool.jsonl', 2, previous=ck1, smoke=True)
        old.write(smoke, dict(checkpoint=str(ck2), files=expected['files']))
    assert read(smoke)['files'] == expected['files']
    baseline = measurements(read(old.DATA / 'accepted-sft.json')['label'], anchor)
    old.write(RUN / 'baseline.json', baseline)
    saved = saved_models(anchor)
    scored = {}
    for step in six.STEPS:
        label = f'adaptive-q14-timely-v1-{step:04}'
        receipt = RUN / f'six-{step:04}.json'
        if receipt.exists():
            row = measurements(label, saved[step])
            if read(receipt) != row:
                raise ValueError(f'Evaluation receipt mismatch at {step}')
        else:
            if step not in saved:
                if max(saved, default=0) >= step:
                    raise ValueError('Missing earlier checkpoint')
                old.write(RUN / 'status.json', dict(phase='training', target=step))
                saved[step] = train(anchor, pool['path'], step, saved.get(step-50))
            old.write(RUN / 'status.json', dict(phase='six_benchmarks', step=step))
            old.evaluate(label, saved[step])
            row = measurements(label, saved[step])
            old.write(receipt, row)
        scored[step] = row
        print('TIMELY_SIX_VERIFIED', step, json.dumps(row), flush=True)
        decision = six.selection(baseline, scored)
        if decision['reason'] or step == six.STEPS[-1]:
            assert set(scored) == set(saved)
            best = scored.get(decision['selected_step'], baseline)
            old.write(RUN / 'complete.json', dict(**decision, updates=step, selected=best,
                      baseline=baseline, macro_delta_pp=best['macro_pct']-baseline['macro_pct']))
            print('TIMELY_SELECTION_VERIFIED', decision, flush=True)
            return


if __name__ == '__main__':
    os.umask(0o077)
    action, *args = sys.argv[1:]
    if action == 'test':
        cpu_test()
    elif action == 'review':
        anchor, pool = six.verified_inputs(old)
        RUN.mkdir(parents=True, exist_ok=True)
        old.launch([old.TRAIN, __file__, 'test'], dict(old.environment(), CUDA_VISIBLE_DEVICES=''))
        expected = plan(anchor, pool)
        path = RUN / 'plan.json'
        if not path.exists():
            old.write(path, expected)
        assert read(path) == expected
        print('TIMELY_PLAN_VERIFIED', json.dumps(expected), flush=True)
    elif action == 'inspect':
        pid, ticks, boot = args
        print('FOUR_CARD_CHECK', json.dumps(old.occupancy((int(pid), ticks, boot))))
    elif action == 'launch':
        run()
    else:
        raise ValueError(action)
