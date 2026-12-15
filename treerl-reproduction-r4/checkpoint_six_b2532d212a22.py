"""Evaluate each committed 50-step GRPO checkpoint with the original six-task scorer."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

RELEASE = Path(__file__).resolve().parent / 'grpo-chat-release-7e7bc34115aa83'
STEPS = tuple(range(50, 2001, 50))
SUITE = ('math500', 'omni500_public', 'aime2024', 'amc', 'olympiad', 'livecodebench')
RESPONSES = dict(zip(SUITE, (1500, 1500, 960, 83, 675, 266)))


def read(path):
    return json.loads(path.read_text())


def next_action(saved, scored):
    if not set(scored) <= set(saved) <= set(STEPS):
        raise ValueError('Unexpected checkpoint or score without weights')
    for step in STEPS:
        if step in scored:
            continue
        if step in saved:
            return 'evaluate', step
        if max(saved, default=0) > step:
            raise ValueError(f'Missing committed checkpoint {step}')
        return 'train', step
    return None


def verified_inputs(old):
    anchor, pool = old.inputs()
    code = old.fingerprint()
    if read(old.RUN/'review.json') != dict(code=code, anchor=str(anchor), pool=pool['sha256']):
        raise ValueError('Release, accepted SFT or training pool changed')
    smoke = read(old.RUN/'four-card-review.json')
    if smoke['code'] != code or smoke['smoke_step'] != 2:
        raise ValueError('Missing four-card save/resume validation')
    return anchor, pool


def plan(anchor):
    return dict(anchor=str(anchor), release=RELEASE.name, checkpoint_steps=list(STEPS),
                benchmarks=list(SUITE), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def checkpoints(old, anchor):
    saved = {}
    for step, model in old.checkpoints(anchor):
        if step in saved:
            raise ValueError(f'Ambiguous checkpoint {step}')
        saved[step] = model
    return saved


def handoff(old):
    anchor = Path(read(old.RUN/'review.json')['anchor'])
    saved = checkpoints(old, anchor)
    last = max(saved, default=0)
    logs = sorted(old.RUN.glob('attempt-*/metrics.jsonl'), key=lambda p: p.stat().st_mtime_ns)
    step = 0
    if logs:
        for line in logs[-1].read_text().splitlines():
            row = json.loads(line)
            if 'loss' in row['metrics']:
                step = max(step, row['step'])
    matched = bool(last and logs and logs[-1].parent == saved[last].parent and last == step)
    return dict(optimizer_step=step, saved=last, handoff_ready=matched)


def label(step):
    return f'adaptive-q14-chat-r2-grpo-{step:04}'


def check_result(result, model, step):
    if (result['model'] != str(model) or result['label'] != label(step)
            or set(result['scores']) != set(SUITE) or set(result['counts']) != set(SUITE)
            or {name: n for name, (_, n) in result['counts'].items()} != RESPONSES):
        raise ValueError(f'Incomplete or mismatched six-task result at {step}')


def train_to(old, anchor, pool, saved, step):
    previous = max(saved, default=0)
    out = Path(tempfile.mkdtemp(dir=old.RUN, prefix='attempt-'))
    old.assert_four_idle()
    args = [old.TRAIN, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=4',
            RELEASE/'grpo_chat_r2.py', '--anchor', anchor, '--pool', pool['path'],
            '--out', out, '--boundary', step]
    if previous:
        args.extend(['--resume', saved[previous]])
    old.launch(args, old.environment())
    fresh = checkpoints(old, anchor)
    if fresh.get(step) != out/f'checkpoint-{step}':
        raise ValueError(f'Trainer did not commit checkpoint {step}')
    return fresh


def run_series(old, anchor, pool):
    old.hardware()
    saved = checkpoints(old, anchor)
    scored = {}
    for receipt in sorted(old.RUN.glob('six-*.json')):
        row = read(receipt)
        step = row['step']
        audited = old.incoming(label(step))
        check_result(audited, saved[step], step)
        if receipt.name != f'six-{step:04}.json' or row != dict(anchor=str(anchor), step=step, **audited):
            raise ValueError(f'Score receipt mismatch at {step}')
        scored[step] = row
    while task := next_action(saved, scored):
        action, step = task
        old.write(old.RUN/'status.json', dict(phase='GRPO' if action == 'train' else '六项评测',
                  target=step, previous_checkpoint=max(saved, default=0), anchor=str(anchor),
                  protocol='chat-eos-r2', eval_interval=50))
        if action == 'train':
            saved = train_to(old, anchor, pool, saved, step)
            continue
        result = old.evaluate(label(step), saved[step])
        check_result(result, saved[step], step)
        scored[step] = dict(anchor=str(anchor), step=step, **result)
        old.write(old.RUN/f'six-{step:04}.json', scored[step])
    old.write(old.RUN/'complete.json', dict(updates=2000, anchor=str(anchor),
              evaluated_steps=sorted(scored), benchmarks=scored[2000]))
    print('ALL_40_CHECKPOINTS_SIX_VERIFIED', flush=True)


def main():
    os.umask(0o077)
    sys.path.insert(0, str(RELEASE))
    import grpo_flow_r2 as old
    action, *args = sys.argv[1:]
    if action == 'inspect':
        pid, ticks, boot = args
        print('FOUR_CARD_CHECK', json.dumps(old.occupancy((int(pid), ticks, boot))))
    elif action == 'handoff':
        print('CHECKPOINT_HANDOFF', json.dumps(handoff(old)))
    elif action in ('arm', 'launch'):
        anchor, pool = verified_inputs(old)
        path = old.RUN/'checkpoint-eval-plan.json'
        expected = plan(anchor)
        if action == 'arm' and not path.exists():
            old.write(path, expected)
        if read(path) != expected:
            raise ValueError('The recorded six-task plan differs')
        if action == 'arm':
            print('EVAL_PLAN_VERIFIED', len(STEPS), len(SUITE), json.dumps(handoff(old)), flush=True)
        else:
            run_series(old, anchor, pool)
    else:
        raise ValueError(action)


if __name__ == '__main__':
    main()
