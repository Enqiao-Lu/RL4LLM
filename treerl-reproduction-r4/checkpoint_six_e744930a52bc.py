"""Evaluate each committed 50-step GRPO checkpoint with the original six-task scorer."""
import hashlib
import json
import os
from fractions import Fraction
from pathlib import Path
import sys
import tempfile

RELEASE = Path(__file__).resolve().parent / 'grpo-chat-release-7e7bc34115aa83'
STEPS = tuple(range(50, 2001, 50))
SUITE = ('math500', 'omni500_public', 'aime2024', 'amc', 'olympiad', 'livecodebench')
RESPONSES = dict(zip(SUITE, (1500, 1500, 960, 83, 675, 266)))
POLICY = dict(metric='six_task_macro_accuracy_pct', window=3, plateau_pp=0.5,
              consecutive_drops=2, include_sft_in_window=False, ties='earliest',
              include_sft_in_selection=True)
PLAN_FILE = 'checkpoint-early-stop-plan.json'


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
                benchmarks=list(SUITE), early_stop=POLICY,
                sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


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


def macro(row):
    counts = row['counts']
    if set(counts) != set(SUITE):
        raise ValueError('Incomplete selection scores')
    total = Fraction()
    for name, expected in RESPONSES.items():
        correct, n = counts[name]
        if n != expected or not isinstance(correct, int) or not 0 <= correct <= n:
            raise ValueError(f'Invalid response counts for {name}')
        total += Fraction(100 * correct, n)
    return total / len(SUITE)


def stop_signal(points):
    for i in range(2, len(points)):
        a, b, c = (score for _, score in points[i-2:i+1])
        if a > b > c:
            return points[i][0], 'two_consecutive_decreases'
        if max(a, b, c) - min(a, b, c) <= Fraction(1, 2):
            return points[i][0], 'three_point_plateau'
    return None, None


def selection(baseline, scored):
    points = []
    for step in STEPS:
        if step not in scored:
            break
        points.append((step, macro(scored[step])))
    trigger, reason = stop_signal(points)
    best_step, best_score = max([(0, macro(baseline)), *points], key=lambda p: p[1])
    best_grpo = max(points, key=lambda p: p[1])[0] if points else None
    return dict(selected_step=best_step, selected_macro_pct=float(best_score),
                best_grpo_step=best_grpo, trigger_step=trigger, reason=reason)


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
    baseline = dict(anchor=str(anchor), step=0, **old.incoming(read(old.DATA/'accepted-sft.json')['label']))
    if baseline['model'] != str(anchor):
        raise ValueError('Baseline does not match training anchor')
    scored = {}
    for receipt in sorted(old.RUN.glob('six-*.json')):
        row = read(receipt)
        step = row['step']
        audited = old.incoming(label(step))
        check_result(audited, saved[step], step)
        if receipt.name != f'six-{step:04}.json' or row != dict(anchor=str(anchor), step=step, **audited):
            raise ValueError(f'Score receipt mismatch at {step}')
        scored[step] = row
    while True:
        decision = selection(baseline, scored)
        task = next_action(saved, scored)
        if task is None or (decision['reason'] and task[0] == 'train'):
            break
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
    if set(scored) != set(saved) or not scored:
        raise ValueError('Unevaluated saved checkpoint at completion')
    reason = decision['reason'] or 'step_limit'
    selected = scored.get(decision['selected_step'], baseline)
    final = dict(**decision, stop_reason=reason, policy=POLICY, updates=max(saved),
                 anchor=str(anchor), evaluated_steps=sorted(scored), benchmarks=selected,
                 baseline_macro_pct=float(macro(baseline)))
    old.write(old.RUN/'status.json', dict(phase='GRPO 已早停' if decision['reason'] else 'GRPO 已完成',
              protocol='chat-eos-r2', previous_checkpoint=max(saved), **decision))
    old.write(old.RUN/'complete.json', final)
    print('SIX_SELECTION_VERIFIED', reason, decision['selected_step'], selected['model'], flush=True)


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
        original = read(old.RUN/'checkpoint-eval-plan.json')
        if (original['anchor'] != str(anchor) or original['release'] != RELEASE.name
                or original['checkpoint_steps'] != list(STEPS) or original['benchmarks'] != list(SUITE)):
            raise ValueError('The original six-task evaluation plan differs')
        path = old.RUN/PLAN_FILE
        expected = plan(anchor)
        if action == 'arm' and not path.exists():
            old.write(path, expected)
        if read(path) != expected:
            raise ValueError('The recorded six-task plan differs')
        if action == 'arm':
            print('EARLY_STOP_PLAN_VERIFIED', json.dumps(POLICY), json.dumps(handoff(old)), flush=True)
        else:
            run_series(old, anchor, pool)
    else:
        raise ValueError(action)


if __name__ == '__main__':
    main()
