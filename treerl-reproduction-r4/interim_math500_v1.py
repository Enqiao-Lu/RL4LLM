"""Checkpoint selection using MATH-500 in the four allocated rollout engines."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import evaluate as ev
from tree_run import LIMIT, RUN, slot, update_dir, atomic_status

AREA = RUN / 'math500-selection-v1'
PROTOCOL = AREA / 'protocol.json'
DECISION = AREA / 'decision.json'


def read(path):
    return json.loads(path.read_text())


def stable(path, value):
    if path.exists():
        assert read(path) == value, path
    else:
        ev.write_new(path, value)


def checked_slot(step):
    ck = slot(step)
    info = read(update_dir(step) / 'complete.json')
    assert info['step'] == step and read(ck / 'state.json') == info
    ev.validate_weights(ck / 'policy', 'rl')
    assert len([f for f in (ck / 'optimizer/state').glob('*optim_states.pt') if f.stat().st_size]) == 4
    return ck


def initialize():
    AREA.mkdir(exist_ok=True)
    if not PROTOCOL.exists():
        done = [i for i in range(1, LIMIT + 1) if (update_dir(i) / 'complete.json').is_file()]
        assert done and done == list(range(1, done[-1] + 1))
        checked_slot(done[-1])
        stable(PROTOCOL, dict(first=done[-1], interval=10, cap=LIMIT, cases=500, repeats=3,
                              plateau_points=3, plateau_pp=0.5, consecutive_decreases=2,
                              benchmark='math500', selection='highest correct count, earlier step wins ties'))
    print('MATH500_PROTOCOL', json.dumps(read(PROTOCOL)), flush=True)


def due(step):
    first = read(PROTOCOL)['first']
    return step >= first and ((step-first) % 10 == 0 or step == LIMIT)


def pred(step):
    return AREA / f'step-{step:03d}' / 'predictions'


def metric_path(step):
    return pred(step).parent / 'metric.json'


def work(rows):
    plan = [(i, k) for i, k in ev.schedule(rows) if rows[i]['benchmark'] == 'math500']
    assert len(plan) == len(set(plan)) == 1500 and len({i for i, _ in plan}) == 500
    return plan


def generate_loaded(step, rank, llm, tok, eos):
    from selection_decode_v1 import decode
    from vllm import SamplingParams
    rows = ev.source()
    out = pred(step)
    out.mkdir(parents=True, exist_ok=True)
    sampling = SamplingParams(temperature=0, top_p=1.0, n=1, max_tokens=ev.MAX_NEW, stop_token_ids=eos)
    print('MATH500_BEGIN', step, rank, flush=True)
    decode(SimpleNamespace(model=f'math500-step-{step}', rank=rank), rows, work(rows)[rank::4],
           out, llm, tok, sampling)
    print('MATH500_RANK_DONE', step, rank, flush=True)


def grade(step):
    import concurrent.futures
    from score_eval import evaluate_one
    rows = ev.source()
    expected = set(work(rows))
    items = []
    seen = set()
    for f in sorted(pred(step).glob('r*-b*.json')):
        for x in read(f):
            key = x['row'], x['rep']
            assert key in expected and key not in seen
            row = rows[x['row']]
            assert row['id'] == x['id'] and x['benchmark'] == 'math500' and row.get('gold') is not None
            seen.add(key)
            items.append((x, row['gold']))
    assert seen == expected
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        scores = list(pool.map(evaluate_one, items, chunksize=4))
    assert all(x['correct'] in (0, 1) and x['judge'] != 'missing_gold' for x in scores)
    stable(pred(step).parent / 'scores.json', scores)
    correct = sum(x['correct'] for x in scores)
    return dict(step=step, correct=correct, responses=len(scores), questions=500,
                accuracy_pct=100*correct/len(scores))


def reason(counts):
    if len(counts) >= 3:
        a, b, c = counts[-3:]
        if a > b > c:
            return 'two_consecutive_decreases'
        if (max(a, b, c)-min(a, b, c))*200 <= 1500:
            return 'three_point_plateau'
    return None


def points():
    return [read(p) for p in sorted(AREA.glob('step-*/metric.json'))]


def archive(step):
    ck = checked_slot(step)
    target = AREA / f'best-candidate-{step:03d}'
    if not target.is_dir():
        stage = Path(tempfile.mkdtemp(prefix=f'.stage-{step}-', dir=AREA))
        subprocess.run(['cp', '-a', '--reflink=auto', str(ck/'policy'), str(stage/'policy')], check=True)
        ev.validate_weights(stage/'policy', 'rl')
        assert {f.name:f.stat().st_size for f in (ck/'policy').iterdir() if f.is_file()} == {
            f.name:f.stat().st_size for f in (stage/'policy').iterdir() if f.is_file()}
        stable(stage/'state.json', read(ck/'state.json'))
        os.rename(stage, target)
    ev.validate_weights(target/'policy','rl')
    assert read(target/'state.json')['step'] == step
    return target/'policy'


def commit(step):
    prior = [p for p in points() if p['step'] < step]
    path = metric_path(step)
    result = read(path) if path.exists() else grade(step)
    if not prior or result['correct'] > max(p['correct'] for p in prior):
        archive(step)
    stable(path, result)
    track = prior + [result]
    first = read(PROTOCOL)['first']
    assert [p['step'] for p in track] == [i for i in range(first,step+1) if due(i)]
    best = max(track, key=lambda p:p['correct'])
    trigger = reason([p['correct'] for p in track]) or ('limit' if step == LIMIT else None)
    print('MATH500_METRIC', json.dumps(result), flush=True)
    if trigger:
        selection = dict(reason=trigger, stopped_at=step, selected_step=best['step'],
                         selected_correct=best['correct'], history=track,
                         policy=str(AREA/f"best-candidate-{best['step']:03d}"/'policy'))
        stable(DECISION, selection)
        print('MATH500_STOP', json.dumps(selection), flush=True)
    return bool(trigger)


def finalize(guard):
    from compare_stages import audited, ORDER, PAPER_SFT, PAPER_RL, NOTES
    from paired_selection_ci_v1 import group, estimate
    choice = read(DECISION)
    selected = choice['selected_step']
    model = Path(choice['policy'])
    assert read(model.parent/'state.json')['step'] == selected
    ev.validate_weights(model, 'rl')
    label = f'rl-math500-selected-{selected:03d}'
    out = ev.ROOT/'predictions'/label
    if not (out/'summary.json').exists():
        guard()
        env = dict(os.environ, TREERL_SELECTION_LABEL=label)
        subprocess.run([sys.executable, 'selection_evaluate_v1.py','--model','rl','--rl-model-path',str(model)],
                       env=env, check=True)
        subprocess.run([sys.executable, 'score_eval.py', label], check=True)
    audits = {key:audited(tag) for key,tag in [('base','base'),('sft','sft'),('rl',label)]}
    configs = [{k:v for k,v in cfg.items() if k != 'model'} for _,cfg in audits.values()]
    assert configs[0] == configs[1] == configs[2] and audits['rl'][1]['model'] == str(model)
    table = {b:{k:res['benchmarks'][b]['accuracy_pct'] for k,(res,_) in audits.items()} for b in ORDER}
    for i,b in enumerate(ORDER):
        table[b].update(paper_sft=PAPER_SFT[i], paper_rl=PAPER_RL[i],
                        rl_minus_sft_pp=table[b]['rl']-table[b]['sft'])
    excluded = set(map(int,read(ev.ROOT/'train-test-exact-matches.json')['excluded']))
    bundles = {key:group(ev.ROOT/'predictions'/tag/'scores.json') for key,tag in
               [('base','base'),('sft','sft'),('rl',label)]}
    clean = {}
    for b in ORDER:
        clean[b] = {}
        for label0, scores in bundles.items():
            sample = [v for (bench,i),v in scores.items() if bench == b and i not in excluded]
            clean[b][label0] = 100*sum(sum(v.values()) for v in sample)/sum(len(v) for v in sample)
    result = dict(choice=choice, benchmarks_pct=table, exact_unseen_pct=clean,
                  six_benchmark_macro_average={k:sum(row[k] for row in table.values())/len(ORDER)
                                               for k in ['base','sft','rl','rl_minus_sft_pp']},
                  exclusions='Same fixed filter as baseline, including potential training overlaps through step 300.',
                  notes=[n for n in NOTES if 'stops after 300' not in n] +
                        ['MATH-500 was used for checkpoint selection. The other five benchmarks were held out.'],
                  rl_sft_paired_ci={'all':estimate(bundles['sft'],bundles['rl'],set()),
                                    'exact_unseen':estimate(bundles['sft'],bundles['rl'],excluded)})
    stable(AREA/'final.json', result)
    print('TREE_SELECTED_SIX_VERIFIED', selected, choice['stopped_at'], flush=True)


if __name__ == '__main__':
    assert reason([10,9]) is None and reason([12,11,10]) == 'two_consecutive_decreases'
    assert reason([1200,1207,1201]) == 'three_point_plateau' and reason([1200,1208,1200]) is None
    assert reason([1200,1220,1219]) is None and reason([1220,1200,1201]) is None
    assert len(work(ev.source())) == 1500
    print('MATH500_PROTOCOL_TEST_PASSED', flush=True)

