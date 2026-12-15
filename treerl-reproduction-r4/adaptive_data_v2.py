"""Build independent, single-domain training pools and exclude benchmark overlaps."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata

from evaluate import source

DATA = Path('/data/EnqiaoLu/adaptive-sft-grpo-q14-r1')
AIME = ('jonathanyin/aime_1983_2023_qwq-32b_traces', '0fce697e3b7bdc3c8521c9b2647ec5d4eac394a1')
AMC = ('edev2000/amc12-full', '317b5284e569d0b6af9f2b2c04091d2bed6acebb')
MATH = ('EleutherAI/hendrycks_math', '21a5633873b6a120296cce3e2df9d5550074f4a3')
CODE = ('deepmind/code_contests', '802411c3010cb00d1b05bad57ca77365a3c699d6')
MATH_INSTRUCTION = '\n\nPlease reason step by step and put your final answer in \\boxed{}.'
CODE_INSTRUCTION = '\n\nRead standard input and write the requested output to standard output.\nReturn your complete Python 3 solution in a single Python code block.'


def write(path, value):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def tokens(text):
    clean = unicodedata.normalize('NFKC', text).casefold()
    return re.findall(r'[a-z]+|\d+|[^\W\d_]', clean)


class Exclusions:
    def __init__(self):
        self.exact = set()
        self.index = defaultdict(set)
        self.ngrams = []
        for entry in source():
            words = tokens(entry['question'])
            self.exact.add(' '.join(words))
            parts = self.shingles(words)
            idx = len(self.ngrams)
            self.ngrams.append(parts)
            for g in parts:
                self.index[g].add(idx)

    @staticmethod
    def shingles(words):
        return set(zip(*(words[i:] for i in range(6))))

    def matches(self, words):
        if ' '.join(words) in self.exact:
            return True
        parts = self.shingles(words)
        counts = Counter(i for part in parts for i in self.index.get(part, ()))
        return any(n >= 3 and n >= .57 * min(len(parts), len(self.ngrams[i]))
                   for i,n in counts.items())


def fetch(repo, file):
    import requests
    name, revision = repo
    home = DATA/'sources'/name/revision
    path = home/file
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    errors = []
    for host in ('https://hf-mirror.com','https://huggingface.co'):
        try:
            with requests.get(f'{host}/datasets/{name}/resolve/{revision}/{file}',
                              stream=True, timeout=(10, 45)) as resp:
                resp.raise_for_status()
                with tempfile.NamedTemporaryFile('wb', dir=path.parent, delete=False) as handle:
                    for chunk in resp.iter_content(1 << 20):
                        handle.write(chunk)
                    temp = Path(handle.name)
            if file.endswith('.parquet'):
                import pyarrow.parquet as pq
                assert pq.ParquetFile(temp).metadata.num_rows > 0
            else:
                with temp.open() as f:
                    json.loads(f.readline())
            os.replace(temp, path)
            return path
        except Exception as exc:
            errors.append(f'{host} {type(exc).__name__}')
    raise RuntimeError(f'Could not fetch pinned train split {name}/{file}: {errors}')


def parquet(repo, file):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(fetch(repo, file)).iter_batches(batch_size=32):
        yield from batch.to_pylist()


def candidates(domain):
    if domain == 'grpo':
        from tree_run import dataset
        rows, order = dataset()
        for i in order:
            r = rows[i]
            yield str(i), r['text'], r['label']
    elif domain == 'aime2024':
        file='data/train-00000-of-00001.parquet'
        path=fetch(AIME,file)
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()=='a0b97b8ac6bb5f708317bea390a5e0745cc8f564ad68513a57420ddb50b50091'
        for r in parquet(AIME,file):
            if (int(r['Year'])<=2023 and str(r['Correct']).lower()=='true'
                    and str(r['Answer']).strip().isdigit() and r['Answer Attempt'] == int(r['Answer'])):
                sol = str(r['Solution Attempt'] or '').strip()
                if sol:
                    yield r['ID'],r['Question'],sol + '\n\n\\boxed{' + str(r['Answer']) + '}'
    elif domain == 'amc':
        for line in fetch(AMC,'amc12_dataset_full_annotated.jsonl').read_text().splitlines():
            r = json.loads(line)
            if int(r['problem_id'][:4]) > 2015:
                continue
            q = r['question']
            fields = re.split(r'\\(?:textbf|mathrm|text)\{\(([A-E])\)\}',q)
            choices = {k:v.replace(r'\qquad','').strip(' \\$') for k,v in zip(fields[1::2], fields[2::2])}
            val = choices.get(r['answer'])
            if val:
                yield r['problem_id'],q, r'The correct choice is '+r['answer']+r', giving \boxed{'+val+'}.'
    elif domain == 'livecodebench':
        files = ['train-00000-of-00039-e991a271dbfa9925.parquet','train-00001-of-00039-e092fe56fda18715.parquet','train-00002-of-00039-9cea23812e920e41.parquet']
        for name in files:
            for r in parquet(CODE,'data/'+name):
                by_language = zip(r['solutions']['language'], r['solutions']['solution'])
                for language,program in by_language:
                    if language!=3 or not program.strip():
                        continue
                    try:
                        ast.parse(program)
                    except (SyntaxError, ValueError, RecursionError):
                        continue
                    yield r['name'], r['description'], chr(96)*3+'python\n'+program.strip()+'\n'+chr(96)*3
                    break
    else:
        for topic in ('algebra','counting_and_probability','geometry','intermediate_algebra','number_theory','prealgebra','precalculus'):
            for i,r in enumerate(parquet(MATH,topic+'/train-00000-of-00001.parquet')):
                if domain == 'math500' or str(r['level']) in ('Level 4','Level 5'):
                    yield f'{topic}:{i}',r['problem'],r['solution']


def build(domain):
    folder = DATA/'pools'
    folder.mkdir(parents=True,exist_ok=True)
    manifest = folder/(domain+'.json')
    if manifest.exists():
        return json.loads(manifest.read_text())
    block = Exclusions()
    stats = Counter()
    seen = set()
    with tempfile.NamedTemporaryFile('w',dir=folder,delete=False) as f:
        for row_id,q,a in candidates(domain):
            words = tokens(q)
            key = ' '.join(words)
            if not key or not str(a).strip() or key in seen:
                stats['duplicate_or_empty'] += 1
                continue
            if block.matches(words):
                stats['benchmark_overlaps_excluded'] += 1
                continue
            seen.add(key)
            json.dump({'source_id':row_id,'q':q,'a':a},f,ensure_ascii=False)
            f.write('\n')
        tmp = Path(f.name)
    if len(seen)<32:
        raise ValueError(f'Insufficient independent examples: {domain} {len(seen)}')
    sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
    dest = folder/f'{domain}-{sha[:12]}.jsonl'
    os.replace(tmp,dest)
    record = dict(domain=domain, path=str(dest), examples=len(seen), sha256=sha, **stats)
    write(manifest, record)
    print('TRAIN_POOL',json.dumps(record),flush=True)
    return record

if __name__=='__main__':
    import sys
    build(sys.argv[1])
