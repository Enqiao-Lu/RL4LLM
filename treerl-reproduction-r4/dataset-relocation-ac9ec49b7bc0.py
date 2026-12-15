"""Publish verified workspace datasets and redirect the existing training input paths."""
import collections
import ctypes
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time

WORK = Path('/workspace/fudan/EnqiaoLu')
DATA = Path('/data/EnqiaoLu')
TARGET = WORK/'datasets'
BACKUP = DATA/'treerl-datasets-before-workspace-20261211'
RECEIPT = 'treerl-migration-20261211.json'
GROUPS = (
    'treerl-sft/T1', 'treerl-sft/arrow-build', 'treerl-sft/t1-qwen14b-tokens-r1',
    'adaptive-sft-grpo-q14-r1/sources', 'adaptive-sft-grpo-q14-r1/pools',
    'treerl-reproduction-r1/sources', 'treerl-reproduction-r1/benchmarks',
)


def exists(path):
    return os.path.lexists(path)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def inventory(root):
    if root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError(f'Expected a real directory: {root}')
    result = {}
    for p in sorted(root.rglob('*')):
        rel = str(p.relative_to(root))
        info = p.lstat()
        if stat.S_ISLNK(info.st_mode):
            link = os.readlink(p)
            if os.path.isabs(link) or not p.resolve(strict=True).is_relative_to(root):
                raise ValueError(f'Snapshot link leaves dataset: {p}')
            result[rel] = ['link', link]
        elif stat.S_ISDIR(info.st_mode):
            result[rel] = ['dir']
        elif stat.S_ISREG(info.st_mode):
            result[rel] = ['file', info.st_size, digest(p)]
            after = p.stat()
            if (info.st_ino, info.st_mtime_ns, info.st_size) != (after.st_ino, after.st_mtime_ns, after.st_size):
                raise RuntimeError(f'Source changed during verification: {p}')
        else:
            raise ValueError(f'Unexpected file type: {p}')
    return result


def rename_new(src, dst):
    if exists(dst):
        raise FileExistsError(dst)
    os.rename(src, dst)


def write_new(path, record):
    with path.open('x', encoding='utf8') as fp:
        json.dump(record, fp, ensure_ascii=False, sort_keys=True)
        fp.flush()
        os.fsync(fp.fileno())


def publish():
    if exists(TARGET):
        plan = read(TARGET/RECEIPT)
        if TARGET.resolve() != TARGET or plan['groups'] != list(GROUPS) or plan['source'] != str(DATA):
            raise ValueError('Existing workspace dataset directory is unrelated')
        for group in GROUPS:
            if inventory(TARGET/group) != plan['contents'][group]:
                raise ValueError(f'Existing workspace copy differs: {group}')
        return plan
    stage = Path(tempfile.mkdtemp(prefix='.treerl-datasets-stage-', dir=WORK))
    contents = {}
    for group in GROUPS:
        src, dst = DATA/group, stage/group
        if src.resolve(strict=True) != src:
            raise ValueError(f'Unexpected input path: {src}')
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, symlinks=True)
        contents[group] = inventory(src)
        if inventory(dst) != contents[group]:
            raise ValueError(f'Copy verification failed: {group}')
        print('COPY_SHA256_VERIFIED', group, flush=True)
    plan = dict(source=str(DATA), destination=str(TARGET), groups=list(GROUPS), contents=contents)
    write_new(stage/RECEIPT, plan)
    rename_new(stage, TARGET)
    return plan


def exchange(src, staged_link):
    api = getattr(ctypes.CDLL(None, use_errno=True), 'renameat2', None)
    if api is None:
        return False
    api.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    api.restype = ctypes.c_int
    if api(-100, os.fsencode(src), -100, os.fsencode(staged_link), 2) == 0:
        return True
    code = ctypes.get_errno()
    if code in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
        return False
    raise OSError(code, os.strerror(code))


def redirect(group, expected):
    src, dst, backup = DATA/group, TARGET/group, BACKUP/group
    pending = backup.with_name(backup.name + '.pending-link')
    if src.is_symlink():
        if src.resolve(strict=True) != dst or backup.is_symlink() or not backup.is_dir():
            raise ValueError(f'Unrecognized existing redirect: {src}')
        return
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not exists(src):
        if (not backup.is_dir() or backup.is_symlink() or not pending.is_symlink()
                or pending.resolve(strict=True) != dst or inventory(backup) != expected):
            raise ValueError(f'Original path missing with no verified recovery: {src}')
        rename_new(pending, src)
        return
    if inventory(src) != expected:
        raise ValueError(f'Original dataset changed before switch: {src}')
    if not exists(backup) and not exists(pending):
        backup.symlink_to(dst, target_is_directory=True)
    if exists(backup):
        if not backup.is_symlink() or backup.resolve(strict=True) != dst:
            raise FileExistsError(backup)
        if exchange(src, backup):
            return
        rename_new(backup, pending)
    if not pending.is_symlink() or pending.resolve(strict=True) != dst:
        raise ValueError(f'Unexpected staging path: {pending}')
    rename_new(src, backup)
    try:
        rename_new(pending, src)
    except BaseException:
        if not exists(src):
            rename_new(backup, src)
        raise


def verify_inputs():
    for group in GROUPS:
        dst = TARGET/group
        backup = BACKUP/group
        if (dst.resolve(strict=True) != dst or (DATA/group).resolve(strict=True) != dst
                or not backup.is_dir() or backup.is_symlink() or os.path.samefile(backup, dst)):
            raise ValueError(f'Inconsistent dataset locations: {group}')
    pools = TARGET/'adaptive-sft-grpo-q14-r1/pools'
    for dataset in ('aime2024', 'livecodebench', 'grpo'):
        details = read(pools/(dataset + '.json'))
        used = Path(details['path'])
        if used.resolve(strict=True).parent != pools or digest(used) != details['sha256']:
            raise ValueError(f'Pool manifest or resolved input mismatch: {dataset}')
    tasks = DATA/'treerl-reproduction-r1/benchmarks/tasks.jsonl'
    with tasks.open() as f:
        counts = collections.Counter(json.loads(line)['benchmark'] for line in f)
    expected = dict(math500=500, omni500_public=500, aime2024=30, amc=83, olympiad=675, livecodebench=266)
    if counts != expected or digest(tasks) != read(tasks.parent/'manifest.json')['tasks_sha256']:
        raise ValueError('Evaluation dataset or counts changed')
    with (DATA/'treerl-sft/T1/sft.jsonl').open('rb') as f:
        if sum(1 for _ in f) != 10005:
            raise ValueError('T1 training dataset count changed')
    author = WORK/'TreeRL/datasets/train/train_30k.jsonl'
    if digest(author) != '9b6d64dfc0a4c1f80e1fdbcee414edb83103ec5cf41ce25b12066d863620bacc':
        raise ValueError('Author training data changed')
    return dict(counts)


def migrate():
    plan = publish()
    if not exists(BACKUP):
        BACKUP.mkdir()
        write_new(BACKUP/'workspace-target.json', dict(target=str(TARGET), groups=list(GROUPS)))
    marker = read(BACKUP/'workspace-target.json')
    if BACKUP.resolve(strict=True) != BACKUP or marker != dict(target=str(TARGET), groups=list(GROUPS)):
        raise ValueError('Unrecognized backup directory')
    for group in GROUPS:
        redirect(group, plan['contents'][group])
        print('WORKSPACE_INPUT', group, flush=True)
    counts = verify_inputs()
    print('MIGRATION_VERIFIED', json.dumps(dict(destination=str(TARGET), backup=str(BACKUP),
          files=sum(v[0]=='file' for g in plan['contents'].values() for v in g.values()),
          bytes=sum(v[1] for g in plan['contents'].values() for v in g.values() if v[0]=='file'),
          tests=counts, finished_unix=time.time())), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] != ['migrate'] or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Expected a tracked CPU-only migration')
    if WORK.resolve(strict=True) != WORK or DATA.resolve(strict=True) != DATA:
        raise ValueError('Unexpected workspace roots')
    with (Path(__file__).resolve().parent/'.dataset-relocation.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        migrate()
