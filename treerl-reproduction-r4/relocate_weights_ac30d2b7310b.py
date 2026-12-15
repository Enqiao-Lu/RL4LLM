"""Publish verified Qwen and training checkpoints under the user's workspace."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import time


WORK = Path('/workspace/fudan/EnqiaoLu')
DATA = Path('/data/EnqiaoLu')
TARGET = WORK / 'weights'
BACKUP = DATA / 'treerl-weights-before-workspace-20261215'
ADAPTIVE = 'adaptive-sft-grpo-q14-r1/'
ACTIVE = ADAPTIVE + 'grpo-timely-v1'
GROUPS = ('treerl-sft/Qwen2.5-14B', ADAPTIVE + 'sft', ACTIVE,
          ADAPTIVE + 'grpo-chat-r2', 'treerl-sft/runs', 'treerl-reproduction-r1/rl-300')
BLOCK = 8 * 1024**2


def require(ok, reason):
    if not ok:
        raise RuntimeError(str(reason))


def rename_new(source, destination):
    require(not os.path.lexists(destination), destination)
    os.rename(source, destination)


def write_new(path, value):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix='.manifest-', delete=False) as fp:
        json.dump(value, fp, sort_keys=True, ensure_ascii=False)
        fp.flush()
        os.fsync(fp.fileno())
    rename_new(fp.name, path)


def signature(path):
    s = path.lstat()
    require(stat.S_ISREG(s.st_mode), path)
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


def inventory(root):
    require(root.resolve(strict=True) == root and root.is_dir(), root)
    files, folders = {}, set()
    for entry in root.rglob('*'):
        rel = str(entry.relative_to(root))
        if stat.S_ISDIR(entry.lstat().st_mode):
            folders.add(rel)
        else:
            files[rel] = signature(entry)
    return files, folders


def digest(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def copy_checked(source, dest, expected, scratch):
    require(signature(source) == expected, source)
    if os.path.lexists(dest):
        require(signature(dest)[2] == expected[2], dest)
        before = digest(source)
        require(before == digest(dest) and signature(source) == expected, source)
    else:
        h = hashlib.sha256()
        with source.open('rb') as src, tempfile.NamedTemporaryFile(
                dir=scratch, prefix='part-', delete=False) as out:
            while block := src.read(BLOCK):
                h.update(block)
                out.write(block)
            out.flush()
            os.fsync(out.fileno())
            os.fchmod(out.fileno(), stat.S_IMODE(os.fstat(src.fileno()).st_mode) & 0o777)
        before = h.hexdigest()
        partial = Path(out.name)
        require(signature(source) == expected and partial.stat().st_size == expected[2], source)
        require(digest(partial) == before, partial)
        rename_new(partial, dest)
    return dict(source=expected, destination=signature(dest), sha256=before)


def validate_model_files(root):
    indices = list(root.rglob('model.safetensors.index.json'))
    require(indices, f'No weight index under {root}')
    for idx in indices:
        files = set(json.loads(idx.read_text())['weight_map'].values())
        require(files and files == {p.name for p in idx.parent.glob('*.safetensors')}, idx)
        require(all((idx.parent / name).stat().st_size > 0 for name in files), idx)
    for marker in root.rglob('verified.json'):
        record = json.loads(marker.read_text())
        if 'files' in record:
            for name, size in record['files'].items():
                require((marker.parent / name).stat().st_size == size and size > 0, marker)
    return len(indices)


def publish(source, dest, backup, pending):
    # The GPFS mounts cannot exchange a symlink with a directory atomically.
    # Stage both sides, preserve the original directory and roll back on error.
    if not os.path.lexists(pending):
        pending.symlink_to(dest, target_is_directory=True)
    require(pending.is_symlink() and pending.resolve(strict=True) == dest, pending)
    rename_new(source, backup)
    try:
        rename_new(pending, source)
    except BaseException:
        rename_new(backup, source)
        raise
    require(source.is_symlink() and source.resolve(strict=True) == dest, source)
    require(backup.resolve(strict=True) == backup and not backup.samefile(dest), backup)


def migrate(group):
    source, dest, backup = DATA / group, TARGET / group, BACKUP / group
    for parent in (source.parent, dest.parent, backup.parent):
        require(parent.resolve(strict=True) == parent, parent)
    pending = backup.with_name(backup.name + '.pending')
    manifest = backup.with_name(backup.name + '.sha256.json')
    if not os.path.lexists(source) and backup.is_dir() and not backup.is_symlink():
        rename_new(backup, source)
    if source.is_symlink():
        require(source.resolve(strict=True) == dest and backup.is_dir() and not backup.is_symlink(), source)
        record = json.loads(manifest.read_text())
        require(record['target'] == str(dest), manifest)
        for rel, detail in record['files'].items():
            if rel.endswith(('.safetensors', '.pt', '.pth', '.bin')):
                require(signature(dest / rel) == detail['destination'], dest / rel)
        return record['summary']
    require(not os.path.lexists(backup), backup)
    if not dest.exists():
        dest.mkdir()
    require(dest.resolve(strict=True) == dest and dest.is_dir(), dest)
    scratch = TARGET / '.migration-20261215'
    scratch.mkdir(exist_ok=True)
    require(scratch.resolve(strict=True) == scratch, scratch)
    verified = {}
    start = time.monotonic()
    while True:
        files, dirs = inventory(source)
        if group == ACTIVE and any(not (source / rel / 'verified.json').exists()
                                   for rel in dirs if Path(rel).name.startswith('checkpoint-')):
            print('WAITING_FOR_SAVE', group, flush=True)
            time.sleep(45)
            continue
        for rel in sorted(dirs):
            child = dest / rel
            child.mkdir(exist_ok=True)
            require(child.resolve(strict=True) == child, child)
        stable = []
        changing = []
        for rel, sig in files.items():
            if rel in verified and sig == verified[rel]['source']:
                continue
            if group == ACTIVE and (rel in ('status.json', 'complete.json') or
                                    rel.endswith(('/rollouts.jsonl', '/metrics.jsonl'))):
                changing.append(rel)
            else:
                stable.append(rel)
        print('COPY', group, 'files', len(files), 'GiB', round(sum(s[2] for s in files.values())/2**30, 2), flush=True)
        stable.sort(key=lambda rel: files[rel][2], reverse=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            jobs = {pool.submit(copy_checked, source / rel, dest / rel, files[rel], scratch): rel
                    for rel in stable}
            for job in concurrent.futures.as_completed(jobs):
                rel = jobs[job]
                verified[rel] = job.result()
                if files[rel][2] >= 2**30:
                    total = sum(r['source'][2] for r in verified.values())
                    print('VERIFIED_GIB', group, round(total/2**30, 2),
                          'seconds', round(time.monotonic()-start, 1), flush=True)
        if group == ACTIVE and inventory(source) != (files, dirs):
            continue
        for rel in changing:
            if os.path.lexists(dest / rel):
                stale = Path(tempfile.mkdtemp(dir=scratch, prefix='previous-'))
                rename_new(dest / rel, stale / Path(rel).name)
            verified[rel] = copy_checked(source / rel, dest / rel, files[rel], scratch)
        current, actual_dirs = inventory(dest)
        require(actual_dirs == dirs and current == {r: v['destination'] for r, v in verified.items()}, dest)
        models = validate_model_files(dest)
        summary = dict(group=group, files=len(files), bytes=sum(s[2] for s in files.values()), models=models)
        if inventory(source) == (files, dirs):
            break
        require(group == ACTIVE, f'Inconsistent source: {source}')
    if manifest.exists():
        previous = Path(tempfile.mkdtemp(dir=BACKUP, prefix='previous-'))
        rename_new(manifest, previous / manifest.name)
    write_new(manifest, dict(target=str(dest), files=verified, summary=summary))
    require(inventory(source) == (files, dirs), f'Concurrent write: {source}')
    publish(source, dest, backup, pending)
    require(inventory(backup) == (files, dirs), f'Concurrent write during handoff: {backup}')
    print('WORKSPACE_VERIFIED', json.dumps(summary), flush=True)
    return summary


def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    for root in (WORK, DATA, BACKUP, TARGET):
        require(root.resolve(strict=True) == root and root.is_dir(), root)
    with (BACKUP / 'migration.lock').open('a+b') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = [migrate(group) for group in GROUPS]
        for group in GROUPS:
            require((DATA / group).resolve(strict=True) == TARGET / group, group)
        summary = dict(groups=rows, target=str(TARGET), backup=str(BACKUP),
                       files=sum(r['files'] for r in rows), bytes=sum(r['bytes'] for r in rows))
        receipt = TARGET / 'migration-20261215.json'
        if not receipt.exists():
            write_new(receipt, summary)
        require(json.loads(receipt.read_text()) == summary, receipt)
        print('ALL_WEIGHTS_VERIFIED', json.dumps(summary), flush=True)


if __name__ == '__main__' and sys.argv[1:] == ['migrate']:
    os.umask(0o077)
    main()
