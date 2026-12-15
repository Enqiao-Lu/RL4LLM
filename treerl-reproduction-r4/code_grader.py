"""Isolate generated LiveCodeBench programs, then run the pinned public test harness."""
import ctypes as C
import errno
import json
import os
import resource
import sys
from pathlib import Path
import subprocess
import shutil

ROOT = Path("/data/EnqiaoLu/treerl-reproduction-r1/code-grader-root")
CODE = Path(__file__).resolve().parent
PASS, FAIL = 41,42

def init_root():
    if ROOT.exists():
        if not (ROOT/"READY").is_file():raise RuntimeError("Incomplete grader root")
        return
    from tempfile import mkdtemp
    tmp=Path(mkdtemp(prefix="grader-root-",dir=ROOT.parent))
    shutil.copytree("/usr/lib/python3.12",tmp/"stdlib",ignore=shutil.ignore_patterns("site-packages","dist-packages","__pycache__","test","tests"))
    for folder,dirs,files in os.walk(tmp):
        Path(folder).chmod(0o555)
        for nm in files:
            p=Path(folder)/nm
            if not p.is_symlink():p.chmod(0o444)
    (tmp/"READY").touch()
    tmp.rename(ROOT)

def limits():
    import ctypes.util
    libc=C.CDLL(None,use_errno=True)
    lib=C.CDLL("libseccomp.so.2",use_errno=True)
    lib.seccomp_init.argtypes=[C.c_uint32];lib.seccomp_init.restype=C.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[C.c_char_p];lib.seccomp_syscall_resolve_name.restype=C.c_int
    lib.seccomp_rule_add.argtypes=[C.c_void_p,C.c_uint32,C.c_int,C.c_uint];lib.seccomp_rule_add.restype=C.c_int
    lib.seccomp_load.argtypes=[C.c_void_p];lib.seccomp_load.restype=C.c_int
    ctx=lib.seccomp_init(0x00050000|errno.EPERM)
    if not ctx:raise RuntimeError("seccomp init")
    for name in ("read write readv writev pread64 fstat newfstatat stat lstat statx lseek close openat access faccessat faccessat2 readlink readlinkat getdents64 getcwd mmap munmap mprotect mremap madvise brk arch_prctl futex futex_waitv getrandom getpid gettid getuid geteuid getgid getegid rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack setitimer getitimer alarm restart_syscall time clock_gettime clock_getres gettimeofday getrusage times sched_yield sched_getaffinity fcntl dup dup2 dup3 ioctl uname exit exit_group").split():
        num=lib.seccomp_syscall_resolve_name(name.encode())
        if num>=0 and lib.seccomp_rule_add(ctx,0x7fff0000,num,0)!=0:raise RuntimeError("Cannot add sandbox rule")
    os.chroot(ROOT);os.chdir("/")
    os.setgroups([]);os.setresgid(65534,65534,65534);os.setresuid(65534,65534,65534)
    if os.geteuid()==0 or libc.prctl(38,1,0,0,0)!=0:raise RuntimeError("Sandbox credentials")
    for what,count in ((resource.RLIMIT_AS,3*1024**3),(resource.RLIMIT_CORE,0),(resource.RLIMIT_CPU,80),(resource.RLIMIT_NOFILE,32),(resource.RLIMIT_NPROC,0),(resource.RLIMIT_FSIZE,0)):
        resource.setrlimit(what,(count,count))
    os.environ.clear();sys.dont_write_bytecode=True
    sys.path[:]=["/stdlib","/stdlib/lib-dynload"]
    if lib.seccomp_load(ctx)!=0:raise RuntimeError("Sandbox filter")
def child(probe=False):
    import importlib.util
    spec=importlib.util.spec_from_file_location("lcb_testing",CODE/"lcb_testing_28fef95.py")
    test=importlib.util.module_from_spec(spec);spec.loader.exec_module(test)
    import collections, fractions, typing, inspect, io, contextlib, signal, faulthandler, socket, hashlib, statistics
    data=json.load(sys.stdin) if not probe else None
    limits()
    if probe:
        assert os.geteuid()==65534 and not Path("/data").exists() and not Path("/proc").exists()
        try:socket.socket()
        except PermissionError:pass
        else:raise RuntimeError("Unexpected network access")
        return PASS
    outcomes,_=test.run_test({"input_output":json.dumps(data["case"])},test=data["code"],timeout=6)
    return PASS if len(outcomes)==len(data["case"]["inputs"]) and all(v is True or v==1 for v in outcomes) else FAIL

def judge(code,case):
    env={'PATH':'/usr/bin:/bin','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    try:
        res=subprocess.run(['/usr/bin/python3',str(Path(__file__).resolve()),'child'],input=json.dumps({'case':case,'code':code}).encode(),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=90,env=env)
    except subprocess.TimeoutExpired:return False,"timeout"
    if res.returncode==PASS:return True,"pass"
    if res.returncode==FAIL:return False,"wrong_or_runtime"
    return False,"no_verdict_"+str(res.returncode)
if __name__=='__main__':
    if sys.argv[1] in ('child','probe'):
        sys.exit(child(sys.argv[1]=='probe'))
    init_root()
    env={'PATH':'/usr/bin:/bin','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    res=subprocess.run(['/usr/bin/python3',__file__,'probe'],env=env)
    assert res.returncode==PASS,res.returncode
    case={'inputs':['2 3\n','10 4\n'],'outputs':['5','14'],'fn_name':None}
    right=judge('a,b=map(int,input().split()); print(a+b)',case)
    wrong=judge('print(0)',case)
    assert right==(True,'pass') and wrong[0] is False,(right,wrong)
    print('LCB_GRADER_VALIDATED',right,wrong)
