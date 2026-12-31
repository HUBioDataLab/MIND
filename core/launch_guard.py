"""Refuse a second training launch into an output directory that is in use or already holds checkpoints.

Two pretrainings that write into one output directory mix their checkpoints, for example when a run started by hand
and a script that starts the same run later both use the directory. Independent checks stand between a launch and it:

* a ``run`` lock: ``flock`` on a file kept OUTSIDE the output directory, taken by the training process itself
  (:func:`acquire_run_lock`) and held until it exits, so a killed run frees it and a live run cannot be doubled;
* a ``launch`` lock: the same kind of ``flock``, taken by a launcher script that starts a worker whose code does not
  take the run lock (an older checkout). The worker inherits the open file, so it keeps the lock after the launcher is
  gone;
* the process table: any live ``core.train_pretrain`` worker whose ``--output-dir`` resolves to the directory;
* arm state (:func:`arm_state`): RUNNING / DONE / PARTIAL / EMPTY for the run an output directory identifies, so a
  launcher script can wait for a live run, skip a finished one and refuse a stopped one instead of starting a second;
* checkpoints: a directory that already holds ``*.ckpt`` files is refused unless the launch continues that very run
  (``--ckpt-path`` inside the directory, or ``--resume-latest`` / ``RESUME=1``, which pick the newest intact
  epoch-boundary checkpoint of the directory and fail when there is none) or overrides the rule on purpose
  (``--allow-existing-output`` / ``ALLOW_EXISTING_OUTPUT=1``: a from-scratch start that may mix checkpoints).

The lock files carry a JSON note (pid, start time, command line) only to name the holder in messages; the kernel lock
is the authority, so a note of a dead process is reported as stale and never trusted. Standard library only, so the
file can run as ``python core/launch_guard.py`` without importing the training stack.
"""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

LOCK_DIR_ENV = "MIND_LAUNCH_LOCK_DIR"
HELD_ENV = "MIND_LAUNCH_LOCK_HELD"   # a launcher that holds the launch lock exports its path, so the checks it starts accept it
REFUSED_EXIT_CODE = 2
KINDS = ("launch", "run")
_held = {}  # run-lock handles of this process; they stay open until it exits


BUSY_HINT = (" -- that run is in progress and keeps its output; wait for it (a chain script adopts a running arm by itself), "
             "or start a deliberate replica in its own directory (chain scripts: REP=2; make train: OUTPUT_DIR=<dir>_rep2 LOG=<name>_rep2)")


class LaunchRefused(RuntimeError):
    """The launch must not go ahead; the message names the directory, the holder and the way out."""


LEGACY_LOCK_DIR = Path.home() / ".cache" / "mind" / "launch_locks"   # the former location, a cache directory that people clean
STOP_WAIT_SECONDS = 120.0
PROBE_RETRY_SECONDS = 1.0   # a probe holds the lock for microseconds; real acquirers retry for this long before they refuse


def lock_dir() -> Path:
    """The single place that decides where lock files live: a per-user STATE directory (not a cache), or the env override."""
    if os.environ.get(LOCK_DIR_ENV):
        return Path(os.environ[LOCK_DIR_ENV])
    state_home = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(state_home) / "mind" / "launch_locks"


def canonical(output_dir, base=None) -> str:
    """Absolute path with symlinks resolved; a relative path is read against ``base`` (default: the cwd)."""
    return os.path.realpath(os.path.join(base or os.getcwd(), os.path.expanduser(str(output_dir))))


def lock_path(output_dir, kind: str) -> Path:
    if kind not in KINDS:
        raise ValueError(f"lock kind must be one of {KINDS}, got {kind!r}")
    path = canonical(output_dir)
    return lock_dir() / _lock_name(path, kind)


def _lock_name(canonical_path: str, kind: str) -> str:
    digest = hashlib.sha1(canonical_path.encode()).hexdigest()[:12]
    return f"{os.path.basename(canonical_path) or 'root'}-{digest}.{kind}.lock"


def legacy_lock_path(output_dir, kind: str):
    """The pre-22-Dec lock file of the directory (a holder started by older code still has it), or None when it is not
    consulted (an explicit ``MIND_LAUNCH_LOCK_DIR`` replaces every default location)."""
    if os.environ.get(LOCK_DIR_ENV):
        return None
    return LEGACY_LOCK_DIR / _lock_name(canonical(output_dir), kind)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_proc(pid: int):
    """(start_ticks, argv, cwd) of a live process, or None when it is gone or a zombie."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        fields = stat[stat.rindex(")") + 2:].split()
        if fields[0] == "Z":
            return None
        argv = [p.decode(errors="replace") for p in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if p]
        try:
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except OSError:
            cwd = ""
        return int(fields[19]), argv, cwd
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError):
        return None


def _short(argv, limit=200) -> str:
    text = " ".join(argv)
    return text if len(text) <= limit else text[:limit] + "..."


def holder_note(pid: int, kind: str, output_dir) -> dict:
    proc = read_proc(pid)
    return {"kind": kind, "pid": pid, "start_ticks": proc[0] if proc else None, "argv": proc[1] if proc else [],
            "cwd": proc[2] if proc else "", "output_dir": canonical(output_dir), "host": socket.gethostname(),
            "utc": _utc_now()}


def write_note(path: Path, note: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)   # no O_TRUNC: a refused launcher never erases the holder's note
    with os.fdopen(fd, "r+") as handle:
        handle.truncate(0)
        handle.write(json.dumps(note) + "\n")


def read_note(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def note_state(note) -> str:
    """alive / dead / reused for the process a note names."""
    proc = read_proc(note["pid"]) if note and note.get("pid") else None
    if proc is None:
        return "dead"
    return "alive" if note.get("start_ticks") == proc[0] else "reused"


def _open_lock(path: Path, create: bool = True):
    """File descriptor of a lock file; an unusable lock directory is a refusal (never a raw traceback), a missing legacy
    file is None."""
    try:
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
        return os.open(path, os.O_RDWR | (os.O_CREAT if create else 0), 0o644)
    except FileNotFoundError:
        if not create:
            return None
        raise LaunchRefused(f"cannot use the launch lock directory {path.parent} (not creatable); nothing was started")
    except OSError as exc:
        raise LaunchRefused(f"cannot use the launch lock file {path}: {exc}; nothing was started") from None


def _flock_retrying(fd: int, operation: int, seconds: float = PROBE_RETRY_SECONDS) -> bool:
    """flock(NONBLOCK) that retries for ``seconds``: a concurrent probe holds a shared lock for a moment and must not be
    mistaken for a holder. False when the lock is still held after that."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            fcntl.flock(fd, operation | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)


def lock_is_free(path: Path, create: bool = True) -> bool:
    """True when nobody holds the flock. The probe takes a SHARED lock for a moment (probes never exclude each other and
    only an exclusive holder makes it fail); it never keeps the lock."""
    fd = _open_lock(path, create)
    if fd is None:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    finally:
        os.close(fd)


def lock_files(output_dir, kind: str) -> list:
    """Every lock file that can hold the directory for ``kind``: the current one first, then the legacy one."""
    legacy = legacy_lock_path(output_dir, kind)
    return [(lock_path(output_dir, kind), True)] + ([(legacy, False)] if legacy else [])


def processes_holding(path: Path) -> list:
    """pids that have the lock file open (an inherited descriptor keeps the lock alive)."""
    target = os.path.realpath(path)
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            for fd in (entry / "fd").iterdir():
                if os.path.realpath(os.readlink(fd)) == target:
                    found.append(int(entry.name))
                    break
        except OSError:
            continue
    return found


def describe_busy(path: Path, kind: str, output_dir) -> str:
    note = read_note(path)
    named = ""
    if note and note.get("pid"):
        state = note_state(note)
        named = (f"; its note names pid {note['pid']} ({state}) started {note.get('utc')}: {_short(note.get('argv') or [])}")
    holders = processes_holding(path)
    shown = []
    for pid in holders[:6]:
        proc = read_proc(pid)
        shown.append(f"pid {pid}: {_short(proc[1], 120) if proc else '?'}")
    others = f"; processes with the lock file open: {' | '.join(shown) if shown else 'none visible to this user'}"
    return f"{kind} lock {path} is HELD{named}{others}"


DEFAULT_OUTPUT_DIR = "./outputs/universal_pretrain"   # core.train_pretrain's --output-dir default


def ancestor_pids(pid=None) -> set:
    """The process ``pid`` (default: this one) and its parents up to init."""
    found, pid = set(), pid or os.getpid()
    while pid > 1 and pid not in found:
        found.add(pid)
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            pid = int(stat[stat.rindex(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return found


def _worker_output_dir(argv, cwd):
    """The directory a ``core.train_pretrain`` argv writes (its --output-dir or the default), or None when a relative value
    cannot be resolved because the worker's cwd is unreadable (never guessed against the checker's cwd)."""
    value = None
    for i, arg in enumerate(argv):
        if arg == "--output-dir" and i + 1 < len(argv):
            value = argv[i + 1]
        elif arg.startswith("--output-dir="):
            value = arg.split("=", 1)[1]
    value = DEFAULT_OUTPUT_DIR if value is None else value
    if not cwd and not os.path.isabs(os.path.expanduser(value)):
        return None
    return canonical(value, cwd or None)


def _python_entry(argv):
    """What a Python command line runs: ("-m", module), ("script", path), or None for ``-c``, stdin, an interactive
    interpreter, an unknown option or another program. Arguments of the program itself are never looked at."""
    if not argv or not os.path.basename(argv[0]).startswith("python"):
        return None
    rest = list(argv[1:])
    while rest:
        arg = rest.pop(0)
        if arg == "--":
            return ("script", rest[0]) if rest else None
        if arg == "--check-hash-based-pycs":
            rest = rest[1:]
        elif arg == "-" or arg.startswith("--"):
            return None
        elif not arg.startswith("-"):
            return "script", arg
        else:   # single-letter options, possibly joined (-um module, -Werror)
            for i, letter in enumerate(arg[1:], start=2):
                if letter in "mWX":   # the value is the rest of this argument or the next one
                    value = arg[i:] or (rest.pop(0) if rest else "")
                    if letter == "m":
                        return "-m", value
                    break
                if letter not in "bBdEhiIOPqRsStuvVx?":   # -c included
                    return None
    return None


def _runs_trainer(argv, cwd) -> bool:
    """Whether the process really runs the trainer: ``-m core.train_pretrain`` or the script ``core/train_pretrain.py`` of any
    checkout. This decides who may be signalled, so a relative script path with an unreadable cwd is not a match."""
    kind, target = _python_entry(argv) or (None, "")
    if kind == "-m":
        return target == "core.train_pretrain"
    if kind != "script" or not (cwd or os.path.isabs(target)):
        return False
    return Path(os.path.realpath(os.path.join(cwd, target))).parts[-2:] == ("core", "train_pretrain.py")


def _is_trainer(argv) -> bool:
    """Broad match for the launch check, where a false match only refuses a launch; signals use :func:`_runs_trainer`."""
    return (bool(argv) and os.path.basename(argv[0]).startswith("python")
            and any(a == "core.train_pretrain" or a.endswith("train_pretrain.py") for a in argv))


def _checks_the_guard(argv, cwd) -> bool:
    """Whether the trainer script this command line runs asks the guard itself (``guard_worker_start``). Unknown or unreadable
    is False: such a process stays counted as a writer."""
    kind, target = _python_entry(argv) or (None, "")
    if kind == "-m" and target == "core.train_pretrain" and cwd:
        script = Path(cwd) / "core" / "train_pretrain.py"
    elif kind == "script" and (cwd or os.path.isabs(target)):
        script = Path(os.path.join(cwd, target))
    else:
        return False
    try:
        return "guard_worker_start" in script.read_text(errors="replace")
    except OSError:
        return False


def trainers_writing(output_dir, ignore=(), skip_guarded=False) -> list:
    """Live ``core.train_pretrain`` workers whose --output-dir is ``output_dir``: [(pid, argv)].

    ``skip_guarded``: leave out workers whose script asks the guard itself. The caller holds the run lock, so such a worker
    has not taken it (one that had would hold it) and is refused by it, or accepted only after the caller has exited."""
    want = canonical(output_dir)
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) in ignore or int(entry.name) == os.getpid():
            continue
        proc = read_proc(int(entry.name))
        if proc is None:
            continue
        _, argv, cwd = proc
        if not _is_trainer(argv):
            continue
        if _worker_output_dir(argv, cwd) == want and not (skip_guarded and _checks_the_guard(argv, cwd)):
            found.append((int(entry.name), argv))
    return found


def own_trainers() -> dict:
    """Live ``core.train_pretrain`` processes of the current user (the data-loader workers of a run included):
    {pid: (start_ticks, argv, CUDA_VISIBLE_DEVICES)}; the variable is None when it is unset or unreadable."""
    found = {}
    for entry in Path("/proc").iterdir():
        try:
            if not entry.name.isdigit() or entry.stat().st_uid != os.getuid():
                continue
            proc = read_proc(int(entry.name))
            if proc is None or not _runs_trainer(proc[1], proc[2]):
                continue
        except OSError:
            continue
        try:
            values = [item.split(b"=", 1)[1].decode(errors="replace") for item in (entry / "environ").read_bytes().split(b"\0")
                      if item.startswith(b"CUDA_VISIBLE_DEVICES=")]
        except OSError:
            values = []
        found[int(entry.name)] = (proc[0], proc[1], values[0] if values else None)
    return found


def stop_trainers(gpu: str, wait: float, plan: bool = False) -> int:
    """SIGTERM the current user's trainings whose environment has exactly ``CUDA_VISIBLE_DEVICES=<gpu>``; exit code.

    The variable is not in a worker's command line, so it is read from the process environment. Only the main process of
    a run is signalled (its data-loader workers end with it), and 0 is returned only when all of them are gone."""
    gpu = "".join(gpu.split())
    if gpu in ("", "auto"):
        print("STOP REFUSED: name the GPU as it was given to the launch (make stop GPU=<n>); nothing was signalled",
              file=sys.stderr)
        return REFUSED_EXIT_CODE
    trainers = own_trainers()
    matched = {pid: item for pid, item in trainers.items() if item[2] is not None and "".join(item[2].split()) == gpu}
    mains = [pid for pid in sorted(matched) if not (ancestor_pids(pid) - {pid}) & set(matched)]
    if not mains:
        others = "; ".join(f"pid {pid} CUDA_VISIBLE_DEVICES={item[2]}: {_short(item[1])}" for pid, item in sorted(trainers.items())
                           if not (ancestor_pids(pid) - {pid}) & set(trainers))
        print(f"STOP FAILED: no training of this user runs with CUDA_VISIBLE_DEVICES={gpu}; nothing was signalled. "
              f"Trainings of this user: {others or 'none'}", file=sys.stderr)
        return 1
    for pid in mains:
        start_ticks, argv, _ = matched[pid]
        if not plan:
            proc = read_proc(pid)
            if proc is None or proc[0] != start_ticks:
                continue   # ended since the scan; the pid may belong to another process now
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                continue
        print(f"{'Would send' if plan else 'Sent'} SIGTERM to pid {pid} (CUDA_VISIBLE_DEVICES={gpu}): {' '.join(argv)}", flush=True)
    if plan:
        print("PLAN: nothing was signalled")
        return 0

    def alive() -> list:
        states = {pid: read_proc(pid) for pid in matched}
        return sorted(pid for pid, proc in states.items() if proc is not None and proc[0] == matched[pid][0])

    deadline = time.monotonic() + wait
    while alive() and time.monotonic() < deadline:
        time.sleep(0.2)
    left = alive()
    if left:
        print(f"STOP FAILED: still running {wait:g} s after SIGTERM: pid {', '.join(map(str, left))}. A trainer stops at the "
              "end of its current batch; run the same command with PLAN=1 to see what is left", file=sys.stderr)
        return 1
    print("Done: every signalled training has exited.")
    return 0


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:   # a dangling symlink or a file pruned since the listing
        return 0.0


def existing_checkpoints(output_dir) -> list:
    root = Path(output_dir)
    if not root.is_dir():
        return []
    return sorted([*root.glob("*.ckpt"), *root.glob("*/*.ckpt")], key=_mtime)


def newest_resume_checkpoint(output_dir, repo=None):
    """(completed epochs, path) of the newest intact epoch-boundary checkpoint of ``output_dir`` (a ready resume checkpoint
    whose size and sha256 match its marker, or an ``epoch-NNN.ckpt`` milestone), or None.

    The candidates come from ``core.resume_checkpoint.boundary_candidates`` of the checkout in ``repo`` (default: the one
    this file is in; it needs the training environment). Only a checkpoint written at the end of an epoch is an exact
    resume point, so ``last.ckpt`` and the best-metric checkpoint are never picked. Nothing is validated against the
    config of the run (like ``--ckpt-path``; ``core.scaling`` does those checks)."""
    root = str(Path(repo).resolve() if repo else Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from core.resume_checkpoint import boundary_candidates
    for item in boundary_candidates(output_dir):
        path = Path(item["path"])
        if item["kind"] == "resume":
            try:
                marker = json.loads(path.with_name(path.name.replace(".ckpt", ".ready.json")).read_text())
                from core.resume_checkpoint import sha256_file
                intact = path.is_file() and path.stat().st_size == marker.get("bytes") and sha256_file(path) == marker.get("sha256")
            except (OSError, ValueError):
                intact = False
        else:
            intact = path.is_file() and path.stat().st_size > 0
        if intact:
            return item["completed_epochs"], path
    return None


def checkpoint_problem(output_dir, ckpt_path=None, allow_existing=False):
    """Why existing checkpoints forbid a launch (None when there are none or the launch continues this very run)."""
    found = existing_checkpoints(output_dir)
    if not found or allow_existing:
        return None
    here = canonical(output_dir)
    if ckpt_path and os.path.commonpath([here, canonical(ckpt_path)]) == here:
        return None
    return (f"{here} already holds {len(found)} checkpoint(s) from an earlier launch (newest: {found[-1].name}); "
            f"a second run would overwrite or mix them, so nothing was started and that output is untouched. Continue that "
            f"run with RESUME=1 (newest intact epoch-boundary checkpoint of the directory) or CKPT=<checkpoint inside the "
            f"directory>; a deliberate replica needs its own directory (chain scripts: REP=2; make train: "
            f"OUTPUT_DIR=<dir>_rep2 LOG=<name>_rep2); ALLOW_EXISTING_OUTPUT=1 starts from scratch into the used directory "
            f"and can mix checkpoints")


def check_launch(output_dir, ckpt_path=None, allow_existing=False, holding_launch_lock=False, scan=True, ignore=(),
                 own_run_lock=False, read_only=False):
    """(problems, notes) for starting a training into ``output_dir``; no problem means the launch may go ahead.
    ``own_run_lock``: the caller holds the current run lock itself (a worker checking after it took the lock).
    ``read_only``: probe the lock files that exist and create none (a plan that must leave no file behind)."""
    problems, notes = [], []
    holding_launch_lock = holding_launch_lock or os.environ.get(HELD_ENV) == str(lock_path(output_dir, "launch"))
    for kind in KINDS:
        if kind == "launch" and holding_launch_lock:
            continue
        for path, current in lock_files(output_dir, kind):
            if kind == "run" and current and own_run_lock:
                continue
            if lock_is_free(path, create=current and not read_only):
                note = read_note(path)
                if note and note.get("pid") and note_state(note) != "alive":
                    notes.append(f"stale {kind} lock note ignored: {path} names pid {note['pid']} "
                                 f"({note_state(note)}), but the lock itself is free")
            else:
                problems.append(f"{canonical(output_dir)}: " + describe_busy(path, kind, output_dir) + BUSY_HINT)
    if scan:
        for pid, argv in trainers_writing(output_dir, ignore, skip_guarded=own_run_lock):
            problems.append(f"{canonical(output_dir)}: live training worker pid {pid} writes this directory: {_short(argv)}"
                            + BUSY_HINT)
    problem = checkpoint_problem(output_dir, ckpt_path, allow_existing)
    if problem:
        problems.append(problem)
    return problems, notes


def busy_tokens(output_dir, ignore=()) -> list:
    """Who is using the directory right now: ``pid:<n>`` per live worker (pid + argv + output-dir identity) and
    ``lock:<kind>`` per flock still held (a launcher or an inherited descriptor)."""
    found = [f"pid:{pid}" for pid, _ in trainers_writing(output_dir, ignore)]
    found += [f"lock:{kind}" for kind in KINDS
              if not all(lock_is_free(path, create=current) for path, current in lock_files(output_dir, kind))]
    return found


def arm_state(output_dir, final=None, ignore=()):
    """One of RUNNING / DONE / PARTIAL / EMPTY for a run identified by its output directory, plus the busy tokens.

    RUNNING: a live worker or a held lock. DONE: the final checkpoint exists and nobody is writing. PARTIAL: checkpoints
    but no live worker and no final one. EMPTY: nothing to protect."""
    busy = busy_tokens(output_dir, ignore)
    if busy:
        return "RUNNING", busy
    if final and Path(final).is_file() and Path(final).stat().st_size > 0:
        return "DONE", []
    if existing_checkpoints(output_dir):
        return "PARTIAL", []
    return "EMPTY", []


def acquire_run_lock(output_dir, verify=None) -> Path:
    """Take the run lock for this process (held until it exits); LaunchRefused when a live holder has it.

    ``verify`` runs AFTER the lock is held (nothing can start or finish a run in the directory meanwhile) and may raise
    LaunchRefused, which releases the lock again. The holder note is written only once the launch is accepted."""
    path = lock_path(output_dir, "run")
    fd = _open_lock(path)
    if not _flock_retrying(fd, fcntl.LOCK_EX):
        os.close(fd)
        raise LaunchRefused(f"{canonical(output_dir)}: " + describe_busy(path, "run", output_dir) + BUSY_HINT)
    handle = os.fdopen(fd, "r+")
    if verify is not None:
        try:
            verify()
        except BaseException:
            handle.close()   # drops the lock
            raise
    write_note(path, holder_note(os.getpid(), "run", output_dir))
    _held[str(path)] = handle
    # a forked child (data loader worker) must not keep the lock alive after this process is killed
    os.register_at_fork(after_in_child=lambda: handle.close())
    return path


def guard_worker_start(output_dir, ckpt_path=None, allow_existing=False) -> Path:
    """The check the training process runs on itself before it writes anything; raises LaunchRefused.

    Order: run lock first, then everything else (a run that ends or starts between the checks cannot slip through), the
    same checks as the launcher's (process table with this process and its parents ignored, launch lock unless the launcher
    handed it over via ``MIND_LAUNCH_LOCK_HELD``, legacy locks, checkpoints)."""
    def verify():
        problems, _ = check_launch(output_dir, ckpt_path, allow_existing, ignore=tuple(ancestor_pids()), own_run_lock=True)
        if problems:
            raise LaunchRefused("; ".join(problems))
    return acquire_run_lock(output_dir, verify)


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Training launch guard for output directories.")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="exit 2 when a launch into --output-dir must be refused")
    check.add_argument("--output-dir", required=True)
    check.add_argument("--ckpt-path", default=None)
    check.add_argument("--allow-existing", action="store_true")
    check.add_argument("--resume", action="store_true", help="the launch continues the newest intact checkpoint of --output-dir (RESUME=1)")
    check.add_argument("--repo", default=None, help="checkout whose core.resume_checkpoint picks the checkpoint (default: this file's)")
    check.add_argument("--holding-launch-lock", action="store_true", help="the caller already holds the launch lock")
    check.add_argument("--read-only", action="store_true", help="create no lock file or directory (make train PLAN=1)")
    check.add_argument("--ignore-pid", type=int, action="append", default=[])
    state = sub.add_parser("arm-state", help="print RUNNING|DONE|PARTIAL|EMPTY and the busy tokens of --output-dir")
    state.add_argument("--output-dir", required=True)
    state.add_argument("--final", default=None, help="the final checkpoint file that marks the run as finished")
    state.add_argument("--ignore-pid", type=int, action="append", default=[])
    pick = sub.add_parser("pick-resume", help="print '<completed epochs> <path>' of the newest intact epoch-boundary checkpoint; "
                                              "exit 1 when there is none")
    pick.add_argument("--output-dir", required=True)
    pick.add_argument("--repo", default=None)
    busy = sub.add_parser("busy", help="print the busy tokens (live worker pids, held locks); exit 0 when busy, 1 when free")
    busy.add_argument("--output-dir", required=True)
    for name in ("lockpath", "note", "clear"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--output-dir", required=True)
        cmd.add_argument("--kind", choices=KINDS, default="launch")
        if name == "note":
            cmd.add_argument("--pid", type=int, required=True)
    stop = sub.add_parser("stop", help="SIGTERM this user's trainings on --gpu; exit 0 only when they are gone")
    stop.add_argument("--gpu", required=True, help="exact CUDA_VISIBLE_DEVICES value of the launch")
    stop.add_argument("--wait", type=float, default=STOP_WAIT_SECONDS, help="seconds to wait for the exit")
    stop.add_argument("--plan", action="store_true", help="only list what would be signalled")
    args = parser.parse_args(argv)
    if args.command == "stop":
        return stop_trainers(args.gpu, args.wait, args.plan)
    if args.command == "arm-state":
        verdict, busy_now = arm_state(args.output_dir, args.final, tuple(args.ignore_pid))
        print(verdict, *busy_now)
    elif args.command == "pick-resume":
        picked = newest_resume_checkpoint(args.output_dir, args.repo)
        if picked is None:
            print(f"LAUNCH GUARD REFUSED: {canonical(args.output_dir)} holds no intact epoch-boundary checkpoint to resume from "
                  f"(a ready resume-epoch-NNN.ckpt or an epoch-NNN.ckpt); nothing was started", file=sys.stderr)
            return 1
        print(*picked)
    elif args.command == "busy":
        busy_now = busy_tokens(args.output_dir)
        print(*busy_now)
        return 0 if busy_now else 1
    elif args.command == "lockpath":
        print(lock_path(args.output_dir, args.kind))
    elif args.command == "note":
        path = lock_path(args.output_dir, args.kind)
        old = read_note(path)   # the caller holds the lock, so an old note names a dead (or reused) process: say so
        if old and old.get("pid") and note_state(old) != "alive":
            print(f"LAUNCH GUARD NOTE: stale {args.kind} lock note replaced: {path} named pid {old['pid']} "
                  f"({note_state(old)}): {_short(old.get('argv') or [])}", file=sys.stderr)
        write_note(path, holder_note(args.pid, args.kind, args.output_dir))
    elif args.command == "clear":
        path = lock_path(args.output_dir, args.kind)
        if path.exists():
            write_note(path, {})
    else:
        ckpt_path = args.ckpt_path
        if args.resume:
            if ckpt_path or args.allow_existing:
                parser.error("--resume replaces --ckpt-path and --allow-existing")
            picked = newest_resume_checkpoint(args.output_dir, args.repo)
            if picked is None:
                print(f"LAUNCH GUARD REFUSED: RESUME=1 but {canonical(args.output_dir)} holds no intact epoch-boundary "
                      f"checkpoint (a ready resume-epoch-NNN.ckpt or an epoch-NNN.ckpt) to continue from; nothing was started",
                      file=sys.stderr)
                return REFUSED_EXIT_CODE
            ckpt_path = str(picked[1])
            print(f"LAUNCH GUARD NOTE: RESUME=1 continues from {ckpt_path} (completed epochs {picked[0]})", file=sys.stderr)
        problems, notes = check_launch(args.output_dir, ckpt_path, args.allow_existing,
                                       args.holding_launch_lock, ignore=tuple(args.ignore_pid), read_only=args.read_only)
        for note in notes:
            print(f"LAUNCH GUARD NOTE: {note}", file=sys.stderr)
        for problem in problems:
            print(f"LAUNCH GUARD REFUSED: {problem}", file=sys.stderr)
        return REFUSED_EXIT_CODE if problems else 0
    return 0


def _cli() -> int:
    """Exit codes: 0 ok / busy, 1 free or nothing to resume, 2 refused, 3 the tool itself failed (never reads as "free")."""
    try:
        return _main()
    except LaunchRefused as exc:
        print(f"LAUNCH GUARD REFUSED: {exc}", file=sys.stderr)
        return REFUSED_EXIT_CODE
    except Exception as exc:   # noqa: BLE001 - a broken tool must not look like a free directory
        print(f"LAUNCH GUARD ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(_cli())
