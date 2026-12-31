"""Model-size scaling runs with one command: preflight, supervised pretraining, snapshots, downstream evaluation.

    python -m core.scaling run --size 30m --seed 42 --lr 0.00025 --epochs 100 --train-gpu 3 --eval-gpus 4
        [--milestones 25,50,75] [--eval-tasks all] [--heads linear,mlp,finetune] [--run ID]
        [--stages train,snapshot,eval] [--expected INVENTORY.yaml] [--bench REPORT.json] [--plan] [--allow-dirty]
        [--allow-code-change]
        [--ckpt CHECKPOINT] [--resume auto|no] [--force] [--resume-every 5] [--resume-keep 2] [--keep-free 1]
        [--eval-snapshots final|all|<epochs>] [--eval-seeds 0,1,2]
        [--eval-ri-finetune-tasks none|<tasks>|all]
    python -m core.scaling status --run ID [--bench REPORT.json] [--interval 5]
    python -m core.scaling stop --run ID [--timeout 120]
    python -m core.scaling pilot --size 30m --lrs 0.000125 0.00025 0.0005 --gpus 1 2 3 --epochs 10 --seed 42 [--plan]
    python -m core.scaling pilot-pick --size 30m [--seed 42]

``run`` checks everything it can before anything starts, then starts a driver process in its own session (closing
the terminal does not stop it) and returns once the driver reports that its first stage has begun. The driver runs
the stages in order and stops at the first failure:

* ``train``: ``core.train_pretrain`` with the size's config, ``--seed``, ``--lr``, ``--max-epochs`` and the
  milestone epochs (the final epoch is always one), in its own session on one reserved GPU; it writes an
  epoch-boundary resume checkpoint every ``--resume-every`` completed epochs and keeps the newest ``--resume-keep``.
  With ``--ckpt`` (or when an interrupted train stage is resumed) the trainer continues from that full-state
  checkpoint (``--ckpt-path``). FAILED when the trainer exits non-zero, a milestone checkpoint is missing or holds
  another step count than planned (completed epochs x ``epoch_num_batches``), or the CSV log holds a non-finite loss
  or no validation loss.
* ``snapshot``: one registry snapshot per milestone checkpoint, named ``<run>_epoch<k>``. An existing snapshot of the
  same name is accepted only when its checkpoint hash matches; changed content is refused.
* ``eval``: ``downstream.run_all`` (embed, probe, fine-tune, ledger add, report) on the evaluation GPUs for the
  final snapshot and its random-init control (``<final>.random_init``), compared (``--compare-to``). Other milestone
  snapshots are evaluated only when ``--eval-snapshots`` selects them (``all`` or a list of epochs), with the probe
  heads unless ``--heads`` is given. The control probes every evaluated task but fine-tunes only
  ``--ri-finetune-tasks`` (``all``: every task, as the snapshot); the requested and resolved matrix is recorded and
  printed. The stage waits until every evaluation GPU is idle and unreserved; a request that leaves no other GPU
  free only prints a warning (the keep-free rule is advisory).

Layout under the outputs root (``--outputs-root``, else ``$MIND_OUTPUTS_ROOT``, else ``<repo>/outputs``)::

    scaling/runs/<run>/          one run (pilot runs: scaling/pilot/<run>/)
        run.json                 parameter set, config identity and git commit, fixed when the run is created
        state.json               driver state: verifying_data, starting, training, snapshot, waiting_for_gpus, eval, done, failed
        driver.json              identity of the driver process
        manifest.json            run manifest of the training process
        active.json              identity of the process the driver waits for (training or evaluation)
        stages/<stage>.json      completion markers (done or failed, with the reason)
        stages/<stage>.pin.json  commit a snapshot or eval stage runs on, with every change of it
        train/                   core.train_pretrain output (process.json, csv_logs/, epoch-NNN.ckpt, last.ckpt,
                                 resume-epoch-NNN.ckpt + .ready.json, superseded/attempt-<n>/)
    scaling/gpu_locks/<uuid>.json   GPU reservations (``--lock-dir`` or $MIND_GPU_LOCK_DIR overrides the directory)

Every file is written through a temporary sibling and a rename. Re-running ``run`` with the same run id skips the
stages marked done; parameters left out (milestones, tasks, heads, random-init tasks, checkpoint) are taken from
``run.json``, and an explicit parameter that differs from the record is refused. A failed snapshot or eval stage is retried. A failed or
interrupted train stage resumes (``--resume auto``) from the newest epoch-boundary checkpoint of its training
directory once that checkpoint passes every check against the run record; ``--resume no`` refuses it, and without a
valid checkpoint only a new run id starts afresh. Resumes are listed in the run manifest (``resumes``).

A process is identified by pid, start time (clock ticks since boot), boot id, PID namespace, host name, process
group, session, user and command line. ``status`` and ``stop`` act only on a process whose every field matches the
record; without a host-level view of it (another host, boot or PID namespace) they say that liveness cannot be
checked from here.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
SIZES = ("6m", "15m", "30m")
RESUME_MODES = ("auto", "no")
RESUME_EVERY = 5                # completed epochs between resume checkpoints of the train stage
RESUME_KEEP = 2                 # resume checkpoints kept besides the milestones
SOFT_CHECK_NAMES = ("seed", "schedule_length", "config")   # core.resume_checkpoint.SOFT_CHECKS
# Tasks the random-init control fine-tunes by default (its probes cover every evaluated task).
RI_FINETUNE_DEFAULT = "ec,go_mf,fold,mn_tox21,mn_toxcast,mn_muv,mn_esol,mn_qm7,mn_qm9"
RUN_ALL_SEEDS = (0, 1, 2)       # downstream.run_all --seeds default; the pipeline passes seeds only with EVAL_SEEDS
# parameter_counts() of each size's config (tests/test_scale_configs.py holds the same numbers)
EXPECTED_PARAMETERS = {
    "6m": {"downstream_encoder": 5_056_730, "pretraining_heads": 317_843, "graph_readout": 0, "total": 5_374_573},
    "15m": {"downstream_encoder": 15_180_506, "pretraining_heads": 943_187, "graph_readout": 0, "total": 16_123_693},
    "30m": {"downstream_encoder": 30_760_154, "pretraining_heads": 1_900_307, "graph_readout": 0, "total": 32_660_461},
}
STAGES = ("train", "snapshot", "eval")
HEAD_CHOICES = ("linear", "mlp", "finetune")
IDLE_MEMORY_MIB = 1024          # a GPU using more memory than this counts as busy
KEEP_FREE_GPUS = 1              # idle GPUs the repository rule asks to leave after a reservation (advisory: warns only)
CHECKPOINT_BYTES_PER_PARAMETER = 8   # fp32 weights + 8-bit optimizer state, rounded up
DISK_MARGIN_GIB = 20.0          # logs, embeddings and downstream outputs on top of the checkpoints
READY_TIMEOUT_SECONDS = 300.0
POLL_SECONDS = 15.0
GPU_WAIT_POLL_SECONDS = 60.0
STOP_TIMEOUT_SECONDS = 120.0
STATUS_VERDICTS = ("RUNNING", "ALIVE_NO_PROGRESS", "DRIVER_ALIVE", "NOT_RUNNING", "FINISHED", "FAILED",
                   "UNVERIFIED")  # main-ready: allow status verdict required by the process-verification rules


class ScalingError(RuntimeError):
    """A request that cannot be carried out; the message says why."""


class HostError(RuntimeError):
    """Host data (process table, nvidia-smi) is unavailable."""


class DriverTerminated(BaseException):
    """The driver received SIGTERM. Not an ``Exception``: a generic ``except Exception`` must not swallow it."""


class NotStarted(ScalingError):
    """A stage could not begin (no child was started; only the failed state is written); a re-run may try again."""


# ---------------------------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json_atomic(path: Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with open(partial, "w") as handle:
        handle.write(json.dumps(record, indent=1, sort_keys=True, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def read_json(path: Path) -> Optional[dict]:
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


PINNED_STAGES = ("snapshot", "eval")    # stages that import code at several moments and so keep one commit


def git_state(repo: Path = REPO_ROOT) -> tuple[str, bool]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip())
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ScalingError(f"cannot read the git state of {repo}: {exc}") from exc
    return commit, dirty


def code_text(commit: str, dirty: bool) -> str:
    return f"{commit} (dirty)" if dirty else commit


# ---------------------------------------------------------------------------------------------------------------
# Process identity (Linux /proc)
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ProcInfo:
    pid: int
    state: str
    ppid: int
    pgid: int
    sid: int
    start_ticks: int
    uid: int
    argv: tuple


def read_proc(pid: int, proc: Path = Path("/proc")) -> Optional[ProcInfo]:
    """The process table entry of ``pid``, or None when no such process exists."""
    base = proc / str(int(pid))
    try:
        stat = (base / "stat").read_text()
        status = (base / "status").read_text()
        cmdline = (base / "cmdline").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return None
    except PermissionError as exc:
        raise HostError(f"cannot read {base}: {exc}") from exc
    fields = stat[stat.rindex(")") + 2:].split()   # the command name may hold spaces and parentheses
    uid = next(int(line.split()[1]) for line in status.splitlines() if line.startswith("Uid:"))
    argv = tuple(part.decode(errors="replace") for part in cmdline.split(b"\0")[:-1])
    return ProcInfo(pid=int(pid), state=fields[0], ppid=int(fields[1]), pgid=int(fields[2]), sid=int(fields[3]),
                    start_ticks=int(fields[19]), uid=uid, argv=argv)


def host_identity() -> dict:
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        pid_namespace = os.readlink("/proc/self/ns/pid")
    except OSError as exc:
        raise HostError(f"no host process view: {exc}") from exc
    return {"host": socket.gethostname(), "boot_id": boot_id, "pid_namespace": pid_namespace}


def process_record(pid: int) -> dict:
    info = read_proc(pid)
    # Right after Popen returns, a live child can still show an EMPTY command line (the parent resumes at the exec point, a moment
    # before the new program's argv is published in /proc); recording that would make the worker look like another process.
    deadline = time.monotonic() + 5.0
    while info is not None and not info.argv and info.state != "Z" and time.monotonic() < deadline:
        time.sleep(0.01)
        info = read_proc(pid)
    if info is None:
        raise ScalingError(f"process {pid} vanished before it could be recorded")
    return {**host_identity(), "pid": info.pid, "pgid": info.pgid, "sid": info.sid, "start_ticks": info.start_ticks,
            "uid": info.uid, "argv": list(info.argv), "recorded_utc": utc_now()}


@dataclass(frozen=True)
class Verdict:
    """``alive`` (every field matches), ``exited`` (zombie), ``gone`` (no such process, or the host rebooted),
    ``reused`` (the pid belongs to another process), ``mismatch`` (same pid and start, other group or command),
    ``no_view`` (no host-level view of the recorded process)."""

    kind: str
    detail: str
    info: Optional[ProcInfo] = None


def check_process(record: Optional[dict]) -> Verdict:
    if not record:
        return Verdict("gone", "no process recorded")
    try:
        here = host_identity()
    except HostError as exc:
        return Verdict("no_view", str(exc))
    if record.get("host") != here["host"]:
        return Verdict("no_view", f"recorded on host {record.get('host')!r}, this is {here['host']!r}")
    if record.get("boot_id") != here["boot_id"]:
        return Verdict("gone", "the host has rebooted since the process was recorded")
    if record.get("pid_namespace") != here["pid_namespace"]:
        return Verdict("no_view", "recorded in another PID namespace (container or sandbox)")
    try:
        info = read_proc(record["pid"])
    except HostError as exc:
        return Verdict("no_view", str(exc))
    if info is None:
        return Verdict("gone", f"no process {record['pid']} in the process table")
    if info.start_ticks != record["start_ticks"]:
        return Verdict("reused", f"pid {info.pid} now belongs to another process (started at tick "
                                 f"{info.start_ticks}, recorded {record['start_ticks']})", info)
    if info.state == "Z":
        return Verdict("exited", f"pid {info.pid} has exited and is not yet reaped", info)
    differing = [name for name, now, then in (("pgid", info.pgid, record["pgid"]), ("sid", info.sid, record["sid"]),
                                              ("uid", info.uid, record["uid"]),
                                              ("argv", list(info.argv), record["argv"])) if now != then]
    if differing:
        return Verdict("mismatch", f"pid {info.pid} differs from the record in {', '.join(differing)}", info)
    return Verdict("alive", f"pid {info.pid} state {info.state}", info)


def group_members(pgid: int, proc: Path = Path("/proc")) -> list[ProcInfo]:
    members = []
    for entry in proc.iterdir():
        if entry.name.isdigit():
            try:
                info = read_proc(int(entry.name), proc)
            except HostError:
                continue
            if info is not None and info.pgid == pgid:
                members.append(info)
    return members


def processes_with_argument(text: str, proc: Path = Path("/proc")) -> list[ProcInfo]:
    found = []
    for entry in proc.iterdir():
        if entry.name.isdigit() and int(entry.name) != os.getpid():
            try:
                info = read_proc(int(entry.name), proc)
            except HostError:
                continue
            if info is not None and text in info.argv:
                found.append(info)
    return found


# ---------------------------------------------------------------------------------------------------------------
# GPUs
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Gpu:
    index: str
    uuid: str
    memory_used_mib: Optional[int]


def _int_or_none(text: str) -> Optional[int]:
    return int(text) if text.strip().isdigit() else None


class GpuHost:
    """GPU inventory and compute processes from ``nvidia-smi`` (CSV queries)."""

    def __init__(self, nvidia_smi: str = "nvidia-smi", timeout: float = 60.0):
        self.nvidia_smi, self.timeout = nvidia_smi, timeout

    def _rows(self, query: list) -> list[list[str]]:
        try:
            result = subprocess.run([self.nvidia_smi, *query, "--format=csv,noheader,nounits"], capture_output=True,
                                    text=True, timeout=self.timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise HostError(f"nvidia-smi unavailable: {exc}") from exc
        if result.returncode != 0:
            raise HostError(f"nvidia-smi exited with {result.returncode}: {result.stderr.strip()[:300]}")
        return [[cell.strip() for cell in line.split(",")] for line in result.stdout.splitlines()
                if line.strip() and "no running processes found" not in line.lower()]

    def gpus(self) -> list[Gpu]:
        gpus = []
        for row in self._rows(["--query-gpu=index,uuid,memory.used"]):
            if len(row) != 3 or not row[0].isdigit() or not row[1]:
                raise HostError(f"unexpected nvidia-smi GPU line {row}")
            gpus.append(Gpu(row[0], row[1], _int_or_none(row[2])))
        if not gpus:
            raise HostError("nvidia-smi lists no GPU")
        return gpus

    def assigned(self, proc: Path = Path("/proc")) -> dict:
        """GPU index or UUID -> pids whose environment names it in CUDA_VISIBLE_DEVICES.

        Covers processes that hold a GPU assignment but have not created a CUDA context yet (a trainer still loading
        its data). Only environments this user may read are seen.
        """
        found = {}
        for entry in proc.iterdir():
            if not entry.name.isdigit() or int(entry.name) == os.getpid():
                continue
            try:
                environ = (entry / "environ").read_bytes()
            except OSError:
                continue
            for item in environ.split(b"\0"):
                if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                    for token in item.split(b"=", 1)[1].decode(errors="replace").split(","):
                        if token.strip():
                            found.setdefault(token.strip(), []).append(int(entry.name))
        return found

    def compute_apps(self) -> list[tuple[str, int]]:
        apps = []
        for row in self._rows(["--query-compute-apps=gpu_uuid,pid"]):
            if len(row) != 2 or not row[1].isdigit():
                raise HostError(f"unexpected nvidia-smi process line {row}")
            apps.append((row[0], int(row[1])))
        return apps


class GpuLocks:
    """One lock file per GPU UUID, created exclusively under a directory-wide ``flock``.

    The owner is the driver process; a lock whose owner is verified gone (or whose pid now names another process)
    is stale and is replaced. A lock held by a process that cannot be verified from this host is respected.
    """

    def __init__(self, directory: Path):
        self.directory = Path(directory)

    @contextlib.contextmanager
    def mutex(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        handle = os.open(self.directory / ".mutex", os.O_CREAT | os.O_RDWR, 0o666)
        try:
            os.fchmod(handle, 0o666)    # the umask cut the mode above; another user of a shared directory must open it
        except PermissionError:
            pass                        # a file of another user was made writable by its owner already
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
            os.close(handle)

    def path(self, uuid: str) -> Path:
        return self.directory / f"{uuid}.json"

    def holder(self, uuid: str) -> Optional[dict]:
        """The live (or unverifiable) holder of a GPU, None when it is free or its lock is stale."""
        record = read_json(self.path(uuid))
        if record is None:
            return None
        verdict = check_process(record.get("owner"))
        return None if verdict.kind in ("gone", "reused", "exited") else {**record, "verdict": verdict.kind}

    def acquire(self, select: Callable[[], tuple], *, run: str, purpose: str, owner: dict) -> list:
        """Reserve every GPU ``select`` returns, or none.

        ``select`` runs under the mutex and returns ``(problems, gpus)``; any problem refuses the reservation.
        """
        with self.mutex():
            problems, gpus = select()
            if problems:
                raise ScalingError("; ".join(problems))
            created = []
            try:
                for gpu in gpus:
                    path = self.path(gpu.uuid)
                    if path.exists():
                        if self.holder(gpu.uuid) is not None:
                            raise ScalingError(f"GPU {gpu.index} ({gpu.uuid}) is reserved: {path}")
                        path.unlink()
                    record = {"run": run, "purpose": purpose, "gpu_index": gpu.index, "uuid": gpu.uuid,
                              "owner": owner, "acquired_utc": utc_now()}
                    handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                    with os.fdopen(handle, "w") as stream:
                        stream.write(json.dumps(record, indent=1, sort_keys=True) + "\n")
                    created.append(path)
            except BaseException:
                for path in created:
                    path.unlink(missing_ok=True)
                raise
            return gpus

    def release(self, uuids: list, owner: dict) -> None:
        with self.mutex():
            for uuid in uuids:
                record = read_json(self.path(uuid))
                if record and (record.get("owner") or {}).get("pid") == owner["pid"] and \
                        (record.get("owner") or {}).get("start_ticks") == owner["start_ticks"]:
                    self.path(uuid).unlink()


def gpu_problems(host: GpuHost, locks: GpuLocks, requested: list, *, keep_free: int = KEEP_FREE_GPUS,
                 idle_memory_mib: int = IDLE_MEMORY_MIB, warn: bool = True,
                 notes: Optional[list] = None) -> tuple[list, dict]:
    """Problems with taking ``requested`` GPU indices now, and the GPUs by index.

    The keep-free rule is advisory: leaving fewer than ``keep_free`` idle GPUs is never a problem. The warning is
    printed when ``warn`` is set and appended to ``notes`` when a list is given.
    """
    try:
        gpus = {gpu.index: gpu for gpu in host.gpus()}
        apps = host.compute_apps()
    except HostError as exc:
        return [str(exc)], {}
    assigned = host.assigned()
    problems = []
    if len(set(requested)) != len(requested):
        problems.append(f"GPU list {requested} names a GPU twice")
    busy_uuids = {}
    for uuid, pid in apps:
        busy_uuids.setdefault(uuid, []).append(pid)

    def why_busy(gpu: Gpu) -> Optional[str]:
        if gpu.uuid in busy_uuids:
            return f"compute process(es) {busy_uuids[gpu.uuid]}"
        waiting = assigned.get(gpu.index, []) + assigned.get(gpu.uuid, [])
        if waiting:
            return f"assigned to process(es) {sorted(waiting)} by CUDA_VISIBLE_DEVICES (no CUDA context yet)"
        if gpu.memory_used_mib is None or gpu.memory_used_mib >= idle_memory_mib:
            return f"memory used {gpu.memory_used_mib} MiB (idle means < {idle_memory_mib} MiB)"
        holder = locks.holder(gpu.uuid)
        if holder is not None:
            return f"reserved by run {holder.get('run')!r} ({holder.get('purpose')}, {locks.path(gpu.uuid)})"
        return None

    for index in dict.fromkeys(requested):
        if index not in gpus:
            problems.append(f"GPU {index} does not exist (this host has {', '.join(sorted(gpus, key=int))})")
            continue
        reason = why_busy(gpus[index])
        if reason:
            problems.append(f"GPU {index} is not idle: {reason}")
    free_after = sum(1 for index, gpu in gpus.items() if index not in requested and why_busy(gpu) is None)
    if free_after < keep_free:
        note = (f"taking GPU(s) {','.join(requested)} leaves {free_after} idle GPU(s); the repository GPU rule "
                f"asks for {keep_free}. The launch continues because the operator chose these GPUs.")
        if notes is not None:
            notes.append(note)
        if warn:
            print(f"WARNING: {note}", flush=True)
    if keep_free < KEEP_FREE_GPUS:
        if len(set(requested)) != 1:
            print(f"WARNING: KEEP_FREE=0 is meant for a single GPU, not {len(set(requested))}.", flush=True)
        own = own_gpu_use(locks, gpus, apps)
        if own:
            print("WARNING: KEEP_FREE=0 is meant for the case where no other run of this user holds a GPU: "
                  + "; ".join(own), flush=True)
    return problems, gpus


def own_gpu_use(locks: GpuLocks, gpus: dict, apps: list) -> list:
    """GPUs this user holds: compute processes of this uid and live reservations owned by this uid."""
    uid, found = os.getuid(), []
    for uuid, pid in apps:
        try:
            info = read_proc(pid)
        except HostError:
            continue
        if info is not None and info.uid == uid:
            found.append(f"process {pid} on {uuid}")
    for gpu in gpus.values():
        holder = locks.holder(gpu.uuid)
        if holder is not None and (holder.get("owner") or {}).get("uid") == uid:
            found.append(f"GPU {gpu.index} reserved by run {holder.get('run')!r}")
    return found


KEEP_FREE_WARNING = ("WARNING: KEEP_FREE=0 lets the run take the last idle GPU on a shared machine; the launch "
                     "continues and the operator is responsible for the choice.")


# ---------------------------------------------------------------------------------------------------------------
# Parameters, config and layout
# ---------------------------------------------------------------------------------------------------------------

def config_path(size: str) -> Path:
    return REPO_ROOT / "core" / f"pretraining_config_scale_{size}.yaml"


@dataclass(frozen=True)
class ConfigInfo:
    path: str
    sha256: str
    resolved_sha256: str
    parameter_counts: dict
    batches_per_epoch: int
    checkpoint_every_n_epochs: int
    identity_sha256: str = ""       # resolved config without logging-only keys; absent in records of older runs

    @property
    def identity(self) -> tuple:
        """(record key, value) a resume compares: the identity hash when there is one, else the full resolved hash."""
        return ("identity_sha256", self.identity_sha256) if self.identity_sha256 else (
            "resolved_sha256", self.resolved_sha256)


def inspect_config(size: str) -> ConfigInfo:
    """Load and check the size's config and count its parameters on the meta device (no data, no GPU)."""
    import torch

    from core.pretraining_config import (check_yaml_keys, create_pretraining_config, identity_config_hash,
                                         load_config_yaml, semantic_config_hash)
    from core.pretraining_model import PretrainingESAModel

    path = config_path(size)
    values = load_config_yaml(path)
    check_yaml_keys(values, path)
    sampling = (values.get("multi_domain") or {}).get("atom_sampling") or {}
    batches = sampling.get("epoch_num_batches")
    if not sampling.get("enabled") or type(batches) is not int or batches < 1:
        raise ScalingError(f"{path}: multi_domain.atom_sampling must be enabled with a fixed epoch_num_batches; "
                           "without it the planned step count of a run is unknown")
    config = create_pretraining_config(**values)
    with torch.device("meta"):
        model = PretrainingESAModel(config)
    return ConfigInfo(path=str(path.relative_to(REPO_ROOT)), sha256=sha256_file(path),
                      resolved_sha256=semantic_config_hash(values), parameter_counts=dict(model.parameter_counts()),
                      batches_per_epoch=batches,
                      checkpoint_every_n_epochs=int(values.get("checkpoint_every_n_epochs") or 0),
                      identity_sha256=identity_config_hash(values))


def lr_text(lr: float) -> str:
    return format(lr, ".10g")


def default_run_id(size: str, seed: int, lr: float, *, pilot: bool) -> str:
    return f"{'pilot' if pilot else 'scale'}{size}_s{seed}_lr{lr_text(lr)}"


def snapshot_name(run: str, epoch: int) -> str:
    return f"{run}_epoch{epoch}"


def checkpoint_name(epoch: int) -> str:
    from core.milestone_checkpoint import epoch_milestone_name

    return epoch_milestone_name(epoch)


def _check_id(value: str) -> str:
    from downstream.common.registry import _check_name

    try:
        return _check_name("run id", value)
    except ValueError as exc:
        raise ScalingError(str(exc)) from exc


def expand_tasks(text: str) -> str:
    """``all``, or a comma list where molnet / npass / rnalig stand for their task groups (as ``make ds-run``)."""
    from downstream.tasks import MOLNET_TASKS, NPASS_TASKS, RNALIG_TASKS, TASKS

    names = [item.strip() for item in text.replace(" ", ",").split(",") if item.strip()]
    if names == ["all"]:
        return "all"
    groups = {"molnet": MOLNET_TASKS, "npass": NPASS_TASKS, "rnalig": RNALIG_TASKS}
    expanded = list(dict.fromkeys(task for name in names for task in groups.get(name, (name,))))
    unknown = [task for task in expanded if task not in TASKS]
    if not expanded or unknown or "all" in expanded:
        raise ScalingError(f"EVAL_TASKS={text!r}: give 'all' or a comma list of {', '.join(TASKS)} "
                           "(molnet, npass and rnalig stand for their groups)")
    return ",".join(expanded)


def expand_ri_finetune(text: str) -> str:
    """``all``, ``none`` or a comma list of fine-tune capable tasks (groups as in ``expand_tasks``); pair tasks are
    refused."""
    from downstream.tasks import MOLNET_TASKS, NPASS_TASKS, RNALIG_TASKS, TASKS, load_task

    names = [item.strip() for item in text.replace(" ", ",").split(",") if item.strip()]
    if names in (["all"], ["none"]):
        return names[0]
    groups = {"molnet": MOLNET_TASKS, "npass": NPASS_TASKS, "rnalig": RNALIG_TASKS}
    expanded = list(dict.fromkeys(task for name in names for task in groups.get(name, (name,))))
    unknown = [task for task in expanded if task not in TASKS]
    if not expanded or unknown:
        raise ScalingError(f"RI_FINETUNE_TASKS={text!r}: unknown task(s) {unknown or expanded}; give 'all' or a "
                           f"comma list of {', '.join(TASKS)}")
    pairs = [task for task in expanded if load_task(task).KIND == "pair_classification"]
    if pairs:
        raise ScalingError(f"RI_FINETUNE_TASKS={text!r}: {', '.join(pairs)} cannot be fine-tuned (pair tasks)")
    return ",".join(expanded)


def _int_list(text: str, name: str) -> list:
    items = [item for item in text.replace(",", " ").split() if item]
    if not all(item.isdigit() for item in items):
        raise ScalingError(f"{name}={text!r}: expected non-negative integers")
    return [int(item) for item in items]


@dataclass(frozen=True)
class Params:
    """The parameter set of a run; ``fingerprint`` is what a re-run must repeat exactly."""

    size: str
    seed: int
    lr: float
    epochs: int
    milestones: tuple
    eval_tasks: str
    heads: str
    run: str
    pilot: bool
    ckpt: Optional[str] = None
    ri_finetune_tasks: str = "all"

    @property
    def fingerprint(self) -> dict:
        record = {"size": self.size, "seed": self.seed, "lr": lr_text(self.lr), "epochs": self.epochs,
                  "milestones": list(self.milestones), "eval_tasks": self.eval_tasks, "heads": self.heads,
                  "run": self.run, "pilot": self.pilot, "ri_finetune_tasks": self.ri_finetune_tasks}
        return {**record, "ckpt": self.ckpt} if self.ckpt else record


def recorded_params(record: dict) -> dict:
    """The parameter set of ``run.json``; a run recorded before RI_FINETUNE_TASKS existed fine-tuned every task."""
    return {"ri_finetune_tasks": "all", **record["params"]}


def make_params(*, size: str, seed: int, lr: float, epochs: int, milestones: str = "", eval_tasks: str = "all",
                heads: str = "linear,mlp,finetune", run: Optional[str] = None, pilot: bool = False,
                ckpt: Optional[str] = None, ri_finetune_tasks: str = RI_FINETUNE_DEFAULT) -> Params:
    if size not in SIZES:
        raise ScalingError(f"SIZE={size!r}: choose one of {', '.join(SIZES)}")
    if seed < 0:
        raise ScalingError(f"SEED={seed}: must be a non-negative integer")
    if not (math.isfinite(lr) and lr > 0):
        raise ScalingError(f"LR={lr}: must be a positive finite number")
    if epochs < 1:
        raise ScalingError(f"EPOCHS={epochs}: must be at least 1")
    listed = _int_list(milestones, "MILESTONES")
    outside = [value for value in listed if not 1 <= value <= epochs]
    if outside or len(set(listed)) != len(listed):
        raise ScalingError(f"MILESTONES={milestones!r}: completed epochs between 1 and {epochs}, each once")
    chosen = [h.strip() for h in heads.split(",") if h.strip()]
    if not chosen or len(set(chosen)) != len(chosen) or any(h not in HEAD_CHOICES for h in chosen):
        raise ScalingError(f"HEADS={heads!r}: a comma list of {', '.join(HEAD_CHOICES)}, each at most once")
    run = _check_id(run or default_run_id(size, seed, lr, pilot=pilot))
    if ckpt is not None:
        ckpt = str(Path(ckpt).resolve())        # plan_resume requires the file, only when training starts from it
    params = Params(size=size, seed=seed, lr=lr, epochs=epochs, milestones=tuple(sorted(set(listed) | {epochs})),
                    eval_tasks=expand_tasks(eval_tasks), heads=",".join(chosen), run=run, pilot=pilot, ckpt=ckpt,
                    ri_finetune_tasks=expand_ri_finetune(ri_finetune_tasks))
    if chosen == ["finetune"] and params.ri_finetune_tasks != "all" and not control_finetune_tasks(params):
        raise ScalingError(f"HEADS=finetune with RI_FINETUNE_TASKS={ri_finetune_tasks!r}: no evaluated task is left "
                           "for the random-init control")
    return params


def parse_stages(text: str) -> list:
    stages = [s.strip() for s in text.split(",") if s.strip()]
    if not stages or len(set(stages)) != len(stages) or any(s not in STAGES for s in stages):
        raise ScalingError(f"STAGES={text!r}: a comma list of {', '.join(STAGES)}")
    return [s for s in STAGES if s in stages]


def parse_gpus(text: Optional[str], name: str, *, single: bool = False) -> list:
    gpus = [g for g in (text or "").replace(",", " ").split() if g]
    if not all(g.isdigit() for g in gpus) or len(set(gpus)) != len(gpus):
        raise ScalingError(f"{name}={text!r}: GPU indices like 3 or 4,5, each once")
    if single and len(gpus) > 1:
        raise ScalingError(f"{name}={text!r}: one GPU per training run")
    return gpus


@dataclass(frozen=True)
class Layout:
    outputs_root: Path
    log_dir: Path
    lock_dir: Path

    def run_dir(self, run: str, *, pilot: bool) -> Path:
        return self.outputs_root / "scaling" / ("pilot" if pilot else "runs") / run

    def find_run(self, run: str) -> Path:
        found = [path for path in (self.run_dir(run, pilot=False), self.run_dir(run, pilot=True))
                 if (path / "run.json").is_file()]
        if len(found) != 1:
            raise ScalingError(f"run {run!r}: " + ("no run.json under " + str(self.outputs_root / "scaling")
                                                   if not found else f"found twice: {found}"))
        return found[0]


def make_layout(outputs_root: Optional[Path], log_dir: Optional[Path], lock_dir: Optional[Path]) -> Layout:
    from downstream.common import registry

    root = registry.outputs_root(outputs_root).resolve()
    logs = Path(log_dir) if log_dir else REPO_ROOT / "logs" / datetime.now().strftime("%B%Y")
    locks = Path(lock_dir or os.environ.get("MIND_GPU_LOCK_DIR") or root / "scaling" / "gpu_locks")
    return Layout(root, logs.resolve(), locks.resolve())


# ---------------------------------------------------------------------------------------------------------------
# Commands (replaceable in tests)
# ---------------------------------------------------------------------------------------------------------------

def _default_snapshot(ckpt: Path, name: str, *, root: Path, config_path: Path, notes: str) -> Path:
    from downstream.common import registry

    return registry.snapshot_model(ckpt, name, root=root, config_path=config_path, notes=notes)


def checkpoint_progress(path: Path) -> tuple[int, int]:
    """(epoch, global_step) stored in a Lightning checkpoint."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return int(checkpoint["epoch"]), int(checkpoint["global_step"])


def inspect_checkpoint(path: Path, params: Params, config: ConfigInfo):
    """``core.resume_checkpoint.inspect_resume_checkpoint`` against the size's config and this parameter set (CPU)."""
    from core.pretraining_config import load_config_yaml
    from core.resume_checkpoint import inspect_resume_checkpoint

    return inspect_resume_checkpoint(path, expected_values=load_config_yaml(config_path(params.size)),
                                     expected_counts=EXPECTED_PARAMETERS[params.size],
                                     batches_per_epoch=config.batches_per_epoch, seed=params.seed, lr=params.lr,
                                     epochs=params.epochs, milestones=params.milestones)


@dataclass
class Commands:
    python: str = sys.executable
    train: Optional[list] = None
    run_all: Optional[list] = None
    env_check: Optional[list] = None
    verify_data: Optional[list] = None
    driver: Optional[list] = None
    snapshot: Callable = _default_snapshot
    inspect_config: Callable = inspect_config
    checkpoint_progress: Callable = checkpoint_progress
    inspect_checkpoint: Callable = inspect_checkpoint
    git_state: Callable = git_state

    def __post_init__(self):
        self.train = self.train or [self.python, "-u", "-m", "core.train_pretrain"]
        self.run_all = self.run_all or [self.python, "-u", "-m", "downstream.run_all"]
        self.env_check = self.env_check or [self.python, str(REPO_ROOT / "tools" / "env_check.py")]
        self.verify_data = self.verify_data or [self.python, "-m", "data_loading.verify_data"]
        self.driver = self.driver or [self.python, "-u", "-m", "core.scaling"]


def train_argv(commands: Commands, params: Params, config: ConfigInfo, train_dir: Path, *,
               resume_every: int = RESUME_EVERY, resume_keep: int = RESUME_KEEP,
               ckpt_path: Optional[str] = None, wandb_run_name: Optional[str] = None) -> list:
    return commands.train + ["--config-yaml-path", config.path, "--seed", str(params.seed),
                             "--max-epochs", str(params.epochs), "--lr", lr_text(params.lr),
                             "--checkpoint-epochs", ",".join(map(str, params.milestones)),
                             "--output-dir", str(train_dir), "--resume-every", str(resume_every),
                             "--resume-keep", str(resume_keep)] + (
        ["--ckpt-path", ckpt_path] if ckpt_path else []) + (["--wandb-run-name", wandb_run_name]
                                                            if wandb_run_name else [])


def evaluated_tasks(params: Params) -> list:
    from downstream.run_all import ALL_TASKS

    return list(ALL_TASKS) if params.eval_tasks == "all" else params.eval_tasks.split(",")


def control_finetune_tasks(params: Params) -> list:
    """Evaluated tasks the random-init control fine-tunes when RI_FINETUNE_TASKS is a list (``none``: no task)."""
    chosen = [] if params.ri_finetune_tasks == "none" else params.ri_finetune_tasks.split(",")
    return [task for task in evaluated_tasks(params) if task in chosen]


@dataclass(frozen=True)
class EvalJob:
    label: str          # stage marker eval_<label>
    extra: list         # run_all --model [--compare-to]
    tasks: str
    heads: str


def selected_snapshots(params: Params, text: str = "final") -> tuple:
    """Milestone epochs besides the final one that ``text`` (``final``, ``all`` or a list of epochs) selects."""
    text = (text or "final").strip().lower()
    others = tuple(k for k in params.milestones if k != params.epochs)
    if text == "final":
        return ()
    if text == "all":
        return others
    listed = _int_list(text, "EVAL_SNAPSHOTS")
    outside = [k for k in listed if k not in params.milestones]
    if not listed or outside or len(set(listed)) != len(listed):
        raise ScalingError(f"EVAL_SNAPSHOTS={text!r}: 'final', 'all' or epochs among the milestones "
                           f"({', '.join(map(str, params.milestones))}), each once")
    return tuple(sorted(k for k in listed if k != params.epochs))


def snapshot_heads(params: Params, explicit: Optional[str] = None) -> str:
    """Heads of the milestone snapshots: the ones asked for explicitly, else the probe heads of the run."""
    if explicit:
        return explicit
    probes = ",".join(head for head in params.heads.split(",") if head != "finetune")
    if not probes:
        raise ScalingError(f"EVAL_SNAPSHOTS selects milestone snapshots, which get probe heads only, but "
                           f"HEADS={params.heads} has none; pass HEADS explicitly")
    return probes


def random_init_matrix(params: Params) -> dict:
    """Requested and resolved scope of the random-init control: probed tasks, fine-tuned tasks, tasks left out."""
    from downstream.tasks import load_task

    evaluated = evaluated_tasks(params)
    capable = [t for t in evaluated if load_task(t).KIND != "pair_classification"]
    if "finetune" not in params.heads.split(","):
        finetuned = []
    elif params.ri_finetune_tasks == "all":
        finetuned = capable
    else:
        finetuned = [t for t in control_finetune_tasks(params) if t in capable]
    skipped = [t for t in capable if t not in finetuned] if "finetune" in params.heads.split(",") else []
    return {"requested": params.ri_finetune_tasks, "probe_tasks": evaluated, "finetune_tasks": finetuned,
            "skipped_out_of_scope": skipped}


def random_init_matrix_text(matrix: dict) -> str:
    return (f"Random-init control scope (RI_FINETUNE_TASKS={matrix['requested']}): probes {len(matrix['probe_tasks'])} "
            f"evaluated task(s); fine-tunes {len(matrix['finetune_tasks'])}: "
            f"{', '.join(matrix['finetune_tasks']) or 'none'}; not run yet (fine-tune left for later) "
            f"{len(matrix['skipped_out_of_scope'])}: {', '.join(matrix['skipped_out_of_scope']) or 'none'}")


def later_finetune_command(params: Params, matrix: dict, seeds: Optional[tuple] = None) -> str:
    """The command that adds the random-init fine-tunes left out now, to the same ledger and without a new RUN.

    The seeds are always written out (those of the eval, else run_all's default): ``make ds-run`` has its own default.
    """
    if not matrix["skipped_out_of_scope"]:
        return ""
    return (f"make ds-run MODELS={snapshot_name(params.run, params.epochs)}.random_init "
            f"TASKS={','.join(matrix['skipped_out_of_scope'])} HEADS=finetune "
            f"SEEDS=\"{' '.join(map(str, seeds or RUN_ALL_SEEDS))}\" GPU=<ids>")


def more_seeds_command(params: Params) -> str:
    """Extra seeds or milestone snapshots after the eval stage is done go through ``make ds-run``."""
    return (f"make ds-run MODELS={snapshot_name(params.run, params.epochs)} "
            f"SEEDS=\"{' '.join(map(str, RUN_ALL_SEEDS))}\" GPU=<ids> (finished seeds are skipped); a milestone "
            f"snapshot: make ds-run MODELS={params.run}_epoch<k> HEADS=linear,mlp GPU=<ids>")


def eval_jobs(params: Params, selected: tuple = (), milestone_heads: Optional[str] = None) -> list:
    """The final snapshot, its random-init control and their comparison, then the ``selected`` milestone snapshots.

    With ``ri_finetune_tasks`` ``all`` (or without the ``finetune`` head) one ``run_all --compare-to`` completes the
    control exactly like the snapshot. Otherwise the control runs twice, probes on every evaluated task and
    ``finetune`` only on the chosen tasks, and a last ``run_all --compare-to`` with the probe heads (everything already
    complete) runs the comparison and the ledger report.
    """
    final = snapshot_name(params.run, params.epochs)
    control = f"{final}.random_init"
    heads = params.heads.split(",")
    probes = ",".join(head for head in heads if head != "finetune")
    if params.ri_finetune_tasks == "all" or "finetune" not in heads:
        jobs = [EvalJob(final, ["--model", final, "--compare-to", control], params.eval_tasks, params.heads)]
    else:
        subset = ",".join(control_finetune_tasks(params))
        if not subset and not probes:
            raise ScalingError("no random-init job is left: HEADS has no probe head and the control fine-tunes no "
                               f"evaluated task (RI_FINETUNE_TASKS={params.ri_finetune_tasks})")
        jobs = [EvalJob(final, ["--model", final], params.eval_tasks, params.heads)]
        if probes:
            jobs.append(EvalJob(f"{control}.probe", ["--model", control], params.eval_tasks, probes))
        if subset:
            jobs.append(EvalJob(f"{control}.finetune", ["--model", control], subset, "finetune"))
        jobs.append(EvalJob(f"{final}.compare", ["--model", final, "--compare-to", control],
                            params.eval_tasks if probes else subset, probes or "finetune"))
    if selected:
        later = snapshot_heads(params, milestone_heads)
        jobs += [EvalJob(snapshot_name(params.run, k), ["--model", snapshot_name(params.run, k)], params.eval_tasks,
                         later) for k in selected]
    return jobs


def parse_eval_seeds(text: Optional[str]) -> Optional[tuple]:
    """Seeds of ``EVAL_SEEDS`` (None or empty: the run_all default); each once."""
    if text is None or not text.strip():
        return None
    seeds = _int_list(text, "EVAL_SEEDS")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ScalingError(f"EVAL_SEEDS={text!r}: non-negative integers like 0 or 0,1,2, each once")
    return tuple(seeds)


def seeds_text(seeds: Optional[tuple]) -> str:
    return " ".join(map(str, seeds)) if seeds else f"{' '.join(map(str, RUN_ALL_SEEDS))} (run_all default)"


def eval_argv(commands: Commands, params: Params, job: EvalJob, gpus: list, layout: Layout,
              seeds: Optional[tuple] = None) -> list:
    argv = commands.run_all + job.extra + ["--tasks", job.tasks, "--heads", job.heads,
                                           "--gpus", ",".join(gpus), "--log-root", str(layout.log_dir),
                                           "--outputs-root", str(layout.outputs_root)]
    return argv + (["--seeds", *map(str, seeds)] if seeds else [])


def finetune_estimate(tasks: list, seeds: Optional[tuple] = None) -> tuple:
    """(jobs, single-job GPU hours) of fine-tuning ``tasks`` with the run_all seeds: one job per unit (a task with one
    split per seed has one unit per seed), task.yaml ``finetune_seconds_per_epoch`` x ``finetune.epochs`` x seeds of the
    unit (the estimate run_all orders its jobs by)."""
    from downstream import ledger, run_all

    catalog, seconds, jobs = ledger.load_catalog(), 0.0, 0
    used = list(seeds or RUN_ALL_SEEDS)
    for task in tasks:
        units, _ = run_all.expand_tasks(task, catalog, used)
        for unit in units:
            info = run_all.describe_task(unit)
            seconds += info["finetune_seconds"] * len(run_all.unit_seeds(unit, info, used))
            jobs += 1
    return jobs, seconds / 3600


def finetune_hours(tasks: list, seeds: Optional[tuple] = None) -> float:
    return finetune_estimate(tasks, seeds)[1]


def snapshot_finetune_text(params: Params, seeds: Optional[tuple] = None) -> str:
    """Fine-tune jobs and hours of the final snapshot (estimate)."""
    from downstream.tasks import load_task

    if "finetune" not in params.heads.split(","):
        return "Final snapshot: no finetune head"
    try:
        capable = [t for t in evaluated_tasks(params) if load_task(t).KIND != "pair_classification"]
        jobs, hours = finetune_estimate(capable, seeds)
    except Exception as exc:  # noqa: BLE001 - the estimate is informative only
        return f"Final snapshot fine-tune estimate unavailable ({type(exc).__name__}: {exc})"
    return (f"Final snapshot fine-tunes {len(capable)} tasks as {jobs} run_all job(s) (a task with one split per seed, "
            f"the npass tasks, has one job per seed: {len(seeds or RUN_ALL_SEEDS)} seed(s) here): about {hours:.1f} "
            "single-job GPU hours (an estimate, not a measurement)")


def control_saving_text(params: Params, seeds: Optional[tuple] = None) -> str:
    """Fine-tune hours of the random-init control with and without RI_FINETUNE_TASKS (estimate)."""
    from downstream.tasks import load_task

    if params.ri_finetune_tasks == "all" or "finetune" not in params.heads.split(","):
        return "Random-init control: every head on every evaluated task (RI_FINETUNE_TASKS=all or no finetune head)"
    try:
        capable = [t for t in evaluated_tasks(params) if load_task(t).KIND != "pair_classification"]
        chosen = control_finetune_tasks(params)
        full, kept = finetune_hours(capable, seeds), finetune_hours(chosen, seeds)
    except Exception as exc:  # noqa: BLE001 - the estimate is informative only
        return f"Random-init control fine-tune estimate unavailable ({type(exc).__name__}: {exc})"
    return (f"Random-init control fine-tunes {len(chosen)} of {len(capable)} fine-tunable evaluated tasks: about "
            f"{kept:.1f} of {full:.1f} single-job GPU hours, saving about {full - kept:.1f} h (task.yaml "
            f"finetune_seconds_per_epoch x epochs x {len(seeds or RUN_ALL_SEEDS)} seeds; an ordering estimate, not a measurement)")


def shell_line(argv: list, env: Optional[dict] = None) -> str:
    import shlex

    prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in (env or {}).items())
    return (prefix + " " if prefix else "") + " ".join(shlex.quote(str(part)) for part in argv)


# ---------------------------------------------------------------------------------------------------------------
# Run state
# ---------------------------------------------------------------------------------------------------------------

class RunFiles:
    def __init__(self, run_dir: Path):
        self.dir = Path(run_dir)

    run_json = property(lambda self: self.dir / "run.json")
    state_json = property(lambda self: self.dir / "state.json")
    driver_json = property(lambda self: self.dir / "driver.json")
    manifest_json = property(lambda self: self.dir / "manifest.json")
    active_json = property(lambda self: self.dir / "active.json")
    train_dir = property(lambda self: self.dir / "train")
    lock_path = property(lambda self: self.dir / "driver.lock")

    def marker_path(self, stage: str) -> Path:
        return self.dir / "stages" / f"{stage}.json"

    def marker(self, stage: str) -> Optional[dict]:
        return read_json(self.marker_path(stage))

    def done(self, stage: str) -> bool:
        return (self.marker(stage) or {}).get("status") == "done"

    def pin_path(self, stage: str) -> Path:
        return self.dir / "stages" / f"{stage}.pin.json"

    def pin(self, stage: str) -> Optional[dict]:
        return read_json(self.pin_path(stage))

    def mark(self, stage: str, status: str, reason: str = "", **details) -> None:
        write_json_atomic(self.marker_path(stage), {"stage": stage, "status": status, "reason": reason,
                                                    "finished_utc": utc_now(), **details})

    def set_state(self, state: str, **details) -> None:
        write_json_atomic(self.state_json, {"state": state, "updated_utc": utc_now(), "driver_pid": os.getpid(),
                                            **details})


def run_record(params: Params, config: ConfigInfo, commit: str, dirty: bool,
               source: Optional[dict] = None, data_sha256: Optional[str] = None) -> dict:
    record = {"params": params.fingerprint, "config": config.__dict__, "git_commit": commit, "git_dirty": dirty,
              "random_init_matrix": random_init_matrix(params), "created_utc": utc_now()}
    if data_sha256 is not None:
        record["data_inventory_sha256"] = data_sha256
    if source is not None:
        record["source_checkpoint"] = {key: source[key] for key in ("path", "sha256", "completed_epochs",
                                                                     "global_step", "forced")}
    return record


def train_dir_busy(files: RunFiles) -> list:
    """Why the training directory may have a live writer (empty: none seen)."""
    problems = [f"process {info.pid} already writes {files.train_dir}"
                for info in processes_with_argument(str(files.train_dir))]
    active = read_json(files.active_json)
    if active and active.get("label") == "train" and check_process(active).kind in ("alive", "mismatch", "no_view"):
        problems.append(f"the recorded trainer (pid {active.get('pid')}) may still be running")
    return problems


def train_interrupted(files: RunFiles) -> bool:
    """A trainer may have run earlier and the train stage is not done.

    ``train/`` and ``manifest.json`` are both written before a trainer starts, so a failed marker without either means
    that no trainer was started: the stage begins as in a new run.
    """
    return not files.done("train") and (files.train_dir.exists() or files.manifest_json.exists())


def resume_problems(files: RunFiles, params: Params, config: ConfigInfo, stages: list, resume: str = "auto") -> list:
    """Why the run directory cannot take these stages with these parameters (empty: it can)."""
    record = read_json(files.run_json)
    if record is None:
        if files.dir.exists():
            return [f"{files.dir} exists without run.json; inspect it or choose another RUN"]
        return []
    problems = []
    recorded = recorded_params(record)
    changed = {key: (recorded.get(key), value) for key, value in params.fingerprint.items()
               if recorded.get(key) != value}
    if changed:
        problems.append(f"run {params.run} was created with another parameter set; differing: " +
                        ", ".join(f"{key} (recorded {old}, requested {new})" for key, (old, new) in changed.items()) +
                        "; leave a parameter out to use the recorded one, or choose another RUN")
    # a record without identity_sha256 (an older run) is compared by the full resolved hash, as it always was
    key, current = (config.identity if record["config"].get("identity_sha256")
                    else ("resolved_sha256", config.resolved_sha256))
    if record["config"].get(key) != current:
        problems.append(f"the resolved config of {config.path} changed since run {params.run} was created; "
                        "choose another RUN")
    previous = read_json(files.driver_json)
    driver = check_process(None if (previous or {}).get("ended_utc") else previous)
    if driver.kind in ("alive", "mismatch", "no_view"):
        problems.append(f"a driver of run {params.run} may still be running ({driver.kind}: {driver.detail})")
    if files.lock_path.is_file():
        with open(files.lock_path, "a+") as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                problems.append(f"a driver of run {params.run} holds {files.lock_path}")
    train = files.marker("train") or {}
    if "train" in stages and train_interrupted(files):
        if resume == "no":
            problems.append(f"the train stage of run {params.run} did not finish ({train.get('status', 'no marker')}"
                            f"{': ' + train['reason'] if train.get('reason') else ''}); RESUME=no never continues it: "
                            f"its output stays in {files.train_dir}; RESUME=auto resumes it, a new RUN starts afresh")
        elif "non-finite" in (train.get("reason") or ""):
            problems.append(f"the train stage of run {params.run} failed on non-finite values ({train['reason']}); "
                            "a resume would replay the same steps; start a new RUN")
    for stage, needs in (("snapshot", "train"), ("eval", "snapshot")):
        if stage in stages and needs not in stages and not files.done(needs):
            problems.append(f"stage {stage} needs a finished {needs} stage; add {needs} to STAGES")
    return problems


# ---------------------------------------------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def pin_changes(files: RunFiles, stages: list, commit: str, dirty: bool) -> Optional[list]:
    """Requested snapshot/eval stages that started on other code; ``None`` when no pending stage holds a pin."""
    pins = {stage: files.pin(stage) for stage in stages if stage in PINNED_STAGES and not files.done(stage)}
    pins = {stage: pin for stage, pin in pins.items() if pin is not None}
    if not pins:
        return None
    return [f"stage {stage} started on commit {code_text(pin['git_commit'], pin['git_dirty'])}, the checkout is "
            f"{code_text(commit, dirty)}"
            for stage, pin in pins.items() if (pin["git_commit"], pin["git_dirty"]) != (commit, dirty)]


@dataclass
class Request:
    params: Params
    stages: list
    train_gpu: list
    eval_gpus: list
    layout: Layout
    expected: Optional[Path] = None
    bench: Optional[Path] = None
    allow_dirty: bool = False
    nvidia_smi: str = "nvidia-smi"
    resume: str = "auto"
    force: bool = False
    resume_every: int = RESUME_EVERY
    resume_keep: int = RESUME_KEEP
    keep_free: int = KEEP_FREE_GPUS
    eval_ri_finetune_tasks: Optional[str] = None  # eval-time scope of the control's fine-tunes (none, a list; not
                                                  # fingerprinted); None: the recorded RI_FINETUNE_TASKS
    eval_seeds: Optional[tuple] = None      # run_all --seeds of every eval job (not fingerprinted); None: its default
    eval_snapshots: str = "final"           # milestone snapshots to evaluate besides the final one (not fingerprinted)
    milestone_heads: Optional[str] = None   # heads of those snapshots; None: the probe heads of the run
    wandb_run_name: Optional[str] = None    # --wandb-run-name of the trainer (not fingerprinted); None: the YAML name
    from_record: tuple = ()                 # parameters taken from run.json because they were not given
    resume_source: Optional[dict] = None    # set by launch from the preflight result; the driver reads it

    @property
    def files(self) -> RunFiles:
        return RunFiles(self.layout.run_dir(self.params.run, pilot=self.params.pilot))

    @property
    def eval_params(self) -> Params:
        """The parameters the eval stage uses: the run's, with the eval-time scope of the control's fine-tunes."""
        if self.eval_ri_finetune_tasks is None:
            return self.params
        return dataclasses.replace(self.params, ri_finetune_tasks=self.eval_ri_finetune_tasks)


@dataclass
class Preflight:
    checks: list = field(default_factory=list)
    config: Optional[ConfigInfo] = None
    commit: str = ""
    dirty: bool = False
    gpus: dict = field(default_factory=dict)
    resume: Optional[dict] = None      # where the train stage continues from (None: from scratch)
    data_sha256: Optional[str] = None  # sha256 of the EXPECTED data inventory file, bound to the run

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    def add(self, name: str, problems, detail_ok: str) -> None:
        problems = [problems] if isinstance(problems, str) else list(problems)
        self.checks.append(Check(name, not problems, "; ".join(problems) if problems else detail_ok))

    def text(self) -> str:
        return "\n".join(f"  [{'OK' if c.ok else 'FAIL'}] {c.name}: {c.detail}" for c in self.checks)


def data_binding_problems(record: Optional[dict], data_sha256: Optional[str], expected_given: bool, run: str, *,
                          train_pending: bool) -> list:
    """Why the data inventory of this request does not match the one the run is bound to (empty: it does).

    A run created with an inventory keeps it: a changed inventory is refused, and so is a train stage started
    without ``EXPECTED``, because the data would not be checked at all.
    """
    recorded = (record or {}).get("data_inventory_sha256")
    if not recorded:
        return []
    if data_sha256 is not None and recorded != data_sha256:
        return [f"run {run} is bound to the data inventory {recorded[:16]}..., EXPECTED is {data_sha256[:16]}...; "
                "choose another RUN"]
    if not expected_given and train_pending:
        return [f"run {run} is bound to the data inventory {recorded[:16]}... but no EXPECTED was given; pass the "
                "same EXPECTED so the training data is checked again, or choose another RUN"]
    return []


def _run_check(argv: list, env: dict) -> tuple[int, str]:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, cwd=REPO_ROOT, env={**os.environ, **env})
    except OSError as exc:
        return 127, str(exc)
    lines = [line for line in (result.stdout + result.stderr).splitlines() if line.strip()]
    return result.returncode, " | ".join(lines[-3:])[:600]


def required_disk_bytes(params: Params, config: ConfigInfo, resume_keep: int = 0) -> int:
    """Milestones, best, last, ``resume_keep`` resume checkpoints (+1 while one is written), snapshots, margin."""
    every = config.checkpoint_every_n_epochs
    epochs = set(params.milestones) | ({k for k in range(every, params.epochs + 1, every)} if every else set())
    checkpoints = len(epochs) + 2 + (resume_keep + 1 if resume_keep else 0)
    per_checkpoint = config.parameter_counts["total"] * CHECKPOINT_BYTES_PER_PARAMETER
    return per_checkpoint * (checkpoints + len(params.milestones)) + int(DISK_MARGIN_GIB * 1024 ** 3)


def _resume_plan(source, kind: str, forced: dict) -> dict:
    return {**source.record(), "kind": kind, "forced": forced, "notes": list(source.notes)}


def _plan_identity(plan: Optional[dict]) -> Optional[tuple]:
    return None if plan is None else tuple(plan.get(key) for key in ("kind", "path", "sha256", "completed_epochs",
                                                                      "global_step"))


def _plan_text(plan: Optional[dict]) -> str:
    return "a start from scratch" if plan is None else (f"{plan['kind']} {plan['path']} at {plan['completed_epochs']} "
                                                         "completed epochs")


def plan_resume(request: Request, config: ConfigInfo, commands: Commands) -> tuple[Optional[dict], list]:
    """(plan, problems) of where the train stage continues from; a None plan trains from scratch.

    An interrupted train stage of the same run continues from the newest epoch-boundary checkpoint of its training
    directory, which must pass every check against the run's parameter set (nothing can be forced); an older
    checkpoint is never used in its place. A new run with ``CKPT`` continues from that checkpoint; its soft checks
    are accepted only with ``FORCE``.
    """
    from core.resume_checkpoint import boundary_candidates

    params, files = request.params, request.files
    if files.done("train") or "train" not in request.stages:
        return None, []
    if files.run_json.is_file() and train_interrupted(files):
        if request.resume == "no":
            return None, []
        try:
            stop = early_stop(files.train_dir, params)
        except ValueError as exc:
            return None, [str(exc)]
        final_epochs = params.epochs if stop is None else stop["completed_epochs"]
        terminal = files.train_dir / checkpoint_name(final_epochs)
        if terminal.is_file():
            # cut after the terminal checkpoint and before the stage was marked done: nothing is left to train
            problems, _ = training_problems(files.train_dir, params=params, config=config, worker_pid=None,
                                            returncode=None, commands=commands,
                                            first_csv_version=attempt_csv_version(files))
            if not problems:
                return {"path": str(terminal), "sha256": sha256_file(terminal), "completed_epochs": final_epochs,
                        "global_step": final_epochs * config.batches_per_epoch, "kind": "complete", "forced": {},
                        "notes": [], "rng_state": False}, []
            # the terminal checkpoint holds every planned epoch, so no resume can follow it: say why the stage
            # cannot be completed from it instead of letting the resume checks report "EPOCHS is the total target"
            return None, [f"the terminal checkpoint {terminal} exists but the train stage cannot be completed from "
                          f"it: {'; '.join(problems)}; start a new RUN"]
        candidates = boundary_candidates(files.train_dir) if files.train_dir.is_dir() else []
        if candidates:
            newest = candidates[0]
            source = commands.inspect_checkpoint(Path(newest["path"]), params, config)
            problems = list(source.hard) + [f"{name}: {text}" for name, text in source.soft.items()]
            if newest["sha256"] and newest["sha256"] != source.sha256:
                problems.append(f"its sha256 {source.sha256} differs from the ready marker ({newest['sha256']})")
            if source.completed_epochs is not None and source.completed_epochs != newest["completed_epochs"]:
                problems.append(f"it holds {source.completed_epochs} completed epochs, its name says "
                                f"{newest['completed_epochs']}")
            earlier = [k for k in params.milestones
                       if source.completed_epochs is not None and k <= source.completed_epochs]
            missing = [k for k in earlier if not (files.train_dir / checkpoint_name(k)).is_file()]
            if missing:
                problems.append(f"milestone checkpoint(s) {', '.join(checkpoint_name(k) for k in missing)} before "
                                "the resume point are missing")
            for k in earlier:
                if k in missing:
                    continue
                try:
                    saved_epoch, step = commands.checkpoint_progress(files.train_dir / checkpoint_name(k))
                except Exception as exc:  # noqa: BLE001 - an unreadable milestone is a problem of the resume
                    problems.append(f"{checkpoint_name(k)} before the resume point is unreadable: "
                                    f"{type(exc).__name__}: {exc}")
                    continue
                if (saved_epoch, step) != (k - 1, k * config.batches_per_epoch):
                    problems.append(f"{checkpoint_name(k)} before the resume point holds zero-based epoch "
                                    f"{saved_epoch} and global_step {step}, expected {k - 1} and "
                                    f"{k * config.batches_per_epoch}")
            if problems:
                return None, [f"the newest epoch-boundary checkpoint {newest['path']} cannot continue run "
                              f"{params.run}: " + "; ".join(problems) + "; an older checkpoint is not used in its "
                              "place; inspect it, or start a new RUN"]
            return _resume_plan(source, "auto", {}), []
        if not params.ckpt:
            return None, [f"no epoch-boundary checkpoint in {files.train_dir} (resume-epoch-NNN.ckpt with its ready "
                          "marker, or epoch-NNN.ckpt): nothing to resume from; start a new RUN, which trains from "
                          "scratch"]
    elif not params.ckpt:
        return None, []
    if not Path(params.ckpt).is_file():
        return None, [f"CKPT={params.ckpt}: no such file; the train stage has to start from it"]
    source = commands.inspect_checkpoint(Path(params.ckpt), params, config)
    problems, forced = list(source.hard), {}
    registered = (read_json(files.run_json) or {}).get("source_checkpoint")
    if registered and registered.get("sha256") != source.sha256:
        problems.append(f"{params.ckpt} has sha256 {source.sha256[:16]}..., the checkpoint registered for run "
                        f"{params.run} had {str(registered.get('sha256'))[:16]}...; one RUN continues one source "
                        "checkpoint, choose another RUN")
    for name, text in source.soft.items():
        if request.force:
            forced[name] = text
        else:
            problems.append(f"{text} (FORCE=1 accepts the {name} check)")
    early = [k for k in params.milestones if source.completed_epochs is not None and k <= source.completed_epochs]
    if early and not source.hard:
        problems.append(f"MILESTONES {early} lie at or before the checkpoint's {source.completed_epochs} completed "
                        "epochs; the run cannot write them")
    if problems:
        return None, [f"CKPT={params.ckpt}: " + "; ".join(problems)]
    return _resume_plan(source, "checkpoint", forced), []


def _existing_parent(path: Path) -> Path:
    while not path.exists():
        path = path.parent
    return path


def preflight(request: Request, commands: Commands, host: GpuHost, locks: GpuLocks,
              shared_gpus: Optional[list] = None) -> Preflight:
    """Every check that can run before a launch; reads only. ``shared_gpus``: all GPUs of a joint launch."""
    params, files, result = request.params, request.files, Preflight()
    try:
        config = commands.inspect_config(params.size)
        expected = EXPECTED_PARAMETERS[params.size]
        result.config = config
        if config.parameter_counts != expected:
            result.add("parameters", f"{config.path} counts {config.parameter_counts}, expected {expected} for "
                                     f"size {params.size}", "")
        else:
            result.add("parameters", [], f"{params.size}: " + ", ".join(f"{k} {v:,}" for k, v in expected.items()))
    except Exception as exc:  # noqa: BLE001 - any config problem refuses the launch
        result.add("config", f"{config_path(params.size)}: {type(exc).__name__}: {exc}", "")
        return result
    code, tail = _run_check(commands.env_check, {"CUDA_VISIBLE_DEVICES": ""})
    result.add("environment", [] if code == 0 else f"env_check exited {code}: {tail}", "matches environment/lock.txt")
    if request.expected is not None:
        code, tail = _run_check(commands.verify_data + ["--config-yaml-path", config.path, "--expected",
                                                        str(request.expected), "--seed", str(params.seed),
                                                        "--epochs", str(params.epochs)], {"CUDA_VISIBLE_DEVICES": ""})
        result.add("data", [] if code == 0 else f"verify_data exited {code}: {tail}", f"matches {request.expected}")
        if code == 0:
            result.data_sha256 = sha256_file(Path(request.expected))
    try:
        result.commit, result.dirty = commands.git_state()
        result.add("git", [], code_text(result.commit, result.dirty) + (
            f"; WARNING (the launch continues): uncommitted changes in {REPO_ROOT}, recorded as dirty"
            if result.dirty and not request.allow_dirty else ""))
    except ScalingError as exc:
        result.add("git", str(exc), "")
    else:
        changed = pin_changes(files, request.stages, result.commit, result.dirty)
        if changed is not None:
            result.add("code", [], f"WARNING (the launch continues): {'; '.join(changed)}" if changed else
                       f"checkout {result.commit} matches the commit pinned by the earlier snapshot/eval stage start")
    problems = resume_problems(files, params, config, request.stages, request.resume)
    problems += data_binding_problems(read_json(files.run_json), result.data_sha256, request.expected is not None,
                                      params.run, train_pending="train" in request.stages and not files.done("train"))
    if "train" in request.stages and not files.done("train"):
        problems += train_dir_busy(files)
    result.add("run directory", problems, f"{files.dir} ({'existing' if files.run_json.is_file() else 'new'})")
    if "train" in request.stages and not files.done("train") and not problems:
        try:
            result.resume, problems = plan_resume(request, config, commands)
        except Exception as exc:  # noqa: BLE001 - an unreadable checkpoint refuses the launch
            problems = [f"checkpoint inspection failed: {type(exc).__name__}: {exc}"]
        result.add("resume", problems, resume_detail(result.resume, params))
    if "train" in request.stages and not files.done("train"):
        if len(request.train_gpu) != 1:
            result.add("GPUs", "the train stage needs TRAIN_GPU=<one index>", "")
        else:
            gpu_list = shared_gpus if shared_gpus is not None else request.train_gpu
            notes = []
            problems, result.gpus = gpu_problems(host, locks, gpu_list, keep_free=request.keep_free, notes=notes)
            result.add("GPUs", problems, f"GPU {request.train_gpu[0]} idle and unreserved; " + (
                f"WARNING (advisory, the launch continues): {notes[0]}" if notes else
                f"at least {request.keep_free} other GPU stays free after this reservation" if request.keep_free else
                "KEEP_FREE=0: no other GPU stays free (exception for one GPU when no other run of this user holds "
                "a GPU)"))
    if "eval" in request.stages:
        problems = [] if request.eval_gpus else ["the eval stage needs EVAL_GPUS=<indices>"]
        if request.keep_free < KEEP_FREE_GPUS and len(request.eval_gpus) > 1:
            print("WARNING: KEEP_FREE=0 is meant for a single GPU.", flush=True)
        try:
            known = {gpu.index: gpu for gpu in host.gpus()}
            problems += [f"EVAL_GPUS: GPU {g} does not exist" for g in request.eval_gpus if g not in known]
            result.gpus = {**known, **result.gpus}
        except HostError as exc:
            problems.append(str(exc))
        if not os.environ.get("MIND_RESULTS_ROOT"):
            problems.append("MIND_RESULTS_ROOT is not set (the Makefile sets it); the eval stage writes the ledger")
        try:
            eval_jobs(request.eval_params, selected_snapshots(params, request.eval_snapshots),
                      request.milestone_heads)
        except ScalingError as exc:
            problems.append(str(exc))
        notes = []
        if request.eval_gpus and not problems:
            taken = list(request.eval_gpus) + (request.train_gpu if "train" in request.stages
                                               and not files.done("train") else [])
            gpu_problems(host, locks, list(dict.fromkeys(taken)), keep_free=request.keep_free, warn=False, notes=notes)
        result.add("evaluation", problems, f"GPU(s) {','.join(request.eval_gpus)} exist; the stage waits until "
                                           "they are idle" + (f"; WARNING (advisory, the launch continues): {notes[0]}"
                                                              if notes else ""))
    if "train" in request.stages and not files.done("train"):
        free = shutil.disk_usage(_existing_parent(request.layout.outputs_root)).free
        need = required_disk_bytes(params, config, request.resume_keep if request.resume_every else 0)
        result.add("disk", [] if free >= need else f"{free / 1024 ** 3:.1f} GiB free under "
                   f"{request.layout.outputs_root}, about {need / 1024 ** 3:.1f} GiB needed",
                   f"{free / 1024 ** 3:.1f} GiB free, about {need / 1024 ** 3:.1f} GiB needed")
    return result


def resume_detail(plan: Optional[dict], params: Params) -> str:
    if plan is None:
        return "trains from scratch (no checkpoint)"
    if plan["kind"] == "complete":
        return (f"the terminal checkpoint {plan['path']} ({plan['completed_epochs']} epochs) and the CSV log pass every "
                "check: the train stage is completed without starting a trainer")
    text = (f"continues from {plan['path']} ({'own run' if plan['kind'] == 'auto' else 'CKPT'}; sha256 "
            f"{plan['sha256'][:16]}..., {plan['completed_epochs']} completed epochs, step {plan['global_step']}); "
            f"trains epochs {plan['completed_epochs'] + 1}..{params.epochs}; random state "
            f"{'restored' if plan['rng_state'] else 'not recorded (draws differ from an uninterrupted run)'}")
    if plan["forced"]:
        text += "; FORCED: " + "; ".join(f"{name}: {why}" for name, why in plan["forced"].items())
    return text


# ---------------------------------------------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------------------------------------------

def eta_text(bench: Optional[Path], params: Params, config: Optional[ConfigInfo], completed_epochs: int = 0) -> str:
    if bench is None:
        return "ETA: give BENCH=<bench-steps report> for an estimate (core.scale_eta)"
    from core import scale_eta

    try:
        estimate = scale_eta.estimate_run(scale_eta.load_report(bench), epochs=params.epochs - completed_epochs,
                                          batches_per_epoch=config.batches_per_epoch if config else
                                          scale_eta.BATCHES_PER_EPOCH)
    except (scale_eta.EtaError, OSError, ValueError) as exc:
        return f"ETA: unavailable ({exc})"
    bands = estimate["bands"]
    left = f", {params.epochs - completed_epochs} epochs left" if completed_epochs else ""
    return ("ETA of the train stage (core.scale_eta, " + str(bench) + left + "): " +
            ", ".join(f"{name} {bands[name]['run_hours']:.1f} h" for name in ("low", "central", "high")) +
            "; downstream evaluation not included")


def plan_text(request: Request, check: Preflight, commands: Commands) -> str:
    params, files, layout = request.params, request.files, request.layout
    config = check.config
    stamp = "<start time>"
    lines = [f"Run {params.run}: {files.dir}", f"Parameters: {json.dumps(params.fingerprint, sort_keys=True)}"]
    if request.from_record:
        lines.append("Taken from the recorded run.json (not given): " + ", ".join(request.from_record))
    if config:
        lines.append(f"Config {config.path} (sha256 {config.sha256}); expected parameters: " +
                     ", ".join(f"{k} {v:,}" for k, v in EXPECTED_PARAMETERS[params.size].items()))
    lines += ["Preflight:", check.text(), ""]
    for stage in request.stages:
        if files.done(stage):
            lines.append(f"Stage {stage}: SKIP (done: {files.marker_path(stage)})")
            continue
        if stage == "train" and check.resume and check.resume["kind"] == "complete":
            lines.append(f"Stage train: no trainer is started; {resume_detail(check.resume, params)}")
        elif stage == "train":
            gpu = request.train_gpu[0] if request.train_gpu else "?"
            uuid = check.gpus.get(gpu).uuid if gpu in check.gpus else "?"
            source = check.resume
            argv = train_argv(commands, params, config, files.train_dir, resume_every=request.resume_every,
                              resume_keep=request.resume_keep, ckpt_path=source["path"] if source else None,
                              wandb_run_name=request.wandb_run_name) if config else ["<config failed>"]
            steps = params.epochs * config.batches_per_epoch if config else "?"
            lines += [f"Stage train: 1 GPU, GPU {gpu} ({uuid}), reserved under {layout.lock_dir}",
                      f"  {shell_line(argv, {'CUDA_VISIBLE_DEVICES': gpu})}",
                      f"  log {layout.log_dir}/scale_{params.run}_train_{stamp}.log; expected optimizer steps {steps}; "
                      f"checkpoints {', '.join(checkpoint_name(k) for k in params.milestones)}; resume checkpoints "
                      + (f"every {request.resume_every} epochs, newest {request.resume_keep} kept"
                         if request.resume_every else "off")]
            if source:
                lines.append(f"  Resume: {resume_detail(source, params)}")
                lines += [f"  Note: {note}" for note in source["notes"]]
                if source["kind"] == "auto":
                    lines.append(f"  The trainer's last.ckpt, later best checkpoints and incomplete files move to "
                                 f"{files.train_dir / 'superseded'}/attempt-<n>/; the manifest appends the resume")
        elif stage == "snapshot":
            lines.append("Stage snapshot: " + "; ".join(
                f"{files.train_dir / checkpoint_name(k)} -> {layout.outputs_root / 'models' / snapshot_name(params.run, k)}"
                for k in params.milestones))
        else:
            lines.append(f"Stage eval: {len(request.eval_gpus)} GPU(s), GPU {','.join(request.eval_gpus)} (waits "
                         "until idle and unreserved; warns, never refuses, when no other GPU stays free); one after "
                         "another:")
            try:
                chosen = selected_snapshots(params, request.eval_snapshots)
                jobs = eval_jobs(request.eval_params, chosen, request.milestone_heads)
            except ScalingError as exc:
                lines.append(f"  eval matrix refused: {exc}")
                continue
            lines.append(f"  evaluated snapshots: {snapshot_name(params.run, params.epochs)} (final)" +
                         "".join(f", {snapshot_name(params.run, k)}" for k in chosen) + "; EVAL_SNAPSHOTS="
                         f"{request.eval_snapshots}" + ("" if chosen else "; the other milestone snapshots stay "
                                                        "unevaluated"))
            lines.append(f"  job matrix ({len(jobs)} run_all invocations):")
            lines += [f"    {job.label}: {job.extra[1]}{' vs ' + job.extra[3] if '--compare-to' in job.extra else ''}; "
                      f"heads {job.heads}; tasks {job.tasks}" for job in jobs]
            lines += [f"  {shell_line(eval_argv(commands, params, job, request.eval_gpus, layout, request.eval_seeds))}"
                      for job in jobs]
            lines.append(f"  downstream seeds of every job (probes and fine-tunes): {seeds_text(request.eval_seeds)}")
            lines.append(f"  more seeds or milestone snapshots later (a repeat of this stage skips the jobs whose "
                         f"marker is done): {more_seeds_command(params)}")
            lines.append(f"  {snapshot_finetune_text(params, request.eval_seeds)}")
            lines.append(f"  {control_saving_text(request.eval_params, request.eval_seeds)}")
            matrix = random_init_matrix(request.eval_params)
            lines.append(f"  random-init fine-tune scope: RI_FINETUNE_TASKS of the record = {params.ri_finetune_tasks}; "
                         f"EVAL_RI_FINETUNE_TASKS = {request.eval_ri_finetune_tasks or 'not given (the record)'}")
            lines.append(f"  {random_init_matrix_text(matrix)}")
            if matrix["skipped_out_of_scope"]:
                lines.append(f"  Add the remaining random-init fine-tunes later, without a new RUN: "
                             f"{later_finetune_command(params, matrix, request.eval_seeds)}")
            lines.append("  After the last job the ledger summary lists "
                         f"{snapshot_name(params.run, params.epochs)} and its random-init control next to the other "
                         "summary models (added to summary_models of comparisons.yaml when that file exists)")
    completed = (check.resume or {}).get("completed_epochs") or 0
    lines += ["", eta_text(request.bench, params, config, completed)]
    if request.keep_free < KEEP_FREE_GPUS:
        lines.append(KEEP_FREE_WARNING)
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------
# Training checks
# ---------------------------------------------------------------------------------------------------------------

def attempt_csv_version(files: RunFiles) -> Optional[int]:
    """The first CSV log directory of the latest attempt, recorded in the manifest before its trainer started."""
    version = (read_json(files.manifest_json) or {}).get("csv_first_version")
    return version if isinstance(version, int) else None


def early_stop(train_dir: Path, params: Params) -> Optional[dict]:
    """The stop record of a run that converged before its planned EPOCHS (None: it ran to its planned end).

    ``core.convergence_stopping`` writes the record when its rule ends the run; that is a successful ending, with
    fewer epochs than the ceiling EPOCHS. A malformed record raises ValueError.
    """
    from core.stop_record import read_stop_record

    record = read_stop_record(train_dir)
    if record is None or record["reason"] != "convergence" or record["completed_epochs"] >= params.epochs:
        return None
    return record


def effective_params(params: Params, record: dict) -> Params:
    """``params`` with the epoch the run really ended at as its final epoch (for the snapshot and eval stages)."""
    final = record["completed_epochs"]
    return dataclasses.replace(params, epochs=final,
                               milestones=tuple(sorted({k for k in params.milestones if k < final} | {final})))


def reconcile_snapshots(text: str, planned: Params, realized: Params) -> tuple[str, list]:
    """``EVAL_SNAPSHOTS`` for a run that ended early: (selector valid for ``realized``, dropped planned epochs).

    Only epochs that were planned milestones and never came to exist are dropped; ``final`` and ``all`` need no change,
    and an epoch that was never a milestone stays in the list for ``selected_snapshots`` to refuse.
    """
    if (text or "final").strip().lower() in ("final", "all"):
        return text, []
    listed = _int_list(text, "EVAL_SNAPSHOTS")
    dropped = [k for k in listed if k in planned.milestones and k not in realized.milestones]
    if not dropped:
        return text, []
    return ",".join(str(k) for k in listed if k not in dropped) or "final", dropped


def training_problems(train_dir: Path, *, params: Params, config: ConfigInfo, worker_pid: Optional[int],
                      returncode: Optional[int], commands: Commands,
                      first_csv_version: Optional[int]) -> tuple[list, list]:
    """(problems, warnings) of a finished training process.

    The terminal validation and the last logged step must lie in the CSV logs of the attempt (``first_csv_version``
    onwards); a validation of an earlier attempt does not count.
    """
    from core import scale_pilot_summary as pilot

    problems, warnings = [], []
    try:
        stop = early_stop(train_dir, params)
    except ValueError as exc:
        problems.append(str(exc))
        stop = None
    if stop is not None:
        warnings.append(f"the stop rule ended the run after {stop['completed_epochs']} of {params.epochs} epochs "
                        f"({stop['reason']}); that counts as a finished training")
        params = effective_params(params, stop)
        if stop["global_step"] != params.epochs * config.batches_per_epoch:
            problems.append(f"convergence_stop.json records global_step {stop['global_step']}, expected "
                            f"{params.epochs * config.batches_per_epoch} ({params.epochs} epochs x "
                            f"{config.batches_per_epoch} batches)")
    if returncode is not None and returncode != 0:
        problems.append(f"trainer exited with code {returncode}" +
                        (f" (signal {-returncode})" if returncode < 0 else ""))
    process = read_json(train_dir / "process.json")
    if process is None:
        problems.append(f"{train_dir / 'process.json'} missing (the trainer never started)")
    elif worker_pid is not None and process.get("pid") != worker_pid:
        problems.append(f"process.json names pid {process.get('pid')}, the started trainer was {worker_pid}")
    for epoch in params.milestones:
        path = train_dir / checkpoint_name(epoch)
        if not path.is_file():
            problems.append(f"milestone checkpoint {path} missing")
            continue
        try:
            saved_epoch, step = commands.checkpoint_progress(path)
        except Exception as exc:  # noqa: BLE001 - an unreadable checkpoint fails the stage
            problems.append(f"{path} unreadable: {type(exc).__name__}: {exc}")
            continue
        if saved_epoch != epoch - 1:
            problems.append(f"{path.name} records zero-based epoch {saved_epoch}, expected {epoch - 1} "
                            f"(the checkpoint of {epoch} completed epochs)")
        planned = epoch * config.batches_per_epoch
        if step != planned:
            problems.append(f"{path.name} holds global_step {step}, planned {planned} ({epoch} epochs x "
                            f"{config.batches_per_epoch} batches)")
    summary = None
    if first_csv_version is None:
        problems.append("manifest.json holds no csv_first_version: the CSV rows of this attempt cannot be told from "
                        "those of an earlier one")
    else:
        try:
            summary = pilot.summarize_run(train_dir, expected=params.epochs * config.batches_per_epoch,
                                          batches_per_epoch=config.batches_per_epoch, first_version=first_csv_version)
        except (pilot.PilotSummaryError, OSError) as exc:
            problems.append(f"CSV metrics unreadable: {exc}")
    if summary is not None:
        if "NONFINITE" in summary["flags"]:
            problems.append(f"non-finite values in the CSV log: {summary['nonfinite']}")
        if "NO_VAL" in summary["flags"]:
            problems.append("no validation loss in the CSV log")
        if "NO_FINAL_VAL" in summary["flags"]:
            problems.append(f"the last validation row is at step {summary['last_val_step']}, before the last planned "
                            f"step {summary['expected_steps'] - 1}: the final epoch has no validation of this attempt")
        if "UNFINISHED" in summary["flags"]:
            problems.append(f"the CSV log ends at step {summary['last_logged_step']}, fewer than the "
                            f"{summary['expected_steps']} planned steps")
        warnings += [f"CSV log flag {flag}" for flag in summary["flags"] if flag in ("VAL_SPIKE", "TRAIN_SPIKE")]
    return problems, warnings


# ---------------------------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------------------------

def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def new_log(directory: Path, stem: str) -> Path:
    """``<directory>/<stem>_<time>.log``, with a counter when that name exists."""
    base = Path(directory) / f"{stem}_{_stamp()}"
    path, counter = base.with_suffix(".log"), 1
    while path.exists():
        counter += 1
        path = Path(f"{base}_{counter}.log")
    return path


def _raise_terminated(signum, frame):
    raise DriverTerminated()


@contextlib.contextmanager
def _signals_deferred():
    """Hold back SIGTERM and SIGINT until the block ends, then deliver the first one received.

    The handlers are replaced instead of the signals being blocked, because a child inherits a signal mask; an ignored
    signal stays ignored, for the child as well.
    """
    received = []
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    replaced = {sig: handler for sig, handler in previous.items() if callable(handler)}
    try:
        for sig in replaced:
            signal.signal(sig, lambda signum, frame: received.append(signum))
        yield
    finally:
        for sig, handler in replaced.items():
            signal.signal(sig, handler)
        if received:
            signal.raise_signal(received[0])


class Driver:
    """Runs the requested stages of one run in this process; children run in their own sessions."""

    def __init__(self, request: Request, commands: Commands, host: GpuHost, locks: GpuLocks, *,
                 poll: float = POLL_SECONDS, gpu_wait_poll: float = GPU_WAIT_POLL_SECONDS, out=print,
                 sleep=time.sleep):
        self.request, self.commands, self.host, self.locks = request, commands, host, locks
        self.sleep = sleep
        self.files = request.files
        self.params = request.params
        self.poll, self.gpu_wait_poll, self.out = poll, gpu_wait_poll, out
        self.owner: Optional[dict] = None
        self.held: list = []
        self.child: Optional[subprocess.Popen] = None
        self.record = read_json(self.files.run_json)
        self.warned = False     # the keep-free warning is printed once, not at every wait poll
        self.pinned: dict = {}  # stage -> (commit, dirty) recorded for the running stage
        self._lock_handle = None

    def say(self, message: str) -> None:
        self.out(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}")

    @property
    def config(self) -> ConfigInfo:
        return ConfigInfo(**self.record["config"])

    def _claim_driver(self) -> None:
        """Take the per-run driver lock (``flock`` on ``driver.lock``, held until this process ends), then record the
        owner. The kernel grants the lock to one process only, so two drivers can never both pass this point."""
        self.files.dir.mkdir(parents=True, exist_ok=True)
        handle = open(self.files.lock_path, "a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise ScalingError(f"another driver of run {self.params.run} holds {self.files.lock_path}; refusing to "
                               "start a second one") from exc
        self._lock_handle = handle
        previous = read_json(self.files.driver_json)
        verdict = check_process(None if (previous or {}).get("ended_utc") else previous)
        if verdict.kind not in ("gone", "reused", "exited"):
            self._unlock()
            raise ScalingError(f"another driver of run {self.params.run} is recorded ({verdict.kind}: "
                               f"{verdict.detail}); refusing to start a second one")
        self.owner = process_record(os.getpid())
        write_json_atomic(self.files.driver_json, self.owner)

    def _adopt_early_stop(self) -> None:
        """After a run that the stop rule ended before EPOCHS, the later stages use the epoch it ended at as final."""
        record = early_stop(self.files.train_dir, self.params)
        if record is None:
            return
        planned, requested = self.params, self.request.eval_snapshots
        self.params = self.request.params = effective_params(planned, record)
        self.say(f"the stop rule ended the run after {record['completed_epochs']} epochs: the final epoch of the "
                 "snapshot and eval stages is that one")
        self.request.eval_snapshots, dropped = reconcile_snapshots(requested, planned, self.params)
        if dropped:
            self.say(f"WARNING: EVAL_SNAPSHOTS={requested}: epoch(s) {', '.join(map(str, dropped))} do not exist "
                     f"because the run ended early; evaluating EVAL_SNAPSHOTS={self.request.eval_snapshots} and the "
                     f"final epoch {self.params.epochs}")

    def _pin_stage(self, stage: str) -> None:
        """Record the commit a snapshot/eval stage runs on; a later change is recorded and warned about, never refused.

        The stages import code in new processes (every eval job, every snapshot), so a merge or checkout in the
        source directory between two moments mixes commits under one result. The commit of the checkout is
        compared at the stage start and before every child process and snapshot, and so is whether the tree has
        uncommitted edits (not their content).
        """
        self.pinned = {}
        if stage not in PINNED_STAGES:
            return
        commit, dirty = self.commands.git_state()
        pin = self.files.pin(stage)
        if pin is None:
            pin = {"stage": stage, "git_commit": commit, "git_dirty": dirty, "pinned_utc": utc_now()}
            write_json_atomic(self.files.pin_path(stage), pin)
            self.say(f"stage {stage}: pinned to commit {code_text(commit, dirty)}")
        self.pinned = {stage: (pin["git_commit"], pin["git_dirty"])}
        self._check_pin()

    def _check_pin(self) -> None:
        """At the stage start and before a child process or snapshot: record and warn when the code changed."""
        for stage, pinned in list(self.pinned.items()):
            commit, dirty = self.commands.git_state()
            if (commit, dirty) == pinned:
                continue
            self.say(f"WARNING: the code changed since stage {stage} started: commit {code_text(*pinned)} -> "
                     f"{code_text(commit, dirty)}; the stage continues (recorded in {self.files.pin_path(stage)})")
            pin = self.files.pin(stage)
            write_json_atomic(self.files.pin_path(stage), {
                **pin, "git_commit": commit, "git_dirty": dirty,
                "repinned": [*pin.get("repinned", []), {
                    "from": pinned[0], "from_dirty": pinned[1], "to": commit, "to_dirty": dirty, "utc": utc_now()}]})
            self.pinned[stage] = (commit, dirty)

    def _unlock(self) -> None:
        if self._lock_handle is not None:
            self._lock_handle.close()
            self._lock_handle = None

    def _data_problems(self) -> list:
        """Why the data of a run bound to an inventory is not proven to match it; checked by this driver itself.

        A digest handed in by the caller is no proof: the driver runs ``verify_data`` against ``EXPECTED`` under
        the lock and hashes that file, as the preflight does, so a hand-run driver cannot skip the check.
        """
        record, request, params = self.record, self.request, self.params
        train_pending = "train" in request.stages and not self.files.done("train")
        if not record.get("data_inventory_sha256"):
            return []
        if request.expected is None:
            return data_binding_problems(record, None, False, params.run, train_pending=train_pending)
        code, tail = _run_check(self.commands.verify_data + ["--config-yaml-path", self.config.path, "--expected",
                                                             str(request.expected), "--seed", str(params.seed),
                                                             "--epochs", str(params.epochs)],
                                {"CUDA_VISIBLE_DEVICES": ""})
        if code != 0:
            return [f"verify_data of {request.expected} exited {code}: {tail}"]
        return data_binding_problems(record, sha256_file(Path(request.expected)), True, params.run,
                                     train_pending=train_pending)

    def run(self) -> int:
        if self.record is None or recorded_params(self.record) != self.params.fingerprint:
            self.say(f"ERROR: {self.files.run_json} is missing or holds another parameter set")
            return 2
        try:
            self._claim_driver()
        except ScalingError as exc:
            self.say(f"ERROR: {exc}")
            return 2
        self.record = read_json(self.files.run_json)        # re-read under the lock
        if self.record is None or recorded_params(self.record) != self.params.fingerprint:
            self.say(f"ERROR: {self.files.run_json} is missing or holds another parameter set")
            self._unlock()
            return 2
        previous = {signal.SIGTERM: signal.signal(signal.SIGTERM, _raise_terminated),
                    signal.SIGHUP: signal.signal(signal.SIGHUP, signal.SIG_IGN)}
        current = None
        try:
            self.files.set_state("verifying_data")         # bound to this driver's pid: no earlier state stands in
            problems = self._data_problems()               # inside the cleanup scope: SIGTERM, errors and failures end
            if problems:                                   # the run as recorded failures; checked under the lock
                reason = "; ".join(problems)
                self.files.set_state("failed", reason=reason)
                self.say(f"ERROR: {reason}")
                return 2
            self.files.set_state("starting")
            for stage in self.request.stages:
                if self.files.done(stage):
                    self.say(f"stage {stage}: done earlier, skipped ({self.files.marker_path(stage)})")
                    continue
                current = stage
                self.say(f"stage {stage}: start")
                if stage != "train":
                    self._adopt_early_stop()
                self._pin_stage(stage)
                problems, details = getattr(self, f"stage_{stage}")()
                if problems:
                    reason = "; ".join(problems)
                    self.files.mark(stage, "failed", reason, **details)
                    self.files.set_state("failed", stage=stage, reason=reason)
                    self.say(f"stage {stage}: FAILED: {reason}")
                    return 1
                self.files.mark(stage, "done", **details)
                self.say(f"stage {stage}: done")
            self.files.set_state("done")
            self.say(f"run {self.params.run}: every requested stage is done")
            return 0
        except NotStarted as exc:
            self.files.set_state("failed", stage=current, reason=f"not started: {exc}")
            self.say(f"stage {current}: NOT STARTED: {exc}")
            return 1
        except (DriverTerminated, KeyboardInterrupt) as signalled:
            reason = ("driver terminated by SIGTERM" if isinstance(signalled, DriverTerminated)
                      else "driver interrupted by SIGINT")
            self._terminate_child()
            if current:
                self.files.mark(current, "failed", reason)
            self.files.set_state("failed", stage=current, reason=reason)
            self.say(f"FAILED: {reason}")
            return 143 if isinstance(signalled, DriverTerminated) else 130
        except Exception as exc:  # noqa: BLE001 - every driver error ends as a recorded failure
            reason = f"{type(exc).__name__}: {exc}"
            self._terminate_child()
            if current:
                self.files.mark(current, "failed", reason)
            self.files.set_state("failed", stage=current, reason=reason)
            self.say(f"FAILED: {reason}")
            return 1
        finally:
            self._release()
            write_json_atomic(self.files.driver_json, {**self.owner, "ended_utc": utc_now()})
            self._unlock()
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    # -- GPUs ---------------------------------------------------------------------------------------------------

    def _reserve(self, indices: list, purpose: str, *, wait: bool) -> list:
        def select():
            problems, found = gpu_problems(self.host, self.locks, indices, keep_free=self.request.keep_free,
                                           warn=not self.warned)
            self.warned = True
            return problems, ([] if problems else [found[index] for index in indices])

        while True:
            try:
                chosen = self.locks.acquire(select, run=self.params.run, purpose=purpose, owner=self.owner)
            except ScalingError as exc:
                if not wait:
                    raise
                self.files.set_state("waiting_for_gpus", gpus=indices, reason=str(exc))
                self.say(f"waiting for GPU(s) {','.join(indices)}: {exc}")
                self.sleep(self.gpu_wait_poll)
                continue
            self.held += [gpu.uuid for gpu in chosen]
            self.say(f"reserved GPU(s) {', '.join(f'{g.index} ({g.uuid})' for g in chosen)} for {purpose}")
            return chosen

    def _release(self) -> None:
        if self.held and self.owner:
            self.locks.release(self.held, self.owner)
            self.say(f"released GPU reservation(s) {', '.join(self.held)}")
        self.held = []

    # -- children -----------------------------------------------------------------------------------------------

    def _start(self, argv: list, env: dict, log: Path, label: str, gpus: list,
               model: Optional[str] = None) -> subprocess.Popen:
        self._check_pin()
        log.parent.mkdir(parents=True, exist_ok=True)
        # a signal inside this block would leave a running child that self.child or active.json does not name
        with open(log, "x") as handle, _signals_deferred():
            self.child = subprocess.Popen(argv, stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                          cwd=REPO_ROOT, env={**os.environ, **env}, start_new_session=True)
            record = {**process_record(self.child.pid), "label": label, "log": str(log), "model": model,
                      "gpus": [{"index": g.index, "uuid": g.uuid} for g in gpus]}
            write_json_atomic(self.files.active_json, record)
        self.say(f"started {label}: pid {self.child.pid}, log {log}")
        return self.child

    def _wait(self, process: subprocess.Popen) -> int:
        while True:
            try:
                code = process.wait(timeout=self.poll)
            except subprocess.TimeoutExpired:
                continue
            self.child = None
            return code

    def _terminate_child(self, grace: float = 60.0) -> None:
        """Stop and reap the trainer this driver started, whatever active.json holds.

        The Popen handle is the proof of ownership: an unreaped child keeps its pid, and ``start_new_session`` makes
        it the leader of its own process group. A missing or unreadable active.json must not leave it running.
        """
        process = self.child
        if process is None or process.poll() is not None:
            return
        self._signal_group(process, signal.SIGTERM)
        deadline = time.monotonic() + grace
        while process.poll() is None and time.monotonic() < deadline:
            time.sleep(1.0)
        if process.poll() is None:
            self._signal_group(process, signal.SIGKILL)
            process.wait()

    @staticmethod
    def _signal_group(process: subprocess.Popen, sig: int) -> None:
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:                          # the group ended between the check and the signal
            pass

    # -- stages -------------------------------------------------------------------------------------------------

    @contextlib.contextmanager
    def _undo_unstarted_train(self):
        """From the creation of ``train/`` until the trainer exists: an error or a signal leaves no trace of an attempt.

        Only a first attempt is undone: files that existed before it, and everything once a trainer exists, stay.
        """
        files, untouched = self.files, not train_interrupted(self.files)
        try:
            yield
        except BaseException:                               # signals and KeyboardInterrupt too; always raised again
            if untouched and self.child is None:
                with _signals_deferred():
                    try:
                        if files.train_dir.exists():
                            files.train_dir.rmdir()         # refuses a directory with content
                        files.manifest_json.unlink(missing_ok=True)
                    except OSError as exc:
                        self.say(f"WARNING: the files of the attempt that started no trainer stay: {exc}")
            raise

    def stage_train(self) -> tuple[list, dict]:
        params, files, config = self.params, self.files, self.config
        source = self.request.resume_source
        if files.train_dir.exists() and source is None:
            return [f"{files.train_dir} exists before the train stage started"], {}
        if source is not None and sha256_file(Path(source["path"])) != source["sha256"]:
            return [f"{source['path']} changed after the preflight (sha256 differs); nothing was started"], {}
        busy = train_dir_busy(files)
        if busy:
            return busy + ["nothing was started"], {}
        # the preflight plan may be old: another attempt can have written newer checkpoints since; resolve it again
        # here, under the driver lock and before any write, and refuse a start from a plan that no longer holds
        fresh, problems = plan_resume(self.request, config, self.commands)
        if problems:
            return problems + ["nothing was started"], {}
        if _plan_identity(fresh) != _plan_identity(source):
            return [f"the resume plan changed after the preflight (planned {_plan_text(source)}, now "
                    f"{_plan_text(fresh)}); nothing was started; run the command again"], {}
        commit, dirty = self.commands.git_state()           # the commit of this attempt, not only of the creation
        created = (self.record["git_commit"], self.record["git_dirty"])
        if (commit, dirty) != created:
            self.say(f"WARNING: this attempt runs commit {code_text(commit, dirty)}; the run was created on "
                     f"{code_text(*created)}")
        if source is not None and source["kind"] == "complete":
            problems, warnings = training_problems(files.train_dir, params=params, config=config, worker_pid=None,
                                                   returncode=None, commands=self.commands,
                                                   first_csv_version=attempt_csv_version(files))
            self.say(f"the terminal checkpoint {source['path']} exists: completing the train stage without a trainer")
            return problems, {"returncode": None, "completed_from_disk": source["path"], "warnings": warnings}
        try:
            gpu, = self._reserve(self.request.train_gpu, "train", wait=False)
        except ScalingError as exc:
            raise NotStarted(str(exc)) from exc
        previous = read_json(files.manifest_json) or {}
        resumes = list(previous.get("resumes", []))
        superseded = []
        if files.train_dir.exists():
            superseded = set_aside(files.train_dir, source["completed_epochs"], len(resumes) + 1)
            for path in superseded:
                self.say(f"superseded: {path}")
        argv = train_argv(self.commands, params, config, files.train_dir, resume_every=self.request.resume_every,
                          resume_keep=self.request.resume_keep, ckpt_path=source["path"] if source else None,
                          wandb_run_name=self.request.wandb_run_name)
        env = {"CUDA_VISIBLE_DEVICES": gpu.index}
        log = new_log(self.request.layout.log_dir, f"scale_{params.run}_train")
        with self._undo_unstarted_train():
            files.train_dir.mkdir(parents=True, exist_ok=source is not None)
            if source is not None:
                resumes.append({**{key: source[key] for key in ("kind", "path", "sha256", "completed_epochs",
                                                                "global_step", "rng_state", "forced")},
                                "superseded": superseded, "previous_log": previous.get("log_path"),
                                "git_commit": commit, "git_dirty": dirty,
                                "previous_worker": previous.get("worker"), "resumed_utc": utc_now()})
                self.say(f"resuming from {source['path']} ({source['completed_epochs']} completed epochs, step "
                         f"{source['global_step']})")
            files.mark("train", "running", resumed_from=source["path"] if source else None)
            from core import scale_pilot_summary as pilot
            first_csv_version = pilot.next_version(files.train_dir)     # the CSV log directory this start creates
            manifest = {"run": params.run, "command": argv, "command_line": shell_line(argv, env),
                        "config": config.__dict__, "git_commit": commit, "git_dirty": dirty,
                        "run_git_commit": self.record["git_commit"], "run_git_dirty": self.record["git_dirty"],
                        "seed": params.seed, "lr": lr_text(params.lr),
                        "epochs": params.epochs, "milestones": list(params.milestones),
                        "expected_steps": params.epochs * config.batches_per_epoch,
                        "start_step": source["global_step"] if source else 0,
                        "csv_first_version": first_csv_version,
                        "resume_every": self.request.resume_every, "resume_keep": self.request.resume_keep,
                        "wandb_run_name": self.request.wandb_run_name,
                        "source_checkpoint": previous.get("source_checkpoint") or (
                            {key: source[key] for key in ("path", "sha256", "completed_epochs", "global_step")}
                            if source and source["kind"] == "checkpoint" else None),
                        "resumes": resumes,
                        "gpu_index": gpu.index, "gpu_uuid": gpu.uuid, "output_dir": str(files.train_dir),
                        "log_path": str(log), "worker": None, "driver": self.owner, "start_utc": utc_now()}
            # the attempt binding (csv_first_version) is written before the trainer starts: a driver that dies right
            # after the start leaves a manifest that already names the CSV log directory of this attempt, so no later
            # start can take the validation of an earlier attempt for it; a failed write starts no trainer
            write_json_atomic(files.manifest_json, manifest)
            process = self._start(argv, env, log, "train", [gpu])
        write_json_atomic(files.manifest_json, {**manifest, "worker": read_json(files.active_json)})
        files.set_state("training", pid=process.pid, log=str(log), gpu=gpu.index)
        code = self._wait(process)
        self._release()
        self.say(f"trainer exited with code {code}")
        problems, warnings = training_problems(files.train_dir, params=params, config=config, worker_pid=process.pid,
                                               returncode=code, commands=self.commands,
                                               first_csv_version=first_csv_version)
        for warning in warnings:
            self.say(f"warning: {warning}")
        details = {"returncode": code, "log": str(log), "warnings": warnings}
        if not problems:
            stop = early_stop(files.train_dir, params)
            if stop is not None:
                details.update(stop_reason=stop["reason"], stopped_after_epochs=stop["completed_epochs"],
                               stopped_at_step=stop["global_step"])
        return problems, details

    def stage_snapshot(self) -> tuple[list, dict]:
        params, config = self.params, self.config
        models = self.request.layout.outputs_root / "models"
        problems, names = [], {}
        self.files.set_state("snapshot")
        for epoch in params.milestones:
            ckpt = self.files.train_dir / checkpoint_name(epoch)
            name = snapshot_name(params.run, epoch)
            if not ckpt.is_file():
                problems.append(f"{ckpt} missing")
                break
            saved_epoch, step = self.commands.checkpoint_progress(ckpt)
            if saved_epoch != epoch - 1:
                problems.append(f"{ckpt.name} records zero-based epoch {saved_epoch}, expected {epoch - 1}")
                break
            if step != epoch * config.batches_per_epoch:
                problems.append(f"{ckpt.name} holds global_step {step}, planned {epoch * config.batches_per_epoch}")
                break
            sha = sha256_file(ckpt)
            card = read_json(models / name / "card.json")
            if card is not None:
                if card.get("sha256") != sha:
                    problems.append(f"snapshot {name} exists with sha256 {card.get('sha256')}, but {ckpt} is {sha}; "
                                    "refusing changed content under one name")
                    break
                self.say(f"snapshot {name}: exists with the same sha256, kept")
            elif (models / name).exists():
                problems.append(f"{models / name} exists without card.json; inspect it by hand")
                break
            else:
                self._check_pin()
                destination = self.commands.snapshot(ckpt, name, root=self.request.layout.outputs_root,
                                                     config_path=REPO_ROOT / config.path,
                                                     notes=f"scaling run {params.run}, epoch {epoch}")
                card = read_json(Path(destination) / "card.json")
                if card is None or card.get("sha256") != sha:
                    problems.append(f"snapshot {destination} does not record sha256 {sha}")
                    break
                self.say(f"snapshot {name}: created ({destination})")
            counts = card.get("param_counts")
            expected = EXPECTED_PARAMETERS[params.size]["downstream_encoder"]
            if counts is not None and counts.get("downstream_encoder") != expected:
                problems.append(f"snapshot {name} counts {counts.get('downstream_encoder')} encoder parameters, "
                                f"expected {expected}")
                break
            names[name] = sha
        return problems, {"snapshots": names}

    def stage_eval(self) -> tuple[list, dict]:
        params, layout = self.params, self.request.layout
        if not os.environ.get("MIND_RESULTS_ROOT"):
            return ["MIND_RESULTS_ROOT is not set; the eval stage writes the results ledger"], {}
        try:
            chosen = selected_snapshots(params, self.request.eval_snapshots)
            jobs = eval_jobs(self.request.eval_params, chosen, self.request.milestone_heads)
        except ScalingError as exc:
            return [str(exc)], {}
        matrix = random_init_matrix(self.request.eval_params)
        self.say(f"random-init fine-tune scope: recorded RI_FINETUNE_TASKS={params.ri_finetune_tasks}, "
                 f"EVAL_RI_FINETUNE_TASKS={self.request.eval_ri_finetune_tasks or 'not given'}")
        self.say(random_init_matrix_text(matrix))
        self.say(f"downstream seeds: {seeds_text(self.request.eval_seeds)}")
        evaluated = [snapshot_name(params.run, params.epochs)] + [snapshot_name(params.run, k) for k in chosen]
        final = evaluated[0]
        from downstream import ledger_report

        added = ledger_report.add_summary_models(None, [final, f"{final}.random_init"])
        if added:
            self.say(f"summary_models of comparisons.yaml: added {', '.join(added)}")
        # the control's fine-tunes this evaluation leaves out are a planned absence, not a missing result
        try:
            scope_changed = ledger_report.declare_planned_scope(None, f"{final}.random_init", "finetune",
                                                                matrix["skipped_out_of_scope"],
                                                                "random_init_finetune_not_scheduled")
        except ValueError as exc:
            return [f"planned_scope.yaml: {exc}"], {}
        if scope_changed:
            self.say(f"planned_scope.yaml: {final}.random_init fine-tune planned out of scope for "
                     f"{', '.join(matrix['skipped_out_of_scope']) or 'no task'}")
        details = {"evaluated_snapshots": evaluated, "eval_snapshots": self.request.eval_snapshots,
                   "eval_seeds": list(self.request.eval_seeds or RUN_ALL_SEEDS),
                   "eval_seeds_source": "EVAL_SEEDS" if self.request.eval_seeds else "run_all default",
                   "random_init_matrix": matrix, "summary_models_added": added, "planned_scope_changed": scope_changed,
                   "recorded_ri_finetune_tasks": params.ri_finetune_tasks,
                   "eval_ri_finetune_tasks": self.request.eval_ri_finetune_tasks}
        gpus = self._reserve(self.request.eval_gpus, "eval", wait=True)
        indices = [gpu.index for gpu in gpus]
        finished = {}
        used_seeds = list(self.request.eval_seeds or RUN_ALL_SEEDS)
        job_seeds = details["job_seeds"] = {}       # seeds each job ran with (None: a marker that did not record them)
        for job in jobs:
            label = job.label
            marker = f"eval_{label}"
            if self.files.done(marker):
                done = self.files.marker(marker) or {}
                job_seeds[label] = done.get("seeds")
                if job_seeds[label] is not None and job_seeds[label] != used_seeds:
                    self.say(f"warning: eval {label}: done earlier with seeds {job_seeds[label]}, skipped; the "
                             f"requested seeds {used_seeds} are not added to it (make ds-run adds seeds)")
                else:
                    self.say(f"eval {label}: done earlier, skipped")
                finished[label] = done.get("log")
                continue
            argv = eval_argv(self.commands, params, job, indices, layout, self.request.eval_seeds)
            log = new_log(layout.log_dir, f"scale_{params.run}_eval_{label}")
            process = self._start(argv, {"CUDA_VISIBLE_DEVICES": ""}, log, f"eval {label}", gpus, model=label)
            self.files.set_state("eval", model=label, pid=process.pid, log=str(log), gpus=indices)
            code = self._wait(process)
            if code != 0:
                self.files.mark(marker, "failed", f"run_all exited with code {code}", log=str(log))
                self._release()
                return [f"downstream.run_all for {label} exited with code {code}; its summary and the list of "
                        f"missing jobs are in {log}"], {**details, "finished": finished}
            self.files.mark(marker, "done", log=str(log), seeds=used_seeds)
            job_seeds[label] = used_seeds
            finished[label] = str(log)
        self._release()
        self.say(f"evaluated snapshots: {', '.join(evaluated)}")
        self.say(random_init_matrix_text(matrix))
        if matrix["skipped_out_of_scope"]:
            self.say("remaining random-init fine-tunes, without a new RUN: "
                     f"{later_finetune_command(params, matrix, self.request.eval_seeds)}")
        return [], {**details, "finished": finished}


def set_aside(train_dir: Path, completed_epochs: int, attempt: int) -> list:
    """Move what an interrupted attempt wrote after the resume point to ``superseded/attempt-<n>/``; nothing is deleted.

    A name that already exists in the archive (the same attempt number again) gets a ``.dup<k>`` suffix; no archived
    file is overwritten.

    Moved: ``last.ckpt``, best checkpoints of epochs at or after the resume point, incomplete ``.partial`` files and
    resume checkpoints without their ready marker (or markers without their checkpoint). Milestones, ready resume
    checkpoints, the CSV logs and earlier best checkpoints stay.
    """
    import re

    from core.resume_checkpoint import RESUME_PREFIX

    target = Path(train_dir) / "superseded" / f"attempt-{attempt}"
    moved = []
    for path in sorted(Path(train_dir).iterdir()):
        if not path.is_file():
            continue
        name = path.name
        best = re.match(r"best-checkpoint-epoch=(\d+)-", name)
        if name.startswith(RESUME_PREFIX) and name.endswith(".ckpt"):
            stale = not path.with_name(name[:-len(".ckpt")] + ".ready.json").is_file()
        elif name.startswith(RESUME_PREFIX) and name.endswith(".ready.json"):
            stale = not path.with_name(name[:-len(".ready.json")] + ".ckpt").is_file()
        else:
            stale = (name == "last.ckpt" or name.endswith(".partial")
                     or (best is not None and int(best.group(1)) >= completed_epochs))
        if stale:
            target.mkdir(parents=True, exist_ok=True)
            destination = target / name
            copy = 1
            while destination.exists():     # the same attempt number again (an interrupted earlier move): keep both
                destination = target / f"{name}.dup{copy}"
                copy += 1
            os.replace(path, destination)
            moved.append(str(destination))
    return moved


# ---------------------------------------------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------------------------------------------

def create_run(request: Request, check: Preflight) -> None:
    files = request.files
    if files.run_json.is_file():
        return
    files.dir.mkdir(parents=True, exist_ok=False)
    source = check.resume if check.resume and check.resume["kind"] == "checkpoint" else None
    write_json_atomic(files.run_json, run_record(request.params, check.config, check.commit, check.dirty, source,
                                                  check.data_sha256))


def driver_argv(commands: Commands, request: Request) -> list:
    params, layout = request.params, request.layout
    argv = commands.driver + ["drive", "--size", params.size, "--seed", str(params.seed), "--lr", lr_text(params.lr),
                              "--epochs", str(params.epochs), "--milestones", ",".join(map(str, params.milestones)),
                              "--eval-tasks", params.eval_tasks, "--heads", params.heads, "--run", params.run,
                              "--ri-finetune-tasks", params.ri_finetune_tasks,
                              "--stages", ",".join(request.stages), "--outputs-root", str(layout.outputs_root),
                              "--log-dir", str(layout.log_dir), "--lock-dir", str(layout.lock_dir),
                              "--nvidia-smi", request.nvidia_smi]
    argv += ["--train-gpu", request.train_gpu[0]] if request.train_gpu else []
    argv += ["--eval-gpus", ",".join(request.eval_gpus)] if request.eval_gpus else []
    argv += ["--resume", request.resume, "--resume-every", str(request.resume_every), "--resume-keep",
             str(request.resume_keep), "--keep-free", str(request.keep_free), "--eval-snapshots",
             request.eval_snapshots]
    argv += ["--milestone-heads", request.milestone_heads] if request.milestone_heads else []
    argv += ["--eval-seeds", ",".join(map(str, request.eval_seeds))] if request.eval_seeds else []
    argv += (["--eval-ri-finetune-tasks", request.eval_ri_finetune_tasks]
             if request.eval_ri_finetune_tasks is not None else [])
    argv += ["--wandb-run-name", request.wandb_run_name] if request.wandb_run_name else []
    argv += ["--ckpt", params.ckpt] if params.ckpt else []
    argv += ["--force"] if request.force else []
    argv += ["--resume-source", json.dumps(request.resume_source, sort_keys=True)] if request.resume_source else []
    argv += ["--expected", str(Path(request.expected).resolve())] if request.expected is not None else []
    return argv + (["--pilot"] if params.pilot else [])


def spawn_driver(argv: list, log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "x") as handle:
        process = subprocess.Popen(argv, stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   cwd=REPO_ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                                   start_new_session=True)
    return process.pid


def driver_liveness(files: RunFiles, pid: int) -> Verdict:
    """Whether the process ``pid`` that was spawned as the driver is still that driver. When ``driver.json`` records
    this pid (and no end) the full recorded identity decides, so a pid that another process has taken over is
    ``reused`` or ``mismatch``; before the driver has written its record only the pid and its zombie state can be
    checked."""
    record = read_json(files.driver_json)
    if record and record.get("pid") == pid and not record.get("ended_utc"):
        return check_process(record)
    info = read_proc(pid)
    if info is None:
        return Verdict("gone", f"no process {pid} in the process table")
    if info.state == "Z":
        return Verdict("exited", f"pid {pid} has exited and is not yet reaped", info)
    return Verdict("alive", f"pid {pid} state {info.state}", info)


def wait_ready(files: RunFiles, pid: int, *, timeout: float, poll: float = 1.0) -> dict:
    """The driver's first state beyond ``verifying_data`` and ``starting`` (or its failure), or {} when the timeout
    passes first. Only a state written by this driver counts: the state of an earlier driver never does. A driver
    that is gone while its state is not terminal is a failure, whichever phase the state names, and so is a pid that
    belongs to another process than the recorded driver. When the recorded process cannot be looked at from this
    host the result is ``{"state": "unverified", ...}``: liveness is neither confirmed nor refuted."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = read_json(files.state_json) or {}
        bound = state.get("driver_pid") == pid
        beyond_start = bound and state.get("state") not in (None, "starting", "verifying_data")
        if beyond_start and state.get("state") in ("done", "failed"):
            return state                                       # a terminal state it wrote is its own outcome
        verdict = driver_liveness(files, pid)
        if verdict.kind == "no_view":
            return {"state": "unverified", "reason": verdict.detail}
        if verdict.kind == "alive":
            if beyond_start:
                return state
            time.sleep(poll)
            continue
        state = read_json(files.state_json) or {}              # the final state may have been written just now
        if state.get("driver_pid") == pid and state.get("state") in ("done", "failed"):
            return state
        foreign = (f"the process {pid} is not the recorded driver ({verdict.detail})"
                   if verdict.kind in ("reused", "mismatch") else None)
        if state.get("driver_pid") == pid:                     # dead driver whose state stayed at a non-terminal phase
            return {"state": "failed", "reason": (foreign or "the driver exited") + f" while the run state was "
                                                 f"{state.get('state')!r}, before it finished"
                                                 + ("" if state.get("state") in ("starting", "verifying_data") else
                                                    "; a training process it started is not checked here, see "
                                                    "`make scale-status`")}
        return {"state": "failed", "reason": foreign or "the driver exited before it recorded a state"}
    return {}


def launch(request: Request, check: Preflight, commands: Commands, *, spawn=spawn_driver,
           ready_timeout: float = READY_TIMEOUT_SECONDS) -> int:
    files, params = request.files, request.params
    create_run(request, check)
    request.resume_source = check.resume
    log = new_log(request.layout.log_dir, f"scale_{params.run}")
    pid = spawn(driver_argv(commands, request), log)
    print(f"Run {params.run}: driver pid {pid}, log {log}", flush=True)
    state = wait_ready(files, pid, timeout=ready_timeout)
    if not state:
        phase = read_json(files.state_json) or {}
        if phase.get("driver_pid") == pid and phase.get("state") == "verifying_data":
            print(f"The driver is still verifying the data inventory after {ready_timeout:.0f} s (no time limit): the "
                  f"data is not verified yet and no stage has started. It keeps running; follow "
                  f"`make scale-status RUN={params.run}` and {log}")
        else:
            print(f"The driver has not reported a stage within {ready_timeout:.0f} s; check "
                  f"`make scale-status RUN={params.run}` and {log}")
        return 0
    if state.get("state") == "failed":
        print(f"FAILED: {state.get('reason')} (log {log})")
        return 1
    if state.get("state") == "unverified":
        print(f"UNVERIFIED: {state.get('reason')}; the driver is not confirmed running. Check "
              f"`make scale-status RUN={params.run}` and {log}")
        return 0
    detail = ", ".join(f"{k} {v}" for k, v in state.items() if k not in ("updated_utc", "driver_pid"))
    print(f"Running: {detail}\nRun directory: {files.dir}\nFollow: make scale-status RUN={params.run}")
    return 0


# ---------------------------------------------------------------------------------------------------------------
# Status and stop
# ---------------------------------------------------------------------------------------------------------------

def csv_progress(train_dir: Path) -> dict:
    """Last epoch, step and validation loss in the CSV logs of a training output directory."""
    files = sorted((train_dir / "csv_logs").glob("version_*/metrics.csv"),
                   key=lambda path: int(path.parent.name.rsplit("_", 1)[-1]))
    progress = {"step": None, "epoch": None, "val_loss": None}
    for path in files:
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                if (row.get("step") or "").strip():
                    progress["step"] = int(float(row["step"]))
                if (row.get("epoch") or "").strip():
                    progress["epoch"] = int(float(row["epoch"]))
                for column in ("val_total_loss", "val_total_loss_epoch"):
                    if (row.get(column) or "").strip():
                        progress["val_loss"] = float(row[column])
    return progress


def _log_stat(path: Path) -> Optional[tuple]:
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


def status_text(layout: Layout, run: str, host: GpuHost, *, interval: float = 5.0,
                bench: Optional[Path] = None, sleep=time.sleep) -> tuple[str, str]:
    """(report, verdict); the verdict is one of ``STATUS_VERDICTS``."""
    files = RunFiles(layout.find_run(run))
    record = read_json(files.run_json)
    state = read_json(files.state_json) or {"state": "unknown"}
    driver_record = read_json(files.driver_json) or {}
    driver = (Verdict("gone", f"ended at {driver_record['ended_utc']}") if driver_record.get("ended_utc")
              else check_process(driver_record or None))
    # a live driver owns the run: a state it did not write (it may not have written one yet) is an earlier driver's
    foreign = driver.kind == "alive" and state.get("driver_pid") != driver_record.get("pid")
    lines = [f"Run {run}: {files.dir}", f"Parameters: {json.dumps(record['params'], sort_keys=True)}",
             f"State: {state.get('state')}" + (f" ({state.get('reason')})" if state.get("reason") else "")
             + f", updated {state.get('updated_utc')}"
             + ("; this is the record of an earlier driver, the live driver has not recorded a state yet"
                if foreign else "")]
    for stage in STAGES:
        marker = files.marker(stage)
        lines.append(f"  {stage:8s} {marker['status'] if marker else '-'}"
                     + (f": {marker['reason']}" if marker and marker.get("reason") else ""))
    active_record = read_json(files.active_json)
    active = check_process(active_record)
    lines.append(f"Driver: {driver.kind} ({driver.detail})")
    lines.append(f"Active process ({(active_record or {}).get('label', '-')}): {active.kind} ({active.detail})")
    verdict = None
    if "no_view" in (driver.kind, active.kind):
        verdict = "UNVERIFIED"  # main-ready: allow status verdict required by the process-verification rules
        lines.append("No host-level view of the recorded processes: liveness is not verified.")
    elif active.kind == "alive":
        members = group_members(active_record["pgid"])
        states = ", ".join(f"{m.pid}:{m.state}" for m in members)
        lines.append(f"Process group {active_record['pgid']}: {states}" +
                     (" (D = uninterruptible I/O wait, still alive)" if any(m.state == "D" for m in members) else ""))
        try:
            apps = host.compute_apps()
            pids = {m.pid for m in members}
            on_gpu = [(uuid, pid) for uuid, pid in apps if pid in pids]
            expected = {g["uuid"] for g in active_record.get("gpus", [])}
            wrong = [(uuid, pid) for uuid, pid in on_gpu if uuid not in expected]
            lines.append("GPU: " + (", ".join(f"pid {pid} on {uuid}" for uuid, pid in on_gpu) or
                                    "no compute process of this group on any GPU") +
                         (f"; NOT the reserved GPU: {wrong}" if wrong else ""))
        except HostError as exc:
            lines.append(f"GPU: not checked ({exc})")
        watched = [Path(active_record["log"])] + sorted(files.train_dir.glob("csv_logs/version_*/metrics.csv"))
        if active_record.get("model"):
            watched += sorted(Path(active_record["log"]).parent.glob(f"ds_run_{active_record['model']}_*/*.log"))
        before = [_log_stat(path) for path in watched]
        sleep(interval)
        after = [_log_stat(path) for path in watched]
        advanced = any(a is not None and a != b for a, b in zip(after, before))
        lines.append(f"Log progress over {interval:g} s: {'advanced' if advanced else 'none'} ({len(watched)} "
                     f"file(s), first {watched[0]})" + ("" if advanced else "; the process is alive, not stopped; "
                                                        "check again with a longer INTERVAL"))
        verdict = "RUNNING" if advanced else "ALIVE_NO_PROGRESS"
    if files.train_dir.is_dir() and (files.train_dir / "csv_logs").is_dir():
        manifest = read_json(files.manifest_json) or {}
        progress = csv_progress(files.train_dir)
        planned = manifest.get("expected_steps")
        lines.append(f"Training: epoch {progress['epoch']}, step {progress['step']}"
                     + (f" of {planned}" if planned else "") + f", last validation loss {progress['val_loss']}")
        if planned and progress["step"] and not files.done("train") and verdict in ("RUNNING", "ALIVE_NO_PROGRESS"):
            lines.append(remaining_text(progress["step"], planned, manifest.get("start_utc"), bench,
                                        record["params"]["epochs"], record["config"]["batches_per_epoch"],
                                        start_step=manifest.get("start_step") or 0))
    lines += lineage_lines(files, record)
    if verdict is None:
        if foreign:
            verdict = "DRIVER_ALIVE"
        elif state.get("state") == "done":
            verdict = "FINISHED"
        elif state.get("state") == "failed":
            verdict = "FAILED"
        elif driver.kind == "alive":
            verdict = "DRIVER_ALIVE"
            lines.append("The driver is alive and has no child process: it is in the in-process phase named by the "
                         "state above (for example verifying_data, snapshot or waiting_for_gpus).")
        else:
            verdict = "NOT_RUNNING"
            if driver.kind != "alive":
                lines.append("The driver is not running and the run did not record an end state: it was killed "
                             "or the host restarted; the last recorded state is above.")
    lines.append(f"Verdict: {verdict}")
    return "\n".join(lines), verdict


def lineage_lines(files: RunFiles, record: dict) -> list:
    """Where the run came from and where a resume of its train stage would start."""
    from core.resume_checkpoint import boundary_candidates

    lines = []
    source = record.get("source_checkpoint")
    if source:
        lines.append(f"Source checkpoint (CKPT): {source['path']} (sha256 {source['sha256'][:16]}..., "
                     f"{source['completed_epochs']} completed epochs" +
                     (f", forced {', '.join(source['forced'])}" if source.get("forced") else "") + ")")
    for number, entry in enumerate((read_json(files.manifest_json) or {}).get("resumes", []), start=1):
        lines.append(f"Resume {number} ({entry['kind']}, {entry['resumed_utc']}): from {entry['path']} "
                     f"(sha256 {entry['sha256'][:16]}..., {entry['completed_epochs']} completed epochs, step "
                     f"{entry['global_step']}, random state {'restored' if entry['rng_state'] else 'not recorded'}"
                     f"{', ' + str(len(entry['superseded'])) + ' file(s) superseded' if entry['superseded'] else ''})")
    if files.train_dir.is_dir() and not files.done("train"):
        points = boundary_candidates(files.train_dir)
        lines.append("Resume points (newest first): " + (", ".join(
            f"{Path(item['path']).name} ({item['completed_epochs']} epochs)" for item in points[:3]) or "none") +
            ("; a re-run with the same parameters (RESUME=auto) continues from the first one after checking it"
             if points and train_interrupted(files) else ""))
    return lines


def remaining_text(step: int, planned: int, start_utc: Optional[str], bench: Optional[Path], epochs: int,
                   batches: int, start_step: int = 0) -> str:
    fraction = min(1.0, step / planned)
    parts = [f"{100 * fraction:.1f}% of the planned steps"]
    if start_utc and step > start_step:
        elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(start_utc)).total_seconds()
        rate = (step - start_step) / elapsed if elapsed > 0 else 0
        if rate > 0:
            parts.append(f"remaining at the observed rate {(planned - step) / rate / 3600:.1f} h")
    if bench is not None:
        from core import scale_eta

        try:
            estimate = scale_eta.estimate_run(scale_eta.load_report(bench), epochs=epochs, batches_per_epoch=batches)
            central = estimate["bands"]["central"]["run_hours"]
            parts.append(f"remaining by core.scale_eta (central) {central * (1 - fraction):.1f} h")
        except (scale_eta.EtaError, OSError, ValueError) as exc:
            parts.append(f"core.scale_eta unavailable ({exc})")
    return "ETA: " + "; ".join(parts)


def stop_run(layout: Layout, run: str, host: GpuHost, *, timeout: float = STOP_TIMEOUT_SECONDS,
             poll: float = 2.0, out=print, plan: bool = False) -> int:
    """TERM the verified active process group and the driver, then KILL what is still verified after ``timeout``.

    ``plan``: the same read-only verification, then name the groups that would be signalled and signal nothing."""
    files = RunFiles(layout.find_run(run))
    targets = []
    for label, record in (("active process", read_json(files.active_json)), ("driver", read_json(files.driver_json))):
        if not record:
            continue
        if record.get("ended_utc"):
            out(f"{label}: ended at {record['ended_utc']}")
            continue
        verdict = check_process(record)
        if verdict.kind in ("gone", "reused", "exited"):
            out(f"{label}: not running ({verdict.kind}: {verdict.detail})")
            continue
        if verdict.kind != "alive":
            out(f"REFUSED: {label} cannot be verified ({verdict.kind}: {verdict.detail}); nothing was signalled")
            return 2
        if record["uid"] != os.getuid():
            out(f"REFUSED: {label} pid {record['pid']} belongs to uid {record['uid']}, not to this user")
            return 2
        if record["pgid"] != record["pid"]:
            out(f"REFUSED: {label} pid {record['pid']} does not lead its process group {record['pgid']}")
            return 2
        targets.append((label, record))
    if not targets:
        out(f"Run {run}: nothing to stop (verified).")
        return 0
    if plan:
        for label, record in targets:
            out(f"PLAN: would send SIGTERM to {label} process group {record['pgid']} (pid {record['pid']}), then "
                f"SIGKILL if still running after {timeout:g} s; nothing was signalled")
        return 0
    for label, record in targets:
        if check_process(record).kind == "alive":
            os.killpg(record["pgid"], signal.SIGTERM)
            out(f"SIGTERM -> {label} process group {record['pgid']}")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and any(check_process(r).kind == "alive" for _, r in targets):
        time.sleep(poll)
    for label, record in targets:
        if check_process(record).kind == "alive":
            os.killpg(record["pgid"], signal.SIGKILL)
            out(f"SIGKILL -> {label} process group {record['pgid']} (still running after {timeout:g} s)")
    time.sleep(min(poll, 1.0))
    survivors = []
    for label, record in targets:
        survivors += [(label, info) for info in group_members(record["pgid"])
                      if info.sid == record["sid"] and info.state != "Z"]
    try:
        apps = [(uuid, pid) for uuid, pid in host.compute_apps() if pid in {info.pid for _, info in survivors}]
    except HostError as exc:
        apps = []
        out(f"GPU check not possible: {exc}")
    for label, info in survivors:
        out(f"STILL PRESENT: {label} group member pid {info.pid} state {info.state}"
            + (" (D: uninterruptible I/O wait)" if info.state == "D" else ""))
    for uuid, pid in apps:
        out(f"STILL ON GPU: pid {pid} on {uuid}")
    if survivors:
        return 1
    out(f"Run {run}: stopped (every signalled group is gone).")
    for line in lineage_lines(files, read_json(files.run_json) or {}):
        out(line)
    return 0


# ---------------------------------------------------------------------------------------------------------------
# Pilot selection
# ---------------------------------------------------------------------------------------------------------------

def pilot_grid_identity(record: dict) -> str:
    """What the runs of one learning-rate grid must share: everything but the learning rate and the run name."""
    params = {key: value for key, value in recorded_params(record).items() if key not in ("lr", "run")}
    config = record["config"]
    return sha256_json({"params": params, "resolved_sha256": config.get("identity_sha256") or config["resolved_sha256"],
                        "batches_per_epoch": record["config"]["batches_per_epoch"],
                        "data_inventory_sha256": record.get("data_inventory_sha256")})   # None: no inventory bound


def pilot_pick(layout: Layout, size: str, seed: Optional[int], *, out=print) -> int:
    from core import scale_pilot_summary as pilot

    root = layout.outputs_root / "scaling" / "pilot"
    runs = []
    for path in sorted(root.glob("*/run.json")):
        record = json.loads(path.read_text())
        params = record["params"]
        if params["size"] == size and (seed is None or params["seed"] == seed):
            runs.append((path.parent, record))
    if not runs:
        out(f"ERROR: no pilot run of size {size}" + (f" and seed {seed}" if seed is not None else "") + f" in {root}")
        return 1
    if len({(r["params"]["epochs"], r["params"]["seed"]) for _, r in runs}) != 1:
        out("ERROR: the pilot runs differ in epochs or seed: " +
            ", ".join(f"{d.name} (epochs {r['params']['epochs']}, seed {r['params']['seed']})" for d, r in runs))
        return 1
    if len({pilot_grid_identity(r) for _, r in runs}) != 1:
        out("ERROR: the pilot runs are not one grid (they differ in the resolved config, batches per epoch, "
            "data inventory, milestones or other parameters besides the learning rate): " + ", ".join(d.name for d, _ in runs))
        return 1
    unfinished = [d.name for d, _ in runs
                  if (RunFiles(d).marker("train") or {}).get("status") not in ("done", "failed")]
    if unfinished:
        out(f"ERROR: pilot run(s) without a finished train stage: {', '.join(unfinished)}")
        return 1
    summaries = []
    for directory, record in runs:
        expected = record["params"]["epochs"] * record["config"]["batches_per_epoch"]
        first = attempt_csv_version(RunFiles(directory))
        if first is None:
            out(f"ERROR: {directory.name}: manifest.json holds no csv_first_version; its final validation cannot be "
                "tied to the last attempt")
            return 1
        summary = pilot.summarize_run(directory / "train", expected=expected,
                                      batches_per_epoch=record["config"]["batches_per_epoch"], first_version=first)
        if not RunFiles(directory).done("train"):
            summary["flagged"] = True
            summary["status"] = "TRAIN_FAILED+" + summary["status"]
        summaries.append(summary)
    out(pilot.format_table(summaries))
    ranked = sorted(summaries, key=pilot.sort_key)
    best = ranked[0]
    if best["flagged"]:
        out("ERROR: every pilot run is flagged; no learning rate is chosen")
        return 1
    rates = sorted(s["lr"] for s in summaries)
    out(f"CHOSEN_LR {lr_text(best['lr'])} ({Path(best['run']).parent.name}; lower learning rate wins ties)")
    if len(rates) >= 3 and best["lr"] in (rates[0], rates[-1]):
        out("EDGE: the chosen learning rate is at the edge of the grid; extend the grid before relying on it")
        return 3
    return 0


# ---------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------

def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--outputs-root", type=Path, default=None, help="default: $MIND_OUTPUTS_ROOT or <repo>/outputs")
    parser.add_argument("--log-dir", type=Path, default=None, help="default: <repo>/logs/<MonthYear>")
    parser.add_argument("--lock-dir", type=Path, default=None,
                        help="GPU reservations (default: $MIND_GPU_LOCK_DIR or <outputs root>/scaling/gpu_locks)")
    parser.add_argument("--nvidia-smi", default="nvidia-smi")


def _non_empty_text(text: str) -> str:
    value = text.strip()
    if not value:
        raise argparse.ArgumentTypeError("must not be empty")
    return value


def _add_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--size", required=True, choices=SIZES)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--milestones", default=None, help="completed epochs to checkpoint and snapshot (the final "
                                                           "epoch is always one); default: none besides the final, "
                                                           "or the record of an existing run")
    parser.add_argument("--eval-tasks", default=None, help="default: all, or the record of an existing run")
    parser.add_argument("--heads", default=None, help="default: " + ",".join(HEAD_CHOICES) + ", or the record of an "
                                                      "existing run; also the heads of selected milestone snapshots")
    parser.add_argument("--ri-finetune-tasks", default=None,
                        help="tasks the random-init control fine-tunes ('all' = every evaluated task); its probes "
                             "always cover every evaluated task; default: " + RI_FINETUNE_DEFAULT + ", or the record "
                             "of an existing run")
    parser.add_argument("--eval-snapshots", default="final",
                        help="milestone snapshots evaluated besides the final one: final (none), all, or epochs; "
                             "not part of the run fingerprint")
    parser.add_argument("--milestone-heads", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--eval-ri-finetune-tasks", default=None,
                        help="tasks the random-init control fine-tunes in this eval: none (no fine-tune job), a list, "
                             "or all; default: the record of the run; not part of the run fingerprint")
    parser.add_argument("--eval-seeds", default=None,
                        help="downstream.run_all --seeds of every eval job (probes and fine-tunes), e.g. 0 or 0,1,2; "
                             "default: its own (0 1 2); not part of the run fingerprint")
    parser.add_argument("--run", default=None, help="run id (default scale<size>_s<seed>_lr<lr>)")
    parser.add_argument("--wandb-run-name", type=_non_empty_text, default=None,
                        help="W&B run name of the training stage, <YYMMDD>_<exp>_<arm>_<size>_s<seed>_ep<epochs>_"
                             "<cur|clean> (core.train_pretrain --wandb-run-name); default: the YAML name, with a "
                             "WARNING in the trainer log; not part of the run fingerprint")
    parser.add_argument("--stages", default=",".join(STAGES))
    parser.add_argument("--train-gpu", default=None)
    parser.add_argument("--eval-gpus", default=None)
    parser.add_argument("--pilot", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--ckpt", default=None, help="full Lightning checkpoint to continue training from; "
                                                     "--epochs is the total target")
    parser.add_argument("--resume", choices=RESUME_MODES, default="auto",
                        help="auto: an interrupted train stage of the same run continues from its newest epoch-boundary "
                             "checkpoint; no: refuse it")
    parser.add_argument("--force", action="store_true",
                        help="accept the soft checks of --ckpt (" + ", ".join(SOFT_CHECK_NAMES) + ")")
    parser.add_argument("--resume-every", type=_non_negative, default=RESUME_EVERY,
                        help="completed epochs between resume checkpoints (0 = none)")
    parser.add_argument("--resume-keep", type=_positive, default=RESUME_KEEP, help="resume checkpoints kept")
    _add_keep_free(parser)


def _non_negative(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be a non-negative integer, got {text!r}")
    return value


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text!r}")
    return value


ALLOW_DIRTY_HELP = "leave out the preflight warning about uncommitted changes (they are recorded as dirty either way)"
ALLOW_CODE_CHANGE_HELP = ("no effect, accepted for existing commands: a snapshot or eval stage always continues on "
                          "another commit, with a warning and a record of the change")


def _add_keep_free(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--keep-free", type=int, choices=(0, 1), default=KEEP_FREE_GPUS,
                        help="idle GPUs the repository rule asks to leave free (advisory: a request that leaves "
                             "fewer only prints a warning); 0 is meant for a single GPU while no other run of this "
                             "user holds a GPU")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="preflight, then the detached driver")
    _add_run_args(run)
    _add_common(run)
    run.add_argument("--expected", type=Path, default=None, help="expected data inventory (make verify-data)")
    run.add_argument("--bench", type=Path, default=None, help="bench-steps report for the ETA")
    run.add_argument("--plan", action="store_true", help="print the stages and commands; start and write nothing")
    run.add_argument("--allow-dirty", action="store_true", help=ALLOW_DIRTY_HELP)
    run.add_argument("--allow-code-change", action="store_true", help=ALLOW_CODE_CHANGE_HELP)
    run.add_argument("--ready-timeout", type=float, default=READY_TIMEOUT_SECONDS)
    drive = commands.add_parser("drive", help="the driver itself (started by run)")
    _add_run_args(drive)
    _add_common(drive)
    drive.add_argument("--resume-source", type=json.loads, default=None, help=argparse.SUPPRESS)
    drive.add_argument("--expected", type=Path, default=None, help=argparse.SUPPRESS)
    status = commands.add_parser("status")
    status.add_argument("--run", required=True)
    status.add_argument("--interval", type=float, default=5.0, help="seconds between the two log observations")
    status.add_argument("--bench", type=Path, default=None)
    _add_common(status)
    stop = commands.add_parser("stop")
    stop.add_argument("--run", required=True)
    stop.add_argument("--timeout", type=float, default=STOP_TIMEOUT_SECONDS)
    stop.add_argument("--plan", action="store_true", help="verify and name the process groups that would be signalled; signal nothing")
    _add_common(stop)
    pilot = commands.add_parser("pilot", help="one training-only run per learning rate, one GPU each")
    pilot.add_argument("--size", required=True, choices=SIZES)
    pilot.add_argument("--seed", type=int, required=True)
    pilot.add_argument("--epochs", type=int, required=True)
    pilot.add_argument("--lrs", nargs="+", type=float, required=True)
    pilot.add_argument("--gpus", nargs="+", required=True)
    pilot.add_argument("--expected", type=Path, default=None)
    pilot.add_argument("--bench", type=Path, default=None)
    pilot.add_argument("--plan", action="store_true")
    pilot.add_argument("--allow-dirty", action="store_true", help=ALLOW_DIRTY_HELP)
    pilot.add_argument("--ready-timeout", type=float, default=READY_TIMEOUT_SECONDS)
    _add_keep_free(pilot)
    _add_common(pilot)
    pick = commands.add_parser("pilot-pick", help="rank finished pilot runs and print the chosen learning rate")
    pick.add_argument("--size", required=True, choices=SIZES)
    pick.add_argument("--seed", type=int, default=None)
    _add_common(pick)
    return parser


def resolve_params(args, layout: Layout, *, pilot: bool = False) -> tuple[Params, tuple]:
    """The parameter set of the arguments; parameters left out come from ``run.json`` of an existing run.

    Returns the parameters and the names taken from the record. Explicit values are never replaced: one that
    differs from the record is refused by the run-directory check of the preflight.
    """
    pilot = pilot or args.pilot
    given = {"milestones": args.milestones, "eval_tasks": args.eval_tasks, "heads": args.heads,
             "ri_finetune_tasks": args.ri_finetune_tasks, "ckpt": args.ckpt}
    run = _check_id(args.run or default_run_id(args.size, args.seed, args.lr, pilot=pilot))
    record = read_json(layout.run_dir(run, pilot=pilot) / "run.json")
    taken = []
    if record is not None:
        recorded = recorded_params(record)
        for key in given:
            if given[key] is None and recorded.get(key) is not None:
                given[key] = ",".join(map(str, recorded[key])) if key == "milestones" else recorded[key]
                taken.append(key)
    defaults = {"milestones": "", "eval_tasks": "all", "heads": ",".join(HEAD_CHOICES),
                "ri_finetune_tasks": RI_FINETUNE_DEFAULT, "ckpt": None}
    values = {key: defaults[key] if value is None else value for key, value in given.items()}
    params = make_params(size=args.size, seed=args.seed, lr=args.lr, epochs=args.epochs, run=run, pilot=pilot,
                         **values)
    return params, tuple(taken)


def request_from_args(args, layout: Layout, *, pilot: bool = False) -> Request:
    params, taken = resolve_params(args, layout, pilot=pilot)
    selected_snapshots(params, args.eval_snapshots)
    seeds = parse_eval_seeds(args.eval_seeds)
    ri_eval = (expand_ri_finetune(args.eval_ri_finetune_tasks)
               if args.eval_ri_finetune_tasks and args.eval_ri_finetune_tasks.strip() else None)
    return Request(params=params, stages=parse_stages(args.stages),
                   train_gpu=parse_gpus(args.train_gpu, "TRAIN_GPU", single=True),
                   eval_gpus=parse_gpus(args.eval_gpus, "EVAL_GPUS"), layout=layout,
                   expected=getattr(args, "expected", None), bench=getattr(args, "bench", None),
                   allow_dirty=getattr(args, "allow_dirty", False),
                   nvidia_smi=args.nvidia_smi,
                   resume=args.resume, force=args.force, resume_every=args.resume_every,
                   resume_keep=args.resume_keep, keep_free=args.keep_free, eval_snapshots=args.eval_snapshots,
                   eval_seeds=seeds, eval_ri_finetune_tasks=ri_eval, milestone_heads=args.milestone_heads or (params.heads if args.heads is not None
                                                            and args.command == "run" else None),
                   from_record=taken, resume_source=getattr(args, "resume_source", None),
                   wandb_run_name=getattr(args, "wandb_run_name", None))


def run_command(args, commands: Commands, host: GpuHost, locks: GpuLocks, layout: Layout, *, spawn=spawn_driver) -> int:
    request = request_from_args(args, layout)
    if request.keep_free < KEEP_FREE_GPUS:
        print(KEEP_FREE_WARNING, flush=True)
    if request.from_record:
        print("Parameters not given, taken from the recorded run.json: " + ", ".join(
            f"{key}={getattr(request.params, key) if key != 'milestones' else list(request.params.milestones)}"
            for key in request.from_record), flush=True)
    check = preflight(request, commands, host, locks)
    if args.plan:
        print(plan_text(request, check, commands))
        print("PLAN: nothing was started and nothing was written.")
        return 0 if check.ok else 2
    print("Preflight:\n" + check.text(), flush=True)
    if not check.ok:
        print("REFUSED: fix the failed checks above; nothing was started.")
        return 2
    return launch(request, check, commands, spawn=spawn, ready_timeout=args.ready_timeout)


def pilot_command(args, commands: Commands, host: GpuHost, locks: GpuLocks, layout: Layout, *,
                  spawn=spawn_driver) -> int:
    if len(args.lrs) != len(args.gpus):
        raise ScalingError(f"{len(args.lrs)} learning rate(s) but {len(args.gpus)} GPU(s): one GPU per pilot run")
    if len(set(args.lrs)) != len(args.lrs):
        raise ScalingError(f"LRS={args.lrs}: each learning rate once")
    gpus = parse_gpus(" ".join(args.gpus), "GPUS")
    requests = []
    for lr, gpu in zip(args.lrs, gpus):
        params = make_params(size=args.size, seed=args.seed, lr=lr, epochs=args.epochs, pilot=True)
        requests.append(Request(params=params, stages=["train"], train_gpu=[gpu], eval_gpus=[], layout=layout,
                                expected=args.expected, bench=args.bench, allow_dirty=args.allow_dirty,
                                nvidia_smi=args.nvidia_smi, keep_free=args.keep_free))
    if args.keep_free < KEEP_FREE_GPUS:
        print(KEEP_FREE_WARNING, flush=True)
    checks = [preflight(request, commands, host, locks, shared_gpus=gpus) for request in requests]
    for request, check in zip(requests, checks):
        if args.plan:
            print(plan_text(request, check, commands) + "\n")
        else:
            print(f"Preflight {request.params.run}:\n{check.text()}", flush=True)
    if args.plan:
        print("PLAN: nothing was started and nothing was written.")
        return 0 if all(check.ok for check in checks) else 2
    if not all(check.ok for check in checks):
        print("REFUSED: fix the failed checks above; no pilot run was started.")
        return 2
    codes = [launch(request, check, commands, spawn=spawn, ready_timeout=args.ready_timeout)
             for request, check in zip(requests, checks)]
    return max(codes)


def main(argv=None, *, commands: Optional[Commands] = None, spawn=spawn_driver) -> int:
    args = build_parser().parse_args(argv)
    commands = commands or Commands()
    host = GpuHost(args.nvidia_smi)
    try:
        layout = make_layout(args.outputs_root, args.log_dir, args.lock_dir)
        locks = GpuLocks(layout.lock_dir)
        if args.command == "run":
            return run_command(args, commands, host, locks, layout, spawn=spawn)
        if args.command == "pilot":
            return pilot_command(args, commands, host, locks, layout, spawn=spawn)
        if args.command == "drive":
            request = request_from_args(args, layout)
            return Driver(request, commands, host, locks, out=lambda m: print(m, flush=True)).run()
        if args.command == "status":
            text, _ = status_text(layout, args.run, host, interval=args.interval, bench=args.bench)
            print(text)
            return 0
        if args.command == "stop":
            return stop_run(layout, args.run, host, timeout=args.timeout, plan=args.plan)
        return pilot_pick(layout, args.size, args.seed)
    except ScalingError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
