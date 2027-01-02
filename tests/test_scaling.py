"""Scaling-run orchestration (core.scaling) with a stand-in trainer, a stand-in run_all and a fake nvidia-smi.

No test starts a real training or touches a GPU: the trainer and the downstream runner are small Python scripts,
nvidia-smi is a shell script that prints prepared CSV lines, and every run lives in a temporary directory.
"""

import csv
import dataclasses
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from core import scaling

SIZE = "6m"
BATCHES = 4
UUIDS = ["GPU-aaaa", "GPU-bbbb", "GPU-cccc", "GPU-dddd"]

FAKE_SMI = """#!/bin/sh
dir="$(dirname "$0")"
if [ -f "$dir/fail" ]; then echo "NVIDIA-SMI has failed" >&2; exit 9; fi
case "$1" in
  --query-gpu=*) cat "$dir/gpus.csv" ;;
  --query-compute-apps=*) cat "$dir/apps.csv" ;;
esac
"""

FAKE_TRAINER = r'''
import argparse, csv, glob, hashlib, json, os, sys, time
parser = argparse.ArgumentParser()
for name in ("--config-yaml-path", "--seed", "--lr", "--checkpoint-epochs", "--output-dir", "--ckpt-path",
             "--wandb-run-name"):
    parser.add_argument(name)
parser.add_argument("--max-epochs", type=int)
parser.add_argument("--resume-every", type=int, default=0)
parser.add_argument("--resume-keep", type=int, default=2)
args = parser.parse_args()
mode = os.environ.get("FAKE_TRAIN_MODE", "ok")
crash_after = int(os.environ.get("FAKE_CRASH_AFTER", "0"))
stop_after = int(os.environ.get("FAKE_STOP_AFTER", "0"))   # end early, as the convergence rule does
batches = int(os.environ.get("FAKE_BATCHES", "4"))
out = args.output_dir
os.makedirs(out, exist_ok=True)
marker = os.path.join(os.path.dirname(out), "stages", "train.json")
with open(os.path.join(out, "process.json"), "w") as handle:
    json.dump({"pid": os.getpid(), "pgid": os.getpgid(0), "argv": sys.argv,
               "train_marker_at_start": json.load(open(marker)) if os.path.exists(marker) else None}, handle)
if mode == "crash":
    print("trainer failed", flush=True)
    sys.exit(3)
if mode == "sleep":
    while True:
        print("tick", flush=True)
        time.sleep(0.05)
start = json.load(open(args.ckpt_path))["completed"] if args.ckpt_path else 0
version = len(glob.glob(os.path.join(out, "csv_logs", "version_*")))
os.makedirs(os.path.join(out, "csv_logs", f"version_{version}"))
milestones = [int(item) for item in args.checkpoint_epochs.split(",")]


def write_ckpt(path, completed, step):
    with open(path, "w") as handle:
        json.dump({"epoch": completed - 1, "global_step": step, "completed": completed}, handle)


rows = []
for epoch in range(start, args.max_epochs):
    for batch in range(batches):
        step = epoch * batches + batch
        loss = "nan" if mode == "nan" and step == 1 else 1.0 / (step + 1)
        rows.append({"epoch": epoch, "step": step, "train_total_loss_step": loss, "val_total_loss": ""})
    if mode != "trainonly":
        rows.append({"epoch": epoch, "step": (epoch + 1) * batches - 1, "train_total_loss_step": "",
                     "val_total_loss": 1.0 / (epoch + 2)})
    completed = epoch + 1
    if (completed in milestones or completed == stop_after) and not (mode == "nockpt" and completed == args.max_epochs):
        write_ckpt(os.path.join(out, f"epoch-{completed:03d}.ckpt"), completed,
                   completed * batches - (1 if mode == "short" else 0))
    if args.resume_every and completed % args.resume_every == 0 and completed < args.max_epochs:
        name = os.path.join(out, f"resume-epoch-{completed:03d}")
        write_ckpt(name + ".ckpt", completed, completed * batches)
        digest = hashlib.sha256(open(name + ".ckpt", "rb").read()).hexdigest()
        with open(name + ".ready.json", "w") as handle:
            json.dump({"checkpoint": os.path.basename(name) + ".ckpt", "completed_epochs": completed,
                       "global_step": completed * batches, "sha256": digest}, handle)
        ready = sorted(glob.glob(os.path.join(out, "resume-epoch-*.ready.json")))
        for old in ready[:-args.resume_keep]:
            os.remove(old)
            os.remove(old.replace(".ready.json", ".ckpt"))
    if completed in (crash_after, stop_after):
        break
with open(os.path.join(out, "csv_logs", f"version_{version}", "metrics.csv"), "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["epoch", "step", "train_total_loss_step", "val_total_loss"])
    writer.writeheader()
    writer.writerows(rows)
if crash_after and crash_after < args.max_epochs:
    print("trainer crashed", flush=True)
    sys.exit(3)
if stop_after:
    with open(os.path.join(out, "convergence_stop.json"), "w") as handle:
        json.dump({"reason": "convergence", "completed_epochs": stop_after, "global_step": stop_after * batches}, handle)
print("finished", flush=True)
'''

FAKE_RUN_ALL = r'''
import json, os, sys
with open(os.environ["FAKE_EVAL_RECORD"], "a") as handle:
    handle.write(json.dumps(sys.argv[1:]) + "\n")
sys.exit(int(os.environ.get("FAKE_EVAL_CODE", "0")))
'''


# -- helpers ---------------------------------------------------------------------------------------------------

def _set_gpus(smi_dir: Path, memory=(0, 0, 0, 0), apps=()):
    (smi_dir / "gpus.csv").write_text("".join(f"{i}, {UUIDS[i]}, {m}\n" for i, m in enumerate(memory)))
    (smi_dir / "apps.csv").write_text("".join(f"{uuid}, {pid}\n" for uuid, pid in apps))


def _config_info(size=SIZE, counts=None):
    return scaling.ConfigInfo(path=f"core/pretraining_config_scale_{size}.yaml", sha256="0" * 64,
                              resolved_sha256="1" * 64,
                              parameter_counts=dict(counts or scaling.EXPECTED_PARAMETERS[size]),
                              batches_per_epoch=BATCHES, checkpoint_every_n_epochs=0)


def _progress(path):
    record = json.loads(Path(path).read_text())
    return record["epoch"], record["global_step"]


def _fake_inspect(path, params, config):
    """Stand-in for core.scaling.inspect_checkpoint on the JSON checkpoints of the fake trainer.

    Optional JSON fields ``seed``, ``max_epochs`` (soft) and ``arch`` (hard) describe the run that wrote it.
    """
    from core.resume_checkpoint import ResumeSource

    record = json.loads(Path(path).read_text())
    source = ResumeSource(path=str(Path(path).resolve()), sha256=scaling.sha256_file(path),
                          completed_epochs=record["completed"], global_step=record["global_step"], rng_state=True)
    if record.get("arch"):
        source.hard.append(f"architecture differs: {record['arch']}")
    if record["global_step"] != record["completed"] * config.batches_per_epoch:
        source.hard.append("written inside an epoch")
    if params.epochs <= record["completed"]:
        source.hard.append(f"EPOCHS={params.epochs} is the total target; the checkpoint has completed "
                           f"{record['completed']} epochs already")
    if record.get("seed", params.seed) != params.seed:
        source.soft["seed"] = f"the checkpoint was trained with seed {record['seed']}"
    if record.get("max_epochs", params.epochs) != params.epochs:
        source.soft["schedule_length"] = f"the checkpoint's schedule spans {record['max_epochs']} epochs"
    return source


def _fake_snapshot(ckpt, name, *, root, config_path, notes):
    destination = Path(root) / "models" / name
    destination.mkdir(parents=True)
    (destination / "card.json").write_text(json.dumps({
        "sha256": scaling.sha256_file(ckpt),
        "param_counts": {"downstream_encoder": scaling.EXPECTED_PARAMETERS[SIZE]["downstream_encoder"]}}))
    return destination


class Env:
    def __init__(self, tmp_path, monkeypatch):
        self.tmp = tmp_path
        self.smi_dir = tmp_path / "smi"
        self.smi_dir.mkdir()
        smi = self.smi_dir / "nvidia-smi"
        smi.write_text(FAKE_SMI)
        smi.chmod(0o755)
        _set_gpus(self.smi_dir)
        scripts = tmp_path / "scripts"
        scripts.mkdir()
        (scripts / "fake_trainer.py").write_text(FAKE_TRAINER)
        (scripts / "fake_run_all.py").write_text(FAKE_RUN_ALL)
        self.eval_record = tmp_path / "eval_calls.jsonl"
        monkeypatch.setenv("FAKE_EVAL_RECORD", str(self.eval_record))
        monkeypatch.setenv("FAKE_BATCHES", str(BATCHES))
        monkeypatch.setenv("MIND_RESULTS_ROOT", str(tmp_path / "results"))
        monkeypatch.delenv("MIND_GPU_LOCK_DIR", raising=False)
        # the host's own CUDA_VISIBLE_DEVICES assignments must not leak into the fake GPU inventory
        monkeypatch.setattr(scaling.GpuHost, "assigned", lambda self, proc=None: {})
        self.layout = scaling.Layout(tmp_path / "outputs", tmp_path / "logs", tmp_path / "locks")
        self.host = scaling.GpuHost(str(smi))
        self.locks = scaling.GpuLocks(self.layout.lock_dir)
        self.env_ok = [sys.executable, "-c", "raise SystemExit(0)"]
        self.commands = scaling.Commands(
            train=[sys.executable, str(scripts / "fake_trainer.py")],
            run_all=[sys.executable, str(scripts / "fake_run_all.py")],
            env_check=self.env_ok, verify_data=self.env_ok, snapshot=_fake_snapshot,
            inspect_config=lambda size: _config_info(size), checkpoint_progress=_progress,
            inspect_checkpoint=_fake_inspect, git_state=lambda: ("c0ffee", False))

    def request(self, *, epochs=2, milestones="", lr=0.00025, seed=42, stages="train,snapshot,eval", train_gpu="1",
                eval_gpus="2", run=None, pilot=False, expected=None, ckpt=None, **options):
        params = scaling.make_params(size=SIZE, seed=seed, lr=lr, epochs=epochs, milestones=milestones,
                                     eval_tasks="ec", heads="linear,mlp", run=run, pilot=pilot, ckpt=ckpt)
        return scaling.Request(params=params, stages=scaling.parse_stages(stages),
                               train_gpu=scaling.parse_gpus(train_gpu, "TRAIN_GPU", single=True),
                               eval_gpus=scaling.parse_gpus(eval_gpus, "EVAL_GPUS"), layout=self.layout,
                               expected=expected, nvidia_smi=str(self.smi_dir / "nvidia-smi"), **options)

    def preflight(self, request, **kwargs):
        return scaling.preflight(request, self.commands, self.host, self.locks, **kwargs)

    def drive(self, request, **kwargs):
        check = self.preflight(request)
        assert check.ok, check.text()
        scaling.create_run(request, check)
        request.resume_source = check.resume
        messages = []
        driver = scaling.Driver(request, self.commands, self.host, self.locks, poll=0.05, gpu_wait_poll=0.01,
                                out=messages.append, **kwargs)
        return driver.run(), messages

    def eval_calls(self):
        if not self.eval_record.is_file():
            return []
        return [json.loads(line) for line in self.eval_record.read_text().splitlines()]


@pytest.fixture
def env(tmp_path, monkeypatch):
    return Env(tmp_path, monkeypatch)


def _failed(check, name):
    return [c for c in check.checks if c.name == name and not c.ok]


def _sleeper(tmp_path, name="sleeper.log"):
    """A stand-in trainer in sleep mode, in its own session, printing to a log."""
    log = tmp_path / name
    handle = open(log, "w")
    process = subprocess.Popen([sys.executable, "-c", "import time\nwhile True:\n print('tick', flush=True)\n"
                                                      " time.sleep(0.05)"],
                               stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
    handle.close()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and log.stat().st_size == 0:
        time.sleep(0.02)
    return process, log


# -- parameters ------------------------------------------------------------------------------------------------

def test_parameters_are_validated_and_the_final_epoch_is_always_a_milestone():
    params = scaling.make_params(size="30m", seed=42, lr=2.5e-4, epochs=100, milestones="25 50,75")
    assert params.milestones == (25, 50, 75, 100)
    assert params.run == "scale30m_s42_lr0.00025"
    assert scaling.snapshot_name(params.run, 100) == "scale30m_s42_lr0.00025_epoch100"
    assert scaling.make_params(size="6m", seed=1, lr=1e-3, epochs=10, pilot=True).run == "pilot6m_s1_lr0.001"
    for kwargs in ({"size": "40m"}, {"lr": 0.0}, {"lr": float("nan")}, {"epochs": 0}, {"milestones": "101"},
                   {"milestones": "5 5"}, {"heads": "linear,svm"}, {"eval_tasks": "nope"}, {"run": "a/b"}):
        values = {"size": "30m", "seed": 42, "lr": 1e-4, "epochs": 100, **kwargs}
        with pytest.raises(scaling.ScalingError):
            scaling.make_params(**values)
    assert scaling.expand_tasks("molnet,ec").startswith("mn_bbbp,")
    with pytest.raises(scaling.ScalingError):
        scaling.parse_stages("train,deploy")
    with pytest.raises(scaling.ScalingError):
        scaling.parse_gpus("1,2", "TRAIN_GPU", single=True)


def test_nvidia_smi_csv_is_parsed_and_failures_are_loud(env):
    _set_gpus(env.smi_dir, memory=(5, 20000, 0, 0), apps=[(UUIDS[1], 4242)])
    assert [g.index for g in env.host.gpus()] == ["0", "1", "2", "3"]
    assert env.host.gpus()[1].memory_used_mib == 20000
    assert env.host.compute_apps() == [(UUIDS[1], 4242)]
    (env.smi_dir / "fail").write_text("")
    with pytest.raises(scaling.HostError, match="exited with 9"):
        env.host.gpus()
    assert scaling.gpu_problems(env.host, env.locks, ["1"])[0][0].startswith("nvidia-smi exited")


# -- preflight refusals ------------------------------------------------------------------------------------------

def test_preflight_passes_on_an_idle_host(env):
    check = env.preflight(env.request())
    assert check.ok, check.text()


def test_preflight_refuses_a_busy_gpu(env):
    _set_gpus(env.smi_dir, apps=[(UUIDS[1], 999999)])
    assert "compute process" in _failed(env.preflight(env.request()), "GPUs")[0].detail
    _set_gpus(env.smi_dir, memory=(0, 5000, 0, 0))
    assert "memory used 5000" in _failed(env.preflight(env.request()), "GPUs")[0].detail


def test_preflight_warns_but_continues_when_no_gpu_would_stay_free(env, capsys):
    _set_gpus(env.smi_dir, apps=[(UUIDS[0], 11), (UUIDS[2], 12), (UUIDS[3], 13)])
    assert env.preflight(env.request()).ok
    assert "leaves 0 idle GPU(s)" in capsys.readouterr().out
    # a busy GPU is still refused
    _set_gpus(env.smi_dir, apps=[(UUIDS[1], 11)])
    assert _failed(env.preflight(env.request(), shared_gpus=["1"]), "GPUs")
    _set_gpus(env.smi_dir)
    assert env.preflight(env.request(), shared_gpus=["1", "2", "3"]).ok
    assert env.preflight(env.request(), shared_gpus=["0", "1", "2", "3"]).ok
    assert "leaves 0 idle GPU(s)" in capsys.readouterr().out


def test_a_gpu_assigned_to_a_process_without_a_cuda_context_is_busy(env, tmp_path, monkeypatch):
    monkeypatch.undo()
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"})
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and scaling.read_proc(process.pid).argv[:1] != (sys.executable,):
            time.sleep(0.02)
        assigned = env.host.assigned()
        assert process.pid in assigned.get("1", [])
        problems, _ = scaling.gpu_problems(env.host, env.locks, ["1"])
        assert any("assigned to process(es)" in p and str(process.pid) in p for p in problems)
    finally:
        process.kill()
        process.wait()


def test_preflight_refuses_a_gpu_reserved_by_a_live_run(env):
    owner = scaling.process_record(os.getpid())
    gpu = env.host.gpus()[1]
    env.locks.acquire(lambda: ([], [gpu]), run="other", purpose="train", owner=owner)
    assert "reserved by run 'other'" in _failed(env.preflight(env.request()), "GPUs")[0].detail


def test_a_stale_reservation_is_replaced(env):
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    owner = {**scaling.host_identity(), "pid": process.pid, "pgid": process.pid, "sid": process.pid,
             "start_ticks": 1, "uid": os.getuid(), "argv": []}
    gpu = env.host.gpus()[1]
    (env.layout.lock_dir).mkdir(parents=True)
    env.locks.path(gpu.uuid).write_text(json.dumps({"run": "dead", "owner": owner}))
    assert env.locks.holder(gpu.uuid) is None
    assert env.preflight(env.request()).ok
    mine = scaling.process_record(os.getpid())
    env.locks.acquire(lambda: ([], [gpu]), run="mine", purpose="train", owner=mine)
    assert json.loads(env.locks.path(gpu.uuid).read_text())["run"] == "mine"
    env.locks.release([gpu.uuid], mine)
    assert not env.locks.path(gpu.uuid).exists()


def test_preflight_refuses_an_existing_output_dir(env):
    request = env.request()
    request.files.dir.mkdir(parents=True)
    assert "without run.json" in _failed(env.preflight(request), "run directory")[0].detail
    check = env.preflight(env.request(run="other_run"))
    scaling.create_run(env.request(run="other_run"), check)
    env.request(run="other_run").files.train_dir.mkdir()
    # an interrupted train stage without any checkpoint: RESUME=auto finds nothing, RESUME=no refuses it
    assert "no epoch-boundary checkpoint" in _failed(env.preflight(env.request(run="other_run")), "resume")[0].detail
    assert "RESUME=no never continues it" in _failed(env.preflight(env.request(run="other_run", resume="no")),
                                                    "run directory")[0].detail


def test_preflight_refuses_wrong_parameter_counts(env):
    wrong = {**scaling.EXPECTED_PARAMETERS[SIZE], "downstream_encoder": 1}
    env.commands.inspect_config = lambda size: _config_info(size, counts=wrong)
    assert "expected" in _failed(env.preflight(env.request()), "parameters")[0].detail


def test_preflight_refuses_environment_data_and_missing_results_root(env, monkeypatch):
    failing = [sys.executable, "-c", "print('FAIL: mismatch'); raise SystemExit(1)"]
    env.commands.env_check = failing
    env.commands.verify_data = failing
    monkeypatch.delenv("MIND_RESULTS_ROOT")
    check = env.preflight(env.request(expected=env.tmp / "expected.yaml"))
    assert {c.name for c in check.checks if not c.ok} == {"environment", "data", "evaluation"}
    assert "mismatch" in _failed(check, "environment")[0].detail


def test_uncommitted_changes_only_warn_at_preflight_and_are_recorded(env):
    env.commands.git_state = lambda: ("c0ffee", True)
    details = {}
    for allow in (False, True):
        check = env.preflight(env.request(allow_dirty=allow))
        assert check.ok, check.text()
        details[allow], = [c.detail for c in check.checks if c.name == "git"]
    assert "WARNING" in details[False] and "WARNING" not in details[True] and "(dirty)" in details[True]
    request = env.request(epochs=1)
    assert env.drive(request)[0] == 0
    assert json.loads(request.files.run_json.read_text())["git_dirty"] is True


def test_plan_prints_commands_and_writes_nothing(env, capsys):
    argv = ["run", "--size", SIZE, "--seed", "42", "--lr", "0.00025", "--epochs", "2", "--train-gpu", "1",
            "--eval-gpus", "2,3", "--milestones", "1", "--eval-tasks", "ec", "--plan",
            "--outputs-root", str(env.layout.outputs_root), "--log-dir", str(env.layout.log_dir),
            "--lock-dir", str(env.layout.lock_dir), "--nvidia-smi", str(env.smi_dir / "nvidia-smi")]
    assert scaling.main(argv, commands=env.commands) == 0
    text = capsys.readouterr().out
    assert "--max-epochs 2 --lr 0.00025 --checkpoint-epochs 1,2" in text
    assert "CUDA_VISIBLE_DEVICES=1" in text and f"GPU 1 ({UUIDS[1]})" in text
    assert "--compare-to scale6m_s42_lr0.00025_epoch2.random_init" in text and "--gpus 2,3" in text
    assert "downstream_encoder 5,056,730" in text and "PLAN: nothing was started" in text
    assert not env.layout.outputs_root.exists() and not env.layout.log_dir.exists()
    assert not env.layout.lock_dir.exists()


# -- the pipeline ----------------------------------------------------------------------------------------------

def test_all_stages_succeed_and_record_their_outputs(env):
    request = env.request(epochs=2, milestones="1", eval_gpus="2,3", eval_snapshots="all")
    code, messages = env.drive(request)
    assert code == 0, messages
    files = request.files
    assert [files.marker(s)["status"] for s in scaling.STAGES] == ["done"] * 3
    manifest = json.loads(files.manifest_json.read_text())
    assert manifest["gpu_uuid"] == UUIDS[1] and manifest["seed"] == 42 and manifest["lr"] == "0.00025"
    assert manifest["expected_steps"] == 2 * BATCHES and manifest["git_commit"] == "c0ffee"
    assert manifest["worker"]["pid"] == json.loads((files.train_dir / "process.json").read_text())["pid"]
    assert Path(manifest["log_path"]).is_file() and manifest["config"]["sha256"] == "0" * 64
    models = env.layout.outputs_root / "models"
    assert sorted(p.name for p in models.iterdir()) == ["scale6m_s42_lr0.00025_epoch1", "scale6m_s42_lr0.00025_epoch2"]
    calls = env.eval_calls()
    assert [call[:2] for call in calls] == [["--model", "scale6m_s42_lr0.00025_epoch2"],
                                            ["--model", "scale6m_s42_lr0.00025_epoch1"]]
    assert calls[0][2:4] == ["--compare-to", "scale6m_s42_lr0.00025_epoch2.random_init"]
    assert calls[0][calls[0].index("--gpus") + 1] == "2,3" and "--outputs-root" in calls[0]
    assert json.loads(files.state_json.read_text())["state"] == "done"
    assert not list(env.layout.lock_dir.glob("*.json"))


@pytest.mark.parametrize("mode, reason", [
    ("crash", "exited with code 3"),
    ("nan", "non-finite"),
    ("short", "planned 8"),
    ("nockpt", "epoch-002.ckpt missing"),
])
def test_a_failed_training_stops_the_pipeline(env, monkeypatch, mode, reason):
    monkeypatch.setenv("FAKE_TRAIN_MODE", mode)
    request = env.request(epochs=2)
    code, messages = env.drive(request)
    assert code == 1
    marker = request.files.marker("train")
    assert marker["status"] == "failed" and reason in marker["reason"]
    assert request.files.marker("snapshot") is None and request.files.marker("eval") is None
    assert not (env.layout.outputs_root / "models").exists() and env.eval_calls() == []
    state = json.loads(request.files.state_json.read_text())
    assert state["state"] == "failed" and state["stage"] == "train"
    assert not list(env.layout.lock_dir.glob("*.json"))
    # without a valid epoch-boundary checkpoint the failed train stage is not re-run in place
    check = env.preflight(request)
    assert _failed(check, "run directory") or _failed(check, "resume")
    assert "RESUME=no never continues it" in _failed(env.preflight(env.request(epochs=2, resume="no")),
                                                    "run directory")[0].detail


def test_a_failed_snapshot_stops_before_eval_and_changed_content_is_refused(env):
    request = env.request(epochs=1, stages="train")
    assert env.drive(request)[0] == 0
    name = scaling.snapshot_name(request.params.run, 1)
    (env.layout.outputs_root / "models" / name).mkdir(parents=True)
    (env.layout.outputs_root / "models" / name / "card.json").write_text(json.dumps({"sha256": "f" * 64}))
    request = env.request(epochs=1)
    code, _ = env.drive(request)
    assert code == 1
    assert "refusing changed content" in request.files.marker("snapshot")["reason"]
    assert request.files.marker("eval") is None and env.eval_calls() == []


def test_snapshots_are_idempotent(env):
    request = env.request(epochs=1, stages="train,snapshot")
    assert env.drive(request)[0] == 0
    card = env.layout.outputs_root / "models" / scaling.snapshot_name(request.params.run, 1) / "card.json"
    before = card.read_text()
    request.files.marker_path("snapshot").unlink()
    code, messages = env.drive(env.request(epochs=1, stages="snapshot"))
    assert code == 0 and any("exists with the same sha256, kept" in m for m in messages)
    assert card.read_text() == before


def test_a_failed_eval_is_retried_on_rerun_and_done_stages_are_skipped(env, monkeypatch):
    monkeypatch.setenv("FAKE_EVAL_CODE", "1")
    request = env.request(epochs=1)
    assert env.drive(request)[0] == 1
    assert request.files.marker("eval")["status"] == "failed" and len(env.eval_calls()) == 1
    assert json.loads(request.files.state_json.read_text())["stage"] == "eval"
    monkeypatch.setenv("FAKE_EVAL_CODE", "0")
    train_log = request.files.marker("train")["log"]
    code, messages = env.drive(env.request(epochs=1))
    assert code == 0 and len(env.eval_calls()) == 2
    assert any("stage train: done earlier, skipped" in m for m in messages)
    assert request.files.marker("train")["log"] == train_log
    code, messages = env.drive(env.request(epochs=1))
    assert code == 0 and len(env.eval_calls()) == 2


def test_a_changed_parameter_set_is_refused(env):
    request = env.request(epochs=1, run="fixed_id", stages="train")
    assert env.drive(request)[0] == 0
    for changed in (env.request(epochs=1, run="fixed_id", lr=0.0005, stages="snapshot"),
                    env.request(epochs=2, run="fixed_id", stages="snapshot")):
        assert "another parameter set" in _failed(env.preflight(changed), "run directory")[0].detail
    other_config = _config_info()
    env.commands.inspect_config = lambda size: scaling.ConfigInfo(**{**other_config.__dict__,
                                                                     "resolved_sha256": "2" * 64})
    assert "resolved config" in _failed(env.preflight(env.request(epochs=1, run="fixed_id", stages="snapshot")),
                                        "run directory")[0].detail


def test_eval_waits_for_busy_gpus(env):
    _set_gpus(env.smi_dir, apps=[(UUIDS[2], 31)])
    request = env.request(epochs=1)
    waits = []

    def sleep(seconds):
        waits.append(json.loads(request.files.state_json.read_text())["state"])
        _set_gpus(env.smi_dir)
    code, messages = env.drive(request, sleep=sleep)
    assert code == 0 and waits == ["waiting_for_gpus"]
    assert any("waiting for GPU(s) 2" in m for m in messages)


def test_a_train_stage_that_cannot_reserve_its_gpu_leaves_no_marker(env):
    request = env.request(epochs=1)
    check = env.preflight(request)
    scaling.create_run(request, check)
    other = scaling.process_record(os.getpid())
    gpu = env.host.gpus()[1]
    env.locks.acquire(lambda: ([], [gpu]), run="other", purpose="train", owner=other)
    driver = scaling.Driver(request, env.commands, env.host, env.locks, poll=0.05, out=lambda m: None)
    assert driver.run() == 1
    assert request.files.marker("train") is None and not request.files.train_dir.exists()
    assert "not started" in json.loads(request.files.state_json.read_text())["reason"]
    env.locks.release([gpu.uuid], other)
    assert env.drive(env.request(epochs=1))[0] == 0


def _git_fails_in_the_driver(env, monkeypatch):
    states = iter([("c0ffee", False)])                       # the preflight reads it, the driver's read fails

    def git_state():
        try:
            return next(states)
        except StopIteration:
            raise scaling.ScalingError("cannot read the git state") from None
    monkeypatch.setattr(env.commands, "git_state", git_state)


def _gpu_mutex_cannot_be_opened(env, monkeypatch):
    def acquire(*args, **kwargs):
        raise PermissionError("cannot open .mutex")
    monkeypatch.setattr(env.locks, "acquire", acquire)


def _sigterm_before_the_reservation(env, monkeypatch):
    def acquire(*args, **kwargs):
        raise scaling.DriverTerminated()
    monkeypatch.setattr(env.locks, "acquire", acquire)


def _trainer_cannot_be_executed(env, monkeypatch):
    monkeypatch.setattr(env.commands, "train", [str(env.tmp / "missing-python")])


def _manifest_cannot_be_written(env, monkeypatch):
    write = scaling.write_json_atomic

    def failing(path, record):
        if path.name == "manifest.json":
            raise OSError("no space left on device")
        write(path, record)
    monkeypatch.setattr(scaling, "write_json_atomic", failing)


def _at_write(monkeypatch, name, action, *, status=None, after=False):
    """Run ``action`` at the write of the record ``name`` (with that ``status``), before or after the write."""
    write = scaling.write_json_atomic

    def acting(path, record):
        hit = path.name == name and (status is None or record.get("status") == status)
        if hit and not after:
            action()
        write(path, record)
        if hit and after:
            action()
    monkeypatch.setattr(scaling, "write_json_atomic", acting)


def _disk_full():
    raise OSError("no space left on device")


def _signal_self(signum=signal.SIGTERM):
    os.kill(os.getpid(), signum)


def _running_marker_cannot_be_written(env, monkeypatch):
    _at_write(monkeypatch, "train.json", _disk_full, status="running")


def _sigterm_at_the_running_marker(env, monkeypatch):
    _at_write(monkeypatch, "train.json", _signal_self, status="running")


def _sigterm_after_the_manifest(env, monkeypatch):
    _at_write(monkeypatch, "manifest.json", _signal_self, after=True)


@pytest.fixture
def default_sigint():
    """Python's own SIGINT handling for the test: a process started by ``nohup ... &`` inherits SIGINT as ignored."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


def _sigint_after_the_manifest(env, monkeypatch):
    _at_write(monkeypatch, "manifest.json", lambda: _signal_self(signal.SIGINT), after=True)


def _sigterm_while_the_trainer_cannot_be_executed(env, monkeypatch):
    spawn = subprocess.Popen

    def popen(argv, *args, **kwargs):
        if argv[:2] != env.commands.train:
            return spawn(argv, *args, **kwargs)
        _signal_self()
        raise FileNotFoundError("no such interpreter")
    monkeypatch.setattr(scaling.subprocess, "Popen", popen)


@pytest.mark.parametrize("with_ckpt", [False, True])
@pytest.mark.parametrize("break_start", [_running_marker_cannot_be_written, _sigterm_at_the_running_marker,
                                         _sigterm_after_the_manifest, _sigint_after_the_manifest,
                                         _sigterm_while_the_trainer_cannot_be_executed,
                                         _git_fails_in_the_driver, _gpu_mutex_cannot_be_opened,
                                         _sigterm_before_the_reservation, _trainer_cannot_be_executed,
                                         _manifest_cannot_be_written])
def test_a_failure_before_the_trainer_starts_leaves_the_run_startable(env, monkeypatch, default_sigint, break_start,
                                                                      with_ckpt):
    options = {"epochs": 3, "stages": "train", "resume": "no"}      # RESUME=no: it must not count as interrupted
    if with_ckpt:
        options["ckpt"] = str(_source_checkpoint(env, 1))
    with monkeypatch.context() as patch:
        break_start(env, patch)
        code, _ = env.drive(env.request(**options))
    files = env.request(**options).files
    marker = files.marker("train")
    assert marker["status"] == "failed" and marker["reason"]         # the cause stays visible in scale-status
    expected = 143 if "sigterm" in break_start.__name__ else 130 if "sigint" in break_start.__name__ else 1
    assert code == expected, marker
    assert ("SIGTERM" in marker["reason"], "SIGINT" in marker["reason"]) == (code == 143, code == 130)
    assert not files.train_dir.exists() and not files.manifest_json.exists() and not files.active_json.exists()
    code, messages = env.drive(env.request(**options))
    assert code == 0, messages
    assert ("--ckpt-path" in json.loads((files.train_dir / "process.json").read_text())["argv"]) is with_ckpt


def test_a_trained_run_never_starts_afresh(env, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_MODE", "crash")
    request = env.request(epochs=2, stages="train")
    assert env.drive(request)[0] == 1
    monkeypatch.delenv("FAKE_TRAIN_MODE")
    assert "nothing to resume from" in _failed(env.preflight(request), "resume")[0].detail
    request.files.train_dir.rename(env.tmp / "moved_away")           # the manifest still tells that a trainer ran
    assert "nothing to resume from" in _failed(env.preflight(request), "resume")[0].detail


@pytest.mark.parametrize("point", ["active_write", "child_record", "manifest_update"])
def test_an_error_right_after_the_trainer_started_stops_it_and_keeps_the_attempt(env, monkeypatch, point):
    monkeypatch.setenv("FAKE_TRAIN_MODE", "sleep")
    write, process_record = scaling.write_json_atomic, scaling.process_record

    def failing_write(path, record):
        if point == "active_write" and path.name == "active.json":
            raise OSError("no space left on device")
        if point == "manifest_update" and path.name == "manifest.json" and record.get("worker"):
            raise OSError("no space left on device")
        write(path, record)

    def failing_record(pid):
        if point == "child_record" and pid != os.getpid():
            raise scaling.HostError("the identity of the child cannot be read")
        return process_record(pid)
    request = env.request(epochs=2, stages="train")
    check = env.preflight(request)
    scaling.create_run(request, check)
    messages = []
    driver = scaling.Driver(request, env.commands, env.host, env.locks, poll=0.05, out=messages.append)
    with monkeypatch.context() as patch:
        patch.setattr(scaling, "write_json_atomic", failing_write)
        patch.setattr(scaling, "process_record", failing_record)
        try:
            code = driver.run()
            stopped = driver.child.poll()                   # before any manual clean-up: the driver itself stopped it
        finally:
            if driver.child is not None and driver.child.poll() is None:
                driver.child.kill()
            if driver.child is not None:
                driver.child.wait()
    assert code == 1 and stopped is not None, (stopped, messages)
    assert any("FAILED: OSError" in m or "FAILED: HostError" in m for m in messages), messages   # the cause is reported
    assert not env.locks.path(UUIDS[1]).exists()            # the GPU reservation is released
    assert request.files.train_dir.exists() and request.files.manifest_json.exists()
    assert "nothing to resume from" in _failed(env.preflight(request), "resume")[0].detail


def test_a_signal_while_the_trainer_is_spawned_stops_it_and_keeps_the_attempt(env, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_MODE", "sleep")
    popen, spawned = subprocess.Popen, []

    def spawn_then_signal(argv, **kwargs):
        process = popen(argv, **kwargs)
        if argv[:2] == env.commands.train:
            spawned.append(process)
            _signal_self()                                  # the driver does not know the process yet
        return process
    request = env.request(epochs=2, stages="train")
    with monkeypatch.context() as patch:
        patch.setattr(scaling.subprocess, "Popen", spawn_then_signal)
        try:
            code, _ = env.drive(request)
            stopped = [process.poll() for process in spawned]
        finally:
            for process in spawned:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    assert code == 143 and stopped == [-signal.SIGTERM]
    assert request.files.train_dir.exists() and request.files.manifest_json.exists()
    assert json.loads(request.files.active_json.read_text())["pid"] == spawned[0].pid
    assert "nothing to resume from" in _failed(env.preflight(request), "resume")[0].detail


@pytest.mark.parametrize("break_start", [_running_marker_cannot_be_written, _sigterm_after_the_manifest])
def test_a_resume_that_starts_no_trainer_keeps_the_earlier_attempt(env, monkeypatch, break_start):
    options = {"epochs": 4, "stages": "train", "resume_every": 1}
    monkeypatch.setenv("FAKE_CRASH_AFTER", "2")
    assert env.drive(env.request(**options))[0] == 1
    monkeypatch.delenv("FAKE_CRASH_AFTER")
    files = env.request(**options).files
    before = {path: path.read_bytes() for path in files.train_dir.rglob("*") if path.is_file()}
    with monkeypatch.context() as patch:
        break_start(env, patch)
        assert env.drive(env.request(**options))[0] in (1, 143)
    assert before and {path: path.read_bytes() for path in files.train_dir.rglob("*") if path.is_file()} == before
    assert files.manifest_json.exists()
    check = env.preflight(env.request(**options))
    assert check.ok and check.resume["completed_epochs"] == 2, check.text()
    assert env.drive(env.request(**options))[0] == 0


def test_a_failed_start_never_removes_a_train_directory_with_content(env, monkeypatch):
    request = env.request(epochs=2, stages="train")

    def foreign_file_then_error():
        (request.files.train_dir / "unknown.ckpt").write_text("x")
        _disk_full()
    with monkeypatch.context() as patch:
        _at_write(patch, "manifest.json", foreign_file_then_error, after=True)
        code, messages = env.drive(request)
    assert code == 1 and "no space left" in request.files.marker("train")["reason"]     # the original error
    assert (request.files.train_dir / "unknown.ckpt").exists() and request.files.manifest_json.exists()
    assert any("started no trainer stay" in message for message in messages)


def test_sigterm_stops_the_trainer_and_records_the_failure(env, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_MODE", "sleep")
    request = env.request(epochs=1)
    timer = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGTERM))
    timer.start()
    try:
        code, _ = env.drive(request)
    finally:
        timer.cancel()
    assert code == 143
    assert request.files.marker("train")["reason"] == "driver terminated by SIGTERM"
    worker = json.loads(request.files.active_json.read_text())
    assert scaling.check_process(worker).kind in ("gone", "exited")
    assert not list(env.layout.lock_dir.glob("*.json"))


def test_launch_spawns_the_driver_and_waits_for_its_first_state(env, capsys):
    request = env.request(epochs=1)

    def spawn(argv, log):
        assert argv[len(env.commands.driver)] == "drive"
        code = scaling.main(argv[len(env.commands.driver):], commands=env.commands)
        assert code == 0
        return os.getpid()
    check = env.preflight(request)
    assert scaling.launch(request, check, env.commands, spawn=spawn, ready_timeout=5) == 0
    assert "Running: state done" in capsys.readouterr().out


def test_the_driver_runs_in_its_own_session(tmp_path):
    log = tmp_path / "logs" / "driver.log"
    pid = scaling.spawn_driver([sys.executable, "-c", "import os, time; print(os.getsid(0)); time.sleep(0.3)"], log)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not log.read_text().strip():
        time.sleep(0.02)
    assert int(log.read_text().split()[0]) == pid
    with pytest.raises(FileExistsError):
        scaling.spawn_driver([sys.executable, "-c", "pass"], log)


# -- process identity, status and stop -------------------------------------------------------------------------

def test_process_verdicts_cover_live_reused_mismatched_hidden_and_gone(tmp_path):
    process, _ = _sleeper(tmp_path)
    try:
        record = scaling.process_record(process.pid)
        assert record["pgid"] == process.pid and record["sid"] == process.pid
        assert scaling.check_process(record).kind == "alive"
        assert scaling.check_process({**record, "start_ticks": record["start_ticks"] + 1}).kind == "reused"
        assert scaling.check_process({**record, "argv": ["other"]}).kind == "mismatch"
        assert scaling.check_process({**record, "pid_namespace": "pid:[1]"}).kind == "no_view"
        assert scaling.check_process({**record, "host": "elsewhere"}).kind == "no_view"
        assert scaling.check_process({**record, "boot_id": "earlier-boot"}).kind == "gone"
    finally:
        process.kill()
        process.wait()
    assert scaling.check_process(record).kind == "gone"


def _running_run(env, process, log):
    request = env.request(epochs=1)
    check = env.preflight(request)
    scaling.create_run(request, check)
    files = request.files
    files.train_dir.mkdir()
    record = {**scaling.process_record(process.pid), "label": "train", "log": str(log),
              "gpus": [{"index": "1", "uuid": UUIDS[1]}]}
    scaling.write_json_atomic(files.active_json, record)
    scaling.write_json_atomic(files.manifest_json, {"expected_steps": BATCHES, "start_utc": scaling.utc_now()})
    files.set_state("training", pid=process.pid)
    return request, record


def test_status_verifies_a_live_worker_and_reports_reused_pids(env, tmp_path):
    process, log = _sleeper(tmp_path)
    try:
        request, record = _running_run(env, process, log)
        _set_gpus(env.smi_dir, apps=[(UUIDS[1], process.pid)])
        text, verdict = scaling.status_text(env.layout, request.params.run, env.host, interval=0.3)
        assert verdict == "RUNNING", text
        assert f"pid {process.pid} on {UUIDS[1]}" in text and "Log progress over 0.3 s: advanced" in text
        _set_gpus(env.smi_dir, apps=[(UUIDS[3], process.pid)])
        text, _ = scaling.status_text(env.layout, request.params.run, env.host, interval=0.1)
        assert "NOT the reserved GPU" in text
        os.kill(process.pid, signal.SIGSTOP)
        try:
            text, verdict = scaling.status_text(env.layout, request.params.run, env.host, interval=0.2)
        finally:
            os.kill(process.pid, signal.SIGCONT)
        assert verdict == "ALIVE_NO_PROGRESS" and f"{process.pid}:T" in text
        scaling.write_json_atomic(request.files.active_json, {**record, "start_ticks": record["start_ticks"] - 1})
        text, verdict = scaling.status_text(env.layout, request.params.run, env.host, interval=0.1)
        assert verdict == "NOT_RUNNING" and "belongs to another process" in text
        scaling.write_json_atomic(request.files.active_json, {**record, "pid_namespace": "pid:[1]"})
        text, verdict = scaling.status_text(env.layout, request.params.run, env.host, interval=0.1)
        assert verdict == "UNVERIFIED" and "not verified" in text  # main-ready: allow status verdict under test
    finally:
        process.kill()
        process.wait()
    scaling.write_json_atomic(request.files.active_json, record)
    request.files.mark("train", "failed", "trainer exited with code -9")
    request.files.set_state("failed", stage="train", reason="trainer exited with code -9")
    assert scaling.status_text(env.layout, request.params.run, env.host, interval=0.1)[1] == "FAILED"


def test_stop_terminates_only_a_verified_group(env, tmp_path):
    process, log = _sleeper(tmp_path)
    try:
        request, record = _running_run(env, process, log)
        messages = []
        scaling.write_json_atomic(request.files.active_json, {**record, "start_ticks": record["start_ticks"] + 7})
        assert scaling.stop_run(env.layout, request.params.run, env.host, out=messages.append) == 0
        assert process.poll() is None and "not running (reused" in messages[0]
        scaling.write_json_atomic(request.files.active_json, {**record, "argv": ["python", "something-else"]})
        assert scaling.stop_run(env.layout, request.params.run, env.host, out=messages.append) == 2
        assert process.poll() is None and messages[-1].startswith("REFUSED")
        scaling.write_json_atomic(request.files.active_json, {**record, "pid_namespace": "pid:[1]"})
        assert scaling.stop_run(env.layout, request.params.run, env.host, out=messages.append) == 2
        assert process.poll() is None
        scaling.write_json_atomic(request.files.active_json, record)
        messages.clear()
        assert scaling.stop_run(env.layout, request.params.run, env.host, timeout=10, poll=0.05,
                                out=messages.append) == 0
        assert process.wait(timeout=10) == -signal.SIGTERM
        assert any(m.startswith("SIGTERM -> active process") for m in messages)
        assert scaling.stop_run(env.layout, request.params.run, env.host, out=messages.append) == 0
        assert "nothing to stop" in messages[-1]
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_a_stop_plan_names_the_verified_group_and_signals_nothing(env, tmp_path):
    process, log = _sleeper(tmp_path)
    try:
        request, record = _running_run(env, process, log)
        messages = []
        assert scaling.stop_run(env.layout, request.params.run, env.host, out=messages.append, plan=True) == 0
        assert process.poll() is None
        assert any(m.startswith("PLAN: would send SIGTERM to active process") for m in messages)
        assert not any(m.startswith("SIGTERM ->") for m in messages)
        scaling.write_json_atomic(request.files.active_json, {**record, "argv": ["python", "something-else"]})
        messages.clear()
        assert scaling.stop_run(env.layout, request.params.run, env.host, out=messages.append, plan=True) == 2
        assert messages[-1].startswith("REFUSED") and process.poll() is None  # the plan refuses what a real stop refuses
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_stop_escalates_to_kill_for_a_group_that_ignores_term(env, tmp_path):
    log = tmp_path / "stubborn.log"
    with open(log, "w") as handle:
        process = subprocess.Popen([sys.executable, "-c", "import signal, time\nsignal.signal(signal.SIGTERM, "
                                    "signal.SIG_IGN)\nprint('ready', flush=True)\nwhile True: time.sleep(0.05)"],
                                   stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and "ready" not in log.read_text():
        time.sleep(0.02)
    try:
        request, _ = _running_run(env, process, log)
        messages = []
        assert scaling.stop_run(env.layout, request.params.run, env.host, timeout=0.5, poll=0.05,
                                out=messages.append) == 0
        assert process.wait(timeout=10) == -signal.SIGKILL
        assert any(m.startswith("SIGKILL -> active process") for m in messages)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


# -- pilot -----------------------------------------------------------------------------------------------------

def _pilot_run(env, lr, final_val, *, done=True):
    request = env.request(epochs=1, lr=lr, stages="train", pilot=True)
    check = env.preflight(request)
    scaling.create_run(request, check)
    train = request.files.train_dir
    (train / "csv_logs" / "version_0").mkdir(parents=True)
    with open(train / "csv_logs" / "version_0" / "metrics.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "step", "train_total_loss_step", "val_total_loss"])
        writer.writeheader()
        writer.writerows([{"epoch": 0, "step": s, "train_total_loss_step": 1.0, "val_total_loss": ""}
                          for s in range(BATCHES)] + [{"epoch": 0, "step": BATCHES - 1, "val_total_loss": final_val}])
    (train / "process.json").write_text(json.dumps({"argv": ["train", "--lr", scaling.lr_text(lr),
                                                             "--max-epochs", "1"]}))
    scaling.write_json_atomic(request.files.manifest_json, {"csv_first_version": 0})
    if done:
        request.files.mark("train", "done")
    return request


def test_pilot_pick_prefers_the_lower_learning_rate_on_ties_and_flags_the_grid_edge(env):
    for lr, val in ((0.000125, 0.9), (0.00025, 0.5), (0.0005, 0.5)):
        _pilot_run(env, lr, val)
    messages = []
    assert scaling.pilot_pick(env.layout, SIZE, 42, out=messages.append) == 0
    assert messages[-1].startswith("CHOSEN_LR 0.00025")
    _pilot_run(env, 0.001, 0.1)
    assert scaling.pilot_pick(env.layout, SIZE, 42, out=messages.append) == 3
    assert messages[-2].startswith("CHOSEN_LR 0.001") and messages[-1].startswith("EDGE")


def test_pilot_pick_refuses_unfinished_and_failed_runs(env):
    _pilot_run(env, 0.00025, 0.5)
    _pilot_run(env, 0.0005, 0.4, done=False)
    messages = []
    assert scaling.pilot_pick(env.layout, SIZE, 42, out=messages.append) == 1
    assert "without a finished train stage" in messages[-1]
    scaling.RunFiles(env.layout.run_dir("pilot6m_s42_lr0.0005", pilot=True)).mark("train", "failed", "crash")
    assert scaling.pilot_pick(env.layout, SIZE, 42, out=messages.append) == 0
    assert messages[-1].startswith("CHOSEN_LR 0.00025")
    assert scaling.pilot_pick(env.layout, "30m", 42, out=messages.append) == 1


def test_pilot_launches_one_training_only_run_per_gpu(env):
    launched = []

    def spawn(argv, log):
        launched.append(argv)
        scaling.main(argv[len(env.commands.driver):], commands=env.commands)
        return os.getpid()
    common = ["--size", SIZE, "--seed", "42", "--epochs", "1", "--outputs-root", str(env.layout.outputs_root),
              "--log-dir", str(env.layout.log_dir), "--lock-dir", str(env.layout.lock_dir),
              "--nvidia-smi", str(env.smi_dir / "nvidia-smi")]
    with pytest.raises(SystemExit):
        scaling.build_parser().parse_args(["pilot"])
    assert scaling.main(["pilot", "--lrs", "0.001", "0.002", "--gpus", "1"] + common, commands=env.commands) == 2
    # taking every GPU only warns: the operator chose them
    assert scaling.main(["pilot", "--lrs", "0.016", "0.032", "0.064", "0.128", "--gpus", "0", "1", "2", "3"]
                        + common, commands=env.commands, spawn=spawn) == 0
    assert len(launched) == 4
    launched.clear()
    assert scaling.main(["pilot", "--lrs", "0.001", "0.002", "--gpus", "1", "2"] + common, commands=env.commands,
                        spawn=spawn) == 0
    assert [argv[argv.index("--train-gpu") + 1] for argv in launched] == ["1", "2"]
    assert all("--pilot" in argv and argv[argv.index("--stages") + 1] == "train" for argv in launched)
    for lr in ("0.001", "0.002"):
        files = scaling.RunFiles(env.layout.run_dir(f"pilot6m_s42_lr{lr}", pilot=True))
        assert files.done("train") and files.marker("snapshot") is None


# -- end to end: a detached driver process -----------------------------------------------------------------------

DRIVER_WRAPPER = r'''
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.environ["SCALING_TEST_REPO"])
from core import scaling

scaling.GpuHost.assigned = lambda self, proc=None: {}

setup = json.loads(os.environ["SCALING_TEST_SETUP"])


def info(size):
    return scaling.ConfigInfo(path=f"core/pretraining_config_scale_{size}.yaml", sha256="0" * 64,
                              resolved_sha256="1" * 64, parameter_counts=scaling.EXPECTED_PARAMETERS[size],
                              batches_per_epoch=setup["batches"], checkpoint_every_n_epochs=0)


def progress(path):
    record = json.loads(Path(path).read_text())
    return record["epoch"], record["global_step"]


def snapshot(ckpt, name, *, root, config_path, notes):
    destination = Path(root) / "models" / name
    destination.mkdir(parents=True)
    (destination / "card.json").write_text(json.dumps({"sha256": scaling.sha256_file(ckpt)}))
    return destination


commands = scaling.Commands(train=[sys.executable, setup["trainer"]], run_all=[sys.executable, setup["run_all"]],
                            env_check=[sys.executable, "-c", "pass"], snapshot=snapshot, inspect_config=info,
                            checkpoint_progress=progress, git_state=lambda: ("c0ffee", False),
                            driver=[sys.executable, os.path.abspath(__file__)])
sys.exit(scaling.main(sys.argv[1:], commands=commands))
'''


@pytest.fixture
def detached(env, monkeypatch):
    wrapper = env.tmp / "scripts" / "driver_wrapper.py"
    wrapper.write_text(DRIVER_WRAPPER)
    monkeypatch.setenv("SCALING_TEST_REPO", str(scaling.REPO_ROOT))
    monkeypatch.setenv("SCALING_TEST_SETUP", json.dumps({
        "batches": BATCHES, "trainer": env.commands.train[1], "run_all": env.commands.run_all[1]}))
    env.commands.driver = [sys.executable, str(wrapper)]
    argv = ["run", "--size", SIZE, "--seed", "42", "--lr", "0.00025", "--epochs", "1", "--train-gpu", "1",
            "--eval-gpus", "2", "--eval-tasks", "ec", "--heads", "linear,mlp", "--ready-timeout", "60",
            "--outputs-root", str(env.layout.outputs_root), "--log-dir", str(env.layout.log_dir),
            "--lock-dir", str(env.layout.lock_dir), "--nvidia-smi", str(env.smi_dir / "nvidia-smi")]
    files = scaling.RunFiles(env.layout.run_dir("scale6m_s42_lr0.00025", pilot=False))
    yield argv, files
    for path in (files.active_json, files.driver_json):
        record = scaling.read_json(path)
        if record and scaling.check_process(record).kind == "alive":
            os.killpg(record["pgid"], signal.SIGKILL)


def _wait_for(predicate, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def test_process_record_waits_for_the_command_line_of_a_fresh_child(monkeypatch):
    real = scaling.read_proc
    calls = []

    def read_proc(pid, *args, **kwargs):
        info = real(pid, *args, **kwargs)
        calls.append(1)
        return dataclasses.replace(info, argv=()) if len(calls) < 4 else info   # the first reads see an empty command line

    monkeypatch.setattr(scaling, "read_proc", read_proc)
    assert scaling.process_record(os.getpid())["argv"] == list(real(os.getpid()).argv) != []
    assert len(calls) == 4


def test_detached_driver_runs_every_stage(env, detached, capsys):
    argv, files = detached
    assert scaling.main(argv, commands=env.commands) == 0
    assert _wait_for(lambda: (scaling.read_json(files.state_json) or {}).get("state") in ("done", "failed"))
    state = scaling.read_json(files.state_json)
    assert state["state"] == "done", (state, sorted(env.layout.log_dir.iterdir()))
    # "done" is written inside the driver's try block, ended_utc by its finally block a moment later (after the GPU release)
    assert _wait_for(lambda: (scaling.read_json(files.driver_json) or {}).get("ended_utc"))
    driver = scaling.read_json(files.driver_json)
    assert driver["pid"] == driver["pgid"] == driver["sid"] and driver["ended_utc"]
    assert len(env.eval_calls()) == 1 and not list(env.layout.lock_dir.glob("*.json"))
    assert "Run scale6m_s42_lr0.00025: driver pid" in capsys.readouterr().out


def test_detached_driver_status_and_stop(env, detached, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_MODE", "sleep")
    argv, files = detached
    assert scaling.main(argv, commands=env.commands) == 0
    assert scaling.read_json(files.state_json)["state"] == "training"
    worker = scaling.read_json(files.active_json)
    assert worker["pid"] == worker["pgid"] and worker["argv"][worker["argv"].index("--output-dir") + 1] == str(files.train_dir)
    assert json.loads(env.locks.path(UUIDS[1]).read_text())["run"] == "scale6m_s42_lr0.00025"
    _set_gpus(env.smi_dir, apps=[(UUIDS[1], worker["pid"])])
    text, verdict = scaling.status_text(env.layout, "scale6m_s42_lr0.00025", env.host, interval=0.5)
    assert verdict == "RUNNING", text
    assert "Driver: alive" in text
    messages = []
    assert scaling.stop_run(env.layout, "scale6m_s42_lr0.00025", env.host, timeout=30, poll=0.1,
                            out=messages.append) == 0, messages
    assert "Resume points (newest first): none" in messages
    assert _wait_for(lambda: (scaling.read_json(files.state_json) or {}).get("state") == "failed")
    assert files.marker("train")["status"] == "failed"
    assert scaling.check_process(worker).kind == "gone"
    assert not list(env.layout.lock_dir.glob("*.json"))
    text, verdict = scaling.status_text(env.layout, "scale6m_s42_lr0.00025", env.host, interval=0.1)
    assert verdict == "FAILED"


# -- resume ------------------------------------------------------------------------------------------------------

def _crashed_run(env, monkeypatch, *, epochs=5, crash_after=3, milestones="1", resume_every=2):
    """A run whose stand-in trainer exits 3 after ``crash_after`` epochs (resume checkpoints every ``resume_every``)."""
    monkeypatch.setenv("FAKE_CRASH_AFTER", str(crash_after))
    request = env.request(epochs=epochs, milestones=milestones, resume_every=resume_every)
    code, _ = env.drive(request)
    assert code == 1 and "exited with code 3" in request.files.marker("train")["reason"]
    monkeypatch.delenv("FAKE_CRASH_AFTER")
    return request


def test_an_interrupted_train_stage_resumes_from_its_newest_epoch_boundary_checkpoint(env, monkeypatch):
    request = _crashed_run(env, monkeypatch)
    train = request.files.train_dir
    assert sorted(p.name for p in train.glob("resume-epoch-*")) == ["resume-epoch-002.ckpt",
                                                                    "resume-epoch-002.ready.json"]
    # what the interrupted trainer leaves behind besides its checkpoints
    for name in ("last.ckpt", "best-checkpoint-epoch=01-val_total_loss=0.5000.ckpt",
                 "best-checkpoint-epoch=02-val_total_loss=0.4000.ckpt", ".epoch-004.ckpt.partial",
                 "resume-epoch-004.ckpt"):
        (train / name).write_text("{}")
    again = env.request(epochs=5, milestones="1", resume_every=2)
    check = env.preflight(again)
    assert check.ok, check.text()
    assert check.resume["kind"] == "auto" and check.resume["completed_epochs"] == 2
    assert check.resume["path"] == str(train / "resume-epoch-002.ckpt")
    assert "continues from" in [c for c in check.checks if c.name == "resume"][0].detail
    code, messages = env.drive(again)
    assert code == 0, messages
    files = again.files
    assert [files.marker(stage)["status"] for stage in scaling.STAGES] == ["done"] * 3
    process = json.loads((train / "process.json").read_text())
    argv = process["argv"]
    assert argv[argv.index("--ckpt-path") + 1] == str(train / "resume-epoch-002.ckpt")
    assert argv[argv.index("--resume-every") + 1] == "2" and argv[argv.index("--resume-keep") + 1] == "2"
    assert process["train_marker_at_start"]["status"] == "running"     # the failed stage runs again
    manifest = json.loads(files.manifest_json.read_text())
    entry, = manifest["resumes"]
    assert entry["kind"] == "auto" and entry["completed_epochs"] == 2 and entry["global_step"] == 2 * BATCHES
    assert entry["sha256"] == scaling.sha256_file(train / "resume-epoch-002.ckpt")
    assert manifest["start_step"] == 2 * BATCHES and manifest["expected_steps"] == 5 * BATCHES
    assert entry["previous_log"] and entry["previous_log"] != manifest["log_path"]
    superseded = sorted(Path(path).name for path in entry["superseded"])
    assert superseded == [".epoch-004.ckpt.partial", "best-checkpoint-epoch=02-val_total_loss=0.4000.ckpt",
                          "last.ckpt", "resume-epoch-004.ckpt"]
    assert all(Path(path).parent == train / "superseded" / "attempt-1" for path in entry["superseded"])
    assert (train / "best-checkpoint-epoch=01-val_total_loss=0.5000.ckpt").is_file()
    assert sorted(p.name for p in (train / "csv_logs").iterdir()) == ["version_0", "version_1"]
    # the run is finished: a re-run skips every stage, a changed parameter set is still refused
    assert env.drive(env.request(epochs=5, milestones="1", resume_every=2))[0] == 0
    assert "another parameter set" in _failed(env.preflight(env.request(epochs=6, milestones="1")),
                                              "run directory")[0].detail


def test_a_resume_is_refused_without_a_valid_newest_checkpoint_and_never_falls_back(env, monkeypatch):
    request = _crashed_run(env, monkeypatch, epochs=6, crash_after=5, resume_every=2)
    train = request.files.train_dir
    newest = train / "resume-epoch-004.ckpt"
    record = json.loads(newest.read_text())
    newest.write_text(json.dumps({**record, "arch": "W48"}))
    detail = _failed(env.preflight(env.request(epochs=6, milestones="1")), "resume")[0].detail
    assert "resume-epoch-004.ckpt cannot continue" in detail and "differs from the ready marker" in detail
    assert "an older checkpoint is not used" in detail
    for path in train.glob("resume-epoch-*"):
        path.unlink()
    (train / "epoch-001.ckpt").unlink()
    detail = _failed(env.preflight(env.request(epochs=6, milestones="1")), "resume")[0].detail
    assert "no epoch-boundary checkpoint" in detail and "start a new RUN" in detail


def test_a_resume_after_non_finite_values_is_refused(env, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_MODE", "nan")
    request = env.request(epochs=2, resume_every=1)
    assert env.drive(request)[0] == 1
    assert "non-finite" in _failed(env.preflight(env.request(epochs=2)), "run directory")[0].detail


def _source_checkpoint(env, completed, **fields):
    path = env.tmp / "elsewhere" / f"epoch-{completed:03d}.ckpt"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"epoch": completed - 1, "global_step": completed * BATCHES,
                                "completed": completed, **fields}))
    return path


def test_ckpt_continues_a_new_run_and_records_its_lineage(env):
    source = _source_checkpoint(env, 2)
    request = env.request(epochs=4, milestones="3", ckpt=str(source), run="continued", eval_snapshots="all")
    check = env.preflight(request)
    assert check.ok, check.text()
    assert check.resume["kind"] == "checkpoint" and check.resume["completed_epochs"] == 2
    code, messages = env.drive(request)
    assert code == 0, messages
    files = request.files
    argv = json.loads((files.train_dir / "process.json").read_text())["argv"]
    assert argv[argv.index("--ckpt-path") + 1] == str(source) and argv[argv.index("--max-epochs") + 1] == "4"
    record = json.loads(files.run_json.read_text())
    assert record["params"]["ckpt"] == str(source)
    assert record["source_checkpoint"]["sha256"] == scaling.sha256_file(source)
    manifest = json.loads(files.manifest_json.read_text())
    assert manifest["source_checkpoint"]["path"] == str(source) and manifest["start_step"] == 2 * BATCHES
    assert manifest["resumes"][0]["kind"] == "checkpoint" and manifest["resumes"][0]["superseded"] == []
    assert sorted(p.name for p in files.train_dir.glob("epoch-*.ckpt")) == ["epoch-003.ckpt", "epoch-004.ckpt"]
    assert [call[1] for call in env.eval_calls()] == ["continued_epoch4", "continued_epoch3"]
    text, _ = scaling.status_text(env.layout, "continued", env.host, interval=0.01)
    assert f"Source checkpoint (CKPT): {source}" in text and "Resume 1 (checkpoint" in text


def test_ckpt_checks_hard_and_soft_problems(env):
    def detail(request):
        return _failed(env.preflight(request), "resume")[0].detail
    source = _source_checkpoint(env, 2)
    assert "total target" in detail(env.request(epochs=2, ckpt=str(source), run="r1"))
    assert "MILESTONES [1, 2]" in detail(env.request(epochs=4, milestones="1,2", ckpt=str(source), run="r2"))
    assert "architecture differs" in detail(env.request(epochs=4, ckpt=str(_source_checkpoint(env, 1, arch="W48")),
                                                        run="r3"))
    other = _source_checkpoint(env, 3, seed=7, max_epochs=10)
    text = detail(env.request(epochs=4, ckpt=str(other), run="r4"))
    assert "FORCE=1 accepts the seed check" in text and "FORCE=1 accepts the schedule_length check" in text
    forced = env.request(epochs=4, ckpt=str(other), run="r4", force=True)
    check = env.preflight(forced)
    assert check.ok and set(check.resume["forced"]) == {"seed", "schedule_length"}
    assert "FORCED: seed" in [c for c in check.checks if c.name == "resume"][0].detail
    assert "no such file" in detail(env.request(epochs=4, ckpt=str(env.tmp / "missing.ckpt"), run="r5"))


def test_later_stages_do_not_need_the_ckpt_source_once_training_is_done(env):
    source = _source_checkpoint(env, 1)
    assert env.drive(env.request(epochs=3, ckpt=str(source), run="continued", stages="train"))[0] == 0
    source.unlink()
    argv = ["run", "--size", SIZE, "--seed", "42", "--lr", "0.00025", "--epochs", "3", "--run", "continued",
            "--stages", "snapshot,eval", "--eval-gpus", "2"]             # CKPT comes from run.json
    request = scaling.request_from_args(scaling.build_parser().parse_args(argv), env.layout)
    assert request.params.ckpt == str(source)
    drive = scaling.driver_argv(env.commands, request)
    scaling.request_from_args(scaling.build_parser().parse_args(drive[len(env.commands.driver):]), env.layout)
    code, messages = env.drive(request)
    assert code == 0, messages


def test_a_resume_needs_the_ckpt_source_only_without_an_own_checkpoint(env, monkeypatch):
    source = _source_checkpoint(env, 1)
    options = {"epochs": 5, "ckpt": str(source), "stages": "train", "resume_every": 1}
    monkeypatch.setenv("FAKE_CRASH_AFTER", "3")
    assert env.drive(env.request(run="own", **options))[0] == 1
    monkeypatch.delenv("FAKE_CRASH_AFTER")
    monkeypatch.setenv("FAKE_TRAIN_MODE", "crash")
    assert env.drive(env.request(run="none", **options))[0] == 1
    monkeypatch.delenv("FAKE_TRAIN_MODE")
    source.unlink()
    assert "no such file" in _failed(env.preflight(env.request(run="none", **options)), "resume")[0].detail
    request = env.request(run="own", **options)
    check = env.preflight(request)
    assert check.ok and check.resume["kind"] == "auto" and check.resume["completed_epochs"] == 3, check.text()
    assert env.drive(request)[0] == 0


def test_plan_shows_the_resume_source_epochs_left_and_eta(env, monkeypatch, capsys):
    request = _crashed_run(env, monkeypatch)
    bench = env.tmp / "bench.json"
    bench.write_text(json.dumps({"compute_step_seconds_after_warmup": {"count": 100, "mean": 0.25, "median": 0.25,
                                                                       "p50": 0.25, "p90": 0.3},
                                 "cuda_available": True, "guard_failures": []}))
    argv = ["run", "--size", SIZE, "--seed", "42", "--lr", "0.00025", "--epochs", "5", "--train-gpu", "1",
            "--eval-gpus", "2", "--milestones", "1", "--eval-tasks", "ec", "--heads", "linear,mlp",
            "--resume-every", "2", "--plan", "--bench", str(bench),
            "--outputs-root", str(env.layout.outputs_root), "--log-dir", str(env.layout.log_dir),
            "--lock-dir", str(env.layout.lock_dir), "--nvidia-smi", str(env.smi_dir / "nvidia-smi")]
    before = sorted(str(p) for p in env.tmp.rglob("*"))
    assert scaling.main(argv, commands=env.commands) == 0
    text = capsys.readouterr().out
    train = request.files.train_dir
    assert f"--ckpt-path {train / 'resume-epoch-002.ckpt'}" in text
    assert "Resume: continues from" in text and "trains epochs 3..5" in text
    assert "3 epochs left" in text and "superseded" in text
    assert sorted(str(p) for p in env.tmp.rglob("*")) == before            # PLAN=1 writes nothing


def test_status_and_stop_show_the_resume_points(env, monkeypatch, tmp_path):
    request = _crashed_run(env, monkeypatch)
    text, verdict = scaling.status_text(env.layout, request.params.run, env.host, interval=0.01)
    assert verdict == "FAILED"
    assert "Resume points (newest first): resume-epoch-002.ckpt (2 epochs), epoch-001.ckpt (1 epochs)" in text
    assert "RESUME=auto" in text
    messages = []
    assert scaling.stop_run(env.layout, request.params.run, env.host, out=messages.append) == 0
    assert "nothing to stop" in messages[-1]


def test_required_disk_counts_the_resume_checkpoints():
    params = scaling.make_params(size=SIZE, seed=1, lr=1e-3, epochs=10)
    config = _config_info()
    per = config.parameter_counts["total"] * scaling.CHECKPOINT_BYTES_PER_PARAMETER
    assert scaling.required_disk_bytes(params, config, 2) - scaling.required_disk_bytes(params, config) == 3 * per


# -- GPU rule exception and deferred evaluation ------------------------------------------------------------------

def test_keep_free_zero_takes_the_last_idle_gpu_and_warns_about_other_runs(env, capsys):
    _set_gpus(env.smi_dir, apps=[(UUIDS[0], 999999), (UUIDS[2], 999998), (UUIDS[3], 999997)])
    assert env.preflight(env.request(stages="train")).ok
    capsys.readouterr()
    check = env.preflight(env.request(stages="train", keep_free=0))
    assert check.ok, check.text()
    assert "KEEP_FREE=0" in [c for c in check.checks if c.name == "GPUs"][0].detail
    # a process of this user on another GPU, or a live reservation of this user, only warns
    _set_gpus(env.smi_dir, apps=[(UUIDS[0], os.getpid()), (UUIDS[2], 999998), (UUIDS[3], 999997)])
    assert env.preflight(env.request(stages="train", keep_free=0)).ok
    assert f"process {os.getpid()}" in capsys.readouterr().out
    _set_gpus(env.smi_dir, apps=[(UUIDS[2], 999998), (UUIDS[3], 999997)])
    gpu = env.host.gpus()[0]
    env.locks.acquire(lambda: ([], [gpu]), run="mine", purpose="train", owner=scaling.process_record(os.getpid()))
    assert env.preflight(env.request(stages="train", keep_free=0)).ok
    assert "reserved by run 'mine'" in capsys.readouterr().out
    env.locks.release([gpu.uuid], scaling.process_record(os.getpid()))
    # a busy GPU is still refused
    _set_gpus(env.smi_dir, memory=(0, 5000, 0, 0))
    assert "memory used 5000" in _failed(env.preflight(env.request(stages="train", keep_free=0)), "GPUs")[0].detail
    argv = ["run", "--size", SIZE, "--seed", "42", "--lr", "0.00025", "--epochs", "1", "--train-gpu", "1",
            "--stages", "train", "--keep-free", "0", "--plan", "--outputs-root", str(env.layout.outputs_root),
            "--log-dir", str(env.layout.log_dir), "--lock-dir", str(env.layout.lock_dir),
            "--nvidia-smi", str(env.smi_dir / "nvidia-smi")]
    scaling.main(argv, commands=env.commands)
    assert "KEEP_FREE=0 lets the run take the last idle GPU" in capsys.readouterr().out


def test_keep_free_zero_drives_a_run_on_the_last_idle_gpu(env):
    _set_gpus(env.smi_dir, apps=[(UUIDS[0], 999999), (UUIDS[2], 999998), (UUIDS[3], 999997)])
    request = env.request(epochs=1, stages="train,snapshot", eval_gpus="", keep_free=0)
    code, messages = env.drive(request)
    assert code == 0, messages
    assert request.files.done("snapshot")


def test_train_and_snapshot_without_eval_gpus_then_eval_later(env, monkeypatch):
    monkeypatch.delenv("MIND_RESULTS_ROOT")
    request = env.request(epochs=2, milestones="1", stages="train,snapshot", eval_gpus="")
    code, messages = env.drive(request)
    assert code == 0, messages
    assert request.files.done("train") and request.files.done("snapshot") and request.files.marker("eval") is None
    assert env.eval_calls() == []
    monkeypatch.setenv("MIND_RESULTS_ROOT", str(env.tmp / "results"))
    later = env.request(epochs=2, milestones="1", stages="eval", eval_gpus="3", eval_snapshots="all")
    code, messages = env.drive(later)
    assert code == 0, messages
    assert [call[1] for call in env.eval_calls()] == ["scale6m_s42_lr0.00025_epoch2", "scale6m_s42_lr0.00025_epoch1"]


def test_the_driver_command_line_carries_the_resume_settings(env):
    source = _source_checkpoint(env, 2)
    request = env.request(epochs=4, ckpt=str(source), resume="no", force=True, resume_every=3, resume_keep=4,
                          keep_free=0)
    request.resume_source = {"kind": "checkpoint", "path": str(source), "sha256": "ab" * 32, "completed_epochs": 2,
                             "global_step": 8, "rng_state": False, "forced": {"seed": "why"}, "notes": []}
    argv = scaling.driver_argv(env.commands, request)
    args = scaling.build_parser().parse_args(argv[len(env.commands.driver):])
    again = scaling.request_from_args(args, env.layout)
    assert again.params == request.params and again.resume_source == request.resume_source
    assert (again.resume, again.force, again.resume_every, again.resume_keep, again.keep_free) == ("no", True, 3, 4, 0)


# -- random-init control: probes everywhere, fine-tuning on a subset ----------------------------------------------

def _matrix(snapshots="all", milestone_heads=None, **kwargs):
    params = scaling.make_params(size=SIZE, seed=42, lr=0.00025, epochs=2, milestones="1", **kwargs)
    jobs = scaling.eval_jobs(params, scaling.selected_snapshots(params, snapshots), milestone_heads)
    return [(job.label, job.extra, job.tasks, job.heads) for job in jobs]


def test_the_default_control_fine_tunes_only_the_decisive_tasks():
    final, control = "scale6m_s42_lr0.00025_epoch2", "scale6m_s42_lr0.00025_epoch2.random_init"
    jobs = _matrix(eval_tasks="all")
    assert jobs == [
        (final, ["--model", final], "all", "linear,mlp,finetune"),
        (f"{control}.probe", ["--model", control], "all", "linear,mlp"),
        (f"{control}.finetune", ["--model", control], scaling.RI_FINETUNE_DEFAULT, "finetune"),
        (f"{final}.compare", ["--model", final, "--compare-to", control], "all", "linear,mlp"),
        ("scale6m_s42_lr0.00025_epoch1", ["--model", "scale6m_s42_lr0.00025_epoch1"], "all", "linear,mlp")]
    # the subset is intersected with the evaluated tasks
    jobs = _matrix(eval_tasks="ec,mn_bbbp,mn_esol,rsr")
    assert jobs[2] == (f"{control}.finetune", ["--model", control], "ec,mn_esol", "finetune")
    assert jobs[1][2] == jobs[3][2] == "ec,mn_bbbp,mn_esol,rsr"


def test_all_keeps_one_compare_run_and_a_custom_list_overrides():
    final = "scale6m_s42_lr0.00025_epoch2"
    assert _matrix(eval_tasks="ec,fold", ri_finetune_tasks="all")[0] == (
        final, ["--model", final, "--compare-to", f"{final}.random_init"], "ec,fold", "linear,mlp,finetune")
    assert len(_matrix(eval_tasks="ec,fold", ri_finetune_tasks="all")) == 2
    assert len(_matrix("final", eval_tasks="ec,fold", ri_finetune_tasks="all")) == 1
    custom = _matrix(eval_tasks="ec,fold,mn_tox21,mn_bace", ri_finetune_tasks="fold,molnet")
    assert custom[2][2:] == ("fold,mn_tox21,mn_bace", "finetune")
    # without a probe head the comparison runs on the fine-tuned subset; without finetune there is no split
    only_ft = _matrix("final", eval_tasks="ec,fold", heads="finetune", ri_finetune_tasks="fold")
    assert [job[0] for job in only_ft[:3]] == [final, f"{final}.random_init.finetune", f"{final}.compare"]
    assert only_ft[2][2:] == ("fold", "finetune")
    assert len(_matrix(eval_tasks="ec", heads="linear,mlp")) == 2


def test_unknown_and_pair_tasks_are_refused_for_the_control_fine_tune():
    with pytest.raises(scaling.ScalingError, match="unknown task"):
        scaling.make_params(size=SIZE, seed=1, lr=1e-3, epochs=2, ri_finetune_tasks="ec,nope")
    for tasks in ("rnalig_robin", "rnalig", "ec,rnalig_biosensor"):
        with pytest.raises(scaling.ScalingError, match="pair tasks"):
            scaling.make_params(size=SIZE, seed=1, lr=1e-3, epochs=2, ri_finetune_tasks=tasks)
    with pytest.raises(scaling.ScalingError, match="no evaluated task is left"):
        scaling.make_params(size=SIZE, seed=1, lr=1e-3, epochs=2, eval_tasks="ec", heads="finetune",
                            ri_finetune_tasks="fold")


def test_the_eval_stage_runs_the_matrix_and_a_rerun_skips_finished_jobs(env):
    params = dict(epochs=1, eval_gpus="2")
    request = env.request(**params)
    request = scaling.Request(**{**request.__dict__, "params": scaling.make_params(
        size=SIZE, seed=42, lr=0.00025, epochs=1, eval_tasks="ec,fold,mn_bbbp", heads="linear,finetune")})
    check = env.preflight(request)
    assert check.ok, check.text()
    scaling.create_run(request, check)
    driver = scaling.Driver(request, env.commands, env.host, env.locks, poll=0.05, out=lambda m: None)
    assert driver.run() == 0
    calls = [(call[1], call[call.index("--tasks") + 1], call[call.index("--heads") + 1], "--compare-to" in call)
             for call in env.eval_calls()]
    final = "scale6m_s42_lr0.00025_epoch1"
    assert calls == [(final, "ec,fold,mn_bbbp", "linear,finetune", False),
                     (f"{final}.random_init", "ec,fold,mn_bbbp", "linear", False),
                     (f"{final}.random_init", "ec,fold", "finetune", False),
                     (final, "ec,fold,mn_bbbp", "linear", True)]
    for label in (final, f"{final}.random_init.probe", f"{final}.random_init.finetune", f"{final}.compare"):
        assert request.files.done(f"eval_{label}")
    assert json.loads(request.files.run_json.read_text())["params"]["ri_finetune_tasks"] == scaling.RI_FINETUNE_DEFAULT


def test_plan_lists_the_job_matrix_and_the_estimated_saving(env, capsys):
    argv = ["run", "--size", SIZE, "--seed", "42", "--lr", "0.00025", "--epochs", "2", "--train-gpu", "1",
            "--eval-gpus", "2", "--eval-tasks", "ec,go_bp,mn_esol", "--plan",
            "--outputs-root", str(env.layout.outputs_root), "--log-dir", str(env.layout.log_dir),
            "--lock-dir", str(env.layout.lock_dir), "--nvidia-smi", str(env.smi_dir / "nvidia-smi")]
    assert scaling.main(argv, commands=env.commands) == 0
    text = capsys.readouterr().out
    assert "job matrix (4 run_all invocations)" in text
    assert "scale6m_s42_lr0.00025_epoch2.random_init.finetune: scale6m_s42_lr0.00025_epoch2.random_init; heads " \
           "finetune; tasks ec,mn_esol" in text
    assert "fine-tunes 2 of 3 fine-tunable evaluated tasks" in text and "saving about" in text
    expected = scaling.finetune_hours(["go_bp"])
    assert f"saving about {expected:.1f} h" in text and expected > 0


def test_a_run_recorded_before_the_control_subset_keeps_fine_tuning_everything(env):
    request = env.request(epochs=1, stages="train", run="older")
    check = env.preflight(request)
    scaling.create_run(request, check)
    record = json.loads(request.files.run_json.read_text())
    del record["params"]["ri_finetune_tasks"]
    request.files.run_json.write_text(json.dumps(record))
    assert scaling.recorded_params(record)["ri_finetune_tasks"] == "all"
    old = scaling.make_params(size=SIZE, seed=42, lr=0.00025, epochs=1, eval_tasks="ec", heads="linear,mlp",
                              run="older", ri_finetune_tasks="all")
    assert not _failed(env.preflight(scaling.Request(**{**request.__dict__, "params": old})), "run directory")
    assert "another parameter set" in _failed(env.preflight(request), "run directory")[0].detail


# -- final-snapshot evaluation by default, parameters from the record, advisory keep-free -----------------------

def _cli(env, *extra, stages="eval"):
    return ["run", "--size", SIZE, "--seed", "42", "--lr", "0.00025", "--epochs", "2", "--stages", stages,
            "--eval-gpus", "2", "--plan", "--outputs-root", str(env.layout.outputs_root),
            "--log-dir", str(env.layout.log_dir), "--lock-dir", str(env.layout.lock_dir),
            "--nvidia-smi", str(env.smi_dir / "nvidia-smi"), *extra]


FINAL = "scale6m_s42_lr0.00025_epoch2"


def test_only_the_final_snapshot_is_evaluated_by_default(env):
    results = env.tmp / "results"
    results.mkdir()
    (results / "comparisons.yaml").write_text("summary_models:\n  - other_model\n")
    request = env.request(epochs=2, milestones="1")
    code, messages = env.drive(request)
    assert code == 0, messages
    assert [call[1] for call in env.eval_calls()] == [FINAL]
    marker = request.files.marker("eval")
    assert marker["evaluated_snapshots"] == [FINAL] and marker["eval_snapshots"] == "final"
    assert marker["random_init_matrix"]["requested"] == scaling.RI_FINETUNE_DEFAULT
    assert marker["summary_models_added"] == [FINAL, f"{FINAL}.random_init"]
    import yaml
    assert yaml.safe_load((results / "comparisons.yaml").read_text())["summary_models"] == [
        "other_model", FINAL, f"{FINAL}.random_init"]
    assert "random_init_matrix" in json.loads(request.files.run_json.read_text())
    assert any("fine-tunes" in m for m in messages)


def test_the_snapshot_selector_adds_milestones_with_probe_heads_unless_heads_are_explicit(env):
    params = scaling.make_params(size=SIZE, seed=42, lr=0.00025, epochs=4, milestones="1,2,3", eval_tasks="ec",
                                 heads="linear,mlp,finetune")
    assert scaling.selected_snapshots(params, "final") == ()
    assert scaling.selected_snapshots(params, "all") == (1, 2, 3)
    assert scaling.selected_snapshots(params, "2 3,4") == (2, 3)
    for bad in ("5", "1,1", "x", ""):
        if bad == "":
            assert scaling.selected_snapshots(params, bad) == ()
            continue
        with pytest.raises(scaling.ScalingError, match="EVAL_SNAPSHOTS|integers"):
            scaling.selected_snapshots(params, bad)
    jobs = scaling.eval_jobs(params, (1, 2))
    later = [job for job in jobs if job.label.endswith(("_epoch1", "_epoch2"))]
    assert [(job.label[-6:], job.heads) for job in later] == [("epoch1", "linear,mlp"), ("epoch2", "linear,mlp")]
    explicit = scaling.eval_jobs(params, (1,), "linear,mlp,finetune")
    assert explicit[-1].heads == "linear,mlp,finetune"
    only_ft = scaling.make_params(size=SIZE, seed=42, lr=0.00025, epochs=4, milestones="1", eval_tasks="ec",
                                  heads="finetune")
    with pytest.raises(scaling.ScalingError, match="pass HEADS explicitly"):
        scaling.eval_jobs(only_ft, (1,))
    # the selector is not part of the run fingerprint
    assert "eval_snapshots" not in params.fingerprint


def test_the_selector_reaches_the_driver(env):
    request = env.request(epochs=2, milestones="1", eval_snapshots="1", milestone_heads="linear")
    args = scaling.build_parser().parse_args(scaling.driver_argv(env.commands, request)[len(env.commands.driver):])
    again = scaling.request_from_args(args, env.layout)
    assert (again.eval_snapshots, again.milestone_heads) == ("1", "linear")
    run_args = scaling.build_parser().parse_args(_cli(env, "--heads", "linear", "--eval-snapshots", "1",
                                                       "--milestones", "1"))
    given = scaling.request_from_args(run_args, env.layout)
    assert given.milestone_heads == "linear" and given.eval_snapshots == "1"
    none = scaling.request_from_args(scaling.build_parser().parse_args(_cli(env)), env.layout)
    assert none.milestone_heads is None and none.eval_snapshots == "final"


def test_a_command_that_leaves_parameters_out_takes_them_from_the_recorded_run(env, capsys):
    request = env.request(epochs=2, milestones="1")
    assert env.drive(request)[0] == 0
    capsys.readouterr()
    assert scaling.main(_cli(env), commands=env.commands) == 0
    text = capsys.readouterr().out
    assert "Taken from the recorded run.json (not given): milestones, eval_tasks, heads, ri_finetune_tasks" in text
    assert '"milestones": [1, 2]' in text and "[OK] run directory" in text
    # the same command for the later stages of a run whose train stage is done
    assert scaling.main(_cli(env, stages="snapshot,eval"), commands=env.commands) == 0
    capsys.readouterr()
    # an explicit parameter that differs from the record is still refused, with the recorded value named
    assert scaling.main(_cli(env, "--milestones", "2"), commands=env.commands) == 2
    refused = capsys.readouterr().out
    assert "milestones (recorded [1, 2], requested [2])" in refused and "leave a parameter out" in refused
    assert scaling.main(_cli(env, "--heads", "linear"), commands=env.commands) == 2
    assert "heads (recorded linear,mlp, requested linear)" in capsys.readouterr().out
    # the same values written out are accepted
    assert scaling.main(_cli(env, "--milestones", "1", "--eval-tasks", "ec", "--heads", "linear,mlp",
                             "--ri-finetune-tasks", scaling.RI_FINETUNE_DEFAULT),
                        commands=env.commands) == 0


def test_a_fresh_run_with_all_stages_plans_with_defaults_only(env, capsys):
    argv = ["run", "--size", SIZE, "--seed", "43", "--lr", "0.00025", "--epochs", "2", "--train-gpu", "1",
            "--eval-gpus", "2,3", "--plan", "--outputs-root", str(env.layout.outputs_root),
            "--log-dir", str(env.layout.log_dir), "--lock-dir", str(env.layout.lock_dir),
            "--nvidia-smi", str(env.smi_dir / "nvidia-smi")]
    assert scaling.main(argv, commands=env.commands) == 0
    text = capsys.readouterr().out
    assert "Taken from the recorded" not in text and "--checkpoint-epochs 2" in text
    assert "evaluated snapshots: scale6m_s43_lr0.00025_epoch2 (final); EVAL_SNAPSHOTS=final" in text
    assert "job matrix (4 run_all invocations)" in text and "--heads linear,mlp,finetune" in text


def test_the_keep_free_rule_warns_in_the_success_lines_and_never_refuses(env, capsys):
    _set_gpus(env.smi_dir, apps=[(UUIDS[0], 11), (UUIDS[2], 12), (UUIDS[3], 13)])
    check = env.preflight(env.request(stages="train"))
    assert check.ok, check.text()
    gpus = [c for c in check.checks if c.name == "GPUs"][0].detail
    assert "WARNING (advisory, the launch continues)" in gpus and "stays free" not in gpus
    # train GPU 1 and evaluation GPUs 2,3 leave GPU 0 free only while it is idle
    _set_gpus(env.smi_dir, apps=[(UUIDS[0], 11)])
    check = env.preflight(env.request(eval_gpus="2,3"))
    assert check.ok, check.text()
    evaluation = [c for c in check.checks if c.name == "evaluation"][0].detail
    assert "WARNING (advisory, the launch continues)" in evaluation and "leaves 0 idle GPU(s)" in evaluation
    _set_gpus(env.smi_dir)
    check = env.preflight(env.request(eval_gpus="2"))
    assert "other GPU stays free" in [c for c in check.checks if c.name == "GPUs"][0].detail
    assert "WARNING" not in [c for c in check.checks if c.name == "evaluation"][0].detail
    # a driver waiting for its evaluation GPUs prints the warning once
    _set_gpus(env.smi_dir, apps=[(UUIDS[0], 11)])
    request = env.request(epochs=1, stages="train,snapshot,eval", eval_gpus="2,3")
    capsys.readouterr()
    code, messages = env.drive(request)
    assert code == 0, messages
    assert capsys.readouterr().out.count("leaves 0 idle GPU(s)") <= 2


def test_the_random_init_scope_is_recorded_printed_and_completed_later(env, capsys):
    params = scaling.make_params(size=SIZE, seed=42, lr=0.00025, epochs=2)
    matrix = scaling.random_init_matrix(params)
    assert matrix["finetune_tasks"] == scaling.RI_FINETUNE_DEFAULT.split(",")
    assert matrix["requested"] == scaling.RI_FINETUNE_DEFAULT
    left = matrix["skipped_out_of_scope"]
    assert left and not set(left) & set(matrix["finetune_tasks"]) and not any(t.startswith("rnalig_") for t in left)
    text = scaling.random_init_matrix_text(matrix)
    assert "not run yet" in text and "planned out of scope" not in text
    command = scaling.later_finetune_command(params, matrix)
    assert command.startswith(f"make ds-run MODELS={FINAL}.random_init TASKS={','.join(left)} HEADS=finetune")
    assert 'SEEDS="0 1 2"' in command and 'SEEDS="0"' in scaling.later_finetune_command(params, matrix, (0,))
    everything = scaling.random_init_matrix(scaling.make_params(size=SIZE, seed=42, lr=0.00025, epochs=2,
                                                                ri_finetune_tasks="all"))
    assert everything["skipped_out_of_scope"] == [] and scaling.later_finetune_command(params, everything) == ""
    probes_only = scaling.random_init_matrix(scaling.make_params(size=SIZE, seed=42, lr=0.00025, epochs=2,
                                                                 heads="linear,mlp"))
    assert probes_only["finetune_tasks"] == [] and probes_only["skipped_out_of_scope"] == []
    assert scaling.main(_cli(env, stages="train,snapshot,eval", ) + ["--train-gpu", "1"], commands=env.commands) == 0
    plan = capsys.readouterr().out
    assert "Add the remaining random-init fine-tunes later, without a new RUN: make ds-run MODELS=" in plan
    assert "summary_models of comparisons.yaml" in plan


def test_eval_seeds_reach_every_eval_job_are_recorded_and_stay_out_of_the_fingerprint(env, capsys):
    assert scaling.parse_eval_seeds(None) is None and scaling.parse_eval_seeds(" ") is None
    assert scaling.parse_eval_seeds("0") == (0,) and scaling.parse_eval_seeds("0,1 2") == (0, 1, 2)
    for bad in ("1,1", "a", "-1"):
        with pytest.raises(scaling.ScalingError, match="EVAL_SEEDS|integers"):
            scaling.parse_eval_seeds(bad)
    request = env.request(epochs=2, eval_seeds=(0,))
    code, messages = env.drive(request)
    assert code == 0, messages
    calls = env.eval_calls()
    assert calls and all(call[call.index("--seeds"):call.index("--seeds") + 2] == ["--seeds", "0"] for call in calls)
    marker = request.files.marker("eval")
    assert marker["eval_seeds"] == [0] and marker["eval_seeds_source"] == "EVAL_SEEDS"
    assert any("downstream seeds: 0" in m for m in messages)
    assert "eval_seeds" not in request.params.fingerprint
    # the default passes no --seeds and records run_all's own
    other = env.request(epochs=2, run="default_seeds")
    assert env.drive(other)[0] == 0
    assert "--seeds" not in env.eval_calls()[-1]
    assert other.files.marker("eval")["eval_seeds"] == [0, 1, 2]
    assert other.files.marker("eval")["eval_seeds_source"] == "run_all default"
    # driver command line, CLI and plan output
    args = scaling.build_parser().parse_args(
        scaling.driver_argv(env.commands, env.request(epochs=2, eval_seeds=(0, 1)))[len(env.commands.driver):])
    assert scaling.request_from_args(args, env.layout).eval_seeds == (0, 1)
    capsys.readouterr()
    fresh = ("--run", "fresh_cli", "--train-gpu", "1")
    assert scaling.main(_cli(env, "--eval-seeds", "0", *fresh, stages="train,snapshot,eval"),
                        commands=env.commands) == 0
    text = capsys.readouterr().out
    assert "downstream seeds of every job (probes and fine-tunes): 0\n" in text and " --seeds 0" in text
    assert scaling.main(_cli(env, *fresh, stages="train,snapshot,eval"), commands=env.commands) == 0
    assert "(probes and fine-tunes): 0 1 2 (run_all default)" in capsys.readouterr().out


# -- eval-time scope of the random-init fine-tunes; what a repeat of the eval stage does ---------------------------

def _plan_args(env, run="fresh_ri", stages="train,snapshot,eval", extra=()):
    return _cli(env, "--run", run, "--train-gpu", "1", *extra, stages=stages)


def test_none_skips_the_random_init_fine_tune_and_marks_every_column_not_run_yet():
    params = scaling.make_params(size=SIZE, seed=42, lr=0.00025, epochs=2, ri_finetune_tasks="none")
    jobs = scaling.eval_jobs(params)
    assert [job.label for job in jobs] == [FINAL, f"{FINAL}.random_init.probe", f"{FINAL}.compare"]
    assert jobs[1].heads == "linear,mlp" and jobs[2].heads == "linear,mlp" and jobs[2].tasks == "all"
    matrix = scaling.random_init_matrix(params)
    assert matrix["requested"] == "none" and matrix["finetune_tasks"] == []
    assert len(matrix["skipped_out_of_scope"]) == 33 and "ec" in matrix["skipped_out_of_scope"]
    assert "thermostability" in matrix["probe_tasks"] and "thermostability" in matrix["skipped_out_of_scope"]
    assert 'SEEDS="1 2"' in scaling.later_finetune_command(params, matrix, (1, 2))
    assert scaling.expand_ri_finetune("none") == "none"
    with pytest.raises(scaling.ScalingError, match="no random-init job is left"):
        scaling.eval_jobs(dataclasses.replace(scaling.make_params(size=SIZE, seed=42, lr=0.00025, epochs=2,
                                                                  heads="finetune", ri_finetune_tasks="fold"),
                                              ri_finetune_tasks="none"))


def test_the_eval_time_scope_replaces_the_record_without_touching_the_fingerprint(env, capsys):
    request = env.request(epochs=2, run="ri_exist", stages="train,snapshot", eval_gpus="")
    assert env.drive(request)[0] == 0
    capsys.readouterr()
    # an existing run recorded with a list; none, a list or nothing at eval time
    assert scaling.main(_cli(env, "--run", "ri_exist", "--eval-ri-finetune-tasks", "none"),
                        commands=env.commands) == 0
    out = capsys.readouterr().out
    assert "EVAL_RI_FINETUNE_TASKS = none" in out and "RI_FINETUNE_TASKS of the record = " in out
    assert "Random-init control scope (RI_FINETUNE_TASKS=none)" in out
    fresh = scaling.request_from_args(scaling.build_parser().parse_args(
        _plan_args(env, extra=("--eval-ri-finetune-tasks", "none", "--heads", "linear,mlp,finetune",
                               "--eval-tasks", "ec,fold"))), env.layout)
    assert fresh.eval_ri_finetune_tasks == "none"
    assert fresh.params.ri_finetune_tasks == scaling.RI_FINETUNE_DEFAULT        # the fingerprint keeps the default
    assert [job.label for job in scaling.eval_jobs(fresh.eval_params)] == [
        "fresh_ri_epoch2", "fresh_ri_epoch2.random_init.probe", "fresh_ri_epoch2.compare"]
    assert "eval_ri_finetune_tasks" not in fresh.params.fingerprint
    plan = scaling.main(_plan_args(env, extra=("--eval-ri-finetune-tasks", "none", "--eval-seeds", "0")),
                        commands=env.commands)
    text = capsys.readouterr().out
    assert plan == 0 and "job matrix (3 run_all invocations)" in text
    assert "random_init.finetune" not in text and " --seeds 0" in text
    assert 'HEADS=finetune SEEDS="0" GPU=<ids>' in text
    assert "Final snapshot fine-tunes" in text and "run_all job(s)" in text
    # an explicit list narrows the control, and unknown or pair tasks are refused
    assert scaling.main(_plan_args(env, extra=("--eval-ri-finetune-tasks", "ec")), commands=env.commands) == 0
    assert "fine-tunes 1: ec" in capsys.readouterr().out
    assert scaling.main(_plan_args(env, extra=("--eval-ri-finetune-tasks", "nope")), commands=env.commands) == 2
    # the driver carries it and records requested and resolved scope in the eval marker
    request = env.request(epochs=2, run="ri_none", eval_ri_finetune_tasks="none", eval_seeds=(0,))
    code, messages = env.drive(request)
    assert code == 0, messages
    marker = request.files.marker("eval")
    assert marker["eval_ri_finetune_tasks"] == "none" and marker["random_init_matrix"]["requested"] == "none"
    assert marker["recorded_ri_finetune_tasks"] == scaling.RI_FINETUNE_DEFAULT
    assert marker["random_init_matrix"]["finetune_tasks"] == []
    assert any("EVAL_RI_FINETUNE_TASKS=none" in m for m in messages)
    assert any("remaining random-init fine-tunes" in m and 'SEEDS="0"' in m for m in messages) or \
        not marker["random_init_matrix"]["skipped_out_of_scope"]
    args = scaling.build_parser().parse_args(scaling.driver_argv(env.commands, request)[len(env.commands.driver):])
    assert scaling.request_from_args(args, env.layout).eval_ri_finetune_tasks == "none"


def test_the_eval_stage_declares_the_controls_left_out_fine_tunes_as_planned_out_of_scope(env):
    import yaml

    def drive(run, **options):
        params = scaling.make_params(size=SIZE, seed=42, lr=0.00025, epochs=2, eval_tasks="ec,fold,rsr",
                                     heads="linear,mlp,finetune", run=run, ri_finetune_tasks="ec")
        request = dataclasses.replace(env.request(epochs=2, run=run, eval_seeds=(0,), **options), params=params)
        code, messages = env.drive(request)
        assert code == 0, messages
        return request, messages

    path = env.tmp / "results" / "planned_scope.yaml"
    request, messages = drive("scope_a")
    assert request.files.marker("eval")["random_init_matrix"]["skipped_out_of_scope"] == ["fold", "rsr"]
    assert yaml.safe_load(path.read_text())["planned_out_of_scope"] == [
        {"model": "scope_a_epoch2.random_init", "protocol_family": "finetune", "tasks": ["fold", "rsr"],
         "reason": "random_init_finetune_not_scheduled"}]
    assert request.files.marker("eval")["planned_scope_changed"] is True
    assert any("planned_scope.yaml" in m and "fold, rsr" in m for m in messages)
    # another run adds its own entry beside the first
    drive("scope_b", eval_ri_finetune_tasks="none")
    entries = {e["model"]: e["tasks"] for e in yaml.safe_load(path.read_text())["planned_out_of_scope"]}
    assert entries == {"scope_a_epoch2.random_init": ["fold", "rsr"],
                       "scope_b_epoch2.random_init": ["ec", "fold", "rsr"]}
    path.write_text("schema_version: 1\nplanned_out_of_scope: oops\n")  # a bad file stops the stage, loudly
    params = scaling.make_params(size=SIZE, seed=42, lr=0.00025, epochs=2, eval_tasks="ec,fold", heads="linear,mlp,finetune",
                                 run="scope_c", ri_finetune_tasks="ec")
    bad = dataclasses.replace(env.request(epochs=2, run="scope_c", eval_seeds=(0,)), params=params)
    code, messages = env.drive(bad)
    assert code != 0 and any("planned_scope.yaml" in m and "planned_out_of_scope list" in m for m in messages)


def test_a_repeat_of_the_eval_stage_skips_finished_jobs_and_the_text_says_where_extra_seeds_go(env, capsys):
    request = env.request(epochs=2, eval_seeds=(0,))
    assert env.drive(request)[0] == 0
    calls = len(env.eval_calls())
    again = env.request(epochs=2, eval_seeds=(0, 1, 2), stages="eval")
    code, messages = env.drive(again)
    assert code == 0 and len(env.eval_calls()) == calls            # a no-op: the markers are done
    plan = scaling.more_seeds_command(request.params)
    assert plan.startswith(f"make ds-run MODELS={FINAL} SEEDS=\"0 1 2\"") and "HEADS=linear,mlp" in plan
    text_args = _plan_args(env, run="never_ran")
    assert scaling.main(text_args, commands=env.commands) == 0
    out = capsys.readouterr().out
    assert "a repeat of this stage skips the jobs whose marker is done" in out and "adds only the missing seeds" not in out


def test_the_final_snapshot_fine_tune_count_depends_on_the_seeds_through_the_npass_split_units():
    params = scaling.make_params(size="30m", seed=42, lr=0.00025, epochs=100)
    one = scaling.snapshot_finetune_text(params, (0,))
    three = scaling.snapshot_finetune_text(params)
    assert "as 34 run_all job(s)" in one and "as 50 run_all job(s)" in three
    assert "thermostability" in scaling.evaluated_tasks(params)  # one of the 33 fine-tuned tasks, one job per seed
    assert "Final snapshot fine-tunes 33 tasks" in one and "Final snapshot fine-tunes 33 tasks" in three
    assert "no finetune head" in scaling.snapshot_finetune_text(
        scaling.make_params(size="30m", seed=42, lr=0.00025, epochs=100, heads="linear,mlp"))


# -- a run that converges before its planned EPOCHS -------------------------------------------------------------


@pytest.mark.parametrize("selector, stop_after, milestones_evaluated, dropped", [
    ("all", 2, [1], None),
    ("1,3,4", 2, [1], "3, 4"),          # one kept, one milestone and the planned final epoch gone
    ("1 2 4", 2, [1], "4"),             # the run ended at a requested milestone: evaluated once, as the final
    ("3,4", 2, [], "3, 4"),             # nothing of the request exists: the final snapshot only
    ("1,3", 3, [1], None),              # every requested epoch exists
])
def test_an_early_stop_still_evaluates_the_snapshots_that_exist(env, monkeypatch, selector, stop_after,
                                                               milestones_evaluated, dropped):
    monkeypatch.setenv("FAKE_STOP_AFTER", str(stop_after))
    request = env.request(epochs=4, milestones="1,2,3", eval_snapshots=selector)
    code, messages = env.drive(request)
    assert code == 0, messages
    assert all(request.files.done(stage) for stage in ("train", "snapshot", "eval"))
    expected = [scaling.snapshot_name(request.params.run, k) for k in [stop_after, *milestones_evaluated]]
    assert request.files.marker("eval")["evaluated_snapshots"] == expected
    assert [call[call.index("--model") + 1] for call in env.eval_calls()] == expected
    warnings = [m for m in messages if "WARNING: EVAL_SNAPSHOTS" in m]
    assert len(warnings) == (1 if dropped else 0)
    if dropped:
        assert f"epoch(s) {dropped} do not exist" in warnings[0]


def test_an_eval_stage_started_later_reconciles_the_snapshots_of_an_early_stop(env, monkeypatch):
    monkeypatch.setenv("FAKE_STOP_AFTER", "2")
    assert env.drive(env.request(epochs=4, milestones="1,3", stages="train,snapshot"))[0] == 0
    later = env.request(epochs=4, milestones="1,3", stages="eval", eval_snapshots="1,3")
    code, messages = env.drive(later)
    assert code == 0, messages
    assert later.files.marker("eval")["evaluated_snapshots"] == [
        scaling.snapshot_name(later.params.run, k) for k in (2, 1)]


def test_reconciling_never_hides_an_epoch_that_was_not_planned():
    planned = scaling.make_params(size=SIZE, seed=42, lr=0.00025, epochs=4, milestones="1,3")
    realized = scaling.effective_params(planned, {"completed_epochs": 2})
    assert scaling.reconcile_snapshots("1,3,7", planned, realized) == ("1,7", [3])
    with pytest.raises(scaling.ScalingError, match="EVAL_SNAPSHOTS"):
        scaling.selected_snapshots(realized, "1,7")


# -- commit pin of the snapshot and eval stages -------------------------------------------------------------------


def test_snapshot_and_eval_pin_the_commit_they_start_on_and_train_does_not(env):
    request = env.request(epochs=1)
    assert env.drive(request)[0] == 0
    for stage in ("snapshot", "eval"):
        pin = request.files.pin(stage)
        assert pin["git_commit"] == "c0ffee" and pin["git_dirty"] is False
    assert request.files.pin("train") is None


CHANGED_CODE = [("deadbeef", False), ("c0ffee", True), ("deadbeef", True)]      # commit, uncommitted edits, both


def _code_warnings(messages):
    return [m for m in messages if "WARNING: the code changed" in m]


@pytest.mark.parametrize("changed", CHANGED_CODE)
def test_code_change_at_preflight_only_warns(env, monkeypatch, changed):
    monkeypatch.setenv("FAKE_EVAL_CODE", "1")
    assert env.drive(env.request(epochs=1))[0] == 1
    env.commands.git_state = lambda: changed
    check = env.preflight(env.request(epochs=1, allow_dirty=True))
    assert check.ok, check.text()
    code, = [c for c in check.checks if c.name == "code"]
    assert "WARNING" in code.detail and "c0ffee" in code.detail and scaling.code_text(*changed) in code.detail


@pytest.mark.parametrize("changed", CHANGED_CODE)
def test_code_change_at_stage_start_only_warns_and_continues(env, monkeypatch, changed):
    monkeypatch.setenv("FAKE_EVAL_CODE", "1")
    request = env.request(epochs=1)
    assert env.drive(request)[0] == 1
    monkeypatch.setenv("FAKE_EVAL_CODE", "0")
    env.commands.git_state = lambda: changed
    code, messages = env.drive(env.request(epochs=1, allow_dirty=True))
    assert code == 0, messages
    warning, = _code_warnings(messages)
    assert "stage eval" in warning and f"c0ffee -> {scaling.code_text(*changed)}" in warning
    pin = request.files.pin("eval")
    assert (pin["git_commit"], pin["git_dirty"]) == changed
    change, = pin["repinned"]
    assert (change["from"], change["from_dirty"], change["to"], change["to_dirty"]) == ("c0ffee", False, *changed)


@pytest.mark.parametrize("changed", CHANGED_CODE)
def test_code_change_during_stage_only_warns_and_continues(env, changed):
    request = env.request(epochs=1)
    request = scaling.Request(**{**request.__dict__, "params": scaling.make_params(
        size=SIZE, seed=42, lr=0.00025, epochs=1, eval_tasks="ec,fold,mn_bbbp", heads="linear,finetune")})
    env.commands.git_state = lambda: changed if env.eval_calls() else ("c0ffee", False)
    code, messages = env.drive(request)
    assert code == 0, messages
    assert len(env.eval_calls()) == len(scaling.eval_jobs(request.params)) > 1
    assert len(_code_warnings(messages)) == len(request.files.pin("eval")["repinned"]) == 1


def test_code_change_between_snapshots_only_warns_and_continues(env):
    request = env.request(epochs=2, milestones="1", stages="train,snapshot")
    models = env.layout.outputs_root / "models"
    env.commands.git_state = lambda: ("deadbeef" if models.exists() else "c0ffee", False)
    code, messages = env.drive(request)
    assert code == 0, messages
    assert len(request.files.marker("snapshot")["snapshots"]) == 2
    assert len(_code_warnings(messages)) == len(request.files.pin("snapshot")["repinned"]) == 1


def test_the_same_commit_continues_a_pinned_stage_without_a_warning(env, monkeypatch):
    monkeypatch.setenv("FAKE_EVAL_CODE", "1")
    request = env.request(epochs=1)
    assert env.drive(request)[0] == 1
    monkeypatch.setenv("FAKE_EVAL_CODE", "0")
    code, messages = env.drive(env.request(epochs=1))
    assert code == 0 and not _code_warnings(messages)
    assert "repinned" not in request.files.pin("eval")


def test_the_code_change_flag_is_still_accepted_and_changes_nothing(env):
    parser = scaling.build_parser()
    plain, flagged = (scaling.request_from_args(parser.parse_args(_cli(env, *extra)), env.layout)
                      for extra in ((), ("--allow-code-change",)))
    assert plain == flagged


# -- milestone and terminal validation of a finished training --------------------------------------------------


def _finished_training(env):
    request = env.request(epochs=2, stages="train")
    assert env.drive(request)[0] == 0
    return request, request.files.train_dir


def _training_problems(env, request):
    check = env.preflight(request)
    config = check.config
    return scaling.training_problems(request.files.train_dir, params=request.params, config=config, worker_pid=None,
                                     returncode=0, commands=env.commands,
                                     first_csv_version=scaling.attempt_csv_version(request.files))


def test_a_milestone_checkpoint_of_another_epoch_is_a_problem(env):
    request, train = _finished_training(env)
    assert _training_problems(env, request)[0] == []
    ckpt = train / scaling.checkpoint_name(2)
    record = json.loads(ckpt.read_text())
    ckpt.write_text(json.dumps({**record, "epoch": 0}))        # the right step, the wrong internal epoch
    problems = _training_problems(env, request)[0]
    assert any("zero-based epoch 0, expected 1" in p for p in problems)


def test_a_last_train_row_with_only_an_older_validation_is_a_problem(env):
    request, train = _finished_training(env)
    metrics = next((train / "csv_logs").glob("version_*/metrics.csv"))
    lines = metrics.read_text().splitlines()
    assert lines[-1].split(",")[3]                              # the last row is the final validation
    metrics.write_text("\n".join(lines[:-1]) + "\n")
    problems = _training_problems(env, request)[0]
    assert any("no validation of this attempt" in p for p in problems)


def test_a_csv_that_stops_early_is_a_problem_and_not_only_a_warning(env):
    request, train = _finished_training(env)
    metrics = next((train / "csv_logs").glob("version_*/metrics.csv"))
    lines = metrics.read_text().splitlines()
    metrics.write_text("\n".join(lines[:4]) + "\n")
    problems, warnings = _training_problems(env, request)
    assert any("planned steps" in p for p in problems) and not any("UNFINISHED" in w for w in warnings)


def test_the_snapshot_stage_checks_the_checkpoint_epoch(env):
    request, train = _finished_training(env)
    ckpt = train / scaling.checkpoint_name(2)
    ckpt.write_text(json.dumps({**json.loads(ckpt.read_text()), "epoch": 5}))
    request = env.request(epochs=2, stages="snapshot")
    code, _ = env.drive(request)
    assert code == 1 and "zero-based epoch 5" in request.files.marker("snapshot")["reason"]


def test_pilot_pick_refuses_runs_that_are_not_one_grid(env):
    _pilot_run(env, 0.00025, 0.5)
    _pilot_run(env, 0.0005, 0.4)
    other = env.layout.run_dir("pilot6m_s42_lr0.0005", pilot=True) / "run.json"
    record = json.loads(other.read_text())
    record["config"]["resolved_sha256"] = "9" * 64               # another resolved config
    other.write_text(json.dumps(record))
    messages = []
    assert scaling.pilot_pick(env.layout, SIZE, 42, out=messages.append) == 1
    assert "not one grid" in messages[-1]


def test_pilot_pick_refuses_runs_bound_to_different_data_inventories(env):
    _pilot_run(env, 0.00025, 0.5)
    _pilot_run(env, 0.0005, 0.4)
    messages = []
    assert scaling.pilot_pick(env.layout, SIZE, 42, out=messages.append) == 0       # no inventory on either: one grid
    for lr, digest in ((0.00025, "a" * 64), (0.0005, "b" * 64)):
        path = env.layout.run_dir(f"pilot6m_s42_lr{lr}", pilot=True) / "run.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "data_inventory_sha256": digest}))
    assert scaling.pilot_pick(env.layout, SIZE, 42, out=messages.append) == 1
    assert "not one grid" in messages[-1] and "data inventory" in messages[-1]
    path = env.layout.run_dir("pilot6m_s42_lr0.0005", pilot=True) / "run.json"      # one bound, one not bound
    record = json.loads(path.read_text())
    del record["data_inventory_sha256"]
    path.write_text(json.dumps(record))
    assert scaling.pilot_pick(env.layout, SIZE, 42, out=messages.append) == 1
    path.write_text(json.dumps({**record, "data_inventory_sha256": "a" * 64}))      # the same inventory again
    assert scaling.pilot_pick(env.layout, SIZE, 42, out=messages.append) == 0


# -- resume recovery ---------------------------------------------------------------------------------------------


def test_set_aside_never_overwrites_an_archived_file_of_the_same_attempt(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    (train / "last.ckpt").write_text("first")
    first = scaling.set_aside(train, 1, 1)
    (train / "last.ckpt").write_text("second")
    second = scaling.set_aside(train, 1, 1)               # the same attempt number again
    assert first != second and len(set(first + second)) == 2
    assert sorted(Path(path).read_text() for path in first + second) == ["first", "second"]


def test_a_run_cut_after_the_terminal_checkpoint_is_completed_without_a_trainer(env):
    request = env.request(epochs=2, stages="train,snapshot")
    assert env.drive(request)[0] == 0
    marker = request.files.marker_path("train")
    marker.unlink()                                       # cut after the last checkpoint, before the done marker
    check = env.preflight(env.request(epochs=2, stages="train,snapshot"))
    assert check.ok, check.text()
    assert check.resume["kind"] == "complete" and "without starting a trainer" in check.text()
    original = env.commands.train
    env.commands.train = [sys.executable, "-c", "raise SystemExit(7)"]       # any trainer start would fail the stage
    code, messages = env.drive(env.request(epochs=2, stages="train,snapshot"))
    env.commands.train = original
    assert code == 0, messages
    assert request.files.marker("train")["completed_from_disk"].endswith("epoch-002.ckpt")


def test_an_unfinished_csv_is_not_completed_from_disk(env):
    request = env.request(epochs=2, stages="train")
    assert env.drive(request)[0] == 0
    request.files.marker_path("train").unlink()
    metrics = next((request.files.train_dir / "csv_logs").glob("version_*/metrics.csv"))
    metrics.write_text("\n".join(metrics.read_text().splitlines()[:-1]) + "\n")   # the final validation is missing
    check = env.preflight(env.request(epochs=2, stages="train"))
    assert check.resume is None or check.resume["kind"] != "complete"


def test_an_earlier_milestone_of_another_content_blocks_the_resume(env, monkeypatch):
    request = _crashed_run(env, monkeypatch, epochs=5, crash_after=3, milestones="1,2,3,5", resume_every=2)
    assert not _failed(env.preflight(env.request(epochs=5, milestones="1,2,3,5", stages="train")), "resume")
    ckpt = request.files.train_dir / scaling.checkpoint_name(1)
    ckpt.write_text(json.dumps({**json.loads(ckpt.read_text()), "global_step": 99}))
    check = env.preflight(env.request(epochs=5, milestones="1,2,3,5", stages="train"))
    assert "epoch-001.ckpt before the resume point holds" in _failed(check, "resume")[0].detail


# -- one driver per run, source and data identity -------------------------------------------------------------


def test_a_held_run_lock_refuses_a_second_driver_and_the_preflight(env):
    import fcntl

    request = env.request(epochs=1, stages="train")
    check = env.preflight(request)
    scaling.create_run(request, check)
    with open(request.files.lock_path, "a+") as holder:           # holder of the run lock
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        messages = []
        driver = scaling.Driver(request, env.commands, env.host, env.locks, poll=0.05, out=messages.append)
        assert driver.run() == 2 and any("holds" in m for m in messages)
        assert scaling.read_json(request.files.state_json) is None and not request.files.train_dir.exists()
        assert "holds" in _failed(env.preflight(env.request(epochs=1, stages="train")), "run directory")[0].detail
    assert env.preflight(env.request(epochs=1, stages="train")).ok       # released with the holder


def test_the_data_inventory_is_bound_to_the_run(env):
    one, two = env.tmp / "one.yaml", env.tmp / "two.yaml"
    one.write_text("a: 1\n")
    two.write_text("a: 2\n")
    request = env.request(epochs=1, stages="train", expected=one)
    check = env.preflight(request)
    assert check.ok, check.text()
    scaling.create_run(request, check)
    assert scaling.read_json(request.files.run_json)["data_inventory_sha256"] == scaling.sha256_file(one)
    assert env.preflight(env.request(epochs=1, stages="train", expected=one)).ok
    assert "bound to the data inventory" in _failed(
        env.preflight(env.request(epochs=1, stages="train", expected=two)), "run directory")[0].detail


def test_a_retry_with_changed_checkpoint_content_is_refused_for_the_registered_run(env, monkeypatch):
    source = _source_checkpoint(env, 2)
    monkeypatch.setenv("FAKE_TRAIN_MODE", "crash")
    request = env.request(epochs=4, ckpt=str(source), run="continued", stages="train")
    assert env.drive(request)[0] == 1
    monkeypatch.delenv("FAKE_TRAIN_MODE")
    assert env.preflight(env.request(epochs=4, ckpt=str(source), run="continued", stages="train")).ok
    source.write_text(json.dumps({**json.loads(source.read_text()), "other": 1}))      # same name, new content
    detail = _failed(env.preflight(env.request(epochs=4, ckpt=str(source), run="continued", stages="train")),
                     "resume")[0].detail
    assert "registered for run continued" in detail


def test_every_attempt_records_its_own_commit_in_the_manifest(env, monkeypatch):
    monkeypatch.setenv("FAKE_CRASH_AFTER", "1")
    request = env.request(epochs=3, resume_every=1, stages="train")
    assert env.drive(request)[0] == 1
    monkeypatch.delenv("FAKE_CRASH_AFTER")
    env.commands.git_state = lambda: ("deadbeef", True)
    again = env.request(epochs=3, resume_every=1, stages="train", allow_dirty=True)
    check = env.preflight(again)
    assert check.ok, check.text()
    again.resume_source = check.resume
    messages = []
    assert scaling.Driver(again, env.commands, env.host, env.locks, poll=0.05, out=messages.append).run() == 0
    manifest = json.loads(request.files.manifest_json.read_text())
    assert manifest["git_commit"] == "deadbeef" and manifest["git_dirty"] is True
    assert manifest["run_git_commit"] == "c0ffee"
    assert manifest["resumes"][0]["git_commit"] == "deadbeef"
    assert any("WARNING: this attempt runs commit deadbeef" in m for m in messages)


# -- the plan is re-resolved under the driver lock --------------------------------------------------------------


def _advance_to_epoch(train, completed):
    """What another attempt leaves behind when it reaches ``completed`` epochs: a resume checkpoint and its marker."""
    name = train / f"resume-epoch-{completed:03d}"
    name.with_suffix(".ckpt").write_text(json.dumps({"epoch": completed - 1, "global_step": completed * BATCHES,
                                                     "completed": completed}))
    name.with_suffix(".ready.json").write_text(json.dumps({
        "checkpoint": name.name + ".ckpt", "completed_epochs": completed, "global_step": completed * BATCHES,
        "sha256": scaling.sha256_file(name.with_suffix(".ckpt"))}))


def test_a_driver_with_a_stale_resume_plan_is_refused_under_the_lock(env, monkeypatch):
    request = _crashed_run(env, monkeypatch, epochs=6, crash_after=3, milestones="1", resume_every=2)
    train = request.files.train_dir
    delayed = env.request(epochs=6, milestones="1", resume_every=2)
    check = env.preflight(delayed)
    assert check.ok and check.resume["completed_epochs"] == 2, check.text()
    delayed.resume_source = check.resume                              # the plan of the preflight: epoch 2
    _advance_to_epoch(train, 4)                                       # another attempt reached epoch 4 meanwhile
    manifest_before = request.files.manifest_json.read_text()
    messages = []
    driver = scaling.Driver(delayed, env.commands, env.host, env.locks, poll=0.05, out=messages.append)
    assert driver.run() == 1, messages
    reason = request.files.marker("train")["reason"]
    assert "resume plan changed" in reason and "nothing was started" in reason
    assert request.files.manifest_json.read_text() == manifest_before and not (train / "superseded").exists()
    assert not any("started train" in m for m in messages)


# -- the terminal validation must belong to the current attempt ------------------------------------------------


def test_a_terminal_validation_of_an_earlier_attempt_does_not_pass_the_current_attempt(env, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_MODE", "nockpt")          # the whole CSV incl. the terminal validation, no last ckpt
    request = env.request(epochs=2, resume_every=1, stages="train")
    code, _ = env.drive(request)
    assert code == 1 and "milestone checkpoint" in request.files.marker("train")["reason"]
    monkeypatch.setenv("FAKE_TRAIN_MODE", "trainonly")       # the resumed attempt logs train rows and no validation
    again = env.request(epochs=2, resume_every=1, stages="train")
    code, messages = env.drive(again)
    assert code == 1, messages
    assert "no validation loss" in again.files.marker("train")["reason"]
    assert sorted(p.name for p in (again.files.train_dir / "csv_logs").iterdir()) == ["version_0", "version_1"]
    assert json.loads(again.files.manifest_json.read_text())["csv_first_version"] == 1


def test_complete_from_disk_reads_the_validation_of_the_last_attempt(env):
    request = env.request(epochs=2, stages="train")
    assert env.drive(request)[0] == 0
    request.files.marker_path("train").unlink()               # cut before the done marker: complete from disk
    assert env.preflight(env.request(epochs=2, stages="train")).resume["kind"] == "complete"
    manifest = json.loads(request.files.manifest_json.read_text())
    scaling.write_json_atomic(request.files.manifest_json, {**manifest, "csv_first_version": 1})   # a later attempt
    check = env.preflight(env.request(epochs=2, stages="train"))
    assert check.resume is None or check.resume["kind"] != "complete"
    (request.files.train_dir / "csv_logs" / "version_1").mkdir()
    (request.files.train_dir / "csv_logs" / "version_1" / "metrics.csv").write_text(
        "epoch,step,train_total_loss_step,val_total_loss\n1,7,0.1,\n")
    check = env.preflight(env.request(epochs=2, stages="train"))
    assert check.resume is None or check.resume["kind"] != "complete"


def test_a_driver_crash_right_after_the_trainer_start_never_accepts_the_earlier_attempts_validation(env, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_MODE", "nockpt")          # attempt 1: version_0 holds the terminal validation
    first = env.request(epochs=2, resume_every=1, stages="train")
    assert env.drive(first)[0] == 1
    monkeypatch.delenv("FAKE_TRAIN_MODE")
    second = env.request(epochs=2, resume_every=1, stages="train")
    check = env.preflight(second)
    assert check.ok and check.resume["completed_epochs"] == 1
    second.resume_source = check.resume
    driver = scaling.Driver(second, env.commands, env.host, env.locks, poll=0.05, out=lambda m: None)

    def start_then_die(argv, child_env, log, label, gpus, model=None):
        # the trainer is running (its CSV directory exists, it writes train rows only and ends with the terminal
        # checkpoint) and the driver dies before _start returns
        assert scaling.attempt_csv_version(second.files) == 1, "the attempt binding is not durable before the start"
        version = second.files.train_dir / "csv_logs/version_1"
        version.mkdir()
        (version / "metrics.csv").write_text("epoch,step,train_total_loss_step,val_total_loss\n1,7,0.1,\n")
        (second.files.train_dir / "epoch-002.ckpt").write_text(json.dumps({"epoch": 1, "global_step": 8,
                                                                            "completed": 2}))
        raise scaling.ScalingError("simulated driver failure after the trainer start")

    monkeypatch.setattr(driver, "_start", start_then_die)
    assert driver.run() == 1
    assert scaling.attempt_csv_version(second.files) == 1
    fresh = env.preflight(env.request(epochs=2, resume_every=1, stages="train"))
    assert not fresh.ok and (fresh.resume is None or fresh.resume["kind"] != "complete"), fresh.text()
    assert "no validation loss" in _failed(fresh, "resume")[0].detail
    assert not second.files.done("train")


# -- the recorded inventory link survives an omitted EXPECTED ----------------------------------------------------


def test_an_omitted_expected_is_refused_for_a_run_bound_to_an_inventory(env):
    one = env.tmp / "one.yaml"
    one.write_text("a: 1\n")
    request = env.request(epochs=1, stages="train", expected=one)
    check = env.preflight(request)
    scaling.create_run(request, check)
    (env.tmp / "one.yaml").write_text("a: 2\n")                      # the inventory changed since
    check = env.preflight(env.request(epochs=1, stages="train"))
    assert not check.ok and check.data_sha256 is None
    assert "no EXPECTED was given" in _failed(check, "run directory")[0].detail
    one.write_text("a: 1\n")
    assert env.preflight(env.request(epochs=1, stages="train", expected=one)).ok
    # a finished train stage needs no inventory for the later stages
    assert env.drive(env.request(epochs=1, stages="train", expected=one))[0] == 0
    assert not _failed(env.preflight(env.request(epochs=1, stages="snapshot,eval", train_gpu="")), "run directory")


def test_the_driver_checks_the_inventory_binding_under_the_lock(env):
    one = env.tmp / "one.yaml"
    one.write_text("a: 1\n")
    request = env.request(epochs=1, stages="train", expected=one)
    check = env.preflight(request)
    scaling.create_run(request, check)
    stale = env.request(epochs=1, stages="train")                    # a preflight of a command without EXPECTED
    stale.resume_source = None                                       # (it ran before the run was bound)
    messages = []
    assert scaling.Driver(stale, env.commands, env.host, env.locks, poll=0.05, out=messages.append).run() == 2
    assert any("no EXPECTED was given" in m for m in messages) and not stale.files.train_dir.exists()
    assert "no EXPECTED" in scaling.read_json(stale.files.state_json)["reason"]
    argv = scaling.driver_argv(env.commands, request)
    assert argv[argv.index("--expected") + 1] == str(one.resolve()) and "--data-sha256" not in argv
    assert scaling.Driver(request, env.commands, env.host, env.locks, poll=0.05, out=messages.append).run() == 0


def test_a_digest_handed_to_the_driver_is_no_proof_that_expected_was_checked(env):
    inventory = env.tmp / "inventory.yaml"
    inventory.write_text("a: 1\n")
    request = env.request(epochs=1, stages="train", expected=inventory)
    check = env.preflight(request)
    assert check.ok
    scaling.create_run(request, check)
    bypass = env.request(epochs=1, stages="train")                   # a hand-run driver: no EXPECTED
    bypass.data_sha256 = check.data_sha256                            # a self-asserted digest changes nothing
    messages = []
    assert scaling.Driver(bypass, env.commands, env.host, env.locks, poll=0.05, out=messages.append).run() == 2
    assert any("no EXPECTED was given" in m for m in messages) and not bypass.files.train_dir.exists()
    assert scaling.read_json(bypass.files.state_json)["state"] == "failed"
    assert not scaling.read_json(bypass.files.driver_json).get("ended_utc") is None
    parser = scaling.build_parser()
    with pytest.raises(SystemExit):                                   # the digest option no longer exists
        parser.parse_args(["drive", "--size", SIZE, "--seed", "42", "--lr", "0.00025", "--epochs", "1",
                           "--data-sha256", check.data_sha256])


def test_the_driver_verifies_the_inventory_itself_under_the_lock(env):
    inventory = env.tmp / "inventory.yaml"
    inventory.write_text("a: 1\n")
    request = env.request(epochs=1, stages="train", expected=inventory)
    check = env.preflight(request)
    scaling.create_run(request, check)
    calls = env.tmp / "verify_calls.txt"
    env.commands.verify_data = [sys.executable, "-c", f"import sys; open({str(calls)!r}, 'a').write(' '.join(sys.argv[1:]) "
                                                     "+ chr(10)); raise SystemExit(0)"]
    messages = []
    driver = scaling.Driver(env.request(epochs=1, stages="train", expected=inventory), env.commands, env.host,
                            env.locks, poll=0.05, out=messages.append)
    assert driver.run() == 0, messages
    assert str(inventory) in calls.read_text()                         # the driver ran verify_data on EXPECTED
    # a failing verification and a changed file both refuse the run before anything is started
    scaling.create_run(env.request(epochs=1, stages="train", run="other", expected=inventory),
                       env.preflight(env.request(epochs=1, stages="train", run="other", expected=inventory)))
    env.commands.verify_data = [sys.executable, "-c", "print('bad inventory'); raise SystemExit(3)"]
    failing = env.request(epochs=1, stages="train", run="other", expected=inventory)
    assert scaling.Driver(failing, env.commands, env.host, env.locks, poll=0.05, out=messages.append).run() == 2
    assert "verify_data" in scaling.read_json(failing.files.state_json)["reason"] and not failing.files.train_dir.exists()
    env.commands.verify_data = env.env_ok
    inventory.write_text("a: 2\n")
    changed = env.request(epochs=1, stages="train", run="other", expected=inventory)
    assert scaling.Driver(changed, env.commands, env.host, env.locks, poll=0.05, out=messages.append).run() == 2
    assert "bound to the data inventory" in scaling.read_json(changed.files.state_json)["reason"]


def test_a_record_without_the_attempt_binding_names_the_real_cause_on_terminal_recovery(env):
    request = env.request(epochs=2, stages="train")
    assert env.drive(request)[0] == 0
    request.files.marker_path("train").unlink()                 # cut after the terminal checkpoint
    manifest = scaling.read_json(request.files.manifest_json)
    del manifest["csv_first_version"]                           # a record written before the field existed
    scaling.write_json_atomic(request.files.manifest_json, manifest)
    check = env.preflight(env.request(epochs=2, stages="train"))
    assert not check.ok
    detail = _failed(check, "resume")[0].detail
    assert "csv_first_version" in detail and "terminal checkpoint" in detail
    assert "total target" not in detail and "completed 2 epochs already" not in detail


# -- the data verification phase of the driver -----------------------------------------------------------------

def _bound_run(env, **options):
    """A created run bound to an inventory file; returns the request."""
    inventory = env.tmp / "inventory.yaml"
    inventory.write_text("a: 1\n")
    request = env.request(epochs=1, stages="train", expected=inventory, **options)
    scaling.create_run(request, env.preflight(request))
    return request


def _driver(env, request, messages=None):
    return scaling.Driver(request, env.commands, env.host, env.locks, poll=0.02,
                          out=(messages if messages is not None else []).append)


def _lock_is_free(files):
    import fcntl

    with open(files.lock_path, "a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


_OLD_STATES = [None, "done", "failed"]


def _write_old_state(request, old_state):
    if old_state:
        scaling.write_json_atomic(request.files.state_json, {"state": old_state, "driver_pid": 987654321})


@pytest.mark.parametrize("old_state", _OLD_STATES)
def test_a_live_driver_that_verifies_the_data_records_and_reports_that_phase(env, monkeypatch, old_state):
    request = _bound_run(env)
    _write_old_state(request, old_state)
    seen = {}

    def blocking_checker(argv, extra_env):
        state = scaling.read_json(request.files.state_json)
        text, verdict = scaling.status_text(env.layout, request.params.run, env.host, interval=0)
        seen.update(state=state, text=text, verdict=verdict, locked=not _lock_is_free(request.files),
                    ready=scaling.wait_ready(request.files, os.getpid(), timeout=0.01, poll=0.005))
        return 0, ""

    monkeypatch.setattr(scaling, "_run_check", blocking_checker)
    assert _driver(env, request).run() == 0
    assert seen["state"]["state"] == "verifying_data" and seen["state"]["driver_pid"] == os.getpid()
    assert seen["locked"] and "Driver: alive" in seen["text"] and "verifying_data" in seen["text"]
    assert seen["verdict"] == "DRIVER_ALIVE", seen["text"]
    assert seen["ready"] == {}                                   # verification is not "ready"
    assert scaling.read_json(request.files.state_json)["state"] == "done"


@pytest.mark.parametrize("old_state", _OLD_STATES)
def test_status_never_reports_a_stale_end_state_of_an_earlier_driver_while_this_driver_is_alive(env, old_state):
    request = _bound_run(env)
    _write_old_state(request, old_state)
    driver = _driver(env, request)
    driver._claim_driver()          # the lock is held and the owner recorded; no state of this driver yet
    try:
        text, verdict = scaling.status_text(env.layout, request.params.run, env.host, interval=0)
        assert "Driver: alive" in text and verdict == "DRIVER_ALIVE", text
        if old_state:
            assert "earlier driver" in text
    finally:
        scaling.write_json_atomic(request.files.driver_json, {**driver.owner, "ended_utc": scaling.utc_now()})
        driver._unlock()


def _raise_keyboard_interrupt(argv, extra_env):
    raise KeyboardInterrupt


def _vanishing_inventory(request):
    def checker(argv, extra_env):
        Path(request.expected).unlink()      # the verifier "succeeds" and EXPECTED can no longer be read
        return 0, ""
    return checker


def _sigterm_checker(argv, extra_env):
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(5)                            # the handler raises before this returns
    return 0, ""


@pytest.mark.parametrize("case,exit_code,reason", [
    ("nonzero", 2, "verify_data of"),
    ("oserror", 2, "exited 127"),
    ("hash", 1, "FileNotFoundError"),
    ("sigint", 130, "SIGINT"),
    ("sigterm", 143, "SIGTERM")])
def test_every_way_the_data_verification_ends_records_a_failure_ends_the_owner_and_unlocks(
        env, monkeypatch, case, exit_code, reason):
    request = _bound_run(env)
    if case == "nonzero":
        env.commands.verify_data = [sys.executable, "-c", "raise SystemExit(7)"]
    elif case == "oserror":
        env.commands.verify_data = ["/this-path-does-not-exist/verify-data"]
    elif case == "hash":
        monkeypatch.setattr(scaling, "_run_check", _vanishing_inventory(request))
    elif case == "sigint":
        monkeypatch.setattr(scaling, "_run_check", _raise_keyboard_interrupt)
    else:
        monkeypatch.setattr(scaling, "_run_check", _sigterm_checker)

    def default_handler_reached(signum, frame):      # what an unprotected driver would run (kills the process)
        raise RuntimeError("SIGTERM reached the default handler: the verification is outside the signal scope")

    previous = signal.signal(signal.SIGTERM, default_handler_reached)
    try:
        try:
            code = _driver(env, request).run()
        except BaseException as exc:                 # an escaping exception means no cleanup ran
            code = f"escaped {type(exc).__name__}: {exc}"
    finally:
        restored = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, previous)
    assert code == exit_code
    assert restored is default_handler_reached                 # the driver put the process handler back
    state = scaling.read_json(request.files.state_json)
    assert state["state"] == "failed" and reason in state["reason"], state
    assert scaling.read_json(request.files.driver_json)["ended_utc"] and _lock_is_free(request.files)
    assert not request.files.train_dir.exists()


def test_wait_ready_ignores_the_state_of_another_driver_when_the_driver_is_gone(env):
    request = _bound_run(env)
    scaling.write_json_atomic(request.files.state_json, {"state": "done", "driver_pid": 987654321})
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    state = scaling.wait_ready(request.files, gone.pid, timeout=5, poll=0.01)
    assert state["state"] == "failed" and "exited before it recorded a state" in state["reason"]


@pytest.mark.parametrize("phase", ["starting", "verifying_data"])
def test_launch_fails_when_the_driver_died_in_a_non_terminal_state(env, capsys, phase):
    request = _bound_run(env)
    check = env.preflight(request)

    def spawn(argv, log):
        process = subprocess.Popen([sys.executable, "-c", "pass"])      # a real process that has really exited
        process.wait(timeout=10)
        assert scaling.read_proc(process.pid) is None
        scaling.write_json_atomic(request.files.state_json, {"state": phase, "driver_pid": process.pid})
        return process.pid

    assert scaling.launch(request, check, env.commands, spawn=spawn, ready_timeout=0.2) == 1
    out = capsys.readouterr().out
    assert "FAILED" in out and repr(phase) in out and "Running:" not in out


@pytest.mark.parametrize("phase", ["training", "snapshot", "waiting_for_gpus", "eval"])
def test_launch_fails_when_the_driver_died_after_it_left_the_pre_stage_states(env, capsys, phase):
    request = _bound_run(env)
    check = env.preflight(request)

    def spawn(argv, log):
        process = subprocess.Popen([sys.executable, "-c", "pass"])      # a real process that has really exited
        process.wait(timeout=10)
        assert scaling.read_proc(process.pid) is None
        scaling.write_json_atomic(request.files.state_json, {"state": phase, "driver_pid": process.pid})
        return process.pid

    assert scaling.launch(request, check, env.commands, spawn=spawn, ready_timeout=0.2) == 1
    out = capsys.readouterr().out
    assert "FAILED" in out and repr(phase) in out and "scale-status" in out and "Running:" not in out


def test_wait_ready_fails_for_a_zombie_driver_in_the_training_state(env):
    request = _bound_run(env)
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        deadline = time.monotonic() + 10
        while getattr(scaling.read_proc(process.pid), "state", None) != "Z":
            assert time.monotonic() < deadline, "the child never became a zombie"
            time.sleep(0.01)
        scaling.write_json_atomic(request.files.state_json, {"state": "training", "driver_pid": process.pid})
        state = scaling.wait_ready(request.files, process.pid, timeout=5, poll=0.01)
    finally:
        process.wait(timeout=10)
    assert state["state"] == "failed" and "'training'" in state["reason"]


@pytest.mark.parametrize("phase", ["training", "snapshot", "waiting_for_gpus", "eval"])
def test_wait_ready_still_returns_the_state_of_a_live_driver_beyond_the_pre_stage(env, phase):
    request = _bound_run(env)
    scaling.write_json_atomic(request.files.state_json, {"state": phase, "driver_pid": os.getpid()})
    assert scaling.wait_ready(request.files, os.getpid(), timeout=5, poll=0.01) == {
        "state": phase, "driver_pid": os.getpid()}


def _record_driver(request, **changes):
    """driver.json of the live test process, as a driver would have recorded it, with some fields changed."""
    record = {**scaling.process_record(os.getpid()), **changes}
    scaling.write_json_atomic(request.files.driver_json, record)
    return record


def test_wait_ready_accepts_a_live_driver_whose_recorded_identity_matches(env):
    request = _bound_run(env)
    _record_driver(request)
    scaling.write_json_atomic(request.files.state_json, {"state": "training", "driver_pid": os.getpid()})
    assert scaling.wait_ready(request.files, os.getpid(), timeout=5, poll=0.01)["state"] == "training"


@pytest.mark.parametrize("changes, wording", [
    ({"start_ticks": scaling.process_record(os.getpid())["start_ticks"] - 1}, "started at tick"),
    ({"argv": ["another", "command"]}, "argv"),
])
def test_wait_ready_fails_when_the_pid_is_not_the_recorded_driver(env, changes, wording):
    request = _bound_run(env)
    _record_driver(request, **changes)
    scaling.write_json_atomic(request.files.state_json, {"state": "training", "driver_pid": os.getpid()})
    state = scaling.wait_ready(request.files, os.getpid(), timeout=5, poll=0.01)
    assert state["state"] == "failed" and "not the recorded driver" in state["reason"] and wording in state["reason"]
    assert "'training'" in state["reason"]


def test_wait_ready_fails_for_a_reused_pid_that_never_recorded_a_state(env):
    request = _bound_run(env)
    _record_driver(request, start_ticks=scaling.process_record(os.getpid())["start_ticks"] - 1)
    state = scaling.wait_ready(request.files, os.getpid(), timeout=5, poll=0.01)
    assert state["state"] == "failed" and "not the recorded driver" in state["reason"]


def test_wait_ready_ignores_the_driver_record_of_another_pid_and_of_an_ended_driver(env):
    request = _bound_run(env)
    scaling.write_json_atomic(request.files.state_json, {"state": "training", "driver_pid": os.getpid()})
    stale = scaling.process_record(os.getpid())
    for record in ({**stale, "pid": stale["pid"] + 1, "start_ticks": 1}, {**stale, "start_ticks": 1, "ended_utc": "t"}):
        scaling.write_json_atomic(request.files.driver_json, record)
        assert scaling.wait_ready(request.files, os.getpid(), timeout=5, poll=0.01)["state"] == "training"


def test_wait_ready_reports_no_host_view_as_unverified_and_not_as_failed(env, capsys):
    request = _bound_run(env)
    _record_driver(request, pid_namespace="pid:[1]")             # recorded where this host's process table is not seen
    scaling.write_json_atomic(request.files.state_json, {"state": "training", "driver_pid": os.getpid()})
    state = scaling.wait_ready(request.files, os.getpid(), timeout=5, poll=0.01)
    assert state["state"] == "unverified" and "PID namespace" in state["reason"]
    check = env.preflight(request)
    assert scaling.launch(request, check, env.commands, spawn=lambda argv, log: os.getpid(), ready_timeout=1) == 0
    out = capsys.readouterr().out
    assert "UNVERIFIED" in out and "Running:" not in out and "FAILED" not in out


@pytest.mark.parametrize("final", ["done", "failed"])
def test_wait_ready_still_returns_the_terminal_state_of_a_dead_driver(env, final):
    request = _bound_run(env)
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait(timeout=10)
    scaling.write_json_atomic(request.files.state_json, {"state": final, "driver_pid": gone.pid})
    assert scaling.wait_ready(request.files, gone.pid, timeout=5, poll=0.01)["state"] == final


def test_launch_names_the_verification_phase_when_the_driver_is_still_verifying(env, capsys):
    request = _bound_run(env)
    check = env.preflight(request)

    def spawn(argv, log):
        scaling.write_json_atomic(request.files.state_json, {"state": "verifying_data", "driver_pid": os.getpid()})
        return os.getpid()

    assert scaling.launch(request, check, env.commands, spawn=spawn, ready_timeout=0.05) == 0
    out = capsys.readouterr().out
    assert "verif" in out and "not reported a stage" not in out
    assert "Running:" not in out and "no stage has started" in out and "not verified yet" in out


# -- review fixes: L1 (SIGTERM is not an Exception), L3 (shared lock mutex), D6 (seeds of the eval jobs), T04 -------

def test_driver_terminated_is_not_an_exception_so_a_generic_handler_cannot_swallow_it():
    assert issubclass(scaling.DriverTerminated, BaseException)
    assert not issubclass(scaling.DriverTerminated, Exception)


def test_a_sigterm_during_the_final_checkpoint_checks_ends_the_run_as_terminated(env):
    def terminated(path):
        raise scaling.DriverTerminated()
    env.commands.checkpoint_progress = terminated
    request = env.request(epochs=2, stages="train")
    code, messages = env.drive(request)
    marker = request.files.marker("train")
    assert code == 143, (messages, marker)
    assert "SIGTERM" in marker["reason"] and "unreadable" not in marker["reason"]


def test_the_gpu_lock_mutex_is_writable_for_other_users_whatever_the_umask(tmp_path):
    locks = scaling.GpuLocks(tmp_path / "locks")
    old = os.umask(0o022)
    try:
        with locks.mutex():
            pass
    finally:
        os.umask(old)
    assert (tmp_path / "locks" / ".mutex").stat().st_mode & 0o666 == 0o666


def test_the_eval_marker_records_the_seeds_each_job_ran_with_and_the_text_says_when_a_done_job_kept_others(env):
    first = env.request(epochs=2, milestones="1", eval_seeds=(0,), eval_snapshots="all")
    assert env.drive(first)[0] == 0
    snapshot_job = f"scale6m_s42_lr0.00025_epoch1"
    assert first.files.marker(f"eval_{FINAL}")["seeds"] == [0]
    # the second job failed in the story of the review: its marker and the stage marker are gone
    first.files.marker_path(f"eval_{snapshot_job}").unlink()
    first.files.marker_path("eval").unlink()
    again = env.request(epochs=2, milestones="1", eval_seeds=(0, 1, 2), eval_snapshots="all", stages="eval")
    code, messages = env.drive(again)
    assert code == 0, messages
    marker = again.files.marker("eval")
    assert marker["eval_seeds"] == [0, 1, 2]
    assert marker["job_seeds"] == {FINAL: [0], snapshot_job: [0, 1, 2]}
    assert any(FINAL in m and "seeds [0]" in m and "[0, 1, 2]" in m for m in messages), messages


def test_a_done_eval_marker_without_seeds_is_kept_and_recorded_as_unknown(env):
    request = env.request(epochs=2, eval_seeds=(0,))
    assert env.drive(request)[0] == 0
    path = request.files.marker_path(f"eval_{FINAL}")
    record = json.loads(path.read_text())
    record.pop("seeds")                                     # a marker written before the seeds were recorded
    path.write_text(json.dumps(record))
    request.files.marker_path("eval").unlink()
    again = env.request(epochs=2, eval_seeds=(0,), stages="eval")
    calls = len(env.eval_calls())
    code, messages = env.drive(again)
    assert code == 0 and len(env.eval_calls()) == calls
    assert again.files.marker("eval")["job_seeds"] == {FINAL: None}


def test_the_wandb_run_name_reaches_the_trainer_and_stays_out_of_the_fingerprint(env):
    name = "261226_scalecmp_a_6m_s42_ep2_clean"
    request = env.request(epochs=2, stages="train", wandb_run_name=name)
    assert "wandb_run_name" not in request.params.fingerprint
    code, messages = env.drive(request)
    assert code == 0, messages
    argv = json.loads((request.files.train_dir / "process.json").read_text())["argv"]
    assert argv[argv.index("--wandb-run-name") + 1] == name
    assert json.loads(request.files.manifest_json.read_text())["wandb_run_name"] == name
    plain = env.request(epochs=2, stages="train", run="no_name")
    assert env.drive(plain)[0] == 0
    assert "--wandb-run-name" not in json.loads((plain.files.train_dir / "process.json").read_text())["argv"]


def test_the_wandb_run_name_travels_through_the_cli_and_the_driver_command_and_the_plan(env, capsys):
    name = "261226_scalecmp_a_6m_s42_ep2_clean"
    args = scaling.build_parser().parse_args(_cli(env, "--run", "named", "--train-gpu", "1",
                                                  "--wandb-run-name", name, stages="train"))
    request = scaling.request_from_args(args, env.layout)
    assert request.wandb_run_name == name
    driven = scaling.build_parser().parse_args(scaling.driver_argv(env.commands, request)[len(env.commands.driver):])
    assert scaling.request_from_args(driven, env.layout).wandb_run_name == name
    assert scaling.main(_cli(env, "--run", "named", "--train-gpu", "1", "--wandb-run-name", name, stages="train"),
                        commands=env.commands) == 0
    assert f"--wandb-run-name {name}" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        scaling.build_parser().parse_args(_cli(env, "--wandb-run-name", "  ", stages="train"))
