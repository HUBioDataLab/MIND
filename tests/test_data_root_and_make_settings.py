"""MIND_DATA_ROOT expansion in configs and the machine-independent Makefile defaults (``make -n`` only, nothing runs)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

from core.pretraining_config import load_config_yaml
from data_loading import data_root as dr
from downstream.tasks import MOLNET_TASKS
from downstream.tasks.ec import dataset as ec_dataset

REPO = Path(__file__).resolve().parents[1]
# Settings a caller may have in its environment; MAKEFLAGS would pass an outer `make VAR=...` to the inner make.
LOCAL_SETTINGS = ("MIND_CONDA_ENV", "CONDA_ROOT", "MIND_DATA_ROOT", "MIND_MODELS_ROOT", "MIND_HF_HOME",
                  "MIND_RESULTS_ROOT", "MAKEFLAGS", "MFLAGS", "MAKELEVEL")
no_local_mk = pytest.mark.skipif((REPO / "local.mk").exists(), reason="a local.mk overrides the defaults")


def _make(*args, makefiles=(), extra_env=None):
    env = {k: v for k, v in os.environ.items() if k not in LOCAL_SETTINGS}
    env["XDG_CONFIG_HOME"] = "/nonexistent"  # keep a per-user local.mk out of the Makefile defaults under test
    env.update(extra_env or {})
    files = [arg for path in makefiles for arg in ("-f", str(path))]
    result = subprocess.run(["make", "--no-print-directory", *files, *args], cwd=REPO, env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return " ".join(result.stdout.replace("\\\n", " ").split())


# -- data root -------------------------------------------------------------------------------------------

def test_expansion_uses_the_environment_and_defaults_to_repo_datasets(monkeypatch):
    monkeypatch.setenv("MIND_DATA_ROOT", "/data/x")
    assert dr.expand_data_root({"a": ["${MIND_DATA_ROOT}/p", 3], "b": "plain"}) == {"a": ["/data/x/p", 3], "b": "plain"}
    monkeypatch.setenv("MIND_DATA_ROOT", "")
    assert dr.expand_data_root("${MIND_DATA_ROOT}/p") == f"{REPO / 'datasets'}/p"
    monkeypatch.delenv("MIND_DATA_ROOT")
    assert dr.data_root() == REPO / "datasets"


def test_unknown_variable_is_refused(monkeypatch):
    monkeypatch.setenv("MIND_DATA_ROOT", "/data/x")
    with pytest.raises(ValueError, match="only"):
        dr.expand_data_root({"chunk_dir": "${MIND_DATA_DIR}/proteins"})


def test_pretraining_and_task_configs_resolve_under_the_data_root(monkeypatch):
    monkeypatch.setenv("MIND_DATA_ROOT", "/data/x")
    config = load_config_yaml(REPO / "core" / "pretraining_config_multidomain_1m_coconut.yaml")
    split = config["multi_domain"]["datasets"]["pdb"]["splits"]["train"]
    assert split["chunk_dir"] == "/data/x/proteins/processed_14atom_1m_edgefree_train"
    assert config["dataset_download_dir"].startswith("/data/x/")
    assert ec_dataset.load_task_config()["data_root"] == "/data/x/downstream/ec/protein"


def test_no_tracked_config_or_makefile_names_a_home_directory():
    tracked = subprocess.run(["git", "ls-files", "Makefile", "*.yaml"], cwd=REPO, capture_output=True, text=True,
                             check=True).stdout.split()
    assert tracked
    offenders = [path for path in tracked if "/home/" in (REPO / path).read_text()]
    assert offenders == []
    for path in tracked:
        if path.endswith(".yaml"):
            yaml.safe_load((REPO / path).read_text())


# -- Makefile settings ------------------------------------------------------------------------------------

@no_local_mk
def test_defaults_are_repo_relative_and_use_the_calling_environment():
    text = _make("-n", "ds-ledger-verify")
    assert f'MIND_RESULTS_ROOT="{REPO}/results"' in text
    assert "HF_HOME" not in text and "conda activate" not in text
    text = _make("-n", "ds-embed", "TASK=ec", "MODEL=esm2_t6_8M_UR50D", "GPU=1")
    assert f"--hf-cache-dir {REPO}/models/huggingface/hub" in text
    text = _make("-n", "ds-embed", "TASK=ec", "MODEL=esm2_t6_8M_UR50D", "GPU=1", "MIND_HF_HOME=/hf")
    assert 'export HF_HOME="/hf"' in text and "--hf-cache-dir /hf/hub" in text


def test_conda_environment_and_roots_come_from_local_mk(tmp_path):
    (tmp_path / "local.mk").write_text("MIND_CONDA_ENV ?= /envs/mind\nCONDA_ROOT ?= /opt/conda\n"
                                       "MIND_RESULTS_ROOT ?= /results/mind\nMIND_DATA_ROOT ?= /data/mind\n")
    if (REPO / "local.mk").exists():
        pytest.skip("a local.mk in the repository takes precedence over -I")
    text = _make("-I", str(tmp_path), "-n", "ds-ledger-verify")
    assert 'source "/opt/conda/etc/profile.d/conda.sh" && conda activate "/envs/mind"' in text
    assert 'MIND_RESULTS_ROOT="/results/mind"' in text
    text = _make("-I", str(tmp_path), "-n", "ds-ledger-verify", extra_env={"MIND_RESULTS_ROOT": "/env/results"})
    assert 'MIND_RESULTS_ROOT="/env/results"' in text


def test_data_and_model_roots_are_exported_to_every_recipe(tmp_path):
    probe = tmp_path / "probe.mk"
    probe.write_text("print-roots:\n\t@echo data=$$MIND_DATA_ROOT models=$$MIND_MODELS_ROOT\n")
    assert _make("print-roots", "MIND_DATA_ROOT=/d", "MIND_MODELS_ROOT=/m",
                 makefiles=(REPO / "Makefile", probe)) == "data=/d models=/m"
    assert _make("print-roots", makefiles=(REPO / "Makefile", probe),
                 extra_env={"MIND_DATA_ROOT": "/env/d"}).startswith("data=/env/d ")


def test_molnet_alias_expands_to_the_registered_moleculenet_tasks():
    tasks = ",".join(MOLNET_TASKS)
    assert f"--tasks {tasks} " in _make("-n", "ds-run", "MODEL=m", "GPU=0", "PLAN=1", "TASKS=molnet")
    assert f"--tasks {tasks},ec " in _make("-n", "ds-run", "MODEL=m", "GPU=0", "PLAN=1", "TASKS=molnet,ec")
    assert "--tasks all " in _make("-n", "ds-run", "MODEL=m", "GPU=0", "PLAN=1")
    assert "--tasks ec,lba " in _make("-n", "ds-run", "MODEL=m", "GPU=0", "PLAN=1", "TASKS=ec,lba")


def test_moleculenet_download_target_and_help():
    text = _make("-n", "ds-download", "TASK=mn_bbbp")
    assert "python -u -m downstream.tasks.molnet.prepare download --task mn_bbbp" in text
    help_text = _make("help")
    for name in ("ds-run", "ds-status", "ds-validate", "TASKS=all|molnet", "ds-download TASK=mn_bbbp"):
        assert name in help_text, name


def test_train_extra_arguments_and_step_benchmark_target():
    text = _make("-n", "train", "GPU=1", "CONFIG=pretraining_config_scale_30m", "EPOCHS=10",
                 "TRAIN_ARGS=--lr 0.00025 --checkpoint-epochs 25 75")
    assert "--config-yaml-path core/pretraining_config_scale_30m.yaml" in text
    assert "--lr 0.00025 --checkpoint-epochs 25 75" in text
    assert "--lr" not in _make("-n", "train", "GPU=1", "CONFIG=pretraining_config_scale_30m", "EPOCHS=10")
    bench = _make("-n", "bench-steps", "GPU=1", "CONFIG=pretraining_config_scale_30m",
                  "REPORT=/r/report.json", "OUT=/r/out", "STEPS=50")
    assert "core.benchmark_pretraining_steps" in bench and "--steps 50" in bench
    assert '--report "/r/report.json"' in bench and 'CUDA_VISIBLE_DEVICES=1' in bench
    help_text = _make("help")
    assert "bench-steps" in help_text and "TRAIN_ARGS" in help_text


def test_pilot_summary_and_scale_eta_targets():
    text = _make("-n", "pilot-summary", "RUNS=/o/run_a /o/run_b")
    assert "core.scale_pilot_summary" in text and '--run "/o/run_a" --run "/o/run_b"' in text
    assert 'CUDA_VISIBLE_DEVICES=""' in text
    eta = _make("-n", "scale-eta", "REPORT=/r/report.json", "EPOCHS=50", "GPUS=3")
    assert "core.scale_eta" in eta and '--report "/r/report.json"' in eta
    assert "--epochs 50" in eta and "--gpus 3" in eta
    default = _make("-n", "scale-eta", "REPORT=/r/report.json")
    assert "--epochs 100" in default and "--gpus 2" in default
    help_text = _make("help")
    assert "pilot-summary" in help_text and "scale-eta" in help_text
    for args in (["pilot-summary"], ["scale-eta"]):
        result = subprocess.run(["make", "--no-print-directory", *args], cwd=REPO, capture_output=True, text=True)
        assert result.returncode != 0 and "ERROR: set" in result.stdout + result.stderr


def test_scaling_targets():
    run = _make("-n", "scale-run", "SIZE=30m", "SEED=42", "LR=0.00025", "EPOCHS=100", "TRAIN_GPU=3", "EVAL_GPUS=4,5",
                "MILESTONES=25 50 75", "RUN=custom_id", "STAGES=train,snapshot", "EXPECTED=/r/expected.yaml",
                "BENCH=/r/bench.json", "PLAN=1")
    assert "python -m core.scaling run --size 30m --seed 42 --lr 0.00025 --epochs 100" in run
    assert "--train-gpu 3 --eval-gpus 4,5" in run and '--milestones "25 50 75"' in run
    # parameters left out are not passed: a new run takes the defaults, an existing run its record
    assert "--eval-tasks" not in run and "--heads" not in run and "--eval-snapshots" not in run
    assert '--run "custom_id"' in run and "--stages train,snapshot" in run and "--plan" in run
    assert '--expected "/r/expected.yaml"' in run and '--bench "/r/bench.json"' in run
    assert 'CUDA_VISIBLE_DEVICES=""' in run and "MIND_RESULTS_ROOT=" in run and "--log-dir logs/" in run
    default = _make("-n", "scale-run", "SIZE=6m", "SEED=1", "LR=0.001", "EPOCHS=10", "HEADS=linear",
                    "EVAL_TASKS=molnet", "OUTPUTS_ROOT=/o", "MIND_GPU_LOCK_DIR=/locks")
    assert "--heads linear " in default and '--eval-tasks "molnet"' in default and "--plan" not in default
    assert '--outputs-root "/o"' in default and '--lock-dir "/locks"' in default
    assert "--ckpt" not in default and "--force" not in default and "--keep-free" not in default
    resumed = _make("-n", "scale-run", "SIZE=30m", "SEED=42", "LR=0.00025", "EPOCHS=150", "TRAIN_GPU=3",
                    "STAGES=train,snapshot", "CKPT=/c/epoch-100.ckpt", "FORCE=1", "RESUME=no", "RESUME_EVERY=10",
                    "RESUME_KEEP=3", "KEEP_FREE=0")
    assert '--ckpt "/c/epoch-100.ckpt" --force --resume no --resume-every 10 --resume-keep 3' in resumed
    assert "--keep-free 0" in resumed and "--stages train,snapshot" in resumed and "--eval-gpus" not in resumed
    assert "--ri-finetune-tasks" not in resumed
    subset = _make("-n", "scale-run", "SIZE=30m", "SEED=42", "LR=0.00025", "EPOCHS=100", "RI_FINETUNE_TASKS=all")
    assert '--ri-finetune-tasks "all"' in subset
    selected = _make("-n", "scale-run", "SIZE=30m", "SEED=42", "LR=0.00025", "EPOCHS=100", "EVAL_SNAPSHOTS=all",
                     "HEADS=linear,mlp,finetune", "EVAL_SEEDS=0",
                     "EVAL_RI_FINETUNE_TASKS=none")
    assert '--eval-snapshots "all"' in selected and "--heads linear,mlp,finetune" in selected
    assert '--eval-seeds "0"' in selected and "--eval-seeds" not in run
    assert '--eval-ri-finetune-tasks "none"' in selected and "--eval-ri-finetune-tasks" not in run
    pilot_free = _make("-n", "scale-pilot", "SIZE=30m", "LRS=0.00025", "GPUS=1", "EPOCHS=10", "SEED=42", "KEEP_FREE=0")
    assert "--keep-free 0" in pilot_free
    status = _make("-n", "scale-status", "RUN=custom_id", "BENCH=/r/bench.json")
    assert 'core.scaling status --run "custom_id" --bench "/r/bench.json"' in status
    assert 'core.scaling stop --run "custom_id"' in _make("-n", "scale-stop", "RUN=custom_id")
    pilot = _make("-n", "scale-pilot", "SIZE=30m", "LRS=0.000125 0.00025 0.0005", "GPUS=1 2 3", "EPOCHS=10",
                  "SEED=42", "PLAN=1")
    assert "core.scaling pilot --size 30m --seed 42 --epochs 10 --lrs 0.000125 0.00025 0.0005 --gpus 1 2 3" in pilot
    assert "--plan" in pilot
    pick = _make("-n", "scale-pilot-pick", "SIZE=30m", "SEED=42")
    assert "core.scaling pilot-pick --size 30m --seed 42" in pick
    help_text = _make("help")
    assert "scale-run" in help_text and "scale-pilot" in help_text and "scale-status" in help_text
    for args in (["scale-run", "SIZE=30m"], ["scale-status"], ["scale-stop"], ["scale-pilot", "SIZE=30m"],
                 ["scale-pilot-pick"]):
        result = subprocess.run(["make", "--no-print-directory", *args], cwd=REPO, capture_output=True, text=True)
        assert result.returncode != 0 and "ERROR: set" in result.stdout + result.stderr
