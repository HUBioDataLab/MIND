"""The CORPUS switch of the Makefile (``make -n`` only, nothing runs) and the --corpus-exclusions flag of the plan check."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from core import check_epoch_plan

REPO = Path(__file__).resolve().parents[1]
SETTINGS = ("MIND_CONDA_ENV", "CONDA_ROOT", "MIND_DATA_ROOT", "MIND_MODELS_ROOT", "MIND_HF_HOME", "MIND_RESULTS_ROOT",
            "CORPUS", "CORPUS_MANIFEST", "MAKEFLAGS", "MFLAGS", "MAKELEVEL")
no_local_mk = pytest.mark.skipif((REPO / "local.mk").exists(), reason="a local.mk overrides the defaults")
# Every target that launches core.train_pretrain, core.evaluate_pretrain or core.check_epoch_plan.
HONOURING = {
    "train": ["GPU=0", "CONFIG=m"],
    "check-epoch-plan": ["CONFIG=m"],
    "eval-pretrain": ["GPU=0", "CKPT=c.ckpt", "SPLIT=test", "OUT=o"],
    "eval-counterfactual": ["GPU=0", "CKPT=c.ckpt", "SPLIT=test", "OUT_ROOT=o", "CF_MODES=none masked_pos_noise"],
}


def _run(target, *args, extra_env=None):
    env = {k: v for k, v in os.environ.items() if k not in SETTINGS}
    env["XDG_CONFIG_HOME"] = "/nonexistent"  # keep a per-user local.mk out of the Makefile under test
    env.update(extra_env or {})
    return subprocess.run(["make", "--no-print-directory", "-n", "_LOG_DATETIME=T0", target, *args], cwd=REPO,
                          env=env, capture_output=True, text=True)


def _plan(target, *args, extra_env=None):
    result = _run(target, *args, extra_env=extra_env)
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "exclusions.json"
    path.write_text("{}")
    return path


@no_local_mk
@pytest.mark.parametrize("target", HONOURING)
def test_current_is_the_default_and_adds_nothing(target):
    default = _plan(target, *HONOURING[target])
    assert "corpus" not in default
    assert _plan(target, *HONOURING[target], "CORPUS=current") == default
    # A manifest that is configured but not selected changes nothing either.
    assert _plan(target, *HONOURING[target], "CORPUS_MANIFEST=/no/such.json") == default


@no_local_mk
def test_current_train_arguments_keep_the_extra_flag_slot_after_train_args():
    text = _plan("train", "GPU=0", "CONFIG=m", "TRAIN_ARGS=--lr 0.1")
    assert "\t--lr 0.1 \\\n\t--output-dir" in text


@no_local_mk
@pytest.mark.parametrize("target", HONOURING)
def test_clean_adds_the_flag_to_every_launching_target(target, manifest):
    default = _plan(target, *HONOURING[target])
    text = _plan(target, *HONOURING[target], "CORPUS=clean", f"CORPUS_MANIFEST={manifest}")
    flag = f'--corpus-exclusions "{manifest}"'
    assert text.count(flag) == 1
    assert text.replace(f" {flag}", "") == default


@no_local_mk
def test_clean_flag_follows_train_args(manifest):
    text = _plan("train", "GPU=0", "CONFIG=m", "TRAIN_ARGS=--lr 0.1", "CORPUS=clean", f"CORPUS_MANIFEST={manifest}")
    assert f'--lr 0.1 --corpus-exclusions "{manifest}" \\\n\t--output-dir' in text


@no_local_mk
def test_manifest_may_come_from_local_mk(tmp_path, manifest):
    (tmp_path / "local.mk").write_text(f"CORPUS_MANIFEST ?= {manifest}\n")
    env = {k: v for k, v in os.environ.items() if k not in SETTINGS}
    env["XDG_CONFIG_HOME"] = "/nonexistent"
    result = subprocess.run(["make", "--no-print-directory", "-I", str(tmp_path), "-n", "train", "GPU=0", "CORPUS=clean"],
                            cwd=REPO, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert f'--corpus-exclusions "{manifest}"' in result.stdout


@no_local_mk
@pytest.mark.parametrize("target", HONOURING)
def test_clean_without_a_manifest_is_refused(target):
    result = _run(target, *HONOURING[target], "CORPUS=clean")
    assert result.returncode != 0
    assert "CORPUS=clean needs CORPUS_MANIFEST" in result.stderr
    assert result.stdout == ""


@no_local_mk
@pytest.mark.parametrize("target", HONOURING)
def test_clean_with_a_missing_manifest_is_refused(target, tmp_path):
    missing = tmp_path / "absent.json"
    result = _run(target, *HONOURING[target], "CORPUS=clean", f"CORPUS_MANIFEST={missing}")
    assert result.returncode != 0
    assert f"CORPUS_MANIFEST is not a file: {missing}" in result.stderr
    assert result.stdout == ""
    result = _run(target, *HONOURING[target], "CORPUS=clean", f"CORPUS_MANIFEST={tmp_path}")
    assert result.returncode != 0 and "is not a file" in result.stderr


@no_local_mk
@pytest.mark.parametrize("value", ["Clean", "dirty", "none", "1"])
def test_unknown_corpus_value_is_refused(value, manifest):
    result = _run("train", "GPU=0", "CONFIG=m", f"CORPUS={value}", f"CORPUS_MANIFEST={manifest}")
    assert result.returncode != 0
    assert f'CORPUS must be current or clean, not "{value}"' in result.stderr
    assert result.stdout == ""


@no_local_mk
@pytest.mark.parametrize("target,args", [("scale-run", ["SIZE=30m", "SEED=1", "LR=0.1", "EPOCHS=1"]),
                                         ("scale-pilot", ["SIZE=30m", "SEED=1", "EPOCHS=1", "LRS=0.1", "GPUS=0"]),
                                         ("bench-steps", ["GPU=0", "REPORT=r", "OUT=o"])])
def test_targets_that_cannot_honour_clean_refuse_it(target, args, manifest):
    assert "--corpus-exclusions" not in _plan(target, *args)
    result = _run(target, *args, "CORPUS=clean", f"CORPUS_MANIFEST={manifest}")
    assert result.returncode != 0
    assert f"CORPUS=clean is not supported by {target}" in result.stderr


@no_local_mk
def test_unrelated_targets_ignore_the_switch():
    assert _plan("ds-status", "CORPUS=whatever") == _plan("ds-status")


def test_help_lists_the_switch():
    result = subprocess.run(["make", "--no-print-directory", "help"], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0
    assert "CORPUS=clean CORPUS_MANIFEST=<json>" in result.stdout


def test_no_tracked_makefile_default_names_a_manifest_path():
    text = (REPO / "Makefile").read_text()
    assert "\nCORPUS_MANIFEST ?=\n" in text


# -- the plan check takes the same flag ---------------------------------------------------------------------

def test_check_epoch_plan_passes_the_manifest_into_the_multi_domain_config(capsys):
    seen = {}

    def fake_counts(config, epochs):
        seen["value"] = config.multi_domain.get("corpus_exclusions")
        return 100, [{"epoch": 0, "natural_batches": 90, "actual_total_atoms": 900, "mean_atoms_per_batch": 10.0}]

    base = ["check_epoch_plan", "--config-yaml-path", str(REPO / "core/pretraining_config_multidomain_1m_coconut.yaml"),
            "--epochs", "1"]
    with mock.patch.object(check_epoch_plan, "natural_plan_counts", side_effect=fake_counts):
        with mock.patch.object(sys, "argv", base):
            assert check_epoch_plan.main() == 0
        assert seen["value"] is None
        with mock.patch.object(sys, "argv", base + ["--corpus-exclusions", "/m.json"]):
            assert check_epoch_plan.main() == 0
        assert seen["value"] == "/m.json"
