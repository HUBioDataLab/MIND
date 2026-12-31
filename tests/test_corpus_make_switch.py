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
            "CORPUS", "CORPUS_MANIFEST", "CORPUS_MANIFEST_SHA256", "MAKEFLAGS", "MFLAGS", "MAKELEVEL")
no_local_mk = pytest.mark.skipif((REPO / "local.mk").exists(), reason="a local.mk overrides the defaults")
# Every target that launches core.train_pretrain, core.evaluate_pretrain or core.check_epoch_plan.
HONOURING = {
    "train": ["GPU=0", "CONFIG=m"],
    "check-epoch-plan": ["CONFIG=m"],
    "eval-pretrain": ["GPU=0", "CKPT=c.ckpt", "SPLIT=test", "OUT=o"],
    "eval-counterfactual": ["GPU=0", "CKPT=c.ckpt", "SPLIT=test", "OUT_ROOT=o", "CF_MODES=none masked_pos_noise"],
    "eval-counterfactual-coconut": ["GPU=0", "CKPT=c.ckpt", "SPLIT=test", "OUT_ROOT=o", "CF_MODES_COCONUT=none"],
}


def _run(target, *args, extra_env=None):
    env = {k: v for k, v in os.environ.items() if k not in SETTINGS}
    env["XDG_CONFIG_HOME"] = "/nonexistent"  # keep a per-user local.mk out of the Makefile under test
    env.update(extra_env or {})
    return subprocess.run(["make", "--no-print-directory", "-n", "_LOG_DATETIME=T0", target, *args], cwd=REPO,
                          env=env, capture_output=True, text=True)


def _make_for_real(target, *args):
    env = {k: v for k, v in os.environ.items() if k not in SETTINGS}
    env["XDG_CONFIG_HOME"] = "/nonexistent"
    return subprocess.run(["make", "--no-print-directory", "_LOG_DATETIME=T0", target, *args], cwd=REPO, env=env,
                          capture_output=True, text=True)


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
    assert "--lr 0.1 --output-dir" in " ".join(text.split())  # the recipe line layout is not part of the contract


@no_local_mk
@pytest.mark.parametrize("target", HONOURING)
def test_clean_adds_the_flag_to_every_launching_target(target, manifest):
    default = _plan(target, *HONOURING[target])
    text = _plan(target, *HONOURING[target], "CORPUS=clean", f"CORPUS_MANIFEST={manifest}")
    flag = f'--corpus-exclusions "{manifest}"'
    assert text.count(flag) == 1
    assert text.replace(f" {flag}", "") == default


@no_local_mk
@pytest.mark.parametrize("target", HONOURING)
def test_clean_with_a_pin_adds_the_digest_flag_to_every_launching_target(target, manifest):
    digest = "ab" * 32
    plain = _plan(target, *HONOURING[target], "CORPUS=clean", f"CORPUS_MANIFEST={manifest}")
    assert "--corpus-exclusions-sha256" not in plain
    pinned = _plan(target, *HONOURING[target], "CORPUS=clean", f"CORPUS_MANIFEST={manifest}",
                   f"CORPUS_MANIFEST_SHA256={digest}")
    flag = f'--corpus-exclusions-sha256 "{digest}"'
    assert pinned.count(flag) == 1
    assert pinned.replace(f" {flag}", "") == plain


@no_local_mk
def test_a_pin_without_the_clean_switch_is_refused(manifest):
    result = _run("train", "GPU=0", "CONFIG=m", f"CORPUS_MANIFEST={manifest}", f"CORPUS_MANIFEST_SHA256={'ab' * 32}")
    assert result.returncode != 0 and "CORPUS_MANIFEST_SHA256 needs CORPUS=clean" in result.stderr
    assert result.stdout == ""
    # a pin that is unset keeps the current recipe byte-identical
    assert _plan("train", "GPU=0", "CONFIG=m", "CORPUS_MANIFEST_SHA256=") == _plan("train", "GPU=0", "CONFIG=m")


@no_local_mk
def test_clean_flag_follows_train_args(manifest):
    text = _plan("train", "GPU=0", "CONFIG=m", "TRAIN_ARGS=--lr 0.1", "CORPUS=clean", f"CORPUS_MANIFEST={manifest}")
    assert f'--lr 0.1 --corpus-exclusions "{manifest}" --output-dir' in " ".join(text.split())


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
                                         ("bench-steps", ["GPU=0", "REPORT=r", "OUT=o"]),
                                         ("seen-counts", ["OUT=o"])])
def test_targets_that_cannot_honour_clean_refuse_it(target, args, manifest):
    assert "--corpus-exclusions" not in _plan(target, *args)
    result = _run(target, *args, "CORPUS=clean", f"CORPUS_MANIFEST={manifest}")
    assert result.returncode != 0
    assert f"CORPUS=clean is not supported by {target}" in result.stderr


@no_local_mk
def test_unrelated_targets_ignore_the_switch():
    assert _plan("ds-status", "CORPUS=whatever") == _plan("ds-status")


DS_RUN = ["MODEL=snap", "GPU=0"]


@no_local_mk
@pytest.mark.parametrize("modes", [None, "none", "none masked_pos_noise esa_edges_shuffle"])
@pytest.mark.parametrize("plan", [False, True])
def test_ds_run_counterfactual_refuses_clean_before_anything_starts(modes, plan, manifest):
    args = [*DS_RUN, "COUNTERFACTUAL=1", *([f"CF_MODES={modes}"] if modes else []), *(["PLAN=1"] if plan else [])]
    for extra in (["CORPUS=clean", f"CORPUS_MANIFEST={manifest}"], ["CORPUS=clean"]):
        result = _run("ds-run", *args, *extra)
        assert result.returncode != 0
        assert "CORPUS=clean is not supported by ds-run COUNTERFACTUAL=1" in result.stderr
        assert result.stdout == ""


@no_local_mk
def test_ds_run_counterfactual_with_current_is_unchanged_and_plain_ds_run_ignores_clean(manifest):
    cf = [*DS_RUN, "COUNTERFACTUAL=1", "CF_MODES=none masked_pos_noise"]
    default = _plan("ds-run", *cf)
    assert _plan("ds-run", *cf, "CORPUS=current") == default
    assert "--counterfactual" in default
    # Downstream-only ds-run reads no pretraining corpus: the switch stays ignored there.
    assert _plan("ds-run", *DS_RUN, "CORPUS=clean", f"CORPUS_MANIFEST={manifest}") == _plan("ds-run", *DS_RUN)
    assert _plan("ds-run", *DS_RUN, "COUNTERFACTUAL=0", "CORPUS=clean") == _plan("ds-run", *DS_RUN, "COUNTERFACTUAL=0")


CF_TARGETS = {
    "eval-counterfactual": ["GPU=0", "CKPT=c.ckpt", "SPLIT=test", "CF_MODES=none masked_pos_noise"],
    "eval-counterfactual-coconut": ["GPU=0", "CKPT=c.ckpt", "SPLIT=test", "CF_MODES_COCONUT=none coconut_geometry_hidden"],
}


def _root_guard_lines(target, root, *extra):
    """The recipe lines that reserve or check OUT_ROOT (``make -n`` prints them without running them)."""
    lines = _plan(target, *CF_TARGETS[target], f"OUT_ROOT={root}", *extra).splitlines()
    return [line for line in lines if "OUT_ROOT exists" in line]


@no_local_mk
@pytest.mark.parametrize("target", CF_TARGETS)
def test_counterfactual_sweeps_reserve_a_new_out_root_atomically_and_refuse_an_existing_one(target, tmp_path):
    root = tmp_path / "sweep"
    guard, = _root_guard_lines(target, root)
    assert guard.startswith("mkdir -p") and guard.count('{ mkdir "') == 1  # parents with -p, the root with one plain mkdir
    first = subprocess.run(["bash", "-c", guard], capture_output=True, text=True)
    assert first.returncode == 0 and root.is_dir() and list(root.iterdir()) == []
    second = subprocess.run(["bash", "-c", guard], capture_output=True, text=True)
    assert second.returncode == 1 and f"OUT_ROOT exists or cannot be created: {root}" in second.stdout
    (root / "mark").write_text("another run")
    third = subprocess.run(["bash", "-c", guard], capture_output=True, text=True)
    assert third.returncode == 1 and (root / "mark").read_text() == "another run"


@no_local_mk
def test_the_coconut_plan_run_checks_the_root_with_the_same_guard_and_creates_nothing(tmp_path):
    ckpt = tmp_path / "c.ckpt"
    ckpt.write_bytes(b"x")
    args = ["GPU=0", f"CKPT={ckpt}", "SPLIT=test", "CF_MODES_COCONUT=none", "PLAN=1"]
    fresh = tmp_path / "fresh"
    guard, = _root_guard_lines("eval-counterfactual-coconut", fresh, "PLAN=1", f"CKPT={ckpt}")
    assert guard.startswith("test ! -e") and "mkdir" not in guard
    assert not fresh.exists()  # make -n ran nothing
    existing = tmp_path / "existing"
    existing.mkdir()
    refused = _make_for_real("eval-counterfactual-coconut", *args, f"OUT_ROOT={existing}")
    assert refused.returncode != 0 and f"OUT_ROOT exists: {existing}" in refused.stdout + refused.stderr
    assert "=== counterfactual" not in refused.stdout          # stopped before the evaluator ran
    created = _make_for_real("eval-counterfactual-coconut", *args, f"OUT_ROOT={fresh}")
    assert "=== counterfactual none" in created.stdout           # the guard passed; the evaluator then rejects the fake checkpoint
    assert not fresh.exists()                                    # a plan run never creates the root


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


@no_local_mk
def test_the_coconut_counterfactual_sweep_applies_the_manifest_inside_its_mode_loop_and_in_its_plan_run(manifest):
    modes = ["CF_MODES_COCONUT=none coconut_geometry_hidden"]
    args = ["GPU=0", "CKPT=c.ckpt", "SPLIT=test", "OUT_ROOT=o", *modes]
    flag = f'--corpus-exclusions "{manifest}"'
    assert _plan("eval-counterfactual-coconut", *args, "CORPUS=clean", f"CORPUS_MANIFEST={manifest}").count(flag) == 1  # one shell loop over all modes
    plan = _plan("eval-counterfactual-coconut", *args, "PLAN=1", "CORPUS=clean", f"CORPUS_MANIFEST={manifest}")
    assert plan.count(flag) == 1 and "--plan" in plan and "coconut_geometry_hidden" in plan
    assert "--corpus-exclusions" not in _plan("eval-counterfactual-coconut", *args, "PLAN=1")
