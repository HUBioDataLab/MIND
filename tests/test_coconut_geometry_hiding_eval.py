"""Evaluation override, provenance and ledger tests of the COCONUT masked-geometry hiding.

``--coconut-geometry-hiding checkpoint|on|off`` of ``core/evaluate_pretrain.py`` and the ledger settings hash.
"""

import copy
import os

import pytest
import torch

import test_evaluate_pretrain as tev
from core import evaluate_pretrain as ev
from core.pretraining_config import create_pretraining_config

OFF = {"enabled": False, "bond_drop_max": 0.0}
LEVEL1 = {"enabled": True, "bond_drop_max": 0.0}
LEVEL2 = {"enabled": True, "bond_drop_max": 0.5}


@pytest.fixture
def model_setup(tmp_path, monkeypatch, cpu_flash):
    return tev._make_setup(tmp_path, monkeypatch)


def _values():
    return tev.load_config_yaml(os.path.join(tev.REPO, "core", "pretraining_config_multidomain_1m_coconut.yaml"))


def _checkpoint_with(setup, coconut, name):
    config = tev._config(setup["tmp"] / "data")
    if coconut is not None:
        config.coconut_masked_geometry_hiding = dict(coconut)
    return tev._checkpoint(setup["tmp"] / "ckpts" / name, config, 0)  # same weights as "a" (seed 0)


def test_eval_switches_hiding_on_for_a_checkpoint_without_the_key_and_off_for_a_hidden_one(model_setup):
    tmp = model_setup["tmp"]
    old = torch.load(model_setup["a"], map_location="cpu", weights_only=False)
    del old["hyper_parameters"]["config"]["coconut_masked_geometry_hiding"]
    torch.save(old, tmp / "ckpts" / "old.ckpt")
    hidden = _checkpoint_with(model_setup, LEVEL1, "hidden.ckpt")
    level2 = _checkpoint_with(model_setup, LEVEL2, "level2.ckpt")
    run = lambda ckpt, name, *extra: tev._run(ckpt, tmp / name, "--domains", "coconut", *extra)
    plain = run(tmp / "ckpts" / "old.ckpt", "plain")
    forced = run(tmp / "ckpts" / "old.ckpt", "forced", "--coconut-geometry-hiding", "on")
    trained = run(hidden, "trained")
    trained_two = run(level2, "trained_two")
    off = run(hidden, "off", "--coconut-geometry-hiding", "off")
    assert forced["mask_digest"] == plain["mask_digest"] == trained["mask_digest"]
    assert forced["domain_mlm"]["coconut"] == trained["domain_mlm"]["coconut"]  # same weights + forced hiding
    assert forced["domain_mlm"]["coconut"] != plain["domain_mlm"]["coconut"]
    assert off["domain_mlm"]["coconut"] == plain["domain_mlm"]["coconut"]
    assert trained_two["domain_mlm"]["coconut"] == trained["domain_mlm"]["coconut"]  # evaluation is level 1 for both
    key = "coconut_masked_geometry_hiding"
    assert key not in plain["provenance"]  # a checkpoint without the feature keeps its old provenance
    assert forced["provenance"][key] == {"source": "on", "checkpoint": OFF, "effective": LEVEL1}
    assert trained["provenance"][key] == {"source": "checkpoint", "checkpoint": LEVEL1, "effective": LEVEL1}
    assert trained_two["provenance"][key] == {"source": "checkpoint", "checkpoint": LEVEL2, "effective": LEVEL1}
    assert off["provenance"][key] == {"source": "off", "checkpoint": LEVEL1, "effective": OFF}
    # an explicit-off checkpoint (the shipped control config carries the key) also writes nothing
    explicit_off = run(_checkpoint_with(model_setup, OFF, "explicit_off.ckpt"), "explicit_off")
    assert key not in explicit_off["provenance"]
    assert explicit_off["domain_mlm"]["coconut"] == plain["domain_mlm"]["coconut"]


@pytest.mark.parametrize("extra", [["--coconut-geometry-hiding", "maybe"], ["--coconut-geometry-hiding"]])
def test_eval_hiding_arguments_fail_loudly(extra, tmp_path):
    with pytest.raises(SystemExit):
        ev.parse_args(["--ckpt", "x.ckpt", "--split", "test", "--seed", "0", "--output-dir", str(tmp_path / "o"), *extra])


def test_eval_override_refuses_a_checkpoint_without_the_coconut_domain():
    config = dict(vars(create_pretraining_config(**_values())))
    config["multi_domain"] = copy.deepcopy(config["multi_domain"])
    config["multi_domain"]["datasets"]["metabolite"]["enabled"] = False
    forced, record = ev.resolve_coconut_geometry_hiding(config, "on")
    with pytest.raises(ValueError, match="COCONUT"):
        create_pretraining_config(**forced)
    assert record["effective"] == LEVEL1


def test_eval_plan_validates_the_override(model_setup, capsys):
    ckpt = model_setup["a"]
    args = ev.parse_args(["--ckpt", str(ckpt), "--split", "val", "--seed", "5", "--device", "cpu",
                          "--output-dir", str(model_setup["tmp"] / "planned"), "--domains", "coconut",
                          "--coconut-geometry-hiding", "on", "--plan"])
    ev.plan_evaluation(args)
    assert "COCONUT masked-geometry hiding: ENABLED (level 1 in evaluation" in capsys.readouterr().out
    assert not (model_setup["tmp"] / "planned").exists()


def test_eval_make_targets_pass_the_coconut_override():
    import subprocess

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def dry_run(target, *extra):
        out = "OUT=/nonexistent/o" if target == "eval-pretrain" else "OUT_ROOT=/nonexistent/o"
        result = subprocess.run(["make", "--no-print-directory", "-n", target, "CKPT=/c.ckpt", "SPLIT=test", "GPU=0",
                                 out, *extra], cwd=repo, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        return " ".join(result.stdout.replace("\\\n", " ").split())

    for target in ("eval-pretrain", "eval-counterfactual", "eval-counterfactual-coconut"):
        assert "--coconut-geometry-hiding on" in dry_run(target, "COCONUT_HIDING=on")
        assert "--coconut-geometry-hiding off" in dry_run(target, "COCONUT_HIDING=off")
        assert "--coconut-geometry-hiding" not in dry_run(target)


def test_ledger_hash_includes_the_coconut_condition_only_when_enabled(tmp_path):
    import json
    from pathlib import Path

    import test_downstream_ledger as tdl
    from downstream import ledger
    from ledger_helpers import SHA_A, card

    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)

    def eval_dir(name, record):
        path = tdl._eval_dir(tmp_path / "e" / name, counterfactual="none")
        if record is not None:
            metrics = json.loads((path / "metrics.json").read_text())
            metrics["provenance"]["coconut_masked_geometry_hiding"] = record
            (path / "metrics.json").write_text(json.dumps(metrics))
        return path

    dirs = {
        "legacy": eval_dir("legacy", None),
        "off_override": eval_dir("off_override", {"source": "off", "checkpoint": LEVEL1, "effective": OFF}),
        "forced_on": eval_dir("forced_on", {"source": "on", "checkpoint": OFF, "effective": LEVEL1}),
        "trained_on": eval_dir("trained_on", {"source": "checkpoint", "checkpoint": LEVEL1, "effective": LEVEL1}),
        "trained_two": eval_dir("trained_two", {"source": "checkpoint", "checkpoint": LEVEL2, "effective": LEVEL1}),
    }
    ledger.ingest(root, outputs_root=outputs, eval_dirs=list(dirs.values()), command="test")
    sha = {}
    for row in tdl._rows(root, task="counterfactual", subset="unimol", metric="top1_acc_real"):
        sha[Path(row["source_metrics_path"]).parent.name] = row["protocol_settings_sha256"]
    assert set(sha) == set(dirs)
    assert sha["forced_on"] == sha["trained_on"] == sha["trained_two"]  # one evaluation condition, whatever the source
    assert sha["legacy"] == sha["off_override"] != sha["forced_on"]  # a disabled condition equals a file without the key
    legacy_settings = {"masking_protocol": {"mlm_mask_ratio": 0.15}, "counterfactual": {"mode": "none", "domains": ["unimol"]},
                       "domains": None}
    assert sha["legacy"] == ledger.sha256_json(legacy_settings)
    broken = eval_dir("broken", {"source": "on"})
    with pytest.raises(ValueError, match="coconut_masked_geometry_hiding"):
        ledger.ingest(tmp_path / "results2", outputs_root=outputs, eval_dirs=[broken], command="test")


