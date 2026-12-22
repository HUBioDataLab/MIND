"""Probe overrides, the separate read / write roots, the sweep driver and the ledger guard.

Tiny synthetic embeddings only (the LBA task: regression, small config); no real data, no GPU, nothing written outside
``tmp_path``.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from downstream import ledger, probe, probe_sweep
from downstream.common import heads, registry
from ledger_helpers import SHA_A, card, ec_metrics, write_probe

REPO = Path(__file__).resolve().parents[1]
POOLINGS = ("mean_atoms", "ca", "mean_residues", "concat_pocket_ligand")
MODEL = "toy"


def _embeddings(root: Path, *, dim: int = 4, model: str = MODEL) -> None:
    """LBA identity30 / joint embeddings with every pooling the task lists (concat is twice as wide)."""
    rng = np.random.default_rng(0)
    for split, count in {"train": 30, "val": 10, "test": 10}.items():
        features = rng.normal(size=(count, dim)).astype(np.float32)
        labels = (features[:, :1] * 2 + 6.0).astype(np.float32)
        arrays = {f"emb_{name}": features for name in POOLINGS[:3]}
        arrays["emb_concat_pocket_ligand"] = np.concatenate([features, features], axis=1)
        path = root / "downstream" / "lba" / model / "embeddings" / f"identity30.joint.{split}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, chains=np.array([f"{split}{i}" for i in range(count)]), labels=labels, **arrays)
        path.with_suffix(".json").write_text(json.dumps({"split": split}))


def _probe_args(embeddings: Path, outputs: Path, *extra: str, head: str = "mlp") -> list:
    return ["--task", "lba", "--model-id", MODEL, "--head", head, "--seeds", "0", "--pooling", "concat_pocket_ligand",
            "--data-root", str(embeddings.parent / "data"), "--outputs-root", str(outputs),
            "--embeddings-root", str(embeddings), "--threads", "1", *extra]


def _result(outputs: Path, *, head: str = "mlp") -> Path:
    return (outputs / "downstream" / "lba" / MODEL / f"{head}_probe.identity30.joint.concat_pocket_ligand" / "seed0")


def _tree(path: Path) -> set:
    return {p.relative_to(path).as_posix() for p in path.rglob("*")}


@pytest.fixture
def roots(tmp_path):
    embeddings = tmp_path / "shared"
    _embeddings(embeddings)
    return embeddings, tmp_path / "sweep_out"


# ---------------------------------------------------------------------------------------------------------
# Heads
# ---------------------------------------------------------------------------------------------------------

def test_default_mlp_head_is_unchanged_and_variants_are_opt_in():
    torch.manual_seed(3)
    new = heads.build_head("mlp", 7, 2, hidden_dim=5, dropout=0.2)
    torch.manual_seed(3)
    old = nn.Sequential(nn.Linear(7, 5), nn.ReLU(), nn.Dropout(0.2), nn.Linear(5, 2))
    assert [type(m) for m in new] == [type(m) for m in old]
    assert all(torch.equal(a, b) for a, b in zip(new.state_dict().values(), old.state_dict().values()))
    hf = heads.build_head("mlp", 7, 2, hidden_dim=7, dropout=0.1, variant="hf_tanh")
    assert [type(m) for m in hf] == [nn.Dropout, nn.Linear, nn.Tanh, nn.Dropout, nn.Linear]
    assert hf[1].weight.shape == (7, 7) and hf[4].weight.shape == (2, 7) and hf[0].p == 0.1


@pytest.mark.parametrize("kind, kwargs, message", [
    ("mlp", {"hidden_dim": 5, "variant": "hf_tanh"}, "hidden width = input width"),
    ("linear", {"variant": "hf_tanh"}, "mlp head only"),
    ("mlp", {"variant": "gelu"}, "unknown head variant"),
])
def test_head_variant_misuse_fails_loud(kind, kwargs, message):
    with pytest.raises(ValueError, match=message):
        heads.build_head(kind, 7, 2, **kwargs)


# ---------------------------------------------------------------------------------------------------------
# Probe settings and roots
# ---------------------------------------------------------------------------------------------------------

BLOCK = {"pooling": "mean_atoms", "seeds": [0], "epochs": 3, "patience": 2, "batch_size": 8, "lr": 0.001,
         "weight_decay": 0.0001, "mlp_hidden": 512, "mlp_dropout": 0.2}
NONE = {name: None for name in probe.PROBE_OVERRIDES}


def test_no_override_returns_the_task_settings_object_itself():
    settings, applied = probe.resolve_probe_settings(BLOCK, head="mlp", kind="regression", overrides=NONE)
    assert settings is BLOCK and applied == {}


def test_overrides_replace_only_what_is_given_and_are_returned_as_typed():
    settings, applied = probe.resolve_probe_settings(
        BLOCK, head="mlp", kind="regression", overrides={**NONE, "lr": 0.003, "mlp_hidden": "in_dim"})
    assert applied == {"lr": 0.003, "mlp_hidden": "in_dim"}
    assert settings == {**BLOCK, "lr": 0.003, "mlp_hidden": "in_dim"} and BLOCK["lr"] == 0.001
    assert probe.resolve_in_dim(settings, 640)["mlp_hidden"] == 640 and probe.resolve_in_dim(BLOCK, 640) is BLOCK


@pytest.mark.parametrize("head, kind, overrides, message", [
    ("mlp", "regression", {"lr": 0.0}, "lr must be positive"),
    ("mlp", "regression", {"weight_decay": -1.0}, "weight_decay must be >= 0"),
    ("mlp", "regression", {"mlp_dropout": 1.0}, "mlp_dropout must be in"),
    ("mlp", "regression", {"mlp_hidden": 0}, "mlp_hidden must be"),
    ("mlp", "regression", {"head_variant": "hf_tanh"}, "also pass --mlp-hidden in_dim"),
    ("linear", "regression", {"mlp_dropout": 0.5}, "apply to the mlp head only"),
    ("mlp", "pair_classification", {"lr": 0.01}, "pair_classification"),
])
def test_invalid_overrides_fail_loud(head, kind, overrides, message):
    with pytest.raises(ValueError, match=message):
        probe.resolve_probe_settings(BLOCK, head=head, kind=kind, overrides={**NONE, **overrides})


def test_override_roots_must_be_explicit_and_separate(tmp_path, monkeypatch):
    default = tmp_path / "default_outputs"
    monkeypatch.setenv("MIND_OUTPUTS_ROOT", str(default))
    shared = tmp_path / "shared"
    probe.check_override_roots(tmp_path / "sweep", shared)
    with pytest.raises(ValueError, match="need both"):
        probe.check_override_roots(None, shared)
    with pytest.raises(ValueError, match="need both"):
        probe.check_override_roots(tmp_path / "sweep", None)
    for bad in (shared, shared / "inside", default, default / "inside"):
        with pytest.raises(ValueError, match="must not be written next to"):
            probe.check_override_roots(bad, shared)
    shared.mkdir()
    link = tmp_path / "link_to_shared"
    link.symlink_to(shared, target_is_directory=True)     # resolved paths are compared
    with pytest.raises(ValueError, match="must not be written next to"):
        probe.check_override_roots(link, shared)


# ---------------------------------------------------------------------------------------------------------
# probe.main: defaults unchanged, overrides recorded, roots separated
# ---------------------------------------------------------------------------------------------------------

def test_default_probe_run_is_bit_identical_to_the_literal_old_head_and_records_no_new_keys(roots, monkeypatch):
    embeddings, outputs = roots
    assert probe.main(_probe_args(embeddings, outputs)) == 0
    out = _result(outputs)
    config = json.loads((out / "config.json").read_text())
    assert "probe_overrides" not in config and not set(probe.PROBE_OVERRIDES) & set(config["args"])
    assert config["probe"]["mlp_hidden"] == 512 and "head_variant" not in config["probe"]
    state = torch.load(out / "head.pt", weights_only=False)["state_dict"]

    def literal_old_head(kind, in_dim, out_dim, *, hidden_dim, dropout, variant="relu"):
        assert variant == "relu"
        return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim))

    monkeypatch.setattr(probe, "build_head", literal_old_head)
    reference = outputs.parent / "reference_out"
    assert probe.main(_probe_args(embeddings, reference)) == 0
    expected = torch.load(_result(reference) / "head.pt", weights_only=False)["state_dict"]
    assert state.keys() == expected.keys() and all(torch.equal(state[k], expected[k]) for k in state)
    assert (json.loads((out / "metrics.json").read_text())["test"]
            == json.loads((_result(reference) / "metrics.json").read_text())["test"])


def test_overrides_change_the_head_and_are_recorded(roots):
    embeddings, outputs = roots
    before = _tree(embeddings)
    args = _probe_args(embeddings, outputs, "--mlp-hidden", "3", "--mlp-dropout", "0", "--lr", "0.01",
                       "--weight-decay", "0.1")
    assert probe.main(args) == 0
    out = _result(outputs)
    saved = torch.load(out / "head.pt", weights_only=False)
    assert saved["state_dict"]["0.weight"].shape == (3, 8) and saved["state_dict"]["3.weight"].shape == (1, 3)
    config = json.loads((out / "config.json").read_text())
    assert config["probe_overrides"] == {"lr": 0.01, "weight_decay": 0.1, "mlp_hidden": 3, "mlp_dropout": 0.0}
    assert config["probe"] == {**config["probe"], "lr": 0.01, "weight_decay": 0.1, "mlp_hidden": 3, "mlp_dropout": 0.0}
    assert config["args"]["embeddings_root"] == str(embeddings) and config["args"]["lr"] == 0.01
    assert _tree(embeddings) == before          # the read root is untouched


def test_in_dim_and_the_hf_variant_resolve_to_the_feature_width(roots):
    embeddings, outputs = roots
    assert probe.main(_probe_args(embeddings, outputs, "--mlp-hidden", "in_dim", "--mlp-dropout", "0")) == 0
    config = json.loads((_result(outputs) / "config.json").read_text())
    assert config["probe"]["mlp_hidden"] == 8 and config["probe_overrides"]["mlp_hidden"] == "in_dim"  # concat: 2 x 4
    assert torch.load(_result(outputs) / "head.pt", weights_only=False)["state_dict"]["0.weight"].shape == (8, 8)
    other = outputs.parent / "hf_out"
    assert probe.main(_probe_args(embeddings, other, "--mlp-hidden", "in_dim", "--head-variant", "hf_tanh",
                                  "--mlp-dropout", "0.1")) == 0
    state = torch.load(_result(other) / "head.pt", weights_only=False)["state_dict"]
    assert set(state) == {"1.weight", "1.bias", "4.weight", "4.bias"} and state["1.weight"].shape == (8, 8)


def test_overrides_are_refused_without_a_separate_output_root(roots):
    embeddings, outputs = roots
    shared_args = ["--task", "lba", "--model-id", MODEL, "--head", "mlp", "--seeds", "0", "--pooling",
                   "concat_pocket_ligand", "--data-root", str(embeddings.parent / "data"), "--threads", "1", "--lr", "0.01"]
    with pytest.raises(SystemExit):                                        # no roots at all
        probe.main(shared_args)
    with pytest.raises(SystemExit):                                        # written next to the embeddings
        probe.main(shared_args + ["--outputs-root", str(embeddings), "--embeddings-root", str(embeddings)])
    with pytest.raises(SystemExit):                                        # sweep root inside the shared root
        probe.main(shared_args + ["--outputs-root", str(embeddings / "sweep"), "--embeddings-root", str(embeddings)])
    with pytest.raises(SystemExit):                                        # overrides, but the embeddings root is implicit
        probe.main(shared_args + ["--outputs-root", str(outputs)])
    assert not (embeddings / "downstream" / "lba" / MODEL / "mlp_probe.identity30.joint.concat_pocket_ligand").exists()
    assert not outputs.exists()


def test_embeddings_root_needs_an_outputs_root(roots):
    embeddings, _ = roots
    with pytest.raises(SystemExit):
        probe.main(["--task", "lba", "--model-id", MODEL, "--head", "mlp", "--embeddings-root", str(embeddings)])


# ---------------------------------------------------------------------------------------------------------
# Ledger guard
# ---------------------------------------------------------------------------------------------------------

def test_ledger_refuses_probe_results_with_overrides_and_writes_nothing(tmp_path):
    outputs, root = tmp_path / "outputs", tmp_path / "results"
    card(outputs, "model_a", SHA_A)
    write_probe(outputs, ec_metrics("model_a", 0, 0.5, protocol="mlp_probe"))
    assert ledger.ingest(root, outputs_root=outputs, command="test")["rows_added"] > 0     # the default cell is fine
    swept = write_probe(outputs, ec_metrics("model_a", 1, 0.6, protocol="mlp_probe"))
    config = json.loads((swept / "config.json").read_text())
    config["probe_overrides"] = {"lr": 0.003}
    config["probe"] = {**config["probe"], "lr": 0.003}
    (swept / "config.json").write_text(json.dumps(config))
    before = ledger.read_records(root, "measurements")
    with pytest.raises(ValueError, match="ran with overrides .*lr.*not ingested"):
        ledger.ingest(root, outputs_root=outputs, command="test")
    assert ledger.read_records(root, "measurements") == before


# ---------------------------------------------------------------------------------------------------------
# Sweep driver
# ---------------------------------------------------------------------------------------------------------

def _plan(embeddings, outputs, *extra):
    return ["--model-id", MODEL, "--embeddings-root", str(embeddings), "--outputs-root", str(outputs), "--tasks", "lba",
            *extra]


def test_plan_lists_every_setting_writes_nothing_and_uses_one_output_root_per_setting(roots, capsys):
    embeddings, outputs = roots
    before = _tree(embeddings.parent)
    assert probe_sweep.main(_plan(embeddings, outputs, "--plan", "--verbose")) == 0
    text = capsys.readouterr().out
    assert _tree(embeddings.parent) == before and not outputs.exists()
    # pooling: 2 heads x (3 poolings + the task default); sweep: 10 mlp settings
    assert "18 setting runs planned, 18 to run" in text and "Results ledger: not touched" in text
    assert "PLAN: nothing was run, no file was written." in text and "ESTIMATE (not measured here)" in text
    assert f"--outputs-root {outputs}/sweep/mlp.lr0.003 --embeddings-root {embeddings}" in text
    assert "--head-variant hf_tanh --mlp-dropout 0.1 --mlp-hidden in_dim --outputs-root" in text
    assert f"--outputs-root {outputs}/pooling/linear.ca " in text and "--pooling ca " in text


def test_driver_refuses_roots_that_could_reach_shared_results(roots, tmp_path, capsys):
    embeddings, outputs = roots
    held = tmp_path / "looks_like_outputs"
    (held / "downstream").mkdir(parents=True)
    for bad in (embeddings, embeddings / "sweep", held):
        assert probe_sweep.main(_plan(embeddings, bad, "--plan")) == 2
    err = capsys.readouterr().err
    assert err.count("ERROR:") == 3 and "looks like an outputs root" in err and "must not be written next to" in err


def test_driver_fails_loud_on_missing_embeddings_and_unsupported_tasks_and_models(roots, capsys):
    embeddings, outputs = roots
    assert probe_sweep.main(["--model-id", "absent", "--embeddings-root", str(embeddings), "--outputs-root",
                             str(outputs), "--tasks", "lba", "--plan"]) == 2
    assert "embeddings of lba / absent are missing" in capsys.readouterr().err
    assert probe_sweep.main(["--model-id", MODEL, "--embeddings-root", str(embeddings), "--outputs-root", str(outputs),
                             "--tasks", "rsr", "--plan"]) == 2
    assert "rsr" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        probe_sweep.main(["--model-id", "x.random_init", "--embeddings-root", str(embeddings), "--outputs-root",
                          str(outputs), "--plan"])


def _fake_results(planned, outputs_model, val_of, test_of):
    """Write the metrics.json / config.json a probe would write for every planned setting."""
    for job in planned:
        for seed in job.seeds:
            out = job.metrics_path(outputs_model, seed).parent
            out.mkdir(parents=True)
            block = lambda rmse: {"rmse": rmse, "pearson_r": 0.5, "spearman_rho": 0.4, "mae": rmse}  # noqa: E731
            (out / "metrics.json").write_text(json.dumps({
                "task": job.task, "kind": job.kind, "model_id": outputs_model, "protocol": job.protocol,
                "pooling": job.pooling, "seed": seed, "best_epoch": 7, "split_tag": "identity30",
                "representation": "joint", "val": block(val_of(job.setting.id)),
                "test": {"all": block(test_of(job.setting.id))}}))
            (out / "config.json").write_text(json.dumps(
                {"probe_overrides": dict(job.setting.overrides)} if job.setting.overrides else {}))


def test_selection_uses_the_validation_metric_only_and_shows_test_for_the_selected_setting(roots):
    embeddings, outputs = roots
    args = probe_sweep.argparse.Namespace(
        model_id=MODEL, embeddings_root=embeddings, outputs_root=outputs, experiment="sweep", tasks="lba",
        pooling_heads=["linear", "mlp"], sweep_heads=["mlp"], seeds=[0], jobs=1, threads=1, verbose=False)
    planned = probe_sweep.build_plan(args)
    assert len(planned) == 10 and {job.setting.id for job in planned} >= {"mlp.base", "mlp.peer", "mlp.hf_tanh"}
    # the best TEST setting is hidden32 (0.1); the best VALIDATION setting is lr0.003 (rmse is lower-is-better)
    _fake_results(planned, MODEL, lambda s: 0.5 if s == "mlp.lr0.003" else 1.0, lambda s: 0.1 if s == "mlp.hidden32" else 0.9)
    text = probe_sweep.write_report(planned, args)
    assert "Selected: **mlp.lr0.003**" in text and "all.rmse 0.9000" in text and "0.1000" not in text
    assert (outputs / "SELECTION.md").read_text() == text
    selected = json.loads((outputs / "selection.json").read_text())[0]
    assert selected["selected"] == "mlp.lr0.003" and selected["higher_is_better"] is False


def test_incomplete_groups_select_nothing_and_inconsistent_results_fail_loud(roots):
    embeddings, outputs = roots
    args = probe_sweep.argparse.Namespace(
        model_id=MODEL, embeddings_root=embeddings, outputs_root=outputs, experiment="sweep", tasks="lba",
        pooling_heads=["linear", "mlp"], sweep_heads=["mlp"], seeds=[0], jobs=1, threads=1, verbose=False)
    planned = probe_sweep.build_plan(args)
    _fake_results(planned[:-1], MODEL, lambda s: 1.0, lambda s: 1.0)
    assert "INCOMPLETE, nothing selected" in probe_sweep.write_report(planned, args)
    assert json.loads((outputs / "selection.json").read_text())[0]["selected"] is None
    wrong = planned[3].metrics_path(MODEL, 0).with_name("config.json")
    wrong.write_text(json.dumps({}))        # a setting with overrides whose config does not record them
    with pytest.raises(probe_sweep.SweepError, match="records overrides"):
        probe_sweep.write_report(planned, args)


def test_ds_probe_sweep_make_target_dry_run_and_required_variables():
    env = {k: v for k, v in os.environ.items() if k != "MIND_RESULTS_ROOT"}
    run = lambda *a: subprocess.run(["make", "--no-print-directory", *a], cwd=REPO, env=env, capture_output=True, text=True)  # noqa: E731
    result = run("-n", "ds-probe-sweep", "MODEL_ID=m", "EMBEDDINGS_ROOT=/e", "SWEEP_ROOT=/s", "PROBE_JOBS=4", "FOREGROUND=1")
    text = " ".join(result.stdout.replace("\\\n", " ").split())
    assert result.returncode == 0, result.stderr
    assert ('python -u -m downstream.probe_sweep --model-id "m" --embeddings-root "/e" --outputs-root "/s" --experiment both '
            '--tasks ec,go_mf,fold,lba,mn_esol --seeds 0 --jobs 4') in text and 'CUDA_VISIBLE_DEVICES=""' in text
    assert "MIND_RESULTS_ROOT" not in text
    missing = run("ds-probe-sweep", "MODEL_ID=m", "SWEEP_ROOT=/s")
    assert missing.returncode != 0 and "EMBEDDINGS_ROOT" in missing.stdout + missing.stderr


def _two_seed_plan(roots):
    embeddings, outputs = roots
    args = probe_sweep.argparse.Namespace(
        model_id=MODEL, embeddings_root=embeddings, outputs_root=outputs, experiment="sweep", tasks="lba",
        pooling_heads=["linear", "mlp"], sweep_heads=["mlp"], seeds=[0, 1], jobs=1, threads=1, verbose=False,
        log_root=outputs.parent / "logs", status_every=1)
    return probe_sweep.build_plan(args), args


def _seeds_of(argv: list) -> list:
    start = argv.index("--seeds") + 1
    stop = next((i for i in range(start, len(argv)) if argv[i].startswith("--")), len(argv))
    return [int(seed) for seed in argv[start:stop]]


def test_a_rerun_trains_only_the_seeds_without_a_result(roots, monkeypatch):
    planned, args = _two_seed_plan(roots)
    partial = planned[0]
    done = partial.metrics_path(MODEL, 0)
    done.parent.mkdir(parents=True)
    done.write_text("{}")                                      # seed 0 finished earlier, seed 1 did not
    assert partial.missing_seeds(MODEL) == [1]
    launched = {}

    class FakeRunner:
        def __init__(self, *a, **kw):
            pass

        def run(self, jobs, slots):
            results = {}
            for index, job in enumerate(jobs):
                launched[index] = job.argv("cpu0")
                results[index] = (True, None, None)
            launched["check"] = [job.check() for job in jobs]
            return results

    monkeypatch.setattr(probe_sweep, "Runner", FakeRunner)
    monkeypatch.setattr(probe_sweep, "write_report", lambda planned, args: "report")
    assert probe_sweep.run(planned, args) == 0
    todo = [job for job in planned if job.missing_seeds(MODEL)]
    assert todo[0] is partial and len(todo) == len(planned)
    assert _seeds_of(launched[0]) == [1] and "--seeds 1 " in " ".join(launched[0]) + " "
    assert all(_seeds_of(launched[i]) == [0, 1] for i in range(1, len(todo)))
    # every option after the seeds survives, the launch only narrows the list
    rest = lambda argv: argv[argv.index("--outputs-root"):]  # noqa: E731
    assert rest(launched[0]) == rest(partial.argv) and launched[0][:launched[0].index("--seeds")] == partial.argv[:partial.argv.index("--seeds")]
    # the check after the run asks for the seeds that were launched, here seed 1 only: seed 0 existed
    assert launched["check"][0] == "metrics.json missing for seeds [1]"


def test_the_job_check_asks_for_the_launched_seeds_only(roots, monkeypatch):
    planned, args = _two_seed_plan(roots)
    partial = planned[0]
    done = partial.metrics_path(MODEL, 0)
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    seen = {}

    class FakeRunner:
        def __init__(self, *a, **kw):
            pass

        def run(self, jobs, slots):
            job = jobs[0]
            job.argv("cpu0")
            late = partial.metrics_path(MODEL, 1)
            late.parent.mkdir(parents=True)
            late.write_text("{}")                              # the probe wrote the seed it was started for
            seen["after_write"] = job.check()
            return {i: (True, None, None) for i in range(len(jobs))}

    monkeypatch.setattr(probe_sweep, "Runner", FakeRunner)
    monkeypatch.setattr(probe_sweep, "write_report", lambda planned, args: "report")
    probe_sweep.run(planned, args)
    assert seen["after_write"] is None


def _write_default_result(outputs: Path) -> Path:
    return write_probe(outputs, ec_metrics(MODEL, 0, 0.8))


def test_the_standard_report_refuses_a_result_produced_with_probe_overrides(tmp_path):
    from downstream import report

    out = _write_default_result(tmp_path / "root")
    assert report.collect("ec", tmp_path / "root")                       # the default protocol is reported
    config_path = out / "config.json"
    config = json.loads(config_path.read_text())
    config["probe_overrides"] = {"lr": 0.003}
    config_path.write_text(json.dumps(config))
    with pytest.raises(report.ProbeOverrideResult, match="overrides of the task.yaml probe settings") as info:
        report.collect("ec", tmp_path / "root")
    assert str(config_path) in str(info.value)
    # one overridden file among default ones refuses the whole collection
    other = write_probe(tmp_path / "root", {**ec_metrics(MODEL, 1, 0.7)})
    assert other != out
    with pytest.raises(report.ProbeOverrideResult):
        report.collect("ec", tmp_path / "root")


def test_the_report_command_writes_no_table_when_a_result_has_probe_overrides(tmp_path):
    from downstream import report

    root = tmp_path / "root"
    out = _write_default_result(root)
    config = json.loads((out / "config.json").read_text())
    config["probe_overrides"] = {"lr": 0.003}
    (out / "config.json").write_text(json.dumps(config))
    with pytest.raises(SystemExit, match="no report written: .*overrides"):
        report.main(["--task", "ec", "--outputs-root", str(root)])
    assert not (root / "downstream" / "ec" / "results.md").exists()
    assert not (root / "downstream" / "ec" / "results.json").exists()


# ---------------------------------------------------------------------------------------------------------
# Result reuse is tied to the probe settings and the embedding contents
# ---------------------------------------------------------------------------------------------------------

def _sweep_args(embeddings, outputs, *, seeds=(0,)):
    return probe_sweep.argparse.Namespace(
        model_id=MODEL, embeddings_root=embeddings, outputs_root=outputs, experiment="sweep", tasks="lba",
        pooling_heads=["linear", "mlp"], sweep_heads=["mlp"], seeds=list(seeds), jobs=1, threads=1, verbose=False,
        log_root=outputs.parent / "logs", status_every=1)


def _base_job(roots, **kw):
    embeddings, outputs = roots
    args = _sweep_args(embeddings, outputs, **kw)
    planned = probe_sweep.build_plan(args)
    return next(j for j in planned if j.setting.id == "mlp.base"), planned, args


def _write_result(job, seed=0, *, probe_block=None, sidecar_sha=None, inputs=None, config_extra=None):
    """A finished seed as the probe writes it (config.json with the resolved ``probe`` block and the sidecar records)."""
    out = job.metrics_path(MODEL, seed).parent
    out.mkdir(parents=True)
    block = {"rmse": 1.0, "pearson_r": 0.5, "spearman_rho": 0.4, "mae": 1.0}
    (out / "metrics.json").write_text(json.dumps({
        "task": job.task, "kind": job.kind, "model_id": MODEL, "protocol": job.protocol, "pooling": job.pooling,
        "seed": seed, "best_epoch": 3, "val": block, "test": {"all": block}}))
    config = {"probe": dict(job.expected_probe if probe_block is None else probe_block)}
    if sidecar_sha is not None:
        config["embeddings"] = {split: {"split": split, "embedding_sha256": sidecar_sha[split]} for split in sidecar_sha}
    config.update(config_extra or {})
    (out / "config.json").write_text(json.dumps(config))
    if inputs is not None:
        (out / probe_sweep.INPUTS_FILE).write_text(json.dumps({"embeddings": inputs}))
    return out


def _rewrite_embedding(job, split="train"):
    path = job.embedding_files[split]
    with np.load(path) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    arrays["emb_concat_pocket_ligand"] += 100.0
    np.savez(path, **arrays)
    os.utime(path, ns=(1, 2_000_000_000 + path.stat().st_mtime_ns))      # distinct mtime: the hash cache is keyed on it


def test_a_result_with_other_probe_settings_is_not_reused(roots):
    job, planned, args = _base_job(roots)
    assert job.expected_probe["lr"] == 0.001
    _write_result(job, probe_block={**job.expected_probe, "lr": 0.0001}, inputs=job.embedding_identity())
    assert job.missing_seeds(MODEL) == [0]
    assert "lr: recorded 0.0001, now 0.001" in job.stale_seeds(MODEL)[0]
    with pytest.raises(probe_sweep.SweepError, match="other inputs than the current plan .*probe lr"):
        probe_sweep.read_seed(job, MODEL, 0)
    assert "STALE" in probe_sweep.plan_text(planned, args) and "WILL RUN" in probe_sweep.plan_text(planned, args)
    entry = next(e for e in probe_sweep.selection(planned, MODEL) if e["head"] == "mlp")
    assert entry["selected"] is None and "mlp.base" in entry["incomplete"] and entry["stale"]


def test_a_result_with_changed_embedding_content_is_not_reused_and_the_report_says_so(roots):
    job, planned, args = _base_job(roots)
    _write_result(job, inputs=job.embedding_identity())
    assert job.missing_seeds(MODEL) == [] and probe_sweep.read_seed(job, MODEL, 0)["seed"] == 0
    before = job.embedding_identity()
    _rewrite_embedding(job)
    assert job.embedding_identity()["train"] != before["train"]
    assert job.missing_seeds(MODEL) == [0]                   # a result of other contents is not complete for this plan
    assert "embedding train: content changed" in job.stale_seeds(MODEL)[0]
    with pytest.raises(probe_sweep.SweepError, match="other inputs"):
        probe_sweep.read_seed(job, MODEL, 0)
    text = probe_sweep.write_report(planned, args)
    assert "INPUTS DIFFER" in text and "mlp.base seed 0: embedding train: content changed" in text
    assert "Selected: **mlp.base**" not in text
    assert json.loads((args.outputs_root / "selection.json").read_text())[0]["selected"] is None


def test_unchanged_inputs_are_reused_by_both_record_kinds(roots):
    job, planned, args = _base_job(roots)
    identity = job.embedding_identity()
    _write_result(job, inputs=identity)                      # the driver's record
    assert job.seed_state(MODEL, 0) == ("ok", "") and job.missing_seeds(MODEL) == []
    out = job.metrics_path(MODEL, 0).parent
    (out / probe_sweep.INPUTS_FILE).unlink()
    config = json.loads((out / "config.json").read_text())
    config["embeddings"] = {split: {"embedding_sha256": sha} for split, sha in identity.items()}  # the probe's sidecar copy
    (out / "config.json").write_text(json.dumps(config))
    assert job.seed_state(MODEL, 0) == ("ok", "") and "INPUTS DIFFER" not in probe_sweep.selection_markdown(
        probe_sweep.selection(planned, MODEL), args)
    _rewrite_embedding(job, "val")                           # the sidecar record is compared against the real bytes too
    assert job.seed_state(MODEL, 0)[0] == "stale"


def test_a_legacy_result_without_an_identity_is_accepted_with_a_warning_and_listed(roots):
    job, planned, args = _base_job(roots)
    out = _write_result(job)
    config = json.loads((out / "config.json").read_text())
    config.pop("probe")
    (out / "config.json").write_text(json.dumps(config))     # nothing recorded to compare
    state, detail = job.seed_state(MODEL, 0)
    assert state == "legacy" and "no probe settings" in detail and "no embedding content identity" in detail
    assert job.missing_seeds(MODEL) == [] and probe_sweep.read_seed(job, MODEL, 0)["seed"] == 0
    assert "WARNING unverified legacy result accepted: sweep lba mlp.base seed 0" in probe_sweep.plan_text(planned, args)
    entry = next(e for e in probe_sweep.selection(planned, MODEL) if e["head"] == "mlp")
    assert entry["legacy"] and "UNVERIFIED LEGACY" in probe_sweep.selection_markdown([entry], args)
    # a legacy result with a probe block is still checked on it
    (out / "config.json").write_text(json.dumps({"probe": {**job.expected_probe, "epochs": 1}}))
    assert job.seed_state(MODEL, 0)[0] == "stale"


def test_the_run_moves_a_stale_seed_aside_records_the_inputs_of_new_results_and_keeps_old_files(roots, monkeypatch, capsys):
    job, planned, args = _base_job(roots, seeds=(0, 1))
    old = _write_result(job, 0, probe_block={**job.expected_probe, "lr": 0.0001}, inputs=job.embedding_identity())
    kept = _write_result(job, 1, inputs=job.embedding_identity())
    (old / "marker.txt").write_text("old")

    class FakeRunner:
        def __init__(self, *a, **kw):
            pass

        def run(self, jobs, slots):
            for planned_job in jobs:
                planned_job.argv("cpu0")
            assert not (old / "metrics.json").exists()       # moved aside before the probe starts
            _write_result(job, 0)                            # the probe writes the seed again
            return {i: (True, None, None) for i in range(len(jobs))}

    monkeypatch.setattr(probe_sweep, "Runner", FakeRunner)
    monkeypatch.setattr(probe_sweep, "write_report", lambda planned, args: "report")
    todo_only_base = [j for j in planned if j is job]
    assert probe_sweep.run(todo_only_base, args) == 0
    stale = [p for p in old.parent.iterdir() if ".stale_" in p.name]
    assert len(stale) == 1 and stale[0].name.startswith("seed0.stale_") and (stale[0] / "marker.txt").read_text() == "old"
    assert (stale[0] / "metrics.json").is_file() and "STALE result kept as" in capsys.readouterr().out
    assert json.loads((old / probe_sweep.INPUTS_FILE).read_text())["embeddings"] == job.embedding_identity()
    assert kept.is_dir() and job.seed_state(MODEL, 0)[0] == "ok" and job.missing_seeds(MODEL) == []


def test_embeddings_that_change_while_the_probe_runs_leave_no_attributable_result(roots, monkeypatch):
    job, planned, args = _base_job(roots)

    class FakeRunner:
        def __init__(self, *a, **kw):
            pass

        def run(self, jobs, slots):
            jobs[0].argv("cpu0")
            _write_result(job, 0)
            _rewrite_embedding(job)
            return {0: (True, None, None)}

    monkeypatch.setattr(probe_sweep, "Runner", FakeRunner)
    monkeypatch.setattr(probe_sweep, "write_report", lambda planned, args: "report")
    assert probe_sweep.run([job], args) == 1
    assert job.metrics_path(MODEL, 0).exists() is False
    assert [p.name for p in job.metrics_path(MODEL, 0).parent.parent.iterdir() if ".stale_" in p.name]


def test_a_real_probe_result_is_legacy_until_the_driver_records_the_inputs_and_then_follows_the_embeddings(roots):
    embeddings, outputs = roots
    args = _sweep_args(embeddings, outputs)
    planned = probe_sweep.build_plan(args)
    job = next(j for j in planned if j.setting.id == "mlp.peer")           # mlp_hidden in_dim is recorded as the width
    assert probe.main(job.argv[4:]) == 0
    assert job.seed_state(MODEL, 0)[0] == "legacy"                         # toy sidecars carry no embedding_sha256
    assert probe_sweep.record_inputs(job, MODEL, [0], job.embedding_identity()) is None
    assert job.seed_state(MODEL, 0) == ("ok", "") and probe_sweep.read_seed(job, MODEL, 0)["seed"] == 0
    other = next(j for j in planned if j.setting.id == "mlp.lr0.003")
    assert other.seed_state(MODEL, 0)[0] == "missing"
    _rewrite_embedding(job, "test")
    assert job.seed_state(MODEL, 0)[0] == "stale"
