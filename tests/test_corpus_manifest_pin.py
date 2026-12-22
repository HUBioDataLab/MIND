"""The pin of a clean control run: audited manifest digest and a downstream reference scope that matches the registry."""

from __future__ import annotations

import hashlib
import json

import pytest

from data_loading import corpus_exclusions as ce

TASKS = {"mn_a": "molnet", "lba30": "lba", "rnalig_x/random": "rnalig"}


def _scope(tasks=TASKS, **override):
    scope = {task: {"val": 3, "test": 2} for task in tasks}
    scope.update(override)
    return scope


def _write(path, domains=("protein", "coconut", "unimol"), sources=None, scope=...):
    sources = dict(sources or {})
    if scope is not ...:
        if scope is not None:
            sources["downstream_reference_scope"] = scope
    else:
        sources["downstream_reference_scope"] = {
            "coconut_downstream_molecules": _scope(), "unimol_downstream_molecules": _scope()}
    manifest = {"schema": ce.CORPUS_EXCLUSION_SCHEMA,
                "domains": {name: {"mol_ids": [f"{name}_1"]} for name in domains},
                "counts": {}, "sources": sources}
    raw = json.dumps(manifest, sort_keys=True).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_the_pinned_manifest_with_a_current_scope_is_accepted(tmp_path):
    path = tmp_path / "m.json"
    digest = _write(path)
    manifest = ce.require_audited_manifest(path, digest, expected_tasks=TASKS)
    assert manifest.sha256 == digest
    assert ce.require_audited_manifest(path, digest.upper(), expected_tasks=TASKS).sha256 == digest


def test_another_manifest_digest_is_refused_even_with_a_valid_scope(tmp_path):
    path = tmp_path / "m.json"
    _write(path)
    with pytest.raises(ValueError, match="pins " + "0" * 64):
        ce.require_audited_manifest(path, "0" * 64, expected_tasks=TASKS)


@pytest.mark.parametrize("bad", ["", "abc", "g" * 64, "a" * 63, None, 5])
def test_a_malformed_pin_is_refused(tmp_path, bad):
    path = tmp_path / "m.json"
    _write(path)
    with pytest.raises(ValueError, match="64 hexadecimal"):
        ce.require_audited_manifest(path, bad, expected_tasks=TASKS)


def test_a_manifest_without_a_recorded_scope_is_refused_even_when_its_digest_is_pinned(tmp_path):
    path = tmp_path / "older.json"
    digest = _write(path, scope=None)
    with pytest.raises(ValueError, match="records no sources.downstream_reference_scope"):
        ce.require_audited_manifest(path, digest, expected_tasks=TASKS)


@pytest.mark.parametrize("scope, message", [
    ({"coconut_downstream_molecules": _scope()}, "unimol.*records no downstream reference scope"),
    ({"coconut_downstream_molecules": _scope(), "unimol_downstream_molecules": {}}, "unimol.*records no downstream"),
    ({"coconut_downstream_molecules": _scope({"mn_a": 1, "lba30": 1}), "unimol_downstream_molecules": _scope()},
     "missing \\['rnalig_x/random'\\]"),
    ({"coconut_downstream_molecules": _scope(extra_task={"val": 1, "test": 1}),
      "unimol_downstream_molecules": _scope()}, "unknown \\['extra_task'\\]"),
    ({"coconut_downstream_molecules": _scope(mn_a={"val": 3}), "unimol_downstream_molecules": _scope()},
     "no validation and test rows for 'mn_a'"),
    ({"coconut_downstream_molecules": _scope(mn_a={"val": 3, "test": 0}), "unimol_downstream_molecules": _scope()},
     "no validation and test rows for 'mn_a'"),
])
def test_a_recorded_scope_that_differs_from_the_registry_is_refused(tmp_path, scope, message):
    path = tmp_path / "m.json"
    digest = _write(path, scope=scope)
    with pytest.raises(ValueError, match=message):
        ce.require_audited_manifest(path, digest, expected_tasks=TASKS)


def test_only_the_molecule_domains_the_manifest_lists_need_a_scope_table(tmp_path):
    path = tmp_path / "m.json"
    digest = _write(path, domains=("protein", "coconut"), scope={"coconut_downstream_molecules": _scope()})
    assert ce.require_audited_manifest(path, digest, expected_tasks=TASKS).sha256 == digest


def test_a_changed_byte_at_the_same_path_is_no_longer_the_pinned_manifest(tmp_path):
    path = tmp_path / "m.json"
    digest = _write(path)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="has SHA-256"):
        ce.require_audited_manifest(path, digest, expected_tasks=TASKS)


def test_the_default_registry_is_used_when_no_task_set_is_given(tmp_path):
    pytest.importorskip("yaml")
    from data_loading.build_corpus_exclusion_manifest import expected_reference_tasks
    tasks = expected_reference_tasks()
    path = tmp_path / "m.json"
    scope = {"coconut_downstream_molecules": _scope(tasks), "unimol_downstream_molecules": _scope(tasks)}
    digest = _write(path, scope=scope)
    assert ce.require_audited_manifest(path, digest).sha256 == digest
    stale = {"coconut_downstream_molecules": _scope(dict(list(tasks.items())[:-1])),
             "unimol_downstream_molecules": _scope(tasks)}
    stale_path = tmp_path / "stale.json"
    stale_digest = _write(stale_path, scope=stale)
    with pytest.raises(ValueError, match="differs from the active downstream tasks"):
        ce.require_audited_manifest(stale_path, stale_digest)


def test_no_pin_changes_nothing_and_a_pin_needs_a_manifest(tmp_path):
    assert ce.enforce_manifest_pin(None, None) is None
    assert ce.enforce_manifest_pin(str(tmp_path / "anything.json"), None) is None  # not even read
    with pytest.raises(ValueError, match="needs a corpus exclusion manifest"):
        ce.enforce_manifest_pin(None, "a" * 64)
    with pytest.raises(FileNotFoundError):
        ce.enforce_manifest_pin(str(tmp_path / "absent.json"), "a" * 64)


def test_the_command_line_tools_enforce_the_pin_before_loading_any_data(tmp_path, monkeypatch):
    from core import check_epoch_plan, evaluate_pretrain
    path = tmp_path / "m.json"
    _write(path, scope=None)
    calls = []
    monkeypatch.setattr(check_epoch_plan, "natural_plan_counts", lambda *a, **k: calls.append(a))
    config = tmp_path / "c.yaml"
    config.write_text("seed: 1\nmulti_domain: {enabled: true}\n")
    monkeypatch.setattr(check_epoch_plan, "load_config_yaml", lambda p: {"seed": 1, "multi_domain": {"enabled": True}})
    monkeypatch.setattr(check_epoch_plan, "check_yaml_keys", lambda *a: None)
    monkeypatch.setattr("sys.argv", ["x", "--config-yaml-path", str(config), "--corpus-exclusions", str(path),
                                     "--corpus-exclusions-sha256", "0" * 64])
    with pytest.raises(ValueError, match="pins"):
        check_epoch_plan.main()
    assert calls == []
    args = evaluate_pretrain.parse_args(["--ckpt", str(tmp_path / "c.ckpt"), "--split", "val", "--seed", "1",
                                         "--output-dir", str(tmp_path / "out"), "--corpus-exclusions", str(path),
                                         "--corpus-exclusions-sha256", "0" * 64])
    with pytest.raises(ValueError, match="pins"):
        evaluate_pretrain._prepare_paths(args)
    assert not (tmp_path / "out").exists()


def _effective_manifest_setup(tmp_path, monkeypatch, source):
    """A fake checkpoint and an audited manifest; the manifest is named by the checkpoint config or by the YAML."""
    import torch
    import yaml

    monkeypatch.setattr("data_loading.build_corpus_exclusion_manifest.expected_reference_tasks", lambda: TASKS)
    manifest = tmp_path / "m.json"
    digest = _write(manifest)
    inherited = {"enabled": True, "corpus_exclusions": str(manifest) if source == "checkpoint" else None}
    ckpt = tmp_path / "ckpts" / "c.ckpt"
    ckpt.parent.mkdir()
    torch.save({"hyper_parameters": {"config": {"seed": 1, "multi_domain": inherited}}}, ckpt)
    extra = []
    if source == "yaml":
        config = tmp_path / "eval.yaml"
        config.write_text(yaml.safe_dump({"multi_domain": {"enabled": True, "corpus_exclusions": str(manifest)}}))
        extra = ["--config-yaml-path", str(config)]
    return ckpt, digest, extra


def _eval_args(tmp_path, ckpt, extra, digest):
    from core import evaluate_pretrain

    return evaluate_pretrain.parse_args(["--ckpt", str(ckpt), "--split", "val", "--seed", "1", "--device", "cpu",
                                         "--output-dir", str(tmp_path / "out"), *extra,
                                         "--corpus-exclusions-sha256", digest])


@pytest.mark.parametrize("source", ["checkpoint", "yaml"])
def test_the_evaluator_pin_applies_to_the_manifest_the_checkpoint_or_yaml_names(tmp_path, monkeypatch, source):
    import torch

    from core import evaluate_pretrain

    ckpt, digest, extra = _effective_manifest_setup(tmp_path, monkeypatch, source)
    checkpoint = torch.load(ckpt, weights_only=False)
    _, eval_dict, _ = evaluate_pretrain.resolve_evaluation_config(_eval_args(tmp_path, ckpt, extra, digest), checkpoint)
    assert eval_dict["multi_domain"]["corpus_exclusions"] == str(tmp_path / "m.json")
    sentinel = RuntimeError("reached the evaluation")

    def stop(*args, **kwargs):
        raise sentinel

    monkeypatch.setattr(evaluate_pretrain, "_evaluate", stop)
    with pytest.raises(RuntimeError, match="reached the evaluation"):        # the right digest is accepted by the real run
        evaluate_pretrain.evaluate(_eval_args(tmp_path, ckpt, extra, digest))


@pytest.mark.parametrize("source", ["checkpoint", "yaml"])
def test_a_wrong_evaluator_pin_is_refused_before_any_data_or_output(tmp_path, monkeypatch, source):
    from core import evaluate_pretrain

    ckpt, digest, extra = _effective_manifest_setup(tmp_path, monkeypatch, source)

    def boom(*args, **kwargs):
        raise AssertionError("data or model touched before the pin was checked")

    for name in ("load_split_dataset", "_evaluate", "create_pretraining_config", "check_checkpoint_weights"):
        monkeypatch.setattr(evaluate_pretrain, name, boom)
    for run in (evaluate_pretrain.evaluate, evaluate_pretrain.plan_evaluation):
        with pytest.raises(ValueError, match="pins " + "0" * 64):
            run(_eval_args(tmp_path, ckpt, extra, "0" * 64))
        assert not (tmp_path / "out").exists()


def test_the_evaluator_pin_without_any_effective_manifest_is_still_refused(tmp_path, monkeypatch):
    from core import evaluate_pretrain

    ckpt, digest, extra = _effective_manifest_setup(tmp_path, monkeypatch, "yaml")
    with pytest.raises(ValueError, match="needs a corpus exclusion manifest"):
        evaluate_pretrain.evaluate(_eval_args(tmp_path, ckpt, [], digest))      # no YAML and none in the checkpoint
    assert not (tmp_path / "out").exists()
