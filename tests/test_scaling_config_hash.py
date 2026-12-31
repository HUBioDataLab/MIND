"""The resolved-config hash of a scaling run ignores keys that only hold their default-off value.

A run recorded before these keys existed must stay resumable from a config that now spells them out as off; an
enabled or non-null value must still change the hash.
"""

import copy
import json

import pytest

from core import scaling
from core.pretraining_config import (HASH_DEFAULT_KEYS, PretrainingConfig, canonical_config_for_hash,
                                     load_config_yaml, semantic_config_hash)
from core.scaling import sha256_json
from scale_30m_resolved_config_before_lr_stop_keys import RESOLVED_CONFIG

OLD_STYLE_30M = "core/pretraining_config_scale_30m.yaml"
FIXTURE_DATA_ROOT = "/fixture_data_root"
# sha256_json of that fixture: the identity a scaling run recorded with the config of that time carries (the fixture
# is the resolved ``core/pretraining_config_scale_30m.yaml`` of the code before the open-ended LR schedule, the stop
# rule, the mask-ratio range, the COCONUT hiding and the corpus exclusion keys existed, resolved with
# MIND_DATA_ROOT=/fixture_data_root).
RECORDED_HASH = "05155586c1fc8c4fe2d81835449707675693dee47303530bee523401e0bc1f9a"

# The keys that existed neither in the fixture nor in the code of that time, each with a value that is not the default.
NON_DEFAULT_TOP_LEVEL = {
    "lr_schedule_mode": "constant",
    "lr_warmup_steps": 100,
    "lr_stable_fraction": 0.8,
    "lr_decay_epochs": 2,
    "lr_decay_floor_fraction": 0.2,
    "lr_switch_from_cosine": True,
    "lr_switch_ramp_steps": 50,
    "convergence_stopping": {"metrics": [{"name": "val_total_loss", "mode": "min", "min_delta": 0.01}],
                             "window_epochs": 2},
    "protein_block_mlm_ratio_range": [0.15, 0.5],
}


def _old_style(values: dict) -> dict:
    """The config as the code recorded in the fixture wrote it: none of the keys added since."""
    old = copy.deepcopy(values)
    for key in (*HASH_DEFAULT_KEYS, "coconut_masked_geometry_hiding"):
        old.pop(key, None)
    old["multi_domain"].pop("corpus_exclusions", None)
    return old


@pytest.fixture
def values(monkeypatch, tmp_path):
    monkeypatch.setenv("MIND_DATA_ROOT", FIXTURE_DATA_ROOT)
    return load_config_yaml(scaling.REPO_ROOT / OLD_STYLE_30M)


@pytest.fixture
def recorded_values():
    return copy.deepcopy(RESOLVED_CONFIG)


def test_the_fixture_is_the_config_the_recorded_hash_was_made_from(recorded_values):
    assert sha256_json(recorded_values) == RECORDED_HASH
    for key in (*HASH_DEFAULT_KEYS, "coconut_masked_geometry_hiding"):
        assert key not in recorded_values
    assert "corpus_exclusions" not in recorded_values["multi_domain"]


def test_the_current_config_of_a_size_keeps_the_identity_of_the_recorded_run(values, recorded_values):
    """The resolved YAML now spells every added key out; it must still hash like the run recorded without them."""
    assert set(values) - set(recorded_values) >= set(HASH_DEFAULT_KEYS)
    assert semantic_config_hash(values) == RECORDED_HASH
    assert semantic_config_hash(recorded_values) == RECORDED_HASH


def test_every_added_key_spelled_as_its_default_keeps_the_identity(recorded_values):
    spelled = copy.deepcopy(recorded_values)
    spelled.update(HASH_DEFAULT_KEYS)
    spelled["coconut_masked_geometry_hiding"] = {"enabled": False, "bond_drop_max": 0.0}
    spelled["multi_domain"]["corpus_exclusions"] = None
    assert semantic_config_hash(spelled) == RECORDED_HASH


def test_the_default_table_matches_the_dataclass_defaults():
    defaults = PretrainingConfig.__dataclass_fields__
    assert {key: defaults[key].default for key in HASH_DEFAULT_KEYS} == HASH_DEFAULT_KEYS


@pytest.mark.parametrize("key", sorted(NON_DEFAULT_TOP_LEVEL))
def test_each_added_key_at_a_non_default_value_changes_the_identity(recorded_values, key):
    changed = copy.deepcopy(recorded_values)
    changed[key] = NON_DEFAULT_TOP_LEVEL[key]
    assert semantic_config_hash(changed) != RECORDED_HASH


def test_a_key_changed_to_a_value_of_another_kind_than_its_default_changes_the_identity(recorded_values):
    for key, value in (("lr_switch_from_cosine", 0), ("lr_switch_ramp_steps", False), ("lr_stable_fraction", "1.0")):
        changed = copy.deepcopy(recorded_values)
        changed[key] = value
        assert semantic_config_hash(changed) != RECORDED_HASH, key


def test_the_default_off_keys_do_not_change_the_hash(values):
    off = copy.deepcopy(values)
    off["protein_block_mlm_ratio_range"] = None
    off["coconut_masked_geometry_hiding"] = {"enabled": False, "bond_drop_max": 0.0}
    off["multi_domain"]["corpus_exclusions"] = None
    assert semantic_config_hash(off) == sha256_json(_old_style(off))
    assert semantic_config_hash(off) == semantic_config_hash(_old_style(off))
    assert semantic_config_hash(values) == sha256_json(_old_style(values))


@pytest.mark.parametrize("hiding", [None, {}, {"enabled": False}, {"enabled": False, "bond_drop_max": 0.0}])
def test_every_spelling_of_disabled_hiding_hashes_like_a_missing_key(values, hiding):
    config = _old_style(values)
    base = semantic_config_hash(config)
    config["coconut_masked_geometry_hiding"] = hiding
    assert semantic_config_hash(config) == base


def test_enabled_or_non_null_values_change_the_hash(values):
    base = semantic_config_hash(_old_style(values))
    ranged = _old_style(values)
    ranged["protein_block_mlm_ratio_range"] = [0.15, 0.5]
    hidden = _old_style(values)
    hidden["coconut_masked_geometry_hiding"] = {"enabled": True, "bond_drop_max": 0.0}
    dropped = _old_style(values)
    dropped["coconut_masked_geometry_hiding"] = {"enabled": True, "bond_drop_max": 0.3}
    manifest = _old_style(values)
    manifest["multi_domain"]["corpus_exclusions"] = "manifest.json"
    other_range = copy.deepcopy(ranged)
    other_range["protein_block_mlm_ratio_range"] = [0.1, 0.5]
    hashes = {semantic_config_hash(c) for c in (ranged, hidden, dropped, manifest, other_range)}
    assert len(hashes) == 5 and base not in hashes


def test_a_malformed_hiding_mapping_stays_in_the_hash(values):
    config = _old_style(values)
    config["coconut_masked_geometry_hiding"] = {"enabled": "no"}
    assert "coconut_masked_geometry_hiding" in canonical_config_for_hash(config)
    config["coconut_masked_geometry_hiding"] = {"unknown": 1}
    assert "coconut_masked_geometry_hiding" in canonical_config_for_hash(config)


def test_the_canonical_form_leaves_its_input_untouched(values):
    before = json.dumps(values, sort_keys=True, default=str)
    canonical_config_for_hash(values)
    assert json.dumps(values, sort_keys=True, default=str) == before


def test_inspect_config_hashes_like_the_recorded_config(values, monkeypatch):
    info = scaling.inspect_config("30m")
    assert info.resolved_sha256 == RECORDED_HASH


def test_a_run_recorded_with_the_fixture_hash_resumes_from_the_current_config(tmp_path, monkeypatch, values):
    monkeypatch.setenv("MIND_RESULTS_ROOT", str(tmp_path / "results"))
    current = scaling.inspect_config("30m")
    old_hash = RECORDED_HASH
    params = scaling.make_params(size="30m", seed=42, lr=2.5e-4, epochs=2, eval_tasks="ec", heads="linear,mlp")
    files = scaling.RunFiles(tmp_path / "run")
    files.dir.mkdir()
    recorded = scaling.ConfigInfo(**{**current.__dict__, "resolved_sha256": old_hash})
    record = scaling.run_record(params, recorded, "c0ffee", False, None, None)
    del record["config"]["identity_sha256"]                       # the record of that time: the full hash only
    scaling.write_json_atomic(files.run_json, record)
    assert scaling.resume_problems(files, params, current, ["train"]) == []
    changed = scaling.ConfigInfo(**{**current.__dict__, "resolved_sha256": "0" * 64})
    problems = scaling.resume_problems(files, params, changed, ["train"])
    assert any("resolved config" in problem for problem in problems)


# -- logging-only keys do not belong to the run identity ----------------------------------------------------------

LOGGING_EDITS = {"wandb_run_name": "another-name", "wandb_project_name": "other-project", "use_wandb": False,
                 "num_workers": 3, "log_every_n_steps": 7, "log_batch_statistics": False,
                 "batch_stats_log_frequency": 11}


def _edited_30m_yaml(monkeypatch, **edits):
    """inspect_config("30m") with ``edits`` applied to the top-level keys of the loaded 30M YAML."""
    from core import pretraining_config

    monkeypatch.setenv("MIND_DATA_ROOT", FIXTURE_DATA_ROOT)
    load = pretraining_config.load_config_yaml
    monkeypatch.setattr(pretraining_config, "load_config_yaml", lambda path, _chain=(): {**load(path, _chain), **(edits if not _chain else {})})
    return scaling.inspect_config("30m")


def test_the_identity_hash_ignores_logging_keys_and_still_sees_every_other_change(values):
    from core.pretraining_config import identity_config_hash

    base = identity_config_hash(values)
    for key, value in LOGGING_EDITS.items():
        assert identity_config_hash({**values, key: value}) == base, key
    assert identity_config_hash({key: v for key, v in values.items() if key not in LOGGING_EDITS}) == base
    assert semantic_config_hash({**values, "wandb_run_name": "another-name"}) != semantic_config_hash(values)
    for key, value in {"hidden_dims": 7, "max_atoms": 3, "lr": 0.5, "seed": 3}.items():
        if key in values:
            assert identity_config_hash({**values, key: value}) != base, key


def test_a_logging_only_yaml_edit_does_not_block_a_resume_of_a_run_recorded_now(tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_RESULTS_ROOT", str(tmp_path / "results"))
    original = _edited_30m_yaml(monkeypatch)
    edited = _edited_30m_yaml(monkeypatch, **LOGGING_EDITS)
    assert edited.resolved_sha256 != original.resolved_sha256 and edited.identity_sha256 == original.identity_sha256
    params = scaling.make_params(size="30m", seed=42, lr=2.5e-4, epochs=2, eval_tasks="ec", heads="linear,mlp")
    files = scaling.RunFiles(tmp_path / "run")
    files.dir.mkdir()
    scaling.write_json_atomic(files.run_json, scaling.run_record(params, original, "c0ffee", False, None, None))
    assert scaling.resume_problems(files, params, edited, ["train"]) == []
    architecture = _edited_30m_yaml(monkeypatch, attn_residual_dropout=0.25)
    assert any("resolved config" in p for p in scaling.resume_problems(files, params, architecture, ["train"]))


def test_a_run_recorded_before_the_identity_hash_existed_is_still_accepted_unchanged_and_refused_when_changed(
        tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_RESULTS_ROOT", str(tmp_path / "results"))
    current = _edited_30m_yaml(monkeypatch)
    assert current.resolved_sha256 == RECORDED_HASH                # the hash old manifests carry is unchanged
    params = scaling.make_params(size="30m", seed=42, lr=2.5e-4, epochs=2, eval_tasks="ec", heads="linear,mlp")
    files = scaling.RunFiles(tmp_path / "run")
    files.dir.mkdir()
    old = scaling.run_record(params, current, "c0ffee", False, None, None)
    del old["config"]["identity_sha256"]                          # a manifest written before the key existed lacks it
    scaling.write_json_atomic(files.run_json, old)
    assert scaling.resume_problems(files, params, current, ["train"]) == []
    changed = _edited_30m_yaml(monkeypatch, attn_residual_dropout=0.25)
    assert any("resolved config" in p for p in scaling.resume_problems(files, params, changed, ["train"]))


def test_the_pilot_grid_identity_of_an_old_and_a_new_record_is_computable(tmp_path, monkeypatch):
    current = _edited_30m_yaml(monkeypatch)
    params = scaling.make_params(size="30m", seed=42, lr=2.5e-4, epochs=2, eval_tasks="ec", heads="linear,mlp")
    new = scaling.run_record(params, current, "c0ffee", False, None, None)
    old = copy.deepcopy(new)
    del old["config"]["identity_sha256"]
    assert scaling.pilot_grid_identity(new) and scaling.pilot_grid_identity(old)
