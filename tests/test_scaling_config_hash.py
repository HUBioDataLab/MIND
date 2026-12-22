"""The resolved-config hash of a scaling run ignores keys that only hold their default-off value.

A run recorded before these keys existed must stay resumable from a config that now spells them out as off; an
enabled or non-null value must still change the hash.
"""

import copy
import json

import pytest

from core import scaling
from core.pretraining_config import canonical_config_for_hash, load_config_yaml, semantic_config_hash
from core.scaling import sha256_json

OLD_STYLE_30M = "core/pretraining_config_scale_30m.yaml"


def _old_style(values: dict) -> dict:
    """The config as it was written before the three default-off keys existed."""
    old = copy.deepcopy(values)
    old.pop("protein_block_mlm_ratio_range", None)
    old.pop("coconut_masked_geometry_hiding", None)
    old["multi_domain"].pop("corpus_exclusions", None)
    return old


@pytest.fixture
def values(monkeypatch, tmp_path):
    monkeypatch.setenv("MIND_DATA_ROOT", str(tmp_path / "data"))
    return load_config_yaml(scaling.REPO_ROOT / OLD_STYLE_30M)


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


def test_inspect_config_hashes_like_the_config_without_the_new_keys(values, monkeypatch):
    info = scaling.inspect_config("30m")
    assert info.resolved_sha256 == sha256_json(_old_style(values))


def test_a_run_recorded_with_the_old_hash_resumes_from_the_current_config(tmp_path, monkeypatch, values):
    monkeypatch.setenv("MIND_RESULTS_ROOT", str(tmp_path / "results"))
    current = scaling.inspect_config("30m")
    old_hash = sha256_json(_old_style(values))
    params = scaling.make_params(size="30m", seed=42, lr=2.5e-4, epochs=2, eval_tasks="ec", heads="linear,mlp")
    files = scaling.RunFiles(tmp_path / "run")
    files.dir.mkdir()
    recorded = scaling.ConfigInfo(**{**current.__dict__, "resolved_sha256": old_hash})
    scaling.write_json_atomic(files.run_json, scaling.run_record(params, recorded, "c0ffee", False, None, None))
    assert scaling.resume_problems(files, params, current, ["train"]) == []
    changed = scaling.ConfigInfo(**{**current.__dict__, "resolved_sha256": "0" * 64})
    problems = scaling.resume_problems(files, params, changed, ["train"])
    assert any("resolved config" in problem for problem in problems)
