"""Load-time exclusion of graph ids (``multi_domain.corpus_exclusions``); no chunk file is rewritten."""

import copy
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.data.collate import collate

from core.train_pretrain import (
    _build_train_batch_sampler,
    apply_cli_overrides,
    build_arg_parser,
    load_universal_dataset,
    split_dataset,
)
from data_loading.corpus_exclusions import CORPUS_EXCLUSION_SCHEMA, load_corpus_exclusions
from data_loading.lazy_universal_dataset import LazyUniversalDataset

# Metadata dataset types of the loader: config key pdb -> protein, metabolite -> coconut.


def _write_chunk(root, prefix, index, sizes, dataset_type, split=None, with_ids=True):
    """One synthetic chunk with the production metadata layout; ids are ``<prefix><index>_<i>``."""
    processed = root / f"{prefix}_chunk_{index:03d}" / "processed"
    processed.mkdir(parents=True)
    samples = [
        Data(z=torch.full((n,), 6, dtype=torch.long), pos=torch.randn(n, 3),
             edge_index=torch.empty((2, 0), dtype=torch.long),
             mol_id=f"{prefix}{index}_{i}", dataset_type=dataset_type)
        for i, n in enumerate(sizes)
    ]
    data, slices, _ = collate(Data, data_list=samples, increment=False, add_batch=False)
    pt_file = processed / f"{prefix}_{index}.pt"
    torch.save((data, slices), pt_file)
    entries = []
    for i, n in enumerate(sizes):
        entry = {"idx": i, "num_atoms": n, "num_edges": 0, "bucket": 0}
        if with_ids:
            entry["mol_id"] = f"{prefix}{index}_{i}"
        entries.append(entry)
    metadata = {"chunk_file": pt_file.name, "num_samples": len(sizes), "dataset_type": dataset_type,
                "total_atoms": sum(sizes), "total_edges": 0, "samples": entries}
    if split is not None:
        metadata["split"] = split
    (processed / f"{prefix}_{index}_metadata.json").write_text(json.dumps(metadata))
    return str(pt_file)


def _manifest(tmp_path, domains, name="exclusions.json", **extra):
    body = {"schema": CORPUS_EXCLUSION_SCHEMA,
            "domains": {d: {"mol_ids": sorted(ids)} for d, ids in domains.items()}, **extra}
    path = tmp_path / name
    path.write_text(json.dumps(body))
    return str(path)


def _raw_manifest(tmp_path, body, name="raw.json"):
    path = tmp_path / name
    path.write_text(json.dumps(body))
    return str(path)


def _config(tmp_path, exclusions=None, include_key=True, oversized=False):
    protein = {
        "enabled": True,
        "splits": {
            "train": {"chunk_dir": str(tmp_path / "ptrain"), "chunk_range": None},
            "val": {"chunk_dir": str(tmp_path / "pval"), "chunk_range": [0, 0]},
            "test": {"chunk_dir": str(tmp_path / "ptest"), "chunk_range": None},
        },
    }
    if oversized:
        protein.update({"max_graph_atoms": 15, "oversized_graphs": "skip"})
    multi_domain = {
        "enabled": True, "max_cache_chunks": 2,
        "datasets": {
            "pdb": protein,
            "rna": {"enabled": True, "splits": {
                "train": {"chunk_dir": str(tmp_path / "rtrain"), "chunk_range": None},
                "val": {"chunk_dir": str(tmp_path / "rval"), "chunk_range": None},
                "test": {"chunk_dir": str(tmp_path / "rtest"), "chunk_range": None},
            }},
            "unimol": {"enabled": True, "chunk_dir": str(tmp_path / "mol"), "chunk_range": None},
        },
        "atom_sampling": {"enabled": True, "epoch_atom_budget": 4000, "epoch_num_batches": 8,
                          "cycle_to_quota": True,
                          "domain_weights": {"protein": 60, "rna": 20, "unimol": 20}},
    }
    if include_key:
        multi_domain["corpus_exclusions"] = exclusions
    return SimpleNamespace(multi_domain=multi_domain, pretraining_tasks=[], use_improved_sampler=True,
                           seed=7)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """Protein train 3 chunks, val 2 chunks (range [0, 0] loads one), test 1; RNA one chunk per split; UniMol."""
    monkeypatch.setenv("MIND_INDEX_MAP_CACHE_DIR", str(tmp_path / "maps"))
    for index in range(3):
        _write_chunk(tmp_path, "ptrain", index, [10, 12, 14, 16, 18, 10, 12, 14, 16, 18], "protein", split="train")
    for index in range(2):
        _write_chunk(tmp_path, "pval", index, [10, 12, 14, 16, 18, 10], "protein", split="val")
    _write_chunk(tmp_path, "ptest", 0, [10, 12, 14, 16, 18, 10], "protein", split="test")
    _write_chunk(tmp_path, "rtrain", 0, [8, 9, 10, 11, 12, 13], "rna", split="train")
    _write_chunk(tmp_path, "rval", 0, [8, 9, 10], "rna", split="val")
    _write_chunk(tmp_path, "rtest", 0, [8, 9, 10], "rna", split="test")
    _write_chunk(tmp_path, "mol", 0, [5] * 30, "unimol", with_ids=False)
    return tmp_path


def _mol_ids(dataset, indices):
    out = []
    for index in indices:
        meta = dataset.sample_metadata_index[index]
        if meta["dataset_type"] == "unimol":
            out.append(None)
            continue
        out.append(dataset.chunk_metadata[meta["chunk_idx"]]["samples"][meta["local_idx"]]["mol_id"])
    return out


def _split_ids(dataset, subsets):
    return [set(_mol_ids(dataset, subset.indices)) - {None} for subset in subsets]


LISTED = {
    "protein": {"ptrain0_3", "ptrain2_7", "pval0_1", "ptest0_0"},
    "rna": {"rtrain0_5", "rval0_0"},
}


# (1) listed ids vanish from every split ------------------------------------------------------


def test_listed_ids_disappear_from_train_val_and_test(corpus):
    baseline = load_universal_dataset(_config(corpus), "PDB", "")
    base_train, base_val, base_test = split_dataset(baseline, seed=3)
    manifest = _manifest(corpus, LISTED)
    dataset = load_universal_dataset(_config(corpus, manifest), "PDB", "")
    train, val, test = split_dataset(dataset, seed=3)
    listed = LISTED["protein"] | LISTED["rna"]
    for ids in _split_ids(dataset, (train, val, test)):
        assert not ids & listed
    # everything else is untouched: each split loses exactly its listed graphs
    for base, cut in ((base_train, train), (base_val, val), (base_test, test)):
        base_ids = _mol_ids(baseline, base.indices)
        kept = [mol_id for mol_id in base_ids if mol_id not in listed]
        assert _mol_ids(dataset, cut.indices) == kept
    assert len(dataset.excluded_indices) == 6
    assert len(dataset.id_excluded_records) == 6
    assert dataset.excluded_records == []  # the oversized list stays empty: separate lists
    assert {r["split"] for r in dataset.id_excluded_records} == {"train", "val", "test"}
    assert dataset.id_excluded_records[0].keys() >= {"mol_id", "domain", "chunk", "split"}


def test_provenance_records_manifest_path_sha_and_counts(corpus):
    manifest = _manifest(corpus, LISTED, counts={"anything": 1}, sources={"x": "y"})
    dataset = load_universal_dataset(_config(corpus, manifest), "PDB", "")
    record = dataset.corpus_exclusion_provenance
    assert record["manifest"] == str(corpus / "exclusions.json")
    assert record["sha256"] == hashlib.sha256((corpus / "exclusions.json").read_bytes()).hexdigest()
    assert record["requested_ids_by_domain"] == {"protein": 4, "rna": 2}
    assert record["per_domain"]["protein"]["excluded_graphs"] == 4
    assert record["per_domain"]["protein"]["excluded_by_split"] == {"train": 2, "val": 1, "test": 1}
    assert record["per_domain"]["rna"]["excluded_by_split"] == {"train": 1, "val": 1}
    json.dumps(record)  # serialisable for the run record


# (2) missing ids raise, ids outside the loaded range are reported -------------------------------


def test_missing_expected_id_raises(corpus):
    manifest = _manifest(corpus, {"protein": {"ptrain0_3", "ptrain0_999"}})
    with pytest.raises(ValueError, match=r"found in no loaded chunk.*ptrain0_999"):
        load_universal_dataset(_config(corpus, manifest), "PDB", "")


def test_id_in_an_unloaded_chunk_is_reported_not_an_error(corpus):
    # pval1_2 sits in val chunk 1, outside chunk_range [0, 0]; ptrain/ptest ids are all loaded.
    manifest = _manifest(corpus, {"protein": {"ptrain0_3", "pval1_2", "pval0_1"}})
    dataset = load_universal_dataset(_config(corpus, manifest), "PDB", "")
    report = dataset.corpus_exclusion_report["protein"]
    assert report["ids_outside_loaded_range"] == 1
    assert report["excluded_graphs"] == 2
    assert report["requested_ids"] == 3
    assert {r["mol_id"] for r in dataset.id_excluded_records} == {"ptrain0_3", "pval0_1"}


def test_domain_not_loaded_is_reported_not_an_error(corpus):
    manifest = _manifest(corpus, {"protein": {"ptrain0_3"}, "coconut": {"coconut_1", "coconut_2"}})
    dataset = load_universal_dataset(_config(corpus, manifest), "PDB", "")
    report = dataset.corpus_exclusion_report["coconut"]
    assert report["domain_loaded"] is False and report["ids_domain_not_loaded"] == 2
    assert report["excluded_graphs"] == 0


def test_dataset_without_inventory_treats_every_unmatched_id_as_missing(corpus):
    files = [str(next((corpus / f"ptrain_chunk_{i:03d}" / "processed").glob("*.pt"))) for i in range(2)]
    with pytest.raises(ValueError, match=r"found in no loaded chunk.*ptrain2_7"):
        LazyUniversalDataset(chunk_pt_files=files, verbose=False, load_metadata=True,
                             chunk_split_tags=["train", "train"],
                             excluded_ids_by_domain={"protein": {"ptrain0_3", "ptrain2_7"}})


def test_inventory_chunk_of_another_domain_is_refused(corpus):
    files = [str(next((corpus / "ptrain_chunk_000" / "processed").glob("*.pt")))]
    rna = str(next((corpus / "rtrain_chunk_000" / "processed").glob("*.pt")))
    with pytest.raises(ValueError, match="expected 'protein'"):
        LazyUniversalDataset(chunk_pt_files=files, verbose=False, load_metadata=True,
                             chunk_split_tags=["train"],
                             excluded_ids_by_domain={"protein": {"ptrain2_7"}},
                             exclusion_inventory_chunk_files={"protein": [rna]})


def test_loaded_chunk_without_string_ids_cannot_be_matched(tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_INDEX_MAP_CACHE_DIR", str(tmp_path / "maps"))
    pt = _write_chunk(tmp_path, "p", 0, [10] * 20, "protein", with_ids=False)
    with pytest.raises(ValueError, match="without a string mol_id"):
        LazyUniversalDataset(chunk_pt_files=[pt], verbose=False, load_metadata=True,
                             excluded_ids_by_domain={"protein": {"p0_1"}})


def test_duplicate_graph_ids_are_all_excluded_and_counted(tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_INDEX_MAP_CACHE_DIR", str(tmp_path / "maps"))
    first = _write_chunk(tmp_path, "d", 0, [10] * 10, "protein")
    second = _write_chunk(tmp_path, "d", 1, [10] * 10, "protein")
    meta = tmp_path / "d_chunk_001" / "processed" / "d_1_metadata.json"
    data = json.loads(meta.read_text())
    data["samples"][4]["mol_id"] = "d0_2"  # same id as chunk 0 sample 2
    meta.write_text(json.dumps(data))
    dataset = LazyUniversalDataset(chunk_pt_files=[first, second], verbose=False, load_metadata=True,
                                   excluded_ids_by_domain={"protein": {"d0_2"}})
    assert dataset.excluded_indices == {2, 14}
    assert dataset.corpus_exclusion_report["protein"]["ids_matched_more_than_once"] == 1


# (3) without a manifest nothing changes --------------------------------------------------------


def _fingerprint(dataset, config):
    train, val, test = split_dataset(dataset, seed=5)
    sampler = _build_train_batch_sampler(train, config, 600, True, True)
    plans = []
    for epoch in range(3):
        sampler.set_epoch(epoch)
        plans.append([[train.indices[p] for p in batch] for batch in sampler])
    return {
        "excluded": sorted(dataset.excluded_indices),
        "splits": [list(s.indices) for s in (train, val, test)],
        "plans": plans,
    }


def test_default_off_matches_the_pre_change_construction(corpus):
    """Key absent, key null and the direct constructor give the same indices, splits and epoch plans.

    Uses only the constructor and loader arguments that exist without a manifest.
    """
    config = _config(corpus, include_key=False, oversized=True)
    reference = load_universal_dataset(config, "PDB", "")
    variant = _config(corpus, None, include_key=True, oversized=True)
    assert _fingerprint(load_universal_dataset(variant, "PDB", ""), variant) == _fingerprint(reference, config)
    direct = LazyUniversalDataset(chunk_pt_files=reference.chunk_pt_files, verbose=False, load_metadata=True,
                                  chunk_split_tags=reference.chunk_split_tags,
                                  max_graph_atoms_by_domain={"protein": 15},
                                  oversized_graph_policy_by_domain={"protein": "skip"})
    assert sorted(direct.excluded_indices) == sorted(reference.excluded_indices) != []
    assert direct.excluded_records == reference.excluded_records


def test_default_off_leaves_no_exclusion_state(corpus):
    dataset = load_universal_dataset(_config(corpus, None, oversized=True), "PDB", "")
    assert dataset.id_excluded_records == [] and dataset.corpus_exclusion_report is None
    assert dataset.corpus_exclusion_provenance is None
    assert len(dataset.excluded_records) == len(dataset.excluded_indices) > 0


def test_default_off_oversized_golden_values(corpus):
    """Hard-coded expectations for the manifest-free path."""
    dataset = load_universal_dataset(_config(corpus, include_key=False, oversized=True), "PDB", "")
    # limit 15: the 16- and 18-atom graphs go (4 per chunk of 10 in 3 train chunks, 2 in val chunk 0, 2 in test)
    assert len(dataset.excluded_indices) == 12 + 2 + 2
    train, val, test = split_dataset(dataset, seed=1)
    # protein 18/4/4 + RNA 6/3/3 + UniMol 30 random-split 24/3/3
    assert [len(s.indices) for s in (train, val, test)] == [18 + 6 + 24, 4 + 3 + 3, 4 + 3 + 3]


# (4) validation ---------------------------------------------------------------------------------


@pytest.mark.parametrize("body, message", [
    ({"schema": "mind_corpus_exclusions_v2", "domains": {"protein": {"mol_ids": ["a"]}}}, "schema must be"),
    ({"domains": {"protein": {"mol_ids": ["a"]}}}, "schema must be"),
    ({"schema": CORPUS_EXCLUSION_SCHEMA}, "non-empty object"),
    ({"schema": CORPUS_EXCLUSION_SCHEMA, "domains": {}}, "non-empty object"),
    ({"schema": CORPUS_EXCLUSION_SCHEMA, "domains": {"pdb": {"mol_ids": ["a"]}}}, "unknown exclusion domain"),
    ({"schema": CORPUS_EXCLUSION_SCHEMA, "domains": {"unimol": {"mol_ids": ["a"]}}}, "no per-graph ids"),
    ({"schema": CORPUS_EXCLUSION_SCHEMA, "domains": {"protein": {"mol_ids": []}}}, "lists no ids"),
    ({"schema": CORPUS_EXCLUSION_SCHEMA, "domains": {"protein": {"mol_ids": ["a", 3]}}}, "non-empty strings"),
    ({"schema": CORPUS_EXCLUSION_SCHEMA, "domains": {"protein": {"mol_ids": ["a", ""]}}}, "non-empty strings"),
    ({"schema": CORPUS_EXCLUSION_SCHEMA, "domains": {"protein": {"mol_ids": ["a", "a"]}}}, "duplicate"),
    ({"schema": CORPUS_EXCLUSION_SCHEMA, "domains": {"protein": {"mol_ids": "abc"}}}, "must be a list"),
    ({"schema": CORPUS_EXCLUSION_SCHEMA, "domains": {"protein": ["a"]}}, "'mol_ids' list"),
    ({"schema": CORPUS_EXCLUSION_SCHEMA, "domains": {"protein": {"ids": ["a"]}}}, "'mol_ids' list"),
    (["not", "an", "object"], "top level"),
])
def test_manifest_validation_errors(tmp_path, body, message):
    with pytest.raises((ValueError, TypeError), match=message):
        load_corpus_exclusions(_raw_manifest(tmp_path, body))


def test_manifest_file_problems(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_corpus_exclusions(tmp_path / "absent.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError, match="not valid UTF-8 JSON"):
        load_corpus_exclusions(bad)


def test_valid_manifest_ignores_counts_and_sources_and_hashes_bytes(tmp_path):
    path = _manifest(tmp_path, {"protein": {"a", "b"}, "coconut": {"c"}},
                     counts="free text", sources=["anything"])
    loaded = load_corpus_exclusions(path)
    assert loaded.mol_ids == {"protein": frozenset({"a", "b"}), "coconut": frozenset({"c"})}
    assert loaded.sha256 == hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert loaded.path == str((tmp_path / "exclusions.json").resolve())


def test_config_value_must_be_a_path_and_needs_multi_domain(corpus):
    with pytest.raises(ValueError, match="null or a manifest path"):
        load_universal_dataset(_config(corpus, 5), "PDB", "")
    with pytest.raises(ValueError, match="null or a manifest path"):
        load_universal_dataset(_config(corpus, ""), "PDB", "")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_universal_dataset(_config(corpus, str(corpus / "nope.json")), "PDB", "")
    single = SimpleNamespace(multi_domain={"enabled": False, "corpus_exclusions": "x.json"},
                             pretraining_tasks=[], use_improved_sampler=True)
    with pytest.raises(ValueError, match="needs multi_domain.enabled"):
        load_universal_dataset(single, "PDB", str(corpus / "none"))


def test_dataset_constructor_validation(corpus):
    files = [str(next((corpus / "ptrain_chunk_000" / "processed").glob("*.pt")))]
    kwargs = dict(chunk_pt_files=files, verbose=False, load_metadata=True, chunk_split_tags=["train"])
    with pytest.raises(ValueError, match="unknown exclusion domain 'pdb'"):
        LazyUniversalDataset(excluded_ids_by_domain={"pdb": {"a"}}, **kwargs)
    with pytest.raises(ValueError, match="no per-graph ids"):
        LazyUniversalDataset(excluded_ids_by_domain={"unimol": {"a"}}, **kwargs)
    with pytest.raises(ValueError, match="lists no ids"):
        LazyUniversalDataset(excluded_ids_by_domain={"protein": set()}, **kwargs)
    with pytest.raises(ValueError, match="non-empty strings"):
        LazyUniversalDataset(excluded_ids_by_domain={"protein": {"a", 1}}, **kwargs)
    with pytest.raises(ValueError, match="non-empty"):
        LazyUniversalDataset(excluded_ids_by_domain={}, **kwargs)
    with pytest.raises(ValueError, match="needs load_metadata=True"):
        LazyUniversalDataset(chunk_pt_files=files, verbose=False, load_metadata=False,
                             excluded_ids_by_domain={"protein": {"ptrain0_1"}})
    with pytest.raises(ValueError, match="without excluded_ids_by_domain"):
        LazyUniversalDataset(exclusion_inventory_chunk_files={"protein": files}, **kwargs)


# (5) oversized-graph exclusion alone and together with id exclusion --------------------------


def test_oversized_exclusion_alone_and_with_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_INDEX_MAP_CACHE_DIR", str(tmp_path / "maps"))
    pt = _write_chunk(tmp_path, "p", 0, [10, 50, 10, 70] + [10] * 16, "protein")
    common = dict(chunk_pt_files=[pt], verbose=False, load_metadata=True,
                  max_graph_atoms_by_domain={"protein": 40},
                  oversized_graph_policy_by_domain={"protein": "skip"})
    alone = LazyUniversalDataset(**common)
    assert alone.excluded_indices == {1, 3}
    assert alone.id_excluded_records == [] and alone.corpus_exclusion_report is None
    both = LazyUniversalDataset(excluded_ids_by_domain={"protein": {"p0_3", "p0_8"}}, **common)
    assert both.excluded_indices == {1, 3, 8}
    assert [r["mol_id"] for r in both.excluded_records] == ["p0_1", "p0_3"]       # oversized only
    assert [r["mol_id"] for r in both.id_excluded_records] == ["p0_3", "p0_8"]    # ids only
    report = both.corpus_exclusion_report["protein"]
    assert report["excluded_graphs"] == 2 and report["already_excluded_as_oversized"] == 1
    subsets = split_dataset(both, seed=0)
    assert not ({1, 3, 8} & set().union(*(set(s.indices) for s in subsets)))
    # the size policy still raises when it is 'error', independent of the id list
    with pytest.raises(ValueError, match="Oversized graph"):
        LazyUniversalDataset(chunk_pt_files=[pt], verbose=False, load_metadata=True,
                             max_graph_atoms_by_domain={"protein": 40},
                             excluded_ids_by_domain={"protein": {"p0_8"}})


# (6) the epoch plan never visits an excluded index ---------------------------------------------


def test_epoch_plan_never_visits_an_excluded_index(corpus):
    manifest = _manifest(corpus, LISTED)
    config = _config(corpus, manifest)
    dataset = load_universal_dataset(config, "PDB", "")
    train, _, _ = split_dataset(dataset, seed=5)
    excluded = set(dataset.excluded_indices)
    assert excluded and excluded & set(range(len(dataset)))
    sampler = _build_train_batch_sampler(train, config, 600, True, True)
    visited = set()
    for epoch in range(4):
        sampler.set_epoch(epoch)
        for batch in sampler:
            visited.update(train.indices[p] for p in batch)
    assert visited and not visited & excluded
    # with cycling the plan keeps its fixed length although the pool shrank
    assert len(sampler) == 8


def test_exclusion_changes_the_plan_only_by_removing_graphs(corpus):
    base_config = _config(corpus)
    base = load_universal_dataset(base_config, "PDB", "")
    base_train, _, _ = split_dataset(base, seed=5)
    dataset = load_universal_dataset(_config(corpus, _manifest(corpus, LISTED)), "PDB", "")
    train, _, _ = split_dataset(dataset, seed=5)
    assert dataset.excluded_indices
    assert set(train.indices) == set(base_train.indices) - set(dataset.excluded_indices)


# CLI and evaluation ----------------------------------------------------------------------------


def test_cli_flag_overrides_the_config_and_default_leaves_it_alone(tmp_path):
    parser = build_arg_parser()
    base = {"multi_domain": {"enabled": True, "corpus_exclusions": None, "datasets": {}}, "lr": 1e-3}
    plain = parser.parse_args(["--config-yaml-path", "x.yaml"])
    assert apply_cli_overrides(copy.deepcopy(base), plain, parser) == base
    flagged = parser.parse_args(["--config-yaml-path", "x.yaml", "--corpus-exclusions", "/m/clean.json"])
    result = apply_cli_overrides(copy.deepcopy(base), flagged, parser)
    assert result["multi_domain"]["corpus_exclusions"] == "/m/clean.json"
    assert result["multi_domain"]["datasets"] == {} and result["lr"] == 1e-3
    with pytest.raises(SystemExit):
        apply_cli_overrides({"lr": 1e-3}, flagged, parser)


def test_evaluation_split_drops_listed_ids_and_knows_other_splits(corpus):
    from core.evaluate_pretrain import load_split_dataset

    manifest = _manifest(corpus, {"protein": {"pval0_1", "ptrain0_3", "ptest0_0", "pval1_2"}})
    plain_dataset, plain_indices, _ = load_split_dataset(_config(corpus), "val", ["protein"])
    dataset, indices, _ = load_split_dataset(_config(corpus, manifest), "val", ["protein"])
    assert "pval0_1" in _mol_ids(plain_dataset, plain_indices)
    kept = _mol_ids(dataset, indices)
    assert "pval0_1" not in kept and len(indices) == len(plain_indices) - 1
    report = dataset.corpus_exclusion_provenance["per_domain"]["protein"]
    # train id, test id and the unloaded val chunk 1 are not in the loaded val chunk 0
    assert report["ids_outside_loaded_range"] == 3 and report["excluded_graphs"] == 1
    assert dataset.corpus_exclusion_provenance["sha256"] == hashlib.sha256(
        (corpus / "exclusions.json").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="found in no loaded chunk"):
        load_split_dataset(_config(corpus, _manifest(corpus, {"protein": {"nowhere_1"}}, name="n.json")),
                           "val", ["protein"])


def test_base_configs_declare_the_key_so_an_overlay_can_set_it(tmp_path):
    from pathlib import Path

    from core.pretraining_config import load_config_yaml

    core = Path(__file__).resolve().parents[1] / "core"
    for base in ("pretraining_config_multidomain_1m_coconut.yaml", "pretraining_config_multidomain_1m.yaml"):
        assert load_config_yaml(core / base)["multi_domain"]["corpus_exclusions"] is None
        overlay = tmp_path / f"overlay_{base}"
        overlay.write_text(f"base_config: {core / base}\nmulti_domain:\n  corpus_exclusions: /m/clean.json\n")
        assert load_config_yaml(overlay)["multi_domain"]["corpus_exclusions"] == "/m/clean.json"
    # a base without the declaration still refuses the override (typo protection stays on)
    bare = tmp_path / "bare.yaml"
    bare.write_text("multi_domain:\n  enabled: true\n")
    overlay = tmp_path / "overlay_bare.yaml"
    overlay.write_text(f"base_config: {bare}\nmulti_domain:\n  corpus_exclusions: /m/clean.json\n")
    with pytest.raises(KeyError, match="multi_domain.corpus_exclusions"):
        load_config_yaml(overlay)
