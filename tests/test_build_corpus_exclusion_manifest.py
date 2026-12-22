"""Corpus-exclusion manifest generator: synthetic inputs only (no real data)."""

import gzip
import hashlib
import json
from argparse import Namespace
from types import SimpleNamespace
from pathlib import Path

import pytest

from data_loading import build_corpus_exclusion_manifest as gen

KEY_A = "AAAAAAAAAAAAAA-BBBBBBBBBB-C"
KEY_B = "DDDDDDDDDDDDDD-EEEEEEEEEE-F"
KEY_C = "GGGGGGGGGGGGGG-HHHHHHHHHH-I"
SEQ_EC, SEQ_GO, SEQ_LBA = "MKV" * 10, "GAL" * 10, "QRS" * 10


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.endswith(".gz"):
        with gzip.open(path, "wt") as handle:
            handle.write(text)
    else:
        path.write_text(text)
    return path


def _chunk(prefix: Path, split: str, number: int, domain: str, mol_ids, failures=(), records=None, name=None):
    chunk_dir = Path(f"{prefix}_{split}_chunk_{number:03d}")
    samples = []
    for index, mol_id in enumerate(mol_ids):
        sample = {"idx": index, "num_atoms": 5, "num_edges": 0, "bucket": 0, "mol_id": mol_id}
        if records is not None:
            sample["record"] = records[index]
        samples.append(sample)
    metadata = {
        "chunk_file": "x.pt", "num_samples": len(samples), "dataset_type": domain, "split": split,
        "samples": samples, "failures": list(failures),
    }
    _write(chunk_dir / "processed" / (name or f"{chunk_dir.name}_metadata.json"), json.dumps(metadata))
    return chunk_dir


def _tsv(rows, header, sep="\t"):
    return "\n".join([sep.join(header)] + [sep.join(str(v) for v in row) for row in rows]) + "\n"


DOWNSTREAM_HEADER = ("dataset", "task", "split", "smiles", "inchikey", "key14", "fragkey")


def _coverage_padding(key):
    """One validation and one test row for every active downstream task with a molecule side (a fixed key)."""
    rows = []
    for task, dataset in gen.expected_reference_tasks().items():
        for split in ("valid", "test"):
            rows.append((dataset, f"{task}/seed0" if dataset == "npass" else task, split, "C", key, "k", "f"))
    return rows


HIT_HEADER = ("query_seq", "chain_id", "split", "identity", "coverage", "kind", "shared_kmers")
QUERY_HEADER = ("task", "split", "role", "id", "seq", "note")


@pytest.fixture
def world(tmp_path):
    """A tiny corpus of the three domains plus every audit input."""
    protein = tmp_path / "corpus" / "prot"
    _chunk(protein, "train", 0, "protein", ["P1", "P2", "P3", "P4"])
    _chunk(protein, "train", 1, "protein", ["P5", "P6"])
    _chunk(protein, "val", 0, "protein", ["V1", "V2"])
    _chunk(protein, "test", 0, "protein", ["T1", "T2", "T3"])
    rna = tmp_path / "corpus" / "rna"
    _chunk(rna, "train", 0, "rna", ["1abc_A", "1abc_B", "2xyz_A", "3def_A"])
    _chunk(rna, "val", 0, "rna", ["4ghi_A", "4ghi_B"])
    _chunk(rna, "test", 0, "rna", ["5jkl_A", "1abd_A"])
    coco = tmp_path / "corpus" / "coco"
    _chunk(coco, "train", 0, "coconut", ["coconut_10", "coconut_11", "coconut_12"], records=[10, 11, 12])
    _chunk(coco, "train", 1, "coconut", ["coconut_20", "coconut_21"], records=[20, 21],
           failures=[{"record": 22, "id": "coconut_22", "reason": "tokenization error"}])
    _chunk(coco, "val", 0, "coconut", ["coconut_30", "coconut_31"], records=[30, 31])
    _chunk(coco, "test", 0, "coconut", ["coconut_40"], records=[40])
    unimol = tmp_path / "corpus" / "uni"
    _chunk(unimol, "train", 0, "unimol", ["u1"])

    inputs = tmp_path / "inputs"
    screen_queries = _write(inputs / "queries.tsv", _tsv([
        ("ec", "valid", "val", "q1", SEQ_EC, ""), ("go", "test", "test", "q2", SEQ_GO, ""),
        ("ec", "test", "test", "q3", SEQ_EC, ""),
    ], QUERY_HEADER))
    screen_hits = _write(inputs / "hits.tsv.gz", _tsv([
        (SEQ_EC, "P2", "train", 0.80, 0.90, "aligned", 9),     # exactly at both thresholds
        (SEQ_EC, "P3", "train", 0.7999, 0.95, "aligned", 9),   # identity just below
        (SEQ_EC, "P4", "train", 0.95, 0.8999, "aligned", 9),   # coverage just below
        (SEQ_GO, "T1", "test", 1.0, 1.0, "exact", 9),
        (SEQ_GO, "P2", "train", 0.9, 0.99, "aligned", 9),      # second task, same chain
    ], HIT_HEADER))
    lba_queries = _write(inputs / "lba_queries.tsv", _tsv([("lba30", "val", "val", "1abc_A", SEQ_LBA, "x")], QUERY_HEADER))
    lba_hits = _write(inputs / "lba_hits.tsv.gz", _tsv([
        (SEQ_LBA, "P2", "train", 0.9, 0.95, "aligned", 9),     # also in the screen
        (SEQ_LBA, "V1", "val", 0.85, 0.95, "aligned", 9),
    ], HIT_HEADER))
    rna_list = _write(inputs / "rna_B.json", json.dumps({
        "variant": "B", "rule": "r",
        "exclusions": [
            {"chain_id": "1abc_A", "split": "train", "pdb_entry": "1abc", "targets": ["t"], "reasons": ["r"]},
            {"chain_id": "4ghi_A", "split": "val", "pdb_entry": "4ghi", "targets": ["t"], "reasons": ["r"]},
        ],
    }))
    downstream = _write(inputs / "downstream.tsv", _tsv([
        ("molnet", "mn_bace", "valid", "C", KEY_A, "k", "f"), ("molnet", "mn_bace", "test", "CC", KEY_B, "k", "f"),
        ("molnet", "mn_bace", "test", "CCC", "", "k", "f"),
    ] + _coverage_padding(KEY_A), DOWNSTREAM_HEADER))
    molecule_keys = _write(inputs / "molecule_keys.tsv", _tsv([
        (10, "mol_a", "train", "C", 1, KEY_A), (20, "mol_b", "train", "CC", 2, KEY_B),
        (30, "mol_c", "val", "CCC", 3, KEY_C), (40, "mol_d", "test", "CCCC", 4, "ZZZZZZZZZZZZZZ-YYYYYYYYYY-X"),
    ], _MOL_HEADER))
    plan = _write(inputs / "plan.csv.gz", _tsv([
        (10, "train", 0, 0, "mol_a", 1), (11, "train", 0, 1, "mol_a", 2), (12, "train", 0, 2, "mol_c0", 1),
        (20, "train", 1, 0, "mol_b", 1), (21, "train", 1, 1, "mol_b", 2), (22, "train", 1, 2, "mol_b", 3),
        (30, "val", 0, 0, "mol_c", 1), (31, "val", 0, 1, "mol_c", 2), (40, "test", 0, 0, "mol_d", 1),
    ], PLAN_HEADER, ","))
    output = tmp_path / "out" / "manifest.json"
    output.parent.mkdir()
    return Namespace(
        output=output, date="2000-01-02",
        protein_chunk_prefix=protein, protein_screen_hits=screen_hits, protein_screen_queries=screen_queries,
        protein_lba_hits=lba_hits, protein_lba_queries=lba_queries,
        rna_chunk_prefix=rna, rna_exclusion_list=rna_list,
        coconut_chunk_prefix=coco, coconut_downstream_molecules=downstream,
        coconut_molecule_keys=molecule_keys, coconut_plan=plan,
    )


_MOL_HEADER = ("record", "molecule", "split", "smiles", "num_atoms", "inchikey")
PLAN_HEADER = ("record", "split", "chunk", "position", "molecule", "conformer")


def _manifest(world):
    return gen.run(world)


def test_manifest_content_and_counts(world, capsys):
    manifest = _manifest(world)
    assert manifest["schema"] == "mind_corpus_exclusions_v1"
    assert set(manifest["domains"]) == {"protein", "rna", "coconut"}
    # P2 (threshold edge, two tasks, also LBA), T1 (exact) and V1 (LBA only); P3/P4 miss a threshold
    assert manifest["domains"]["protein"]["mol_ids"] == ["P2", "T1", "V1"]
    # entries 1abc and 4ghi are removed whole; 1abd shares only a prefix
    assert manifest["domains"]["rna"]["mol_ids"] == ["1abc_A", "1abc_B", "4ghi_A", "4ghi_B"]
    # mol_a (10, 11) and mol_b (20, 21; 22 is a recorded build failure); mol_c/mol_d do not match
    assert manifest["domains"]["coconut"]["mol_ids"] == ["coconut_10", "coconut_11", "coconut_20", "coconut_21"]
    for entry in manifest["domains"].values():
        assert entry["mol_ids"] == sorted(set(entry["mol_ids"]))

    protein = manifest["counts"]["protein"]
    assert protein["excluded_by_split"] == {"train": 1, "val": 1, "test": 1}
    assert protein["corpus_by_split"] == {"train": 6, "val": 2, "test": 3}
    assert protein["components"]["screen_union"] == 2 and protein["components"]["lba_union"] == 2
    assert protein["components"]["in_both_screen_and_lba"] == 1
    assert protein["components"]["screen_by_task"] == {"ec": 1, "go": 2}
    assert protein["planned_not_in_chunks"] == 0
    rna = manifest["counts"]["rna"]
    assert (rna["listed_chains"], rna["entries"], rna["entry_level_chains"], rna["added_by_entry_expansion"]) == (2, 2, 4, 2)
    assert rna["excluded_by_split"] == {"train": 2, "val": 2, "test": 0}
    coconut = manifest["counts"]["coconut"]
    assert (coconut["matched_molecules"], coconut["planned_total"], coconut["present_total"],
            coconut["planned_not_in_chunks"]) == (2, 5, 4, 1)
    assert coconut["planned_by_split"] == {"train": 5, "val": 0, "test": 0}
    assert coconut["excluded_by_split"] == {"train": 4, "val": 0, "test": 0}
    assert coconut["downstream_rows_without_inchikey"] == 1
    assert manifest["counts"]["unimol"]["excluded_total"] == 0

    printed = capsys.readouterr().out
    assert "[protein]" in printed and "planned_not_in_chunks: 1" in printed and "coconut: 4" in printed
    assert json.loads(world.output.read_text()) == manifest


def test_sources_record_inputs_and_date(world):
    manifest = _manifest(world)
    sources = manifest["sources"]
    assert sources["date"] == "2000-01-02"
    record = sources["inputs"]["rna_exclusion_list"]
    assert record["sha256"] == hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()
    assert record["bytes"] == Path(record["path"]).stat().st_size
    assert set(sources["inputs"]) == {
        "protein_screen_hits", "protein_screen_queries", "protein_lba_hits", "protein_lba_queries",
        "rna_exclusion_list", "coconut_downstream_molecules", "coconut_molecule_keys", "coconut_plan",
    }
    assert sources["chunk_metadata"]["protein"]["metadata_files"] == 4
    assert sources["chunk_metadata"]["coconut"]["metadata_files"] == 4


def test_output_is_byte_identical_for_identical_inputs(world, tmp_path):
    _manifest(world)
    second = Namespace(**{**vars(world), "output": tmp_path / "out" / "second.json"})
    gen.run(second)
    assert world.output.read_bytes() == second.output.read_bytes()


def test_existing_output_is_refused_and_kept(world):
    world.output.write_text("keep me")
    with pytest.raises(gen.ManifestError, match="refusing to overwrite"):
        gen.run(world)
    assert world.output.read_text() == "keep me"
    with pytest.raises(gen.ManifestError, match="refusing to overwrite"):
        gen.write_new(world.output, "x")


def test_missing_output_directory_and_input_file_fail(world, tmp_path):
    with pytest.raises(gen.ManifestError, match="output directory"):
        gen.run(Namespace(**{**vars(world), "output": tmp_path / "nope" / "m.json"}))
    with pytest.raises(gen.ManifestError, match="input file not found"):
        gen.run(Namespace(**{**vars(world), "coconut_plan": tmp_path / "missing.csv"}))
    assert not world.output.exists()


# ----------------------------------------------------------------------------- protein


def test_protein_chain_missing_from_chunks_fails(world):
    _write(world.protein_lba_hits, _tsv([(SEQ_LBA, "NOPE", "train", 0.9, 0.95, "aligned", 9)], HIT_HEADER))
    with pytest.raises(gen.ManifestError, match="'NOPE' was found 0 times"):
        gen.run(world)
    assert not world.output.exists()


def test_protein_duplicate_id_in_chunks_fails(world):
    _chunk(world.protein_chunk_prefix, "train", 2, "protein", ["P2"])
    with pytest.raises(gen.ManifestError, match="'P2' was found 2 times"):
        gen.run(world)


def test_protein_split_disagreement_fails(world):
    _write(world.protein_lba_hits, _tsv([(SEQ_LBA, "V1", "test", 0.9, 0.95, "aligned", 9)], HIT_HEADER))
    with pytest.raises(gen.ManifestError, match="'V1' is in split 'val'"):
        gen.run(world)


def test_protein_two_screens_with_different_splits_fail(world):
    _write(world.protein_lba_hits, _tsv([(SEQ_LBA, "P2", "val", 0.9, 0.95, "aligned", 9)], HIT_HEADER))
    with pytest.raises(gen.ManifestError, match="different splits"):
        gen.run(world)


def test_protein_train_role_query_is_refused(world):
    _write(world.protein_screen_queries, _tsv([("ec", "train", "train", "q1", SEQ_EC, "")], QUERY_HEADER))
    with pytest.raises(gen.ManifestError, match="role 'train'"):
        gen.run(world)


def test_protein_hit_for_unknown_query_fails(world):
    _write(world.protein_screen_hits, _tsv([("UNKNOWN", "P2", "train", 0.9, 0.95, "aligned", 9)], HIT_HEADER))
    with pytest.raises(gen.ManifestError, match="not in the query table"):
        gen.run(world)


@pytest.mark.parametrize("text, message", [
    ("query_seq\tchain_id\tsplit\n" + SEQ_EC + "\tP2\ttrain\n", "lacks column"),
    (_tsv([(SEQ_EC, "P2", "train", "high", 0.9, "aligned", 1)], HIT_HEADER), "non-numeric"),
    (_tsv([(SEQ_EC, "P2", "dev", 0.9, 0.95, "aligned", 1)], HIT_HEADER), "split 'dev'"),
    (_tsv([(SEQ_EC, "", "train", 0.9, 0.95, "aligned", 1)], HIT_HEADER), "empty chain_id"),
    ("\t".join(HIT_HEADER) + "\n" + SEQ_EC + "\tP2\ttrain\n", "wrong number of fields"),
    ("\t".join(HIT_HEADER) + "\n", "has no rows"),
])
def test_protein_malformed_hit_table_fails(world, text, message):
    _write(world.protein_screen_hits, text)
    with pytest.raises(gen.ManifestError, match=message):
        gen.run(world)


# ----------------------------------------------------------------------------- RNA


def test_rna_entry_without_chains_in_chunks_fails(world):
    _write(world.rna_exclusion_list, json.dumps({"variant": "B", "exclusions": [
        {"chain_id": "9zzz_A", "split": "train", "pdb_entry": "9zzz"}]}))
    with pytest.raises(gen.ManifestError, match="'9zzz_A' was found 0 times|not found in the chunk metadata"):
        gen.run(world)


def test_rna_listed_chain_split_must_match_chunks(world):
    _write(world.rna_exclusion_list, json.dumps({"variant": "B", "exclusions": [
        {"chain_id": "1abc_A", "split": "val", "pdb_entry": "1abc"}]}))
    with pytest.raises(gen.ManifestError, match="split 'train' of the chunks"):
        gen.run(world)


def test_rna_entry_spanning_two_splits_fails(world):
    _chunk(world.rna_chunk_prefix, "test", 1, "rna", ["1abc_C"])
    with pytest.raises(gen.ManifestError, match="spanning more than one split"):
        gen.run(world)


@pytest.mark.parametrize("document, message", [
    ({"variant": "A", "exclusions": [{"chain_id": "1abc_A", "split": "train", "pdb_entry": "1abc"}]}, "variant 'B'"),
    ({"variant": "B", "exclusions": []}, "non-empty"),
    ({"variant": "B", "exclusions": [{"chain_id": "1abc_A", "split": "train"}]}, "without chain_id"),
    ({"variant": "B", "exclusions": [{"chain_id": "1abc_A", "split": "train", "pdb_entry": "2xyz"}]}, "does not start"),
    ({"variant": "B", "exclusions": [{"chain_id": "1abc_A", "split": "dev", "pdb_entry": "1abc"}]}, "split 'dev'"),
    ({"variant": "B", "exclusions": [{"chain_id": "1abc_A", "split": "train", "pdb_entry": "1abc"}] * 2}, "duplicate chain"),
])
def test_rna_malformed_list_fails(world, document, message):
    _write(world.rna_exclusion_list, json.dumps(document))
    with pytest.raises(gen.ManifestError, match=message):
        gen.run(world)


def test_rna_list_that_is_not_json_fails(world):
    _write(world.rna_exclusion_list, "{not json")
    with pytest.raises(gen.ManifestError, match="not valid JSON"):
        gen.run(world)


# ----------------------------------------------------------------------------- COCONUT


def test_coconut_planned_record_without_failure_record_fails(world):
    _chunk(world.coconut_chunk_prefix, "train", 1, "coconut", ["coconut_20", "coconut_21"], records=[20, 21])
    with pytest.raises(gen.ManifestError, match="neither in the chunk metadata nor a recorded build failure"):
        gen.run(world)


def test_coconut_failure_in_another_chunk_does_not_excuse_a_record(world):
    _chunk(world.coconut_chunk_prefix, "train", 1, "coconut", ["coconut_20", "coconut_21"], records=[20, 21],
           failures=[{"record": 22, "id": "coconut_22", "reason": "x"}])
    _chunk(world.coconut_chunk_prefix, "train", 2, "coconut", ["coconut_99"], records=[99])
    # re-point the plan: record 22 now planned in chunk 2, but its failure is recorded in chunk 1
    _write(world.coconut_plan, _tsv([
        (10, "train", 0, 0, "mol_a", 1), (20, "train", 1, 0, "mol_b", 1), (21, "train", 1, 1, "mol_b", 2),
        (22, "train", 2, 0, "mol_b", 3),
    ], PLAN_HEADER, ","))
    with pytest.raises(gen.ManifestError, match="neither in the chunk metadata"):
        gen.run(world)


def test_coconut_record_in_other_chunk_than_planned_fails(world):
    _write(world.coconut_plan, _tsv([
        (10, "train", 1, 0, "mol_a", 1), (20, "train", 1, 1, "mol_b", 1),
    ], PLAN_HEADER, ","))
    with pytest.raises(gen.ManifestError, match="coconut_10' is in train/chunk 0"):
        gen.run(world)


def test_coconut_plan_split_disagrees_with_molecule_table(world):
    _write(world.coconut_plan, _tsv([(10, "val", 0, 0, "mol_a", 1), (20, "train", 1, 0, "mol_b", 1)],
                                    PLAN_HEADER, ","))
    with pytest.raises(gen.ManifestError, match="molecule table says"):
        gen.run(world)


def test_coconut_matched_molecule_without_plan_record_fails(world):
    _write(world.coconut_plan, _tsv([(10, "train", 0, 0, "mol_a", 1)],
                                    PLAN_HEADER, ","))
    with pytest.raises(gen.ManifestError, match="no planned record"):
        gen.run(world)


def test_coconut_duplicate_plan_record_fails(world):
    _write(world.coconut_plan, _tsv([(10, "train", 0, 0, "mol_a", 1), (10, "train", 0, 1, "mol_a", 2),
                                     (20, "train", 1, 0, "mol_b", 1)],
                                    PLAN_HEADER, ","))
    with pytest.raises(gen.ManifestError, match="duplicate record 10"):
        gen.run(world)


def test_coconut_mol_id_must_match_record_in_metadata(world):
    _chunk(world.coconut_chunk_prefix, "train", 0, "coconut", ["coconut_10", "coconut_11", "coconut_12"], records=[10, 11, 13])
    with pytest.raises(gen.ManifestError, match="does not match record"):
        gen.run(world)


def test_coconut_input_format_errors(world):
    _write(world.coconut_molecule_keys, _tsv([(10, "mol_a", "train", "C", 1, "bad-key")], _MOL_HEADER))
    with pytest.raises(gen.ManifestError, match="malformed InChIKey"):
        gen.run(world)
    _write(world.coconut_molecule_keys, _tsv([(10, "mol_a", "train", "C", 1, KEY_A), (11, "mol_a", "train", "C", 1, KEY_A)], _MOL_HEADER))
    with pytest.raises(gen.ManifestError, match="duplicate molecule"):
        gen.run(world)
    _write(world.coconut_downstream_molecules, _tsv([("molnet", "t", "train", "C", KEY_A, "", "")],
                                                    ("dataset", "task", "split", "smiles", "inchikey", "key14", "fragkey")))
    with pytest.raises(gen.ManifestError, match="only validation and test"):
        gen.run(world)
    _write(world.coconut_downstream_molecules, _tsv([("molnet", "t", "test", "C", "short", "", "")],
                                                    ("dataset", "task", "split", "smiles", "inchikey", "key14", "fragkey")))
    with pytest.raises(gen.ManifestError, match="malformed InChIKey"):
        gen.run(world)


# ----------------------------------------------------------------------------- reference coverage


def _rewrite_reference(world, keep=lambda row: True, extra=()):
    path = Path(world.coconut_downstream_molecules)
    rows = [line.split("\t") for line in path.read_text().splitlines()[1:]]
    _write(path, _tsv([row for row in rows if keep(row)] + list(extra), DOWNSTREAM_HEADER))


def test_active_molecule_tasks_include_the_rna_ligand_families_and_lba():
    expected = gen.expected_reference_tasks()
    assert expected["rnalig_robin/random"] == "rnalig" and expected["rnalig_biosensor/both"] == "rnalig"
    assert len([task for task in expected if task.startswith("rnalig_")]) == 8
    assert expected["lba30"] == "lba" and expected["lba60"] == "lba"
    assert expected["mn_qm9"] == "molnet" and expected["npass_ache"] == "npass"
    assert not {"ec", "rsr", "fold", "thermostability"} & set(expected)        # protein / RNA inputs only


@pytest.mark.parametrize("dropped, cell", [
    (lambda row: row[1] == "rnalig_robin/random", "rnalig_robin/random:val"),
    (lambda row: row[1] == "rnalig_biosensor/mol" and row[2] == "test", "rnalig_biosensor/mol:test"),
    (lambda row: row[1] == "mn_qm9" and row[2] == "valid", "mn_qm9:val"),
    (lambda row: row[0] == "lba" and row[1] == "lba60", "lba60:val"),
    (lambda row: row[1].startswith("npass_cox1"), "npass_cox1:val"),
])
def test_a_reference_table_that_misses_an_active_task_is_refused(world, dropped, cell):
    _rewrite_reference(world, keep=lambda row: not dropped(row))
    with pytest.raises(gen.ManifestError, match="does not cover every active downstream task") as raised:
        gen.run(world)
    assert cell in str(raised.value)
    assert not world.output.exists()


def test_a_reference_row_of_an_unknown_task_is_refused(world):
    _rewrite_reference(world, extra=[("molnet", "mn_typo", "test", "C", KEY_A, "k", "f")])
    with pytest.raises(gen.ManifestError, match="do not belong to any active downstream task"):
        gen.run(world)
    _rewrite_reference(world, extra=[("npass", "mn_bace", "test", "C", KEY_A, "k", "f")])   # right task, wrong dataset
    with pytest.raises(gen.ManifestError, match="do not belong to any active downstream task"):
        gen.run(world)


def test_a_new_task_modality_must_be_classified(monkeypatch, tmp_path):
    import downstream.tasks as registry

    config = tmp_path / "task.yaml"
    config.write_text("modality: graph_of_everything\n")
    real_load = registry.load_task
    monkeypatch.setattr(registry, "TASKS", registry.TASKS + ("brand_new",))
    monkeypatch.setattr(registry, "load_task",
                        lambda name: SimpleNamespace(TASK_YAML=config) if name == "brand_new" else real_load(name))
    with pytest.raises(gen.ManifestError, match="modality 'graph_of_everything'"):
        gen.expected_reference_tasks()
    config.write_text("modality: small_molecule\n")
    with pytest.raises(gen.ManifestError, match="no rule names its rows"):
        gen.expected_reference_tasks()


def test_manifest_records_the_reference_scope_and_the_identity_the_loader_recomputes(world):
    from data_loading.corpus_exclusions import chunk_metadata_identity

    manifest = gen.run(world)
    scope = manifest["sources"]["downstream_reference_scope"]["coconut_downstream_molecules"]
    assert set(scope) == set(gen.expected_reference_tasks())
    assert scope["rnalig_robin/random"] == {"test": 1, "val": 1} and scope["mn_bace"]["test"] == 3
    for domain, prefix in (("protein", world.protein_chunk_prefix), ("rna", world.rna_chunk_prefix),
                           ("coconut", world.coconut_chunk_prefix)):
        recorded = manifest["sources"]["chunk_metadata"][domain]
        actual = chunk_metadata_identity({split: f"{prefix}_{split}" for split in gen.SPLITS})
        assert (recorded["metadata_files"], recorded["metadata_digest_sha256"]) == (
            actual["metadata_files"], actual["metadata_digest_sha256"])


# ----------------------------------------------------------------------------- chunk metadata


def test_metadata_contract_violations_fail(world):
    prefix = world.rna_chunk_prefix
    wrong_type = Path(f"{prefix}_test_chunk_000") / "processed"
    meta = next(wrong_type.glob("*_metadata.json"))
    original = meta.read_text()
    meta.write_text(original.replace('"rna"', '"protein"'))
    with pytest.raises(gen.ManifestError, match="dataset_type"):
        gen.run(world)
    meta.write_text(original.replace('"split": "test"', '"split": "val"'))
    with pytest.raises(gen.ManifestError, match="expected 'test' from the directory name"):
        gen.run(world)
    meta.write_text(original.replace('"num_samples": 2', '"num_samples": 3'))
    with pytest.raises(gen.ManifestError, match="num_samples"):
        gen.run(world)
    document = json.loads(original)
    document["samples"][0]["mol_id"] = ""
    meta.write_text(json.dumps(document))
    with pytest.raises(gen.ManifestError, match="without a string mol_id"):
        gen.run(world)
    meta.write_text(original)
    (meta.parent / "extra_metadata.json").write_text(original)
    with pytest.raises(gen.ManifestError, match="exactly one"):
        gen.run(world)


def test_staging_directories_are_ignored_and_missing_split_fails(world):
    # an unfinished chunk with the excluded id would double-count if it were read
    _chunk(Path(str(world.rna_chunk_prefix)), "train", 5, "rna", ["1abc_A"])
    staging = Path(f"{world.rna_chunk_prefix}_train_chunk_005")
    staging.rename(f"{staging}.partial")
    manifest = gen.run(world)
    assert manifest["domains"]["rna"]["mol_ids"] == ["1abc_A", "1abc_B", "4ghi_A", "4ghi_B"]
    with pytest.raises(gen.ManifestError, match="no chunk directories found"):
        gen.discover_chunk_dirs(world.rna_chunk_prefix.parent / "absent", "train")


def test_unexpected_chunk_directory_name_fails(world):
    (world.rna_chunk_prefix.parent / f"{world.rna_chunk_prefix.name}_train_chunk_x").mkdir()
    with pytest.raises(gen.ManifestError, match="unexpected entry"):
        gen.run(world)


# ----------------------------------------------------------------------------- CLI


def _argv(world):
    argv = ["--output", str(world.output), "--date", world.date]
    for key, value in vars(world).items():
        if key not in ("output", "date"):
            argv += [f"--{key.replace('_', '-')}", str(value)]
    return argv


def test_cli_success_prints_counts_and_failure_exit_code(world, capsys):
    assert gen.main(_argv(world)) == 0
    out = capsys.readouterr().out
    assert "[rna]" in out and f"wrote {world.output}" in out
    assert gen.main(_argv(world)) == 1                 # second run: output exists
    assert "refusing to overwrite" in capsys.readouterr().err


def test_cli_requires_every_path_and_a_valid_date(world):
    with pytest.raises(SystemExit):
        gen.parse_args(["--output", str(world.output)])
    argv = _argv(world)
    argv[argv.index("--date") + 1] = "2000-13-45"
    with pytest.raises(SystemExit):
        gen.parse_args(argv)


# ----------------------------------------------------------------------------- UniMol

import shutil  # noqa: E402
import sys  # noqa: E402

from data_loading.corpus_exclusions import load_corpus_exclusions  # noqa: E402

UNIMOL_ROWS = [
    # record, SMILES, split, chunk
    (0, "CCO", "train", 0),                  # matches ethanol (identical InChIKey)
    (1, "C[C@H](N)C(=O)O", "train", 0),      # L-alanine; the downstream molecule is D-alanine (connectivity only)
    (2, "CC(=O)[O-]", "val", 0),             # acetate; the downstream molecule is acetic acid (connectivity only)
    (3, "CCCC", "train", 0),                 # no match
    (4, "c1ccccc1", "test", 0),              # no match
    (5, "CCO", "train", 1),                  # same molecule again: a second record
    (6, "C(C)(C)(C)(C)C", "train", 1),       # RDKit cannot parse it: no InChIKey, never matched
    (7, "CCO", "train", 1),                  # same molecule, a recorded build failure
]
UNIMOL_SMILES_LIST = [row[1] for row in UNIMOL_ROWS] + ["CCCCC"]  # the last SMILES is not in the plan
UNIMOL_IDS = ["unimol_0", "unimol_1", "unimol_2", "unimol_5", "unimol_7"]


def _inchikey(smiles):
    from rdkit import Chem
    from rdkit.Chem import inchi

    return inchi.MolToInchiKey(Chem.MolFromSmiles(smiles))


@pytest.fixture
def uni(world, tmp_path):
    """The ``world`` plus a finished UniMol build (plan, chunks with ids, build manifest) and its inputs."""
    inputs = tmp_path / "inputs"
    plan_rows = [(record, split, chunk, position, f"{gen.smiles_molecule_hash(smiles):016x}", 0)
                 for position, (record, smiles, split, chunk) in enumerate(UNIMOL_ROWS)]
    plan = _write(inputs / "uni_plan.csv.gz", _tsv(plan_rows, PLAN_HEADER, ","))
    smiles = _write(inputs / "smiles.csv.gz", "\n".join(UNIMOL_SMILES_LIST) + "\n")
    downstream = _write(inputs / "uni_downstream.tsv", _tsv([
        ("molnet", "mn_bace", "valid", "CCO", _inchikey("CCO"), "k", "f"),
        ("molnet", "mn_bace", "test", "C[C@@H](N)C(=O)O", _inchikey("C[C@@H](N)C(=O)O"), "k", "f"),
        ("molnet", "mn_bbbp", "valid", "CC(=O)O", _inchikey("CC(=O)O"), "k", "f"),
        ("molnet", "mn_bbbp", "test", "bad", "", "k", "f"),
    ] + _coverage_padding(_inchikey("CCO")), DOWNSTREAM_HEADER))
    prefix = tmp_path / "corpus" / "umol"
    _chunk(prefix, "train", 0, "unimol", ["unimol_0", "unimol_1", "unimol_3"], records=[0, 1, 3])
    _chunk(prefix, "train", 1, "unimol", ["unimol_5", "unimol_6"], records=[5, 6],
           failures=[{"record": 7, "id": "unimol_7", "reason": "tokenization error"}])
    _chunk(prefix, "val", 0, "unimol", ["unimol_2"], records=[2])
    _chunk(prefix, "test", 0, "unimol", ["unimol_4"], records=[4])
    build = {"status": "complete", "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
             "code": {"sha256": "c0de"}, "git_sha": "abc123", "finished_utc": "2000-01-01T00:00:00+00:00"}
    _write(Path(f"{prefix}_build_manifest.json"), json.dumps(build))
    return Namespace(**vars(world), unimol_chunk_prefix=prefix, unimol_plan=plan, unimol_smiles=smiles,
                     unimol_downstream_molecules=downstream, unimol_work_dir=None, unimol_workers=2)


def test_unimol_section_lists_every_record_of_a_matched_molecule(uni):
    manifest = gen.run(uni)
    # ethanol (0, 5; 7 failed to build), L-alanine (1) and acetate (2); the benzene/butane rows stay in
    assert manifest["domains"]["unimol"]["mol_ids"] == ["unimol_0", "unimol_1", "unimol_2", "unimol_5"]
    counts = manifest["counts"]["unimol"]
    assert counts["matched_molecules"] == 3
    assert counts["matched_molecules_full_inchikey"] == 1 and counts["matched_molecules_connectivity_only"] == 2
    assert counts["matched_molecules_by_split"] == {"train": 2, "val": 1, "test": 0}
    assert counts["planned_total"] == 5 and counts["planned_by_split"] == {"train": 4, "val": 1, "test": 0}
    assert counts["present_total"] == 4 and counts["planned_not_in_chunks"] == 1
    assert counts["excluded_by_split"] == {"train": 3, "val": 1, "test": 0}
    assert counts["corpus_by_split"] == {"train": 5, "val": 1, "test": 1}
    assert counts["molecules_without_inchikey"] == 1            # the SMILES RDKit rejects
    assert counts["plan_records"] == 8 and counts["plan_molecules"] == 6
    assert counts["smiles_list_lines"] == 9 and counts["downstream_rows_without_inchikey"] == 1
    assert counts["match_level"].startswith("connectivity")
    # the other domains are unchanged by the extra section
    assert manifest["domains"]["protein"]["mol_ids"] == ["P2", "T1", "V1"]
    assert manifest["counts"]["unimol"]["downstream_inchikeys"] == 3


def test_unimol_provenance_and_the_loader_accepts_the_result(uni):
    import rdkit

    manifest = gen.run(uni)
    sources = manifest["sources"]
    assert sources["unimol"]["rdkit"] == rdkit.__version__
    assert sources["unimol"]["match_level"] == gen.UNIMOL_MATCH_LEVEL
    plan_hash = hashlib.sha256(Path(uni.unimol_plan).read_bytes()).hexdigest()
    assert sources["unimol"]["build"]["plan_sha256"] == plan_hash == sources["inputs"]["unimol_plan"]["sha256"]
    assert {"unimol_plan", "unimol_smiles", "unimol_downstream_molecules"} <= set(sources["inputs"])
    assert sources["chunk_metadata"]["unimol"]["metadata_files"] == 4
    loaded = load_corpus_exclusions(uni.output)
    assert loaded.mol_ids["unimol"] == frozenset(manifest["domains"]["unimol"]["mol_ids"])


def test_without_unimol_options_the_manifest_has_no_unimol_section(world):
    manifest = gen.run(world)
    assert "unimol" not in manifest["domains"] and "unimol" not in manifest["sources"]
    assert manifest["counts"]["unimol"] == {"excluded_total": 0, "note": "no UniMol graphs are excluded"}


def test_unimol_output_is_byte_identical_and_reuses_the_shards(uni, tmp_path):
    work = tmp_path / "shards"
    first = Namespace(**{**vars(uni), "unimol_work_dir": work})
    gen.run(first)
    assert sorted(path.suffix for path in work.iterdir()) == [".json", ".keys", ".smi"]
    second = Namespace(**{**vars(uni), "output": tmp_path / "out" / "second.json", "unimol_work_dir": work})
    gen.run(second)
    assert first.output.read_bytes() == second.output.read_bytes()
    third = Namespace(**{**vars(uni), "output": tmp_path / "out" / "third.json"})
    gen.run(third)                                    # a temporary work directory gives the same bytes
    assert first.output.read_bytes() == third.output.read_bytes()
    assert list((tmp_path / "out").glob("unimol_inchikeys_*")) == []


def test_unimol_smiles_list_must_cover_every_planned_molecule(uni):
    _write(Path(uni.unimol_smiles), "\n".join(s for s in UNIMOL_SMILES_LIST if s != "c1ccccc1") + "\n")
    with pytest.raises(gen.ManifestError, match=r"1 of 6 planned molecule\(s\) have no SMILES"):
        gen.run(uni)


def test_unimol_smiles_list_format_errors(uni, monkeypatch):
    _write(Path(uni.unimol_smiles), "CCO\n\nCC\n")
    with pytest.raises(gen.ManifestError, match="line 2 is empty"):
        gen.run(uni)
    _write(Path(uni.unimol_smiles), "")
    with pytest.raises(gen.ManifestError, match="no lines|have no SMILES"):
        gen.run(uni)
    monkeypatch.setattr(gen, "smiles_molecule_hash", lambda smiles: 5)
    _write(Path(uni.unimol_smiles), "CCO\nCC\n")
    with pytest.raises(gen.ManifestError, match="share the molecule hash 0000000000000005"):
        gen.load_smiles_for_plan(Path(uni.unimol_smiles), {5})


def test_unimol_without_any_match_is_refused(uni):
    _write(Path(uni.unimol_downstream_molecules), _tsv(
        [("molnet", "mn_bace", "valid", "CCCCCC", _inchikey("CCCCCC"), "k", "f")] + _coverage_padding(_inchikey("CCCCCC")),
        DOWNSTREAM_HEADER))
    with pytest.raises(gen.ManifestError, match="no planned molecule matches"):
        gen.run(uni)


def test_unimol_downstream_table_may_not_hold_training_molecules(uni):
    _write(Path(uni.unimol_downstream_molecules), _tsv(
        [("molnet", "mn_bace", "train", "CCO", _inchikey("CCO"), "k", "f")],
        DOWNSTREAM_HEADER))
    with pytest.raises(gen.ManifestError, match="only validation and test molecules"):
        gen.run(uni)


@pytest.mark.parametrize("edit, message", [
    (lambda rows: rows + [rows[0]], "more than once"),
    (lambda rows: [rows[0].replace("train", "dev", 1)] + rows[1:], "outside"),
    (lambda rows: [rows[0].rsplit(",", 2)[0] + ",XYZ,0"] + rows[1:], "16 lowercase hex"),
])
def test_unimol_plan_contract(uni, edit, message):
    lines = gzip.open(uni.unimol_plan, "rt").read().splitlines()
    _write(Path(uni.unimol_plan), "\n".join([lines[0], *edit(lines[1:])]) + "\n")
    with pytest.raises(gen.ManifestError, match=message):
        gen.load_unimol_plan(Path(uni.unimol_plan))


def test_unimol_plan_missing_column_and_molecule_in_two_splits(uni):
    _write(Path(uni.unimol_plan), "record,split\n0,train\n")
    with pytest.raises(gen.ManifestError, match="lacks column"):
        gen.load_unimol_plan(Path(uni.unimol_plan))
    rows = [(record, "val" if record == 5 else split, chunk, position,
             f"{gen.smiles_molecule_hash(smiles):016x}", 0)
            for position, (record, smiles, split, chunk) in enumerate(UNIMOL_ROWS)]
    _write(Path(uni.unimol_plan), _tsv(rows, PLAN_HEADER, ","))
    with pytest.raises(gen.ManifestError, match="more than one split"):
        gen.match_unimol(uni.unimol_plan, uni.unimol_smiles, uni.unimol_downstream_molecules,
                         Path(uni.output).parent / "w", 1)


def test_unimol_build_must_be_complete_and_match_the_plan(uni):
    manifest_path = Path(f"{uni.unimol_chunk_prefix}_build_manifest.json")
    good = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**good, "status": "running"}))
    with pytest.raises(gen.ManifestError, match="not 'complete'"):
        gen.run(uni)
    manifest_path.write_text(json.dumps({**good, "plan_sha256": "0" * 64}))
    with pytest.raises(gen.ManifestError, match="records plan sha256"):
        gen.run(uni)
    manifest_path.unlink()
    with pytest.raises(gen.ManifestError, match="build manifest not found"):
        gen.run(uni)
    assert not uni.output.exists()


def test_unimol_planned_record_must_be_in_the_chunks_or_a_recorded_failure(uni):
    prefix = uni.unimol_chunk_prefix
    metadata_path = Path(f"{prefix}_train_chunk_001") / "processed" / "umol_train_chunk_001_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["failures"] = []
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(gen.ManifestError, match="neither in the chunk metadata nor a recorded build failure"):
        gen.run(uni)


def test_unimol_record_in_another_chunk_than_planned_fails(uni):
    prefix = uni.unimol_chunk_prefix
    for number, ids, records in ((0, ["unimol_1", "unimol_3"], [1, 3]), (1, ["unimol_5", "unimol_6", "unimol_0"], [5, 6, 0])):
        _chunk(prefix, "train", number, "unimol", ids, records=records,
               failures=[{"record": 7, "id": "unimol_7", "reason": "x"}] if number == 1 else ())
    with pytest.raises(gen.ManifestError, match="is in train/chunk 1 of the chunks but train/chunk 0 in the plan"):
        gen.run(uni)


def test_unimol_mol_id_must_equal_unimol_record(uni):
    prefix = uni.unimol_chunk_prefix
    _chunk(prefix, "val", 0, "unimol", ["unimol_2"], records=[99])
    with pytest.raises(gen.ManifestError, match="does not match record"):
        gen.run(uni)


def test_inchikeys_survive_a_crashing_rdkit_call(tmp_path):
    crashing = "import sys, os\nif any(line.strip() == 'CCCC' for line in open(sys.argv[1])): os._exit(139)\n"
    command = [sys.executable, "-I", "-c", crashing + gen._INCHIKEY_WORKER]
    smiles = ["CCO", "CC", "CCCC", "c1ccccc1", "CCN", "CCC", "CO", "C", "N", "O"]
    keys, crashes, _ = gen.compute_inchikeys(smiles, tmp_path / "w", workers=2, shard_size=4, command=command)
    assert crashes == ["CCCC"]
    assert [key == _inchikey(s) for key, s in zip(keys, smiles)] == [s != "CCCC" for s in smiles]
    assert keys[2] == ""


def _counting_command(marker):
    """The real worker plus one appended character per call, so a test sees how often a shard was computed."""
    return [sys.executable, "-I", "-c", f"open({str(marker)!r}, 'a').write('x')\n" + gen._INCHIKEY_WORKER]


def test_inchikey_shards_are_reused_only_when_their_content_matches(tmp_path):
    marker = tmp_path / "calls"
    command = _counting_command(marker)
    smiles = ["CCO", "CC", "CCN"]
    keys, _, _ = gen.compute_inchikeys(smiles, tmp_path / "w", workers=1, shard_size=2, command=command)
    assert marker.read_text() == "xx"                                        # two shards computed
    again, _, _ = gen.compute_inchikeys(smiles, tmp_path / "w", workers=1, shard_size=2, command=command)
    assert again == keys and marker.read_text() == "xx"                      # reused: no worker call
    other, _, _ = gen.compute_inchikeys(["CCO", "CC", "CCC"], tmp_path / "w", workers=1, shard_size=2, command=command)
    assert other[:2] == keys[:2] and other[2] == _inchikey("CCC")
    assert marker.read_text() == "xxx"                                       # only the changed shard was recomputed


def test_inchikey_shards_record_a_content_digest_and_the_worker(tmp_path):
    keys, _, _ = gen.compute_inchikeys(["CCO", "CC"], tmp_path / "w", workers=1, shard_size=2)
    record = json.loads((tmp_path / "w" / "shard_00000.json").read_text())
    assert record["keys_sha256"] == hashlib.sha256((tmp_path / "w" / "shard_00000.keys").read_bytes()).hexdigest()
    assert record["worker_sha256"] == hashlib.sha256(gen._INCHIKEY_WORKER.encode()).hexdigest()


def test_a_changed_keys_file_of_the_same_length_stops_the_reuse(tmp_path):
    work = tmp_path / "w"
    keys, _, _ = gen.compute_inchikeys(["CCO", "CC"], work, workers=1, shard_size=2)
    shard = work / "shard_00000.keys"
    shard.write_text("\n".join(reversed(shard.read_text().split("\n")[:-1])) + "\n")   # valid lines, same count
    with pytest.raises(gen.ManifestError, match="content digest .* differs from the recorded"):
        gen.compute_inchikeys(["CCO", "CC"], work, workers=1, shard_size=2)


def test_a_shard_without_a_digest_or_from_another_worker_is_recomputed(tmp_path):
    marker = tmp_path / "calls"
    command = _counting_command(marker)
    work = tmp_path / "w"
    keys, _, _ = gen.compute_inchikeys(["CCO", "CC"], work, workers=1, shard_size=2, command=command)
    meta = work / "shard_00000.json"
    legacy = json.loads(meta.read_text())
    for name in ("keys_sha256", "worker_sha256"):
        del legacy[name]                                                     # what an older version wrote
    meta.write_text(json.dumps(legacy))
    (work / "shard_00000.keys").write_text("\n\n")                           # unverifiable content must not be used
    again, _, _ = gen.compute_inchikeys(["CCO", "CC"], work, workers=1, shard_size=2, command=command)
    assert again == keys and marker.read_text() == "xx"
    gen.compute_inchikeys(["CCO", "CC"], work, workers=1, shard_size=2)      # the default worker is another method
    assert json.loads(meta.read_text())["worker_sha256"] == hashlib.sha256(gen._INCHIKEY_WORKER.encode()).hexdigest()


def test_plan_report_mode_writes_a_report_and_no_manifest(uni, tmp_path, capsys):
    report = tmp_path / "out" / "plan_report.json"
    argv = ["--unimol-plan-report", str(report), "--date", "2000-01-02", "--unimol-plan", str(uni.unimol_plan),
            "--unimol-smiles", str(uni.unimol_smiles),
            "--unimol-downstream-molecules", str(uni.unimol_downstream_molecules), "--unimol-workers", "1"]
    assert gen.main(argv) == 0
    document = json.loads(report.read_text())
    assert document["schema"] == gen.UNIMOL_REPORT_SCHEMA and document["status"] == "plan_only_not_a_manifest"
    # the plan alone lists the failed record 7 as well; the final manifest drops it after the chunk check
    assert document["ids"]["count"] == 5
    assert document["counts"]["planned_by_split"] == {"train": 4, "val": 1, "test": 0}
    expected = hashlib.sha256("\n".join(UNIMOL_IDS).encode()).hexdigest()
    assert document["ids"]["sha256_of_sorted_ids_joined_by_newline"] == expected
    with pytest.raises(ValueError, match="schema must be"):
        load_corpus_exclusions(report)
    assert gen.main(argv) == 1 and "refusing to overwrite" in capsys.readouterr().err


def test_plan_report_mode_needs_its_inputs_and_reads_no_chunk(uni, tmp_path):
    argv = ["--unimol-plan-report", str(tmp_path / "out" / "r.json"), "--date", "2000-01-02",
            "--unimol-plan", str(uni.unimol_plan)]
    with pytest.raises(SystemExit):
        gen.main(argv)
    for path in Path(uni.unimol_chunk_prefix).parent.glob("umol_*"):
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    full = argv + ["--unimol-smiles", str(uni.unimol_smiles),
                   "--unimol-downstream-molecules", str(uni.unimol_downstream_molecules), "--unimol-workers", "1"]
    assert gen.main(full) == 0


def test_cli_unimol_options_go_together(uni):
    gen.parse_args(_argv(uni))                                            # complete set parses
    stripped = _argv(Namespace(**{k: v for k, v in vars(uni).items() if not k.startswith("unimol_")}))
    assert gen.parse_args(stripped).unimol_plan is None                   # none given: legacy invocation
    with pytest.raises(SystemExit):
        gen.parse_args(stripped + ["--unimol-plan", str(uni.unimol_plan)])
    with pytest.raises(SystemExit):
        gen.parse_args(stripped + ["--unimol-work-dir", "x"])
