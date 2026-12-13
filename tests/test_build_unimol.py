"""UniMol builder: LMDB reader, filters, molecule-level splits, reconciliation, completeness check and
the field-by-field comparison with stored chunks. All inputs are synthetic LMDB shards."""

import json
import pickle
import shutil

import lmdb
import numpy as np
import pandas as pd
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from data_loading import build_unimol as bu
from data_loading import compare_unimol_chunks as cmp
from data_loading import unimol_lmdb as ul
from data_loading.build_edge_free_chunks import chunk_directory

SALT = "test-salt"
FRACTIONS = (0.5, 0.25, 0.25)
CONFORMERS = 4

GOOD = [f"{'C' * length}OC(=O)c1ccccc1N" for length in range(3, 27)]
DUPLICATE_OF = GOOD[0]       # a second row with the same SMILES
BROKEN_SMILES = "c1ccccc1"   # atoms of ethanol: the SMILES does not match the atoms


def _embedded(smiles: str, seed: int = 7) -> dict:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ids = list(AllChem.EmbedMultipleConfs(mol, CONFORMERS, randomSeed=seed))
    assert len(ids) == CONFORMERS
    return {
        "atoms": [atom.GetSymbol() for atom in mol.GetAtoms()],
        "coordinates": [mol.GetConformer(cid).GetPositions().astype(np.float32) for cid in ids],
        "smi": smiles, "scaffold": "", "target": (0.0,), "ori_index": 0,
    }


def _special_rows() -> list[dict]:
    ethanol = _embedded("CCO")
    no_conformer = dict(ethanol, coordinates=[])
    only_hydrogen = {**ethanol, "atoms": ["H", "H"], "coordinates": [np.zeros((2, 3), np.float32)], "smi": "[H][H]"}
    collapsed = dict(ethanol, coordinates=[np.zeros((len(ethanol["atoms"]), 3), np.float32)])
    unmatched = dict(ethanol, smi=BROKEN_SMILES)
    return [no_conformer, only_hydrogen, collapsed, unmatched]


def _write_lmdb(path, records: list[dict], key_of=lambda index: str(index).encode()) -> None:
    env = lmdb.open(str(path), subdir=False, map_size=1 << 28)
    with env.begin(write=True) as txn:
        for index, record in enumerate(records):
            txn.put(key_of(index), pickle.dumps(record))
    env.close()


RECORDS = [_embedded(smiles) for smiles in GOOD] + [_embedded(DUPLICATE_OF, seed=11)] + _special_rows()
COUNTS = {"raw": len(RECORDS), "no_conformer": 1, "too_few_heavy_atoms": 1, "degenerate_coordinates": 1,
          "failed": 1, "built": len(GOOD) + 1}


def key_order(count: int) -> list[bytes]:
    """Keys b"0".."N-1" in LMDB (byte-wise) order: b"10" precedes b"2"."""
    return sorted(str(index).encode() for index in range(count))


@pytest.fixture(scope="module")
def shard(tmp_path_factory):
    path = tmp_path_factory.mktemp("raw") / "train.lmdb"
    _write_lmdb(path, RECORDS)
    return path


def _args(tmp_path, shards, **overrides):
    argv = [
        "--input", *map(str, shards), "--dest-prefix", str(tmp_path / "uni"), "--chunk-size", "7",
        "--workers", "2", "--split-salt", SALT, "--split-fractions", *map(str, FRACTIONS),
        "--scan-range-rows", "9", "--max-failure-fraction", "0.5",
    ]
    for key, value in overrides.items():
        flag = f"--{key.replace('_', '-')}"
        argv = [a for i, a in enumerate(argv) if not (a == flag or (i and argv[i - 1] == flag))]
        argv += [flag] + ([] if value is True else [str(value)])
    return bu.parse_args(argv)


@pytest.fixture(scope="module")
def built(shard, tmp_path_factory):
    root = tmp_path_factory.mktemp("built")
    assert bu.run_build(_args(root, [shard])) == 0
    return root


# --- reader ---------------------------------------------------------------------

def _raw(**changes) -> bytes:
    return pickle.dumps({**_embedded("CCO"), **changes})


def test_decode_record_returns_first_conformer_and_keeps_hydrogens():
    record = ul.decode_record(pickle.dumps(RECORDS[0]))
    assert record.atoms == tuple(RECORDS[0]["atoms"]) and record.num_conformers == CONFORMERS
    assert np.array_equal(record.coordinates, RECORDS[0]["coordinates"][0].astype(np.float64))
    assert record.smiles == GOOD[0] and "H" in record.atoms and len(record.heavy_indices) < len(record.atoms)
    stacked = pickle.dumps({**RECORDS[0], "coordinates": np.stack(RECORDS[0]["coordinates"])})
    assert np.array_equal(ul.decode_record(stacked).coordinates, record.coordinates)


def test_record_without_conformer_decodes_with_no_coordinates():
    record = ul.decode_record(_raw(coordinates=[]))
    assert record.coordinates is None and record.num_conformers == 0


@pytest.mark.parametrize("raw, message", [
    (b"not a pickle", "restricted pickle"),
    (pickle.dumps([1, 2]), "expected a dict"),
    (pickle.dumps({"atoms": ["C"], "coordinates": []}), "lacks"),
    (_raw(atoms=[1, 2, 3]), "element symbols"),
    (_raw(atoms=["C", ""]), "empty element"),
    (_raw(smi=""), "non-empty"),
    (_raw(coordinates=np.zeros((9, 3))), "list of conformers"),
    (_raw(coordinates=[np.zeros((2, 3), np.float32)]), "shape"),
    (_raw(coordinates=[np.full((9, 3), np.nan, np.float32)]), "non-finite"),
    (_raw(coordinates=[[["a"] * 3] * 9]), "numeric"),
])
def test_malformed_records_raise(raw, message):
    with pytest.raises(ValueError, match=message):
        ul.decode_record(raw)


def test_restricted_unpickler_blocks_other_globals():
    class Hostile:
        def __reduce__(self):
            return (print, ("hostile",))

    with pytest.raises(ValueError, match="blocked global"):
        ul.decode_record(pickle.dumps({"atoms": [], "coordinates": [], "smi": "C", "x": Hostile()}))


def test_rows_follow_lmdb_key_order(shard):
    expected = key_order(len(RECORDS))
    starts, count = ul.shard_range_starts(shard, 9)
    assert count == len(RECORDS) and starts == expected[::9]
    assert ul.shard_range_starts(shard, 9, limit=11) == (expected[:11:9], 11)
    rows = list(ul.iter_rows(shard, expected[9], 9))
    assert [key for key, _ in rows] == expected[9:18]
    assert pickle.loads(rows[0][1])["smi"] == RECORDS[int(expected[9])]["smi"]
    assert ul.keys_at_rows(shard, [28, 3, 17]) == {3: expected[3], 17: expected[17], 28: expected[28]}
    with pytest.raises(IndexError):
        ul.keys_at_rows(shard, [len(RECORDS)])
    with pytest.raises(ValueError, match="expected 99 rows"):
        list(ul.iter_rows(shard, expected[9], 99))
    with pytest.raises(FileNotFoundError):
        ul.open_shard(shard.with_name("absent.lmdb"))


# --- filters --------------------------------------------------------------------

def test_classify_row_reasons_in_documented_order():
    def classify(raw, **kwargs):
        return bu.classify_row(ul.decode_record(raw), min_heavy_atoms=kwargs.get("min_heavy_atoms", 1))

    assert classify(pickle.dumps(RECORDS[0])) == (13, bu.KEPT)
    assert classify(_raw(coordinates=[]))[1] == 1
    assert classify(pickle.dumps(_special_rows()[1]))[1] == 2
    assert classify(pickle.dumps(_special_rows()[2]))[1] == 3
    assert classify(pickle.dumps(RECORDS[0]), min_heavy_atoms=50)[1] == 2
    # No conformer wins over too few heavy atoms; a single heavy atom is never "degenerate".
    assert classify(pickle.dumps({**_special_rows()[1], "coordinates": []}))[1] == 1
    methane = {**_embedded("C")}
    assert classify(pickle.dumps(methane)) == (1, bu.KEPT)


# --- scan and plan ----------------------------------------------------------------

def _scan(shards, **overrides):
    options = dict(salt=SALT, fractions=FRACTIONS, molecule_key="smiles", min_heavy_atoms=1, workers=2,
                   range_rows=9, max_records=None)
    options.update(overrides)
    return bu.scan_shards(shards, **options)


def test_scan_is_independent_of_range_size_and_counts_reasons(shard):
    small, large = _scan([shard]), _scan([shard], range_rows=1000)
    for name in ("shard", "key", "heavy", "reason", "molecule", "split"):
        assert np.array_equal(getattr(small, name), getattr(large, name)), name
    assert small.num_records == COUNTS["raw"] and small.shard_entries == [COUNTS["raw"]]
    assert [bytes(key) for key in small.key] == key_order(COUNTS["raw"])
    assert bu.reason_counts(small) == {name: COUNTS[name] for name in bu.REASON_NAMES.values()}
    assert small.shard_digests != large.shard_digests  # the digest is tied to the range size, by design
    assert _scan([shard]).shard_digests == small.shard_digests


def test_content_digest_changes_with_any_value(shard, tmp_path):
    changed = [dict(r) for r in RECORDS]
    changed[5] = dict(changed[5], target=(1.0,))
    path = tmp_path / "changed.lmdb"
    _write_lmdb(path, changed)
    assert _scan([path]).shard_digests != _scan([shard]).shard_digests


def test_max_records_limits_the_scan_to_the_first_rows(shard):
    scan = _scan([shard], max_records=11)
    assert scan.num_records == 11 and scan.shard_entries == [11]
    assert [bytes(key) for key in scan.key] == key_order(COUNTS["raw"])[:11]


def test_split_is_per_molecule_and_not_positional(shard, tmp_path):
    scan = _scan([shard])
    order = key_order(COUNTS["raw"])
    first, second = order.index(b"0"), order.index(str(len(GOOD)).encode())
    assert RECORDS[0]["smi"] == RECORDS[len(GOOD)]["smi"]
    assert scan.split[first] == scan.split[second] and scan.molecule[first] == scan.molecule[second]
    plan = bu.shared.build_plan(scan, chunk_size=7, shuffle_seed=1)
    assert plan.groupby("molecule")["split"].nunique().eq(1).all()
    assert plan["molecule"].nunique() == plan["record"].nunique() - 1  # the duplicate SMILES
    assert set(plan["split"]) == {"train", "val", "test"} and not plan["record"].duplicated().any()
    assert (plan["conformer"] == 0).all()
    sizes = plan.groupby(["split", "chunk"]).size()
    for split in bu.SPLITS:
        assert sizes[split].max() <= 7 and sizes[split].max() - sizes[split].min() <= 1
    # Reversing the stored order moves every row but not the split of a molecule.
    reversed_path = tmp_path / "reversed.lmdb"
    _write_lmdb(reversed_path, RECORDS[::-1])
    back = _scan([reversed_path])
    by_molecule = lambda s: dict(zip(s.molecule.tolist(), s.split.tolist()))  # noqa: E731
    assert by_molecule(scan) == by_molecule(back)
    # One molecule per row when asked: the duplicate SMILES no longer shares its molecule.
    per_row = _scan([shard], molecule_key="row")
    assert per_row.molecule[first] != per_row.molecule[second]


def test_two_shards_continue_the_row_numbering(shard, tmp_path):
    valid = tmp_path / "valid.lmdb"
    _write_lmdb(valid, [RECORDS[3], RECORDS[len(GOOD) + 1]])
    scan = _scan([shard, valid])
    assert scan.shard_entries == [COUNTS["raw"], 2] and scan.num_records == COUNTS["raw"] + 2
    assert scan.shard[:COUNTS["raw"]].max() == 0 and scan.shard[COUNTS["raw"]:].tolist() == [1, 1]
    assert bytes(scan.key[COUNTS["raw"]]) == b"0"
    # A SMILES that occurs in both shards lands in one split.
    order = key_order(COUNTS["raw"])
    assert scan.split[order.index(b"3")] == scan.split[COUNTS["raw"]]
    assert bu.row_of_id(bu.row_id(COUNTS["raw"])) == COUNTS["raw"]
    with pytest.raises(ValueError, match="not a row id"):
        bu.row_of_id("coconut_3")


def test_undecodable_row_aborts_with_shard_and_row(tmp_path):
    path = tmp_path / "bad.lmdb"
    records = list(RECORDS)
    _write_lmdb(path, records)
    env = lmdb.open(str(path), subdir=False, map_size=1 << 28)
    with env.begin(write=True) as txn:
        txn.put(b"12", pickle.dumps({"atoms": ["C"]}))
    env.close()
    row = key_order(len(records)).index(b"12")
    with pytest.raises(ValueError, match=rf"bad.lmdb row {row} \(key b'12'\): record lacks"):
        _scan([path])
    with pytest.raises(ValueError, match="record lacks"):
        bu.run_build(_args(tmp_path, [path]))


# --- conversion ----------------------------------------------------------------

def test_converter_builds_fragment_blocks_without_hydrogen():
    converter = bu.RowConverter()
    sample, reason = converter.convert(7, pickle.dumps(RECORDS[0]))
    assert reason is None and sample.mol_id == "unimol_7" and sample.dataset_type == "unimol"
    heavy = [a for a in RECORDS[0]["atoms"] if a != "H"]
    assert sample.z.numel() == len(heavy) and set(sample.pos_code) == {"sm"}
    assert len(sample.block_symbols) == int(sample.block_idx.max()) + 1 > 1
    assert (sample.entity_idx == 0).all() and sample.block_idx.is_floating_point() is False
    assert sorted(sample.z.tolist()) == sorted({"C": 6, "N": 7, "O": 8}[a] for a in heavy)
    # Positions are the heavy atoms of the first conformer, float32, in fragment order.
    expected = np.sort(RECORDS[0]["coordinates"][0][[a != "H" for a in RECORDS[0]["atoms"]]], axis=0)
    assert np.array_equal(np.sort(sample.pos.numpy(), axis=0), expected) and sample.pos.dtype == torch.float32
    # Radius graph: no self loops, at most 64 neighbours, distances are the edge features.
    row, col = sample.edge_index
    assert (row != col).all() and torch.allclose(
        sample.edge_attr[:, 0], (sample.pos[row] - sample.pos[col]).norm(dim=1))
    assert sample.bond_edge_index.shape == (2, 0)


def test_converter_reports_failures_with_a_reason():
    sample, reason = bu.RowConverter().convert(3, pickle.dumps(_special_rows()[3]))
    assert sample is None and reason.startswith("tokenization error")
    sample, reason = bu.RowConverter().convert(3, b"junk")
    assert sample is None and reason.startswith("record:")


def test_non_partition_of_atoms_is_a_failure():
    record = ul.decode_record(pickle.dumps(RECORDS[0]))
    with pytest.raises(ValueError, match="not a partition"):
        bu.universal_molecule(record, ["CC"], [[0, 0]], "unimol_0")


# --- end to end --------------------------------------------------------------------

def test_build_reconciles_exactly(built):
    manifest = json.loads((built / "uni_build_manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["filter_version"] == bu.FILTER_VERSION
    assert manifest["tokenizer"]["name"] == "PS_300" and len(manifest["tokenizer"]["vocab_sha256"]) == 64
    (shard_record,) = manifest["inputs"]["shards"]
    assert shard_record["rows"] == COUNTS["raw"] and len(shard_record["content_sha256"]) == 64
    assert shard_record["file"] == "train.lmdb" and shard_record["file_sha256"] is None
    assert manifest["parameters"]["conformer"] == "first" and manifest["git_sha"]
    report = manifest["build"]
    assert report["raw_records"] == COUNTS["raw"]
    assert report["rejected_by_reason"] == {name: COUNTS[name] for name in bu.REASON_NAMES.values()}
    assert report["failed"] == COUNTS["failed"] and report["built"] == COUNTS["built"]
    assert report["raw_records"] == report["rejected"] + report["failed"] + report["built"]
    assert report["chunks_built"] == report["chunks_planned"] > 3
    assert sum(split["built"] for split in report["per_split"].values()) == COUNTS["built"]


def test_rejected_rows_and_failures_are_recorded_with_ids_and_reasons(built):
    failures = pd.read_csv(built / "uni_failures.csv")
    rejected = pd.read_csv(built / "uni_rejected.csv")
    plan = pd.read_csv(built / "uni_plan.csv.gz")
    assert len(failures) == COUNTS["failed"] and failures["reason"].str.startswith("tokenization error").all()
    assert (failures["id"] == "unimol_" + failures["record"].astype(str)).all()
    assert set(failures["record"]) <= set(plan["record"])
    assert sorted(rejected["reason"]) == sorted(bu.REASON_NAMES.values())
    order = key_order(COUNTS["raw"])
    expected_rows = {order.index(str(len(RECORDS) - 4 + k).encode()): name
                     for k, name in enumerate(("no_conformer", "too_few_heavy_atoms", "degenerate_coordinates"))}
    assert dict(zip(rejected["record"], rejected["reason"])) == expected_rows


def test_hash_files_records_the_file_digest(shard, tmp_path):
    assert bu.run_build(_args(tmp_path, [shard], hash_files=True)) == 0
    manifest = json.loads((tmp_path / "uni_build_manifest.json").read_text())
    assert manifest["inputs"]["shards"][0]["file_sha256"] == bu._sha256(shard)


def test_chunks_hold_the_rows_named_by_their_ids(built):
    order = key_order(COUNTS["raw"])
    plan = pd.read_csv(built / "uni_plan.csv.gz").set_index("record")
    seen = 0
    for split in bu.SPLITS:
        for chunk_dir in sorted(built.glob(f"uni_{split}_chunk_*")):
            data, slices = torch.load(next((chunk_dir / "processed").glob("*.pt")), weights_only=False)
            for index, mol_id in enumerate(data.mol_id):
                row = bu.row_of_id(mol_id)
                assert plan.loc[row, "split"] == split
                atoms = RECORDS[int(order[row])]["atoms"]
                assert slices["z"][index + 1] - slices["z"][index] == sum(a != "H" for a in atoms)
                seen += 1
    assert seen == COUNTS["built"]


def test_chunks_load_through_the_training_config_path(built, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from core.train_pretrain import load_universal_dataset

    monkeypatch.setenv("MIND_INDEX_MAP_CACHE_DIR", str(tmp_path / "maps"))
    config = SimpleNamespace(
        multi_domain={"enabled": True, "max_cache_chunks": 2, "datasets": {"unimol": {
            "enabled": True,
            "splits": {split: {"chunk_dir": str(built / f"uni_{split}"), "chunk_range": None}
                       for split in bu.SPLITS},
        }}},
        pretraining_tasks=[], use_improved_sampler=True,
    )
    dataset = load_universal_dataset(config, "UNIMOL", "")
    assert len(dataset) == COUNTS["built"] and dataset.metadata_loaded
    sample = dataset[0]
    assert sample.dataset_type == "unimol" and sample.mol_id.startswith("unimol_")
    assert sample.pos.shape == (sample.z.numel(), 3) and int(sample.z.max()) < 120


def test_a_complete_prefix_is_only_verified_never_rebuilt(built, shard, tmp_path):
    other = tmp_path / "different.lmdb"
    _write_lmdb(other, RECORDS[:2])
    for args in (_args(built, [shard]), _args(built, [shard], chunk_size=9), _args(built, [other])):
        with pytest.raises(ValueError, match="complete build; check it with --verify-only"):
            bu.run_build(args)
    assert bu.main(["--verify-only", "--dest-prefix", str(built / "uni")]) == 0


def _copy_build(built, tmp_path):
    target = tmp_path / "copy"
    shutil.copytree(built, target)
    return target


def test_missing_chunk_fails_the_completeness_check(built, tmp_path):
    target = _copy_build(built, tmp_path)
    shutil.rmtree(chunk_directory(target / "uni", "train", 0))
    with pytest.raises(bu.BuildVerificationError, match="chunk directory missing") as raised:
        bu.verify_build(target / "uni")
    assert "UniMol build" in str(raised.value)
    assert bu.main(["--verify-only", "--dest-prefix", str(built / "uni")]) == 0


def test_unplanned_chunk_directory_fails(built, tmp_path):
    target = _copy_build(built, tmp_path)
    (target / "uni_train_chunk_999.partial").mkdir()
    with pytest.raises(bu.BuildVerificationError, match="unplanned or unfinished"):
        bu.verify_build(target / "uni")


def test_dropped_row_breaks_the_books(built, tmp_path):
    target = _copy_build(built, tmp_path)
    sidecar = next((chunk_directory(target / "uni", "val", 0) / "processed").glob("*_metadata.json"))
    metadata = json.loads(sidecar.read_text())
    metadata["samples"].pop()
    metadata["num_samples"] -= 1
    sidecar.write_text(json.dumps(metadata))
    with pytest.raises(bu.BuildVerificationError, match="do not equal the .* planned records"):
        bu.verify_build(target / "uni")


def test_altered_counts_break_the_books(built, tmp_path):
    target = _copy_build(built, tmp_path)
    path = target / "uni_build_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["counts"]["raw_records"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(bu.BuildVerificationError, match="raw"):
        bu.verify_build(target / "uni")
    manifest["counts"]["raw_records"] -= 1
    manifest["counts"]["rejected_by_reason"]["no_conformer"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(bu.BuildVerificationError, match="no_conformer differs"):
        bu.verify_build(target / "uni")


def test_interrupted_build_resumes_without_rewriting_chunks(built, shard, tmp_path):
    target = _copy_build(built, tmp_path)
    path = target / "uni_build_manifest.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps(dict(manifest, status="started")))
    victim = chunk_directory(target / "uni", "test", 0)
    shutil.rmtree(victim)
    kept = chunk_directory(target / "uni", "train", 0) / "processed"
    stamp = {p.name: p.stat().st_mtime_ns for p in kept.iterdir()}
    assert bu.run_build(_args(target, [shard])) == 0
    assert victim.exists() and stamp == {p.name: p.stat().st_mtime_ns for p in kept.iterdir()}
    assert json.loads(path.read_text())["build"]["built"] == COUNTS["built"]


def test_resume_refuses_a_different_plan_and_changed_input(built, shard, tmp_path):
    target = _copy_build(built, tmp_path)
    path = target / "uni_build_manifest.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), status="started")))
    with pytest.raises(ValueError, match="differs"):
        bu.run_build(_args(target, [shard], shuffle_seed=43))
    changed = [dict(r) for r in RECORDS]
    changed[5] = dict(changed[5], target=(1.0,))
    other = tmp_path / "other.lmdb"
    _write_lmdb(other, changed)
    with pytest.raises(ValueError, match="different build"):
        bu.run_build(_args(target, [other]))


def _restart(target, victim=("test", 0)):
    """Mark a copied build as interrupted and remove one chunk."""
    path = target / "uni_build_manifest.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), status="started")))
    shutil.rmtree(chunk_directory(target / "uni", *victim))


def test_resume_records_every_writing_revision_and_refuses_other_conversion_code(built, shard, tmp_path, monkeypatch):
    target = _copy_build(built, tmp_path)
    _restart(target)
    monkeypatch.setattr(bu, "_git_sha", lambda: "b" * 40)
    assert bu.run_build(_args(target, [shard])) == 0
    manifest = json.loads((target / "uni_build_manifest.json").read_text())
    assert "b" * 40 in manifest["build"]["chunk_git_shas"] and len(manifest["build"]["chunk_git_shas"]) == 2
    assert manifest["code"]["files"] and "data_loading/build_unimol.py" in manifest["code"]["files"]
    assert {"lmdb", "torch_cluster", "rdkit"} <= set(manifest["versions"])
    _restart(target)
    real = bu.code_identity()
    monkeypatch.setattr(bu, "code_identity", lambda: dict(real, sha256="0" * 64))
    with pytest.raises(ValueError, match=r"different build \(differs in \['code'\]\)"):
        bu.run_build(_args(target, [shard]))


def test_resume_refuses_a_chunk_written_by_another_build(built, shard, tmp_path):
    target = _copy_build(built, tmp_path)
    _restart(target)
    sidecar = next((chunk_directory(target / "uni", "train", 0) / "processed").glob("*_metadata.json"))
    metadata = json.loads(sidecar.read_text())
    metadata["unimol_build"]["code_sha256"] = "0" * 64
    sidecar.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=r"uni_train_chunk_000: written with different \['code_sha256'\]"):
        bu.run_build(_args(target, [shard]))
    assert not chunk_directory(target / "uni", "test", 0).exists()


def _verify_fails(target, message):
    with pytest.raises(bu.BuildVerificationError, match=message):
        bu.verify_build(target / "uni")


def test_verification_checks_every_chunk_payload_and_identity(built, tmp_path):
    target = _copy_build(built, tmp_path)
    processed = chunk_directory(target / "uni", "val", 0) / "processed"
    pt = next(processed.glob("*.pt"))
    original = pt.read_bytes()
    pt.write_bytes(b"\x00" * 16 + original[16:])
    _verify_fails(target, "content differs from the digest")
    pt.write_bytes(original)
    sidecar = next(processed.glob("*_metadata.json"))
    metadata = json.loads(sidecar.read_text())
    sidecar.write_text(json.dumps({**metadata, "pt_sha256": None}))
    _verify_fails(target, "records no payload digest")
    changed = json.loads(json.dumps(metadata))
    changed["unimol_build"]["plan_sha256"] = "0" * 64
    sidecar.write_text(json.dumps(changed))
    _verify_fails(target, r"build provenance differs from the manifest on \['plan_sha256'\]")
    changed = json.loads(json.dumps(metadata))
    changed["failures"] = changed["failures"] + changed["failures"][:1] if changed["failures"] else changed["failures"]
    changed["samples"] = changed["samples"] + changed["samples"][:1]
    changed["num_samples"] = len(changed["samples"])
    sidecar.write_text(json.dumps(changed))
    _verify_fails(target, "listed twice")
    sidecar.write_text(json.dumps(metadata))
    assert bu.verify_build(target / "uni")["built"] == COUNTS["built"]


def test_verification_checks_the_plan_hash_positions_and_exact_row_coverage(built, tmp_path):
    target = _copy_build(built, tmp_path)
    plan_path, manifest_path = target / "uni_plan.csv.gz", target / "uni_build_manifest.json"
    plan = pd.read_csv(plan_path, dtype={"molecule": str})
    plan.assign(position=0).to_csv(plan_path, index=False, compression="gzip")
    _verify_fails(target, "plan file hash differs")
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, "plan_sha256": bu._sha256(plan_path)}))
    _verify_fails(target, "plan positions are not 0..n-1")
    rejected_path = target / "uni_rejected.csv"
    rejected = pd.read_csv(rejected_path)
    for edit, message in ((lambda r: r.assign(record=r["record"].where(r.index != 0, 10 ** 9)), "1 outside that range"),
                          (lambda r: r.assign(record=[r["record"].iloc[0]] * len(r)), "listed more than once")):
        edit(rejected).to_csv(rejected_path, index=False)
        with pytest.raises(bu.BuildVerificationError, match=message):
            bu.verify_build(target / "uni")


def _built_sample(built):
    from torch_geometric.data import InMemoryDataset

    dataset = InMemoryDataset()
    dataset.data, dataset.slices = torch.load(
        next((chunk_directory(built / "uni", "train", 0) / "processed").glob("*.pt")), weights_only=False)
    return dataset[0]


def test_one_writer_per_prefix(built, shard, tmp_path):
    target = _copy_build(built, tmp_path)
    holder = bu.shared.lock_prefix(target / "uni")
    try:
        with pytest.raises(bu.shared.PrefixLockedError, match="one writer per destination prefix"):
            bu.run_build(_args(target, [shard]))
        with pytest.raises(bu.shared.PrefixLockedError):
            bu.main(["--verify-only", "--dest-prefix", str(target / "uni")])
    finally:
        holder.close()
    stale = chunk_directory(target / "uni", "train", 0).with_name("uni_train_chunk_000.partial-interrupted")
    (stale / "processed").mkdir(parents=True)
    _restart(target)
    assert bu.run_build(_args(target, [shard])) == 0  # under the lock, an interrupted writer's staging is removed
    assert not stale.exists()


def test_a_writer_never_touches_the_staging_of_another(built, tmp_path):
    chunk_dir = chunk_directory(tmp_path / "uni", "train", 0)
    active = chunk_dir.with_name(chunk_dir.name + ".partial-active")
    (active / "processed").mkdir(parents=True)
    (active / "processed" / "marker").write_text("in use")
    bu.shared.write_stored_edge_chunk([_built_sample(built)], chunk_dir, record_ids=[0], extra_metadata={})
    assert (active / "processed" / "marker").read_text() == "in use"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["uni_train_chunk_000", "uni_train_chunk_000.partial-active"]
    metadata = json.loads(next((chunk_dir / "processed").glob("*_metadata.json")).read_text())
    assert metadata["pt_sha256"] == bu._sha256(next((chunk_dir / "processed").glob("*.pt")))


def test_verification_without_a_lock_file_writes_nothing(built, tmp_path):
    target = _copy_build(built, tmp_path)
    for lock in target.glob("*.lock"):
        lock.unlink()
    assert bu.main(["--verify-only", "--dest-prefix", str(target / "uni")]) == 0
    assert not list(target.glob("*.lock"))


def test_existing_chunk_is_never_overwritten(built):
    chunk_dir = chunk_directory(built / "uni", "train", 0)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        bu.shared.write_stored_edge_chunk([object()], chunk_dir, record_ids=[0], extra_metadata={})


def test_failure_fraction_aborts_the_build(shard, tmp_path):
    with pytest.raises(RuntimeError, match="failed conversion"):
        bu.run_build(_args(tmp_path, [shard], max_failure_fraction=0.0))


def test_a_row_changed_between_scan_and_conversion_aborts_the_build(shard, tmp_path, monkeypatch):
    source = tmp_path / "src.lmdb"
    shutil.copy(shard, source)
    real_scan = bu.scan_shards

    def scan_then_edit(*args, **kwargs):
        result = real_scan(*args, **kwargs)
        env = lmdb.open(str(source), subdir=False, map_size=1 << 28)
        with env.begin(write=True) as txn:
            record = pickle.loads(txn.get(b"0"))
            record["coordinates"] = [coords + 0.5 for coords in record["coordinates"]]
            txn.put(b"0", pickle.dumps(record))
        env.close()
        return result

    monkeypatch.setattr(bu, "scan_shards", scan_then_edit)
    with pytest.raises(RuntimeError, match="changed between the scan and the conversion"):
        bu.run_build(_args(tmp_path, [source]))


def test_two_shard_build_reconciles(shard, tmp_path):
    valid = tmp_path / "valid.lmdb"
    _write_lmdb(valid, [RECORDS[3], RECORDS[len(GOOD) + 1]])
    assert bu.run_build(_args(tmp_path, [shard, valid])) == 0
    manifest = json.loads((tmp_path / "uni_build_manifest.json").read_text())
    assert [s["rows"] for s in manifest["inputs"]["shards"]] == [COUNTS["raw"], 2]
    report = manifest["build"]
    assert report["raw_records"] == COUNTS["raw"] + 2 == report["rejected"] + report["failed"] + report["built"]
    assert report["built"] == COUNTS["built"] + 1
    assert report["rejected_by_reason"]["no_conformer"] == 2


def test_probe_build_uses_the_first_rows_only(shard, tmp_path):
    assert bu.run_build(_args(tmp_path, [shard], max_records=20)) == 0
    manifest = json.loads((tmp_path / "uni_build_manifest.json").read_text())
    assert manifest["build"]["raw_records"] == 20 and manifest["parameters"]["max_records"] == 20


def test_cli_validation(shard, tmp_path):
    with pytest.raises(SystemExit):
        bu.parse_args(["--dest-prefix", str(tmp_path / "x")])
    with pytest.raises(SystemExit):
        bu.parse_args(["--input", str(shard), str(shard), "--dest-prefix", str(tmp_path / "x")])
    with pytest.raises(SystemExit):
        bu.parse_args(["--input", str(tmp_path / "absent.lmdb"), "--dest-prefix", str(tmp_path / "x")])
    with pytest.raises(SystemExit):
        bu.parse_args(["--input", str(shard), "--dest-prefix", str(tmp_path / "x"), "--split-fractions", "1", "1", "1"])


# --- comparison with stored chunks -------------------------------------------------

def _chunk_dirs(built, count=2):
    return sorted(built.glob("uni_train_chunk_*"))[:count]


def test_rebuilt_molecules_equal_the_built_chunks(built, shard, tmp_path):
    report_path = tmp_path / "report.json"
    code = cmp.main(["--input", str(shard), "--chunk-dir", *map(str, _chunk_dirs(built)),
                     "--num-molecules", "5", "--report", str(report_path)])
    report = json.loads(report_path.read_text())
    assert code == 0 and report["compared"] == 10 and report["identical"] == 10 and report["notes"] == []
    with pytest.raises(SystemExit):
        cmp.parse_args(["--input", str(shard), "--chunk-dir", str(built), "--report", str(report_path)])


def _tamper(built, tmp_path, edit):
    target = tmp_path / "tampered"
    shutil.copytree(built, target)
    chunk_dir = sorted(target.glob("uni_train_chunk_*"))[0]
    pt_path = next((chunk_dir / "processed").glob("*.pt"))
    data, slices = torch.load(pt_path, weights_only=False)
    edit(data, slices)
    torch.save((data, slices), pt_path)
    return chunk_dir


def test_comparison_reports_exact_differences(built, shard, tmp_path):
    def edit(data, slices):
        data.pos[1, 2] += 1e-3                       # sample 0, one coordinate
        data.z[int(slices["z"][1])] += 1             # sample 1, one atom type
        data.block_symbols[2] = ["XX"]               # sample 2, its fragment symbols

    chunk_dir = _tamper(built, tmp_path, edit)
    report = cmp.compare_chunks([shard], [chunk_dir], 4)
    assert (report["compared"], report["identical"], report["different"]) == (4, 1, 3)
    assert set(report["by_field"]) == {"pos", "z", "block_symbols"}
    pos = report["by_field"]["pos"]
    assert pos["molecules"] == 1 and pos["kinds"] == ["values"] and 0 < pos["max_abs_diff"] < 2e-3
    first = report["molecules"][0]["differences"][0]
    assert first["field"] == "pos" and first["differing"] == 1 and first["first_flat_index"] == 5
    assert report["by_field"]["z"]["max_abs_diff"] == 1.0
    assert cmp.main(["--input", str(shard), "--chunk-dir", str(chunk_dir), "--num-molecules", "4"]) == 1


def test_comparison_flags_schema_differences_but_accepts_a_missing_empty_bond_field(built, shard, tmp_path):
    def drop_bonds(data, slices):
        del data["bond_edge_index"]
        del slices["bond_edge_index"]

    chunk_dir = _tamper(built, tmp_path, drop_bonds)
    report = cmp.compare_chunks([shard], [chunk_dir], 3)
    assert report["identical"] == 3 and report["notes"] == ["bond_edge_index: empty in the rebuild, absent in the chunk"]

    def drop_edges(data, slices):
        del data["edge_attr"]
        del slices["edge_attr"]

    report = cmp.compare_chunks([shard], [_tamper(built, tmp_path / "again", drop_edges)], 3)
    assert report["different"] == 3 and report["by_field"]["edge_attr"]["kinds"] == ["only_in_rebuild"]


def test_comparison_reports_rows_that_no_longer_rebuild(built, shard, tmp_path):
    other = tmp_path / "other.lmdb"
    changed = list(RECORDS)
    order = key_order(len(RECORDS))
    chunk_dir = _chunk_dirs(built)[0]
    data, _ = torch.load(next((chunk_dir / "processed").glob("*.pt")), weights_only=False)
    victim = bu.row_of_id(data.mol_id[0])
    changed[int(order[victim])] = dict(RECORDS[int(order[victim])], smi=BROKEN_SMILES)
    _write_lmdb(other, changed)
    report = cmp.compare_chunks([other], [chunk_dir], 3)
    assert report["rebuild_failed"] == 1 and report["molecules"][0]["status"] == "rebuild_failed"
    assert report["molecules"][0]["reason"].startswith("tokenization error")


def test_comparison_rejects_ids_outside_the_shards(built, shard, tmp_path):
    target = tmp_path / "short"
    _write_lmdb(target, RECORDS[:3])
    with pytest.raises(IndexError, match="beyond"):
        cmp.compare_chunks([target], _chunk_dirs(built, 1), 50)
