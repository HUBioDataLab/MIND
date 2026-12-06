"""verify-data: inventory resolution, completeness findings and the expected-spec round trip.

Synthetic chunk directories (metadata sidecars with placeholder payload files) cover the findings;
one test runs against a real tiny COCONUT build (real builder manifest, plan and chunk files) to
cover builder verification, payload counting and hashing.
"""

import copy
import json
import shutil

import pytest
import yaml

from data_loading import verify_data as vd
from data_loading.pt_schema import build_edge_free_schema

from test_build_coconut import built, synthetic_sdf  # noqa: F401  (module-scoped fixtures)

SPLIT_COUNTS = {"train": [4, 3, 2], "val": [3], "test": [2]}
LEGACY_CHUNKS = [5, 4, 3, 2]


def _id(split, chunk, index):
    return f"{split[:2].upper()}{chunk}X{index:03d}"


def make_chunk(root, prefix, number, ids, *, split=None, domain="protein", schema=True,
               failures=0, num_atoms=10, declared_split="same", split_group=None, planned=None):
    name = f"{prefix}_chunk_{number:03d}" if number is not None else prefix
    processed = root / name / "processed"
    processed.mkdir(parents=True)
    stem = f"{name}_edgefree_v1"
    (processed / f"{stem}.pt").write_bytes(b"x" * (100 + len(ids)))
    samples = [
        {"idx": index, "num_atoms": num_atoms + index, "num_edges": 3 * index, "bucket": 0,
         **({"mol_id": mol_id} if mol_id is not None else {})}
        for index, mol_id in enumerate(ids)
    ]
    metadata = {
        "chunk_file": f"{stem}.pt", "num_samples": len(samples), "dataset_type": "pdb",
        "total_atoms": sum(s["num_atoms"] for s in samples), "total_edges": sum(s["num_edges"] for s in samples),
        "samples": samples,
    }
    if split is not None and declared_split == "same":
        metadata["split"] = split
    elif declared_split not in (None, "same"):
        metadata["split"] = declared_split
    if failures or planned is not None:
        metadata["failures"] = [{"id": f"FAIL{number}_{i}", "reason": "x"} for i in range(failures)]
        metadata["planned_ids"] = planned if planned is not None else len(samples) + failures
    if schema:
        source = {"split_group": split_group} if split_group else {}
        metadata["mind_pt_schema"] = build_edge_free_schema(
            domain, ["CA", "N"], 4 if domain == "protein" else None, source)
    (processed / f"{stem}_metadata.json").write_text(json.dumps(metadata))


def write_plan(root, name, members):
    lines = ["id,split,chunk,position"]
    for (split, chunk), ids in sorted(members.items()):
        lines += [f"{mol_id},{split},{chunk},{i}" for i, mol_id in enumerate(ids)]
    (root / f"{name}_plan.csv").write_text("\n".join(lines) + "\n")


@pytest.fixture
def data(tmp_path):
    """Protein-like edge-free build with a plan file, plus a legacy UniMol-like prefix without ids."""
    root = tmp_path / "data"
    root.mkdir()
    members = {}
    for split, sizes in SPLIT_COUNTS.items():
        for chunk, size in enumerate(sizes):
            ids = [_id(split, chunk, i) for i in range(size)]
            members[(split, chunk)] = ids
            make_chunk(root, f"prot_{split}", chunk, ids, split=split)
    write_plan(root, "prot", members)
    for chunk, size in enumerate(LEGACY_CHUNKS):
        make_chunk(root, "legacy", chunk, [None] * size, schema=False)
    return root


def config_for(root, **overrides):
    datasets = {
        "pdb": {"enabled": True, "max_graph_atoms": 12, "splits": {
            "train": {"chunk_dir": str(root / "prot_train"), "chunk_range": None},
            "val": {"chunk_dir": str(root / "prot_val"), "chunk_range": None},
            "test": {"chunk_dir": str(root / "prot_test"), "chunk_range": [0, 0]},
        }},
        "unimol": {"enabled": True, "splits": {
            "train": {"chunk_dir": str(root / "legacy"), "chunk_range": [0, 1]},
            "val": {"chunk_dir": str(root / "legacy"), "chunk_range": [2, 2]},
            "test": {"chunk_dir": str(root / "legacy"), "chunk_range": [3, 3]},
        }},
    }
    config = {"seed": 7, "max_epochs": 12, "multi_domain": {"enabled": True, "datasets": datasets}}
    config.update(overrides)
    return config


def codes(findings):
    return [finding.code for finding in findings]


def collect(config, **kwargs):
    findings = vd.Findings()
    actual = vd.collect(config, workers=1, findings=findings, **kwargs)
    return actual, findings


def write_config(path, config):
    path.write_text(yaml.safe_dump(config))
    return str(path)


# --- a complete inventory ---------------------------------------------------------------------

def test_complete_inventory_has_no_findings_and_exact_counts(data):
    actual, findings = collect(config_for(data))
    assert list(findings) == []
    train = actual["domains"]["pdb"]["train"]
    assert (train["chunks"], train["chunks_on_disk"], train["graphs"]) == (3, 3, 9)
    assert train["ids"] == "unique" and train["build_record"] == "plan"
    assert train["layout"] == "edge_free_fixed_slot_v1/protein"
    assert train["graphs_above_limit"] == sum(
        1 for size in SPLIT_COUNTS["train"] for i in range(size) if 10 + i > 12)
    # chunk_range [0, 0] selects one of the two test chunks only when there are two; here there is one.
    assert actual["domains"]["pdb"]["test"]["chunks"] == 1
    legacy = actual["domains"]["unimol"]
    assert [legacy[s]["chunks"] for s in ("train", "val", "test")] == [2, 1, 1]
    assert [legacy[s]["graphs"] for s in ("train", "val", "test")] == [9, 3, 2]
    assert legacy["train"]["ids"] == "unavailable" and legacy["train"]["build_record"] == "none"
    assert legacy["train"]["layout"] == "stored_edge"
    plan = actual["builds"]["prot"]
    assert plan["reported"]["train"] == {"chunks": 3, "planned": 9}
    assert plan["recomputed"]["train"] == {"chunks": 3, "built": 9, "failed": 0, "planned": 9}


def test_failed_graphs_are_counted_and_close_the_plan_books(data):
    shutil.rmtree(data / "prot_val_chunk_000")
    ids = [_id("val", 0, i) for i in range(3)]
    make_chunk(data, "prot_val", 0, ids[:2], split="val", failures=1, planned=3)
    write_plan(data, "prot", {(s, c): [_id(s, c, i) for i in range(n)] for s, sizes in SPLIT_COUNTS.items()
                              for c, n in enumerate(sizes)} | {("val", 0): ids[:2] + ["FAIL0_0"]})
    actual, findings = collect(config_for(data))
    assert list(findings) == []
    assert actual["domains"]["pdb"]["val"]["failed_graphs"] == 1
    assert actual["builds"]["prot"]["recomputed"]["val"] == {"chunks": 1, "built": 2, "failed": 1, "planned": 3}


# --- findings ----------------------------------------------------------------------------------

def test_missing_middle_chunk_is_a_gap_and_a_count_difference(data, tmp_path):
    expected = vd.collect(config_for(data), workers=1)
    shutil.rmtree(data / "prot_train_chunk_001")
    actual, findings = collect(config_for(data))
    assert "chunk_gap" in codes(findings)
    assert "incomplete_build" in codes(findings) or "count_disagreement" in codes(findings)
    vd.compare(actual, expected, findings)
    assert "chunk_missing" in codes(findings) and "mismatch" in codes(findings)


def test_missing_last_chunk_is_found_by_the_expected_spec(data):
    expected = vd.collect(config_for(data), workers=1)
    shutil.rmtree(data / "prot_train_chunk_002")
    actual, findings = collect(config_for(data))
    vd.compare(actual, expected, findings)
    scopes = [f.scope for f in findings if f.code == "chunk_missing"]
    assert scopes == ["pdb/train/prot_train_chunk_002"]
    assert any(f.code == "mismatch" and f.message.startswith("chunks:") for f in findings)
    assert any(f.code == "count_disagreement" for f in findings)  # the plan still lists the chunk


def test_wrong_graph_count_in_one_chunk(data):
    expected = vd.collect(config_for(data), workers=1)
    sidecar = next((data / "prot_train_chunk_000" / "processed").glob("*_metadata.json"))
    metadata = json.loads(sidecar.read_text())
    metadata["samples"].pop()
    metadata["num_samples"] -= 1
    metadata["total_atoms"] = sum(s["num_atoms"] for s in metadata["samples"])
    metadata["total_edges"] = sum(s["num_edges"] for s in metadata["samples"])
    sidecar.write_text(json.dumps(metadata))
    actual, findings = collect(config_for(data))
    vd.compare(actual, expected, findings)
    messages = [f.message for f in findings]
    assert any(m.startswith("graphs: expected 9, found 8") for m in messages)
    assert any(f.code == "chunk_mismatch" and f.scope.endswith("prot_train_chunk_000") for f in findings)
    assert any(f.code == "count_disagreement" for f in findings)  # plan lists the dropped id


def test_inconsistent_metadata_totals_are_findings(data):
    sidecar = next((data / "prot_train_chunk_000" / "processed").glob("*_metadata.json"))
    metadata = json.loads(sidecar.read_text())
    metadata["num_samples"] += 1
    metadata["total_atoms"] += 5
    sidecar.write_text(json.dumps(metadata))
    _, findings = collect(config_for(data))
    assert codes(findings).count("metadata_mismatch") == 2


def test_split_overlap_by_graph_id(data):
    shutil.rmtree(data / "prot_val_chunk_000")
    make_chunk(data, "prot_val", 0, [_id("train", 0, 0), "VA0X001", "VA0X002"], split="val")
    _, findings = collect(config_for(data))
    overlap = [f for f in findings if f.code == "split_overlap"]
    assert len(overlap) == 1 and "train and val" in overlap[0].message and _id("train", 0, 0) in overlap[0].message


def test_split_overlap_by_pdb_entry_group(data):
    for split, ids in (("train", ["1abc_A", "2xyz_A"]), ("val", ["1abc_B"])):
        shutil.rmtree(data / f"prot_{split}_chunk_000")
        make_chunk(data, f"prot_{split}", 0, ids, split=split, split_group="pdb-entry")
    _, findings = collect(config_for(data))
    assert any(f.code == "split_overlap" and "split group" in f.message and "1abc" in f.message for f in findings)
    assert not any(f.code == "split_overlap" and "graph id" in f.message for f in findings)


def test_overlapping_chunk_ranges_and_declared_split(data):
    config = config_for(data)
    config["multi_domain"]["datasets"]["unimol"]["splits"]["val"]["chunk_range"] = [1, 2]
    _, findings = collect(config)
    assert any(f.code == "split_overlap" and f.scope == "unimol" and "legacy_chunk_001" in f.message for f in findings)

    shutil.rmtree(data / "prot_test_chunk_000")
    make_chunk(data, "prot_test", 0, ["TE0X000", "TE0X001"], declared_split="val")
    _, findings = collect(config_for(data))
    assert any(f.code == "split_overlap" and "declares split 'val'" in f.message for f in findings)


def test_duplicate_ids_inside_a_split(data):
    shutil.rmtree(data / "prot_train_chunk_001")
    make_chunk(data, "prot_train", 1, [_id("train", 0, 0), "TR1X001", "TR1X002"], split="train")
    _, findings = collect(config_for(data))
    assert "duplicate_ids" in codes(findings)


def test_unfinished_build_directory(data):
    (data / "prot_train_chunk_003.partial" / "processed").mkdir(parents=True)
    _, findings = collect(config_for(data))
    assert any(f.code == "incomplete_build" and "chunk_003.partial" in f.message for f in findings)


def test_a_staging_directory_with_a_random_suffix_is_unfinished_and_not_a_chunk(data):
    shutil.copytree(data / "prot_train_chunk_000", data / "prot_train_chunk_000.partial-k3x9")
    actual, findings = collect(config_for(data))
    assert any(f.code == "incomplete_build" and "chunk_000.partial-k3x9" in f.message for f in findings)
    assert not any(f.code in ("duplicate_ids", "chunk_gap", "split_overlap") for f in findings)
    chunks = sorted(p.name for p in vd.resolve_targets(config_for(data), vd.Findings())[0].selected)
    assert all("partial" not in name for name in chunks)


def test_a_staging_directory_given_directly_is_refused_by_training_and_shown_by_verify_data(data):
    from core.train_pretrain import _discover_chunk_files

    staging = data / "prot_train_chunk_000.partial-k3x9"
    shutil.copytree(data / "prot_train_chunk_000", staging)
    with pytest.raises(ValueError, match="staging directory"):
        _discover_chunk_files("pdb", str(staging), None)
    with pytest.raises(ValueError, match="staging directory"):
        _discover_chunk_files("pdb", str(data / "prot_train_chunk_001.partial"), None)
    config = config_for(data)
    config["multi_domain"]["datasets"]["pdb"]["splits"]["train"]["chunk_dir"] = str(staging)
    _, findings = collect(config)
    assert any(f.code == "incomplete_build" and "staging directory" in f.message for f in findings)


def test_training_discovery_drops_both_staging_forms(data, capsys):
    from core.train_pretrain import _discover_chunk_files

    shutil.copytree(data / "prot_train_chunk_000", data / "prot_train_chunk_000.partial-k3x9")
    shutil.copytree(data / "prot_train_chunk_000", data / "prot_train_chunk_001.partial")
    files = _discover_chunk_files("pdb", str(data / "prot_train"), None)
    assert len(files) == len(SPLIT_COUNTS["train"])
    assert all("partial" not in path for path in files)
    assert "unfinished chunk director" in capsys.readouterr().out


def test_plan_disagreeing_with_chunk_metadata(data):
    lines = (data / "prot_plan.csv").read_text().splitlines()
    (data / "prot_plan.csv").write_text("\n".join(lines + ["EXTRA,train,2,99"]) + "\n")
    _, findings = collect(config_for(data))
    messages = [f.message for f in findings if f.code == "count_disagreement"]
    assert any("plan gives planned=10" in m and "gives 9" in m for m in messages)
    assert any("plan lists 3 ids" in m for m in messages)


def test_unresolved_prefix_and_missing_data_file(data, tmp_path):
    config = config_for(data)
    config["multi_domain"]["datasets"]["pdb"]["splits"]["val"]["chunk_dir"] = str(tmp_path / "nowhere" / "prot_val")
    _, findings = collect(config)
    unresolved = [f for f in findings if f.code == "unresolved_prefix"]
    assert [f.scope for f in unresolved] == ["pdb/val"]

    (next((data / "prot_train_chunk_000" / "processed").glob("*.pt"))).unlink()
    _, findings = collect(config_for(data))
    assert any(f.code == "incomplete_build" and "no processed data file" in f.message for f in findings)


def test_schema_mismatch_and_invalid_schema(data):
    shutil.rmtree(data / "prot_train_chunk_002")
    make_chunk(data, "prot_train", 2, ["TR2X000", "TR2X001"], split="train", schema=False)
    _, findings = collect(config_for(data))
    assert any(f.code == "schema_mismatch" and "mixed chunk layouts" in f.message for f in findings)

    sidecar = next((data / "prot_train_chunk_000" / "processed").glob("*_metadata.json"))
    metadata = json.loads(sidecar.read_text())
    metadata["mind_pt_schema"]["version"] = 99
    sidecar.write_text(json.dumps(metadata))
    _, findings = collect(config_for(data))
    assert "schema_invalid" in codes(findings)


def test_oversized_graph_counts_follow_the_config_limit(data):
    config = config_for(data)
    config["multi_domain"]["datasets"]["pdb"]["max_graph_atoms"] = 10
    actual, _ = collect(config)
    assert actual["domains"]["pdb"]["train"]["graphs_above_limit"] == 9 - 3  # every graph with index > 0


# --- expected spec -----------------------------------------------------------------------------

def run_main(tmp_path, config, *extra):
    return vd.main(["--config-yaml-path", write_config(tmp_path / "cfg.yaml", config), "--workers", "1", *map(str, extra)])


def test_write_expected_round_trip_and_report_binding(data, tmp_path, capsys):
    config = config_for(data)
    spec = tmp_path / "out" / "expected.yaml"
    assert run_main(tmp_path, config, "--write-expected", spec) == 0
    assert "mode=write-expected" in capsys.readouterr().out
    recorded = yaml.safe_load(spec.read_text())
    assert recorded["format_version"] == 1 and recorded["domains"]["pdb"]["train"]["graphs"] == 9
    assert "payload_sha256" not in recorded["domains"]["pdb"]["train"]

    report = tmp_path / "out" / "report.json"
    assert run_main(tmp_path, config, "--expected", spec, "--report", report, "--epochs", 5, "--seed", 11) == 0
    out = capsys.readouterr().out
    assert "mode=check" in out and "seed=11 epochs=0..5" in out and "findings=0 status=OK" in out
    result = json.loads(report.read_text())
    assert result["status"] == "OK" and result["seed"] == 11 and result["epoch_range"] == [0, 5]
    assert result["config_sha256"] and result["commit"] and result["payload_check"] == "unchecked"
    assert result["expected_sha256"] == vd._sha256_file(spec)
    assert result["totals"]["graphs"] == 9 + 3 + 2 + 9 + 3 + 2

    # Neither output is ever overwritten.
    assert run_main(tmp_path, config, "--expected", spec, "--report", report) == 2
    assert run_main(tmp_path, config, "--write-expected", spec) == 2
    capsys.readouterr()


def test_outputs_are_refused_inside_the_data_directory(data, tmp_path, capsys):
    config = config_for(data)
    assert run_main(tmp_path, config, "--write-expected", data / "expected.yaml") == 2
    assert "inside the data directory" in capsys.readouterr().err
    assert not (data / "expected.yaml").exists()


def test_write_expected_refuses_an_inventory_with_findings(data, tmp_path, capsys):
    shutil.rmtree(data / "prot_train_chunk_001")
    spec = tmp_path / "bad.yaml"
    assert run_main(tmp_path, config_for(data), "--write-expected", spec) == 1
    assert not spec.exists() and "status=FAIL" in capsys.readouterr().out


def test_expected_mismatches_are_findings_with_exit_one(data, tmp_path, capsys):
    config = config_for(data)
    spec = tmp_path / "expected.yaml"
    assert run_main(tmp_path, config, "--write-expected", spec) == 0
    recorded = yaml.safe_load(spec.read_text())
    recorded["domains"]["pdb"]["train"]["graphs"] += 1
    recorded["domains"]["unimol"]["val"]["atoms"] -= 1
    recorded["domains"]["unimol"]["test"]["layout"] = "edge_free_fixed_slot_v1/protein"
    recorded["domains"]["pdb"]["val"]["pt_bytes"] += 1
    spec.write_text(yaml.safe_dump(recorded))
    capsys.readouterr()
    assert run_main(tmp_path, config, "--expected", spec) == 1
    out = capsys.readouterr().out
    assert out.count("FINDING [mismatch]") == 4
    assert "graphs: expected 10, found 9" in out and "status=FAIL" in out
    # Sizes can be excluded; the other three differences remain.
    assert run_main(tmp_path, config, "--expected", spec, "--ignore-sizes") == 1
    assert capsys.readouterr().out.count("FINDING [mismatch]") == 3


def test_expected_for_another_selection_is_a_config_mismatch(data, tmp_path, capsys):
    config = config_for(data)
    spec = tmp_path / "expected.yaml"
    assert run_main(tmp_path, config, "--write-expected", spec) == 0
    other = copy.deepcopy(config)
    other["multi_domain"]["datasets"]["pdb"]["splits"]["test"]["chunk_range"] = None
    capsys.readouterr()
    assert run_main(tmp_path, other, "--expected", spec) == 1
    out = capsys.readouterr().out
    assert "FINDING [config_mismatch] config: data_config_sha256" in out
    other["multi_domain"]["datasets"]["unimol"]["enabled"] = False
    assert run_main(tmp_path, other, "--expected", spec) == 1
    assert "domain is in the expected spec but not selected" in capsys.readouterr().out


@pytest.mark.parametrize("damage", ["unknown_top", "unknown_split_key", "missing_key", "version"])
def test_malformed_expected_spec_is_refused(data, tmp_path, capsys, damage):
    config = config_for(data)
    spec = tmp_path / "expected.yaml"
    assert run_main(tmp_path, config, "--write-expected", spec) == 0
    recorded = yaml.safe_load(spec.read_text())
    if damage == "unknown_top":
        recorded["extra"] = 1
    elif damage == "unknown_split_key":
        recorded["domains"]["pdb"]["train"]["grafs"] = 1
    elif damage == "missing_key":
        del recorded["domains"]["pdb"]["train"]["edges"]
    else:
        recorded["format_version"] = 2
    spec.write_text(yaml.safe_dump(recorded))
    capsys.readouterr()
    assert run_main(tmp_path, config, "--expected", spec) == 2
    assert "FAIL:" in capsys.readouterr().err


def test_exactly_one_mode_and_multi_domain_config_are_required(data, tmp_path, capsys):
    assert run_main(tmp_path, config_for(data)) == 2
    cfg = config_for(data)
    cfg["multi_domain"]["enabled"] = False
    assert run_main(tmp_path, cfg, "--write-expected", tmp_path / "x.yaml") == 2
    assert "multi_domain" in capsys.readouterr().err


def test_config_digest_ignores_the_data_root(data, monkeypatch, tmp_path):
    other_root = tmp_path / "elsewhere"
    monkeypatch.setenv("MIND_DATA_ROOT", str(data))
    placeholder = {"seed": 7, "multi_domain": {"enabled": True, "datasets": {"x": {"enabled": True, "chunk_dir": f"{data}/a"}}}}
    one = vd.config_digests(placeholder)
    monkeypatch.setenv("MIND_DATA_ROOT", str(other_root))
    moved = {"seed": 7, "multi_domain": {"enabled": True, "datasets": {"x": {"enabled": True, "chunk_dir": f"{other_root}/a"}}}}
    assert vd.config_digests(moved) == one


# --- a real builder manifest, payload counting and hashing --------------------------------------

def coconut_config(root):
    return {"seed": 1, "max_epochs": 3, "multi_domain": {"enabled": True, "datasets": {"metabolite": {
        "enabled": True,
        "splits": {s: {"chunk_dir": str(root / f"coco_{s}"), "chunk_range": None} for s in vd.SPLIT_NAMES},
    }}}}


def test_real_builder_manifest_payload_count_and_hash(built, tmp_path):  # noqa: F811
    root, counts = built
    root = shutil.copytree(root, tmp_path / "copy")
    config = coconut_config(root)
    actual, findings = collect(config, check_payload=True, hash_payload=True)
    assert list(findings) == []
    record = actual["builds"]["coco"]
    assert record["record"] == "manifest" and record["builder"] == "data_loading.build_coconut"
    assert record["status"] == "complete" and record["plan_sha256"] and record["input_digests"]
    assert sum(s["built"] for s in record["recomputed"].values()) == counts["built"]
    for split, entry in record["recomputed"].items():
        assert record["reported"][split] == entry
    assert all(e["build_record"] == "manifest" for e in actual["domains"]["metabolite"].values())
    assert actual["domains"]["metabolite"]["train"]["payload_sha256"]

    spec = tmp_path / "expected.yaml"
    assert run_main(tmp_path, config, "--write-expected", spec, "--hash", "--check-payload") == 0
    assert run_main(tmp_path, config, "--expected", spec, "--hash") == 0
    assert run_main(tmp_path, config, "--expected", spec) == 0  # spec has hashes; run without --hash

    # One changed byte in a chunk file: the hash differs, counts do not.
    victim = next(root.glob("coco_train_chunk_000/processed/*.pt"))
    data_bytes = bytearray(victim.read_bytes())
    data_bytes[-5] ^= 0xFF
    victim.write_bytes(bytes(data_bytes))
    findings = vd.Findings()
    changed = vd.collect(config, workers=1, hash_payload=True, findings=findings)
    vd.compare(changed, yaml.safe_load(spec.read_text()), findings, hashed=True)
    assert any(f.code == "chunk_mismatch" and "payload_sha256" in f.message and f.scope.endswith("coco_train_chunk_000")
               for f in findings)

    # A manifest that disagrees with the chunk metadata is reported with both numbers.
    manifest_path = root / "coco_build_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["build"]["per_split"]["val"]["built"] += 1
    manifest_path.write_text(json.dumps(manifest))
    _, findings = collect(coconut_config(root))
    assert any(f.code == "count_disagreement" and "manifest reports built=" in f.message for f in findings)

    manifest["status"] = "failed_verification"
    manifest_path.write_text(json.dumps(manifest))
    _, findings = collect(coconut_config(root))
    assert any(f.code == "incomplete_build" and "not 'complete'" in f.message for f in findings)


def test_payload_check_reports_a_truncated_chunk(built, tmp_path):  # noqa: F811
    root, _ = built
    root = shutil.copytree(root, tmp_path / "copy")
    victim = next(root.glob("coco_train_chunk_000/processed/*.pt"))
    victim.write_bytes(victim.read_bytes()[:200])
    _, findings = collect(coconut_config(root), check_payload=True)
    assert any(f.code in ("payload_unreadable", "size_mismatch") for f in findings)
    assert "payload_unreadable" in codes(findings)


def test_chunk_level_differences_are_capped_but_counted():
    def split(graphs):
        chunks = {f"c{i:03d}": {"graphs": graphs, "atoms": 1, "edges": 1, "pt_bytes": 1, "metadata_sha256": "a"}
                  for i in range(25)}
        return {field: 0 for field in vd.SPLIT_FIELDS} | {"chunk_details": chunks}

    findings = vd.Findings()
    vd._compare_split("d/train", split(1), split(2), findings, False, False)
    assert len(findings) == vd.MAX_CHUNK_FINDINGS + 1 and "5 more" in findings[-1].message
    assert findings.total() == 25
