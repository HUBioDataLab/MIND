"""RNA-ligand downstream tasks (rnalig_robin, rnalig_biosensor): download allowlist, release validation, RhoFold PDB
reader, entity and pair processing, pair features, probe, metric and baselines, ledger and run_all integration.

Everything runs on CPU against a tiny synthetic release (6 RNAs x 12 ligands written in the layout of the real archive);
no network and no real data. CUDA-only paths (the encoder on both domains, the embed pair branch with a real model) are
reported as skipped.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

import rnalig_helpers as helpers
from downstream.common import metrics as M
from downstream.tasks import KINDS, RNALIG_TASKS, TASKS, load_task
from downstream.tasks.rnalig import baselines, common, prepare, release as rel, structures

REPO = Path(__file__).resolve().parent.parent
CONFIG_PATH = common.TASK_YAML


@pytest.fixture()
def tree(tmp_path):
    """``(config, extracted dir)`` of a synthetic release below ``tmp_path``."""
    config = helpers.synthetic_config(tmp_path)
    extracted = Path(config["source_root"]) / "raw" / "extracted"
    helpers.write_release(extracted)
    _seal(config)
    return config, extracted


# ---------------------------------------------------------------------------
# Config and registry
# ---------------------------------------------------------------------------

def test_registry_lists_both_tasks_and_the_new_kind():
    assert RNALIG_TASKS == ("rnalig_robin", "rnalig_biosensor")
    assert set(RNALIG_TASKS) <= set(TASKS)
    assert "pair_classification" in KINDS
    for name in RNALIG_TASKS:
        module = load_task(name)
        assert module.KIND == "pair_classification" and module.PAIR and module.SPLIT_TAGGED
        config = module.load_task_config(module.TASK_YAML)
        assert config["task"] == name and config["split_tags"] == ["random", "rna", "mol", "both"]
        assert config["modality"] == "rna_small_molecule"
        assert module.processed_dir(config, "rna").parts[-2:] == ("rna", "v1")


def test_config_pins_the_counts_of_both_data_sets():
    robin = common.load_task_config(dataset="robin")
    assert robin["pinned"] and (robin["rnas"], robin["ligands"], robin["pairs"], robin["positives"]) == (26, 1908, 46557, 3508)
    assert robin["expected_counts"]["both"] == {"train": 15002, "valid": 2211, "test": 2091}
    assert sum(robin["expected_positives"]["random"].values()) == 3508
    assert robin["source_file"]["bytes"] == 1458700226 and robin["source_file"]["md5"] == "aa495f59b83378dbba8e23313dedaa80"
    biosensor = common.load_task_config(dataset="biosensor")
    assert biosensor["pinned"] and biosensor["positives"] == 1533 and biosensor["expected_counts"]["both"]["test"] == 612
    assert sum(biosensor["expected_counts"]["mol"].values()) == 16999 and sum(biosensor["expected_positives"]["rna"].values()) == 1533
    assert robin["source_file"]["sha256"] and robin["source_file"]["sha256"] == biosensor["source_file"]["sha256"]
    assert robin["source_file"]["manifest_sha256"] == biosensor["source_file"]["manifest_sha256"]
    assert len(robin["source_file"]["manifest_sha256"]) == 64


def test_config_refuses_inconsistent_pins(tmp_path):
    import yaml

    values = yaml.safe_load(CONFIG_PATH.read_text())
    values["datasets"]["robin"]["expected_counts"]["random"]["train"] += 1
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="sums to"):
        common.load_task_config(path, dataset="robin")
    values = yaml.safe_load(CONFIG_PATH.read_text())
    values["datasets"]["biosensor"]["expected_counts"] = None
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="both be set or both null"):
        common.load_task_config(path, dataset="biosensor")
    values = yaml.safe_load(CONFIG_PATH.read_text())
    values["structure"]["missing_atoms"]["backbone"] = "drop"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="adapter rules"):
        common.load_task_config(path, dataset="robin")
    values = yaml.safe_load(CONFIG_PATH.read_text())
    values["split_tags"] = ["random", "entities"]
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="entities"):
        common.load_task_config(path, dataset="robin")


# ---------------------------------------------------------------------------
# Download: allowlisted streaming extraction
# ---------------------------------------------------------------------------

def _add(archive: tarfile.TarFile, name: str, data: bytes = b"x", *, kind=None, linkname="") -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    if kind is not None:
        info.type, info.linkname, info.size = kind, linkname, 0
        archive.addfile(info)
    else:
        archive.addfile(info, io.BytesIO(data))


def synthetic_archive(path: Path, config: dict, *, extras=()) -> Path:
    """A tar.gz in the layout of the release: the allowlisted files, plus pickles, arrays, a script and checkpoints."""
    scratch = path.parent / "scratch_release"
    helpers.write_release(scratch)
    with tarfile.open(path, "w:gz") as archive:
        _add(archive, "data/", kind=tarfile.DIRTYPE)
        _add(archive, "data/construct_data_pkl.py", b"print('never run')")
        for member in sorted(scratch.rglob("*")):
            if member.is_file():
                _add(archive, f"data/{member.relative_to(scratch)}", member.read_bytes())
        _add(archive, "data/Robin/random/train_data.pkl", b"\x80\x04pickle that must never be loaded")
        _add(archive, "data/Robin/3d/RNA_A/results.npz", b"npz")
        _add(archive, "data/Robin/3d/RNA_A/unrelaxed_model.pdb", b"unrelaxed")
        _add(archive, "data/Robin/Robin_rnafm/RNA_A.npy", b"npy")
        _add(archive, "data/Robin/.ipynb_checkpoints/Robin_random-checkpoint.csv", b"checkpoint")
        for name, data in extras:
            _add(archive, name, data)
    return path


def test_allowlist_matches_only_data_files_of_the_layout():
    configs = [common.load_task_config(dataset=name) for name in ("robin", "biosensor")]
    patterns = prepare.allowlist(configs)
    prefix = "data"
    for name in ("data/Robin/sequences.fasta", "data/Robin/Robin_RNA.csv", "data/Robin/Robin_both.csv",
                 "data/Robin/3d/TPP/relaxed_1000_model.pdb", "data/Biosensor/3d/sequence_7/log.txt",
                 "data/Biosensor/Biosensor_mol.csv"):
        assert prepare.extracted_name(name, patterns, prefix) == name[len("data/"):]
    for name in ("data/Robin/random/train_data.pkl", "data/Robin/3d/TPP/results.npz", "data/Robin/3d/TPP/unrelaxed_model.pdb",
                 "data/Robin/Robin_rnafm/TPP.npy", "data/construct_data_pkl.py", "data/Robin/RNAfold.out",
                 "data/Robin/3d/a/b/relaxed_1000_model.pdb", "data/Robin/.ipynb_checkpoints/Robin_random-checkpoint.csv",
                 "data/Other/sequences.fasta", "data/Robin/Robin_random.csv.pkl"):
        assert prepare.extracted_name(name, patterns, prefix) is None


def test_extraction_writes_only_allowlisted_members_and_never_touches_pickles(tmp_path):
    config = helpers.synthetic_config(tmp_path)
    archive = synthetic_archive(tmp_path / "data.tar.gz", config)
    destination = tmp_path / "out"
    destination.mkdir()
    audit = prepare.extract_allowlisted(archive, destination, [config])
    written = sorted(str(p.relative_to(destination)) for p in destination.rglob("*") if p.is_file())
    assert all(not name.endswith((".pkl", ".npz", ".npy", ".py")) for name in written)
    assert not any("unrelaxed" in name or "checkpoint" in name for name in written)
    assert audit["extracted_files"] == len(written) == 1 + 4 + 2 * len(helpers.RNA_SEQUENCES)
    assert audit["skipped_by_suffix"][".pkl"] == 1 and audit["skipped_by_suffix"][".npz"] == 1
    assert {action for _, _, action in audit["members"]} == {"extracted", "skipped"}
    assert prepare.check_extraction(config, destination) == {"rnas": 6, "relaxed_models": 6}


@pytest.mark.parametrize("name,kind,linkname,message", [
    ("data/Robin/evil_link", tarfile.SYMTYPE, "/etc/passwd", "symbolic link"),
    ("data/Robin/hard_link", tarfile.LNKTYPE, "data/Robin/sequences.fasta", "link"),
    ("data/Robin/fifo", tarfile.FIFOTYPE, "", "fifo"),
    ("data/../escape.txt", None, "", "leaves the archive root"),
    ("/abs/path.txt", None, "", "absolute path"),
])
def test_extraction_refuses_links_special_files_and_escaping_paths(tmp_path, name, kind, linkname, message):
    config = helpers.synthetic_config(tmp_path)
    archive_path = tmp_path / "bad.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        _add(archive, name, b"x", kind=kind, linkname=linkname)
    destination = tmp_path / "out"
    destination.mkdir()
    with pytest.raises(RuntimeError, match=message):
        prepare.extract_allowlisted(archive_path, destination, [config])
    assert not list(destination.rglob("*"))


def test_extraction_refuses_a_duplicated_allowlisted_member(tmp_path):
    config = helpers.synthetic_config(tmp_path)
    archive_path = tmp_path / "dup.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        _add(archive, "data/Robin/sequences.fasta", b">a\nACGU\n")
        _add(archive, "data/Robin/sequences.fasta", b">b\nACGU\n")
    destination = tmp_path / "out"
    destination.mkdir()
    with pytest.raises(RuntimeError, match="occurs twice"):
        prepare.extract_allowlisted(archive_path, destination, [config])


def test_check_extraction_names_a_missing_model(tmp_path):
    config = helpers.synthetic_config(tmp_path)
    archive = synthetic_archive(tmp_path / "data.tar.gz", config)
    destination = tmp_path / "out"
    destination.mkdir()
    prepare.extract_allowlisted(archive, destination, [config])
    (destination / "Robin/3d/RNA_B/relaxed_1000_model.pdb").unlink()
    with pytest.raises(RuntimeError, match="fasta ids and relaxed models differ"):
        prepare.check_extraction(config, destination)
    (destination / "Robin/Robin_mol.csv").unlink()
    with pytest.raises(RuntimeError, match="extraction lacks"):
        prepare.check_extraction(config, destination)


def _download_config(tmp_path, monkeypatch):
    """A synthetic config whose pinned archive is a synthetic tar.gz served by a stubbed network call."""
    config = helpers.synthetic_config(tmp_path)
    source = synthetic_archive(tmp_path / "served.tar.gz", config)
    digest = hashlib.md5(source.read_bytes()).hexdigest()
    config["source_file"] = {**config["source_file"], "bytes": source.stat().st_size, "md5": digest, "sha256": None}
    monkeypatch.setattr(prepare, "_download_to", lambda url, path: path.write_bytes(source.read_bytes()))
    monkeypatch.setattr(prepare, "_dataset_configs", lambda cfg: [cfg])
    sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    files = prepare.extract_allowlisted(source, None, [config])["files"]
    pin = prepare.manifest_digest(prepare.build_manifest(config["source_file"], [config], files, sha256))
    config["source_file"]["manifest_sha256"] = pin
    return config


def test_download_verifies_extracts_once_and_is_idempotent(tmp_path, monkeypatch):
    config = _download_config(tmp_path, monkeypatch)
    paths = common.task_paths(config)
    record = prepare.download(config)
    assert record["extraction"] == "streamed" and record["archive"]["downloaded"] is True
    assert record["archive"]["sha256_first_recorded"] is True and record["checked"] == {"Robin": {"rnas": 6, "relaxed_models": 6}}
    assert (paths["extracted"] / "Robin" / "sequences.fasta").is_file() and not (paths["raw"] / "extracted.partial").exists()
    assert not list(paths["extracted"].rglob("*.pkl"))
    assert not list(paths["raw"].glob("data.tar.gz.*"))                # no partial, no lock left behind
    listing = (paths["extracted"] / "archive_members.tsv").read_text().splitlines()
    assert listing[0] == "member\tbytes\taction" and len(listing) == 1 + record["archive_members"]
    assert any(line.endswith("\tskipped") and ".pkl" in line for line in listing)
    manifest = json.loads((paths["extracted"] / "MANIFEST.json").read_text())
    assert manifest["archive"]["sha256"] == record["archive"]["sha256"] and len(manifest["files"]) == record["extracted_files"]
    assert record["verified"]["files"] == record["extracted_files"] and record["manifest_sha256"]
    from downstream.common.provenance import append_run

    append_run(paths["source_provenance"], {"kind": "download", **record})        # the CLI appends the record
    again = prepare.download(config)
    assert again["extraction"].startswith("kept existing trees (verified") and again["archive"]["sha256_first_recorded"] is False


def test_download_refuses_wrong_size_md5_and_changed_sha256_and_publishes_nothing(tmp_path, monkeypatch):
    config = _download_config(tmp_path, monkeypatch)
    raw = common.task_paths(config)["raw"]
    for change, message in (({"bytes": config["source_file"]["bytes"] + 1}, "bytes, pinned"), ({"md5": "0" * 32}, "md5"),
                            ({"sha256": "0" * 64}, "sha256")):
        wrong = {**config, "source_file": {**config["source_file"], **change}}
        with pytest.raises(RuntimeError, match=message):
            prepare.download(wrong)
        assert not (raw / "data.tar.gz").exists() and not (raw / "data.tar.gz.partial").exists()   # staged, never published
        assert not (raw / "extracted").exists()


def test_download_refuses_a_concurrent_holder_even_with_recover_and_recover_clears_leftovers(tmp_path, monkeypatch):
    config = _download_config(tmp_path, monkeypatch)
    raw = common.task_paths(config)["raw"]
    raw.mkdir(parents=True)
    (raw / "data.tar.gz.partial").write_bytes(b"half")
    (raw / "extracted.partial").mkdir()
    with prepare.ReleaseLock(raw):                                   # a live holder
        for flags in ({}, {"recover_first": True}, {"rebuild_manifest": True}):
            with pytest.raises(RuntimeError, match="locked by a running process"):
                prepare.download(config, **flags)
        assert (raw / "data.tar.gz.partial").exists() and (raw / "extracted.partial").is_dir()    # nothing removed
    with pytest.raises(RuntimeError, match="interrupted download"):   # the lock was dropped on exit; leftovers need --recover
        prepare.download(config)
    record = prepare.download(config, recover_first=True)
    assert len(record["recovered"]) == 2 and record["extraction"] == "streamed"
    assert not (raw / "extracted.partial").exists() and not (raw / "data.tar.gz.partial").exists()


def test_release_lock_is_dropped_when_its_process_ends(tmp_path):
    import subprocess
    import sys

    lock = tmp_path / prepare.LOCK_NAME
    code = ("import sys, time; from pathlib import Path; from downstream.tasks.rnalig import prepare; "
            "lock = prepare.ReleaseLock(Path(sys.argv[1])); lock.__enter__(); print('held', flush=True); time.sleep(60)")
    holder = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], stdout=subprocess.PIPE, text=True,
                              cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)})
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(RuntimeError, match=f"pid {holder.pid}"):
            prepare.ReleaseLock(tmp_path).__enter__()
    finally:
        holder.kill()
        holder.wait()
    with prepare.ReleaseLock(tmp_path):                              # killed holder: no stale lock to clear
        assert lock.is_file()


def test_a_running_extraction_is_not_displaced_by_a_recovering_call(tmp_path, monkeypatch):
    config = _download_config(tmp_path, monkeypatch)
    paths = common.task_paths(config)
    real, inner = prepare.check_extraction, []

    def interleaved(cfg, tree):
        if not inner:
            try:
                prepare.download(config, recover_first=True)       # another caller arrives while staging exists
            except RuntimeError as exc:
                inner.append(str(exc))
        return real(cfg, tree)

    monkeypatch.setattr(prepare, "check_extraction", interleaved)
    record = prepare.download(config)
    assert inner and "locked by a running process" in inner[0]
    assert record["extraction"] == "streamed" and (paths["extracted"] / "MANIFEST.json").is_file()


def test_an_interrupted_extraction_publishes_nothing_and_recovers(tmp_path, monkeypatch):
    config = _download_config(tmp_path, monkeypatch)
    paths = common.task_paths(config)
    real = prepare.check_extraction
    monkeypatch.setattr(prepare, "check_extraction", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("killed")))
    with pytest.raises(RuntimeError, match="killed"):
        prepare.download(config)
    assert not paths["extracted"].exists() and (paths["raw"] / "extracted.partial").is_dir()
    monkeypatch.setattr(prepare, "check_extraction", real)
    with pytest.raises(RuntimeError, match="interrupted extraction"):
        prepare.download(config)
    record = prepare.download(config, recover_first=True)
    assert record["extraction"] == "streamed" and (paths["extracted"] / "MANIFEST.json").is_file()


def test_download_refuses_partial_extraction_and_half_present_trees(tmp_path, monkeypatch):
    config = _download_config(tmp_path, monkeypatch)
    paths = common.task_paths(config)
    paths["raw"].mkdir(parents=True)
    (paths["raw"] / "extracted.partial").mkdir()
    with pytest.raises(RuntimeError, match="interrupted extraction"):
        prepare.download(config)
    (paths["raw"] / "extracted.partial").rmdir()
    other = {**config, "dir": "Biosensor"}
    monkeypatch.setattr(prepare, "_dataset_configs", lambda cfg: [cfg, other])
    (paths["extracted"] / "Robin").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="extracted trees exist for"):
        prepare.download(config)


def _seal(config):
    """Write the manifest of the tree below ``extracted`` (as the downloader would from a verified archive)."""
    root = common.task_paths(config)["extracted"]
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in prepare.METADATA_FILES:
            digest = prepare.file_digests(path)
            files[path.relative_to(root).as_posix()] = {"bytes": digest["bytes"], "sha256": digest["sha256"]}
    archive_sha256 = config["source_file"]["sha256"]
    manifest = prepare.build_manifest(config["source_file"], [config], files, archive_sha256)
    (root / prepare.MANIFEST_NAME).write_text(json.dumps(manifest))
    config["source_file"] = {**config["source_file"], "manifest_sha256": prepare.manifest_digest(manifest)}
    return manifest


def test_extraction_is_bound_to_the_archive_by_a_manifest_that_validate_and_process_check(tree):
    """Swapping the split of two negative train/test pairs keeps every count and axis; only the manifest sees it."""
    import csv as csv_module

    config, extracted = tree
    assert prepare.verify_release(config)["files"] == 2 * 0 + 1 + 4 + 12
    path = rel.csv_path(config, "random")
    with open(path, newline="") as handle:
        reader = csv_module.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    a, b = [next(i for i, r in enumerate(rows) if r["split"] == split and float(r["label"]) == 0) for split in ("train", "test")]
    rows[a]["split"], rows[b]["split"] = rows[b]["split"], rows[a]["split"]
    with open(path, "w", newline="") as handle:
        writer = csv_module.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for action in (lambda: prepare.verify_release(config), lambda: prepare.validate(config),
                   lambda: prepare.build_processed(config, config_path=CONFIG_PATH, dry_run=True)):
        with pytest.raises(RuntimeError, match="content differs from the pinned archive"):
            action()


def test_manifest_check_names_changed_models_extra_missing_and_linked_files(tree, tmp_path):
    config, extracted = tree
    root = common.task_paths(config)["extracted"]
    model = root / "Robin/3d/RNA_A/relaxed_1000_model.pdb"
    original = model.read_text()
    model.write_text(original.replace("1.00  0.00", "1.00  0.01", 1))              # same sequence and completeness
    with pytest.raises(RuntimeError, match="relaxed_1000_model.pdb: content differs"):
        prepare.verify_release(config)
    model.write_text(original)
    (root / "Robin/extra.txt").write_text("x")
    with pytest.raises(RuntimeError, match="unexpected \\['Robin/extra.txt'\\]"):
        prepare.verify_release(config)
    (root / "Robin/extra.txt").unlink()
    (root / "Robin/3d/RNA_B/log.txt").unlink()
    with pytest.raises(RuntimeError, match="missing \\['Robin/3d/RNA_B/log.txt'\\]"):
        prepare.verify_release(config)
    (root / "Robin/3d/RNA_B/log.txt").write_text("RhoFold+ single sequence only (synthetic)\n")
    link = root / "Robin/3d/RNA_C/relaxed_1000_model.pdb"
    target = tmp_path / "elsewhere.pdb"
    target.write_text(link.read_text())
    link.unlink()
    link.symlink_to(target)
    with pytest.raises(RuntimeError, match="not a regular file"):
        prepare.verify_release(config)
    with pytest.raises(RuntimeError, match="fasta ids and relaxed models differ"):
        prepare.check_extraction(config, root)          # a link is no relaxed model, whatever the manifest says
    link.unlink()
    target.rename(link)
    assert prepare.verify_release(config)["files"] == 17


def test_manifest_must_name_the_pinned_archive_and_must_exist(tree):
    config, extracted = tree
    prepare.verify_release(config)
    other = {**config, "source_file": {**config["source_file"], "md5": "1" * 32}}
    with pytest.raises(RuntimeError, match="another archive"):
        prepare.verify_release(other)
    other = {**config, "source_file": {**config["source_file"], "sha256": "b" * 64}}
    with pytest.raises(RuntimeError, match="another archive"):
        prepare.verify_release(other)
    (common.task_paths(config)["extracted"] / "MANIFEST.json").unlink()
    with pytest.raises(FileNotFoundError, match="not bound to the pinned archive"):
        prepare.verify_release(config)
    with pytest.raises(FileNotFoundError, match="make ds-download"):
        prepare.validate(config)


def test_download_rebuilds_a_missing_manifest_from_the_archive_and_refuses_a_changed_tree(tmp_path, monkeypatch):
    config = _download_config(tmp_path, monkeypatch)
    paths = common.task_paths(config)
    prepare.download(config)
    manifest = paths["extracted"] / "MANIFEST.json"
    original = manifest.read_text()
    manifest.unlink()
    record = prepare.download(config)
    assert "manifest rebuilt from the archive" in record["extraction"] and manifest.read_text() == original
    manifest.unlink()
    csv_file = paths["extracted"] / "Robin/Robin_mol.csv"
    csv_file.write_text(csv_file.read_text().replace(",train", ",valid", 1))
    with pytest.raises(RuntimeError, match="content differs from the pinned archive"):
        prepare.download(config)
    assert not manifest.exists()                           # a tree that does not match is never sealed


def _forge_same_length_csv_and_manifest(config):
    """Change one pair CSV byte-for-byte in length and update only its manifest entry (the archive stays genuine)."""
    root = common.task_paths(config)["extracted"]
    csv_file = rel.csv_path(config, "random")
    text = csv_file.read_bytes()
    forged = text.replace(b",train", b",valid", 1)
    assert forged != text and len(forged) == len(text)
    csv_file.write_bytes(forged)
    manifest = json.loads((root / prepare.MANIFEST_NAME).read_text())
    name = csv_file.relative_to(root).as_posix()
    digest = prepare.file_digests(csv_file)
    manifest["files"][name] = {"bytes": digest["bytes"], "sha256": digest["sha256"]}
    (root / prepare.MANIFEST_NAME).write_text(json.dumps(manifest))
    return manifest


def test_a_manifest_edited_together_with_a_file_is_refused_by_reuse_validate_and_process(tree):
    config, extracted = tree
    assert prepare.verify_release(config)
    _forge_same_length_csv_and_manifest(config)
    for action in (lambda: prepare.verify_release(config), lambda: prepare.validate(config),
                   lambda: prepare.build_processed(config, config_path=CONFIG_PATH, dry_run=True)):
        with pytest.raises(RuntimeError, match="differs from the pinned"):
            action()


def test_download_reuse_refuses_a_forged_manifest_and_an_unpinned_release(tmp_path, monkeypatch):
    config = _download_config(tmp_path, monkeypatch)
    paths = common.task_paths(config)
    prepare.download(config)
    root = paths["extracted"]
    original = (root / prepare.MANIFEST_NAME).read_text()
    manifest = json.loads(original)
    name = next(iter(manifest["files"]))
    manifest["files"][name]["sha256"] = "0" * 64
    (root / prepare.MANIFEST_NAME).write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="differs from the pinned"):
        prepare.download(config)
    (root / prepare.MANIFEST_NAME).write_text(original)
    assert prepare.download(config)["extraction"].startswith("kept existing trees (verified")
    unpinned = {**config, "source_file": {k: v for k, v in config["source_file"].items() if k != "manifest_sha256"}}
    with pytest.raises(RuntimeError, match="pins no manifest_sha256"):
        prepare.verify_release(unpinned)
    wrong = {**config, "source_file": {**config["source_file"], "manifest_sha256": "1" * 64}}
    with pytest.raises(RuntimeError, match="differs from the pinned"):
        prepare.download(wrong)
    assert not (paths["raw"] / "extracted.partial").exists()


def test_a_half_written_manifest_gets_a_clear_error_and_an_explicit_verified_recovery(tmp_path, monkeypatch):
    config = _download_config(tmp_path, monkeypatch)
    paths = common.task_paths(config)
    prepare.download(config)
    manifest = paths["extracted"] / prepare.MANIFEST_NAME
    original = manifest.read_text()
    manifest.write_text(original[: len(original) // 2])
    for action in (lambda: prepare.verify_release(config), lambda: prepare.validate(config), lambda: prepare.download(config)):
        with pytest.raises(ValueError, match="not valid JSON.*--rebuild-manifest"):
            action()
    csv_file = paths["extracted"] / "Robin/Robin_mol.csv"
    text = csv_file.read_bytes()
    csv_file.write_bytes(text.replace(b",train", b",valid", 1))             # tree no longer matches the archive
    with pytest.raises(RuntimeError, match="content differs from the pinned archive"):
        prepare.download(config, rebuild_manifest=True)
    assert manifest.read_text() == original[: len(original) // 2]           # nothing was replaced
    csv_file.write_bytes(text)
    record = prepare.download(config, rebuild_manifest=True)
    assert "manifest rebuilt from the archive" in record["extraction"] and manifest.read_text() == original
    assert prepare.verify_release(config)["files"] == record["verified"]["files"]


def test_rebuild_manifest_needs_an_existing_tree(tmp_path, monkeypatch):
    config = _download_config(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="needs the extracted trees"):
        prepare.download(config, rebuild_manifest=True)


def test_the_manifest_is_published_by_a_temporary_sibling_and_a_rename(tmp_path, monkeypatch):
    config = _download_config(tmp_path, monkeypatch)
    paths = common.task_paths(config)
    prepare.download(config)
    manifest = paths["extracted"] / prepare.MANIFEST_NAME
    original = manifest.read_text()
    manifest.unlink()
    monkeypatch.setattr(os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("killed before the rename")))
    with pytest.raises(OSError, match="killed"):
        prepare.download(config)
    assert not manifest.exists()                                           # never a half-written final file
    monkeypatch.undo()
    monkeypatch.setattr(prepare, "_download_to", lambda url, path: None)
    monkeypatch.setattr(prepare, "_dataset_configs", lambda cfg: [cfg])
    assert "manifest rebuilt" in prepare.download(config)["extraction"] and manifest.read_text() == original
    assert (paths["extracted"] / (prepare.MANIFEST_NAME + ".partial")).exists() is False


def test_provenance_appends_from_concurrent_processes_are_all_kept(tmp_path):
    import subprocess
    import sys

    path = tmp_path / "provenance.json"
    code = ("import sys; from pathlib import Path; from downstream.common.provenance import append_run; "
            "[append_run(Path(sys.argv[1]), {'kind': 'x', 'writer': sys.argv[2], 'n': n}) for n in range(15)]")
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    writers = [subprocess.Popen([sys.executable, "-c", code, str(path), str(k)], cwd=REPO, env=env) for k in range(4)]
    assert [w.wait() for w in writers] == [0, 0, 0, 0]
    runs = json.loads(path.read_text())["runs"]
    assert len(runs) == 60 and {(r["writer"], r["n"]) for r in runs} == {(str(k), n) for k in range(4) for n in range(15)}
    assert not list(tmp_path.glob("*.partial"))


def test_download_spec_lists_one_shared_archive_and_both_trees():
    robin = common.load_task_config(dataset="robin")
    biosensor = common.load_task_config(dataset="biosensor")
    from downstream.common.prepare_spec import spec_key

    spec_a, spec_b = prepare.download_spec(robin), prepare.download_spec(biosensor)
    assert spec_key(spec_a) == spec_key(spec_b) and len(spec_a.archives) == 1
    assert spec_a.archives[0].bytes == 1458700226 and spec_a.archives[0].md5 == "aa495f59b83378dbba8e23313dedaa80"
    assert [p.name for p in spec_a.outputs] == ["Robin", "Biosensor", "MANIFEST.json"] and spec_a.extracted_gib == 0.1
    assert prepare.cli_args("download", task="rnalig_robin", workers=16, threads=8) == ["--task", "rnalig_robin"]
    assert prepare.cli_args("process", task="rnalig_robin", workers=16, threads=8) == [
        "--task", "rnalig_robin", "--workers", "16"]


# ---------------------------------------------------------------------------
# Release validation
# ---------------------------------------------------------------------------

def test_validate_accepts_the_synthetic_release_and_reports_counts(tree, capsys):
    config, _ = tree
    assert prepare.validate(config) == 0
    out = capsys.readouterr().out
    summary = json.loads(out[:out.rindex("}") + 1])
    assert summary["totals"] == {"rnas": 6, "ligands": 12, "pairs": 72, "positives": 24}
    assert summary["per_tag"]["both"]["test"]["pairs"] == 2 and summary["per_tag"]["rna"]["train"]["rnas"] == 4
    assert summary["ligands"]["fragment_counts"] == {"1": 11, "2": 1}
    assert summary["rhofold_logs"] == {"logs": 6, "single_sequence": 6}
    assert summary["structure_totals"]["nucleotides_missing_backbone"] == 6        # the 5' end of every RNA


def test_validate_prints_the_pin_block_of_an_unpinned_dataset(tmp_path, capsys):
    config = helpers.synthetic_config(tmp_path, pin=False)
    helpers.write_release(Path(config["source_root"]) / "raw" / "extracted")
    _seal(config)
    assert prepare.validate(config) == 1
    out = capsys.readouterr().out
    assert "NOT pinned" in out and "expected_counts:" in out and "expected_positives:" in out
    with pytest.raises(ValueError, match="null in task.yaml"):
        prepare.build_processed(config, config_path=CONFIG_PATH)


def test_validate_refuses_changed_pins(tree):
    config, _ = tree
    config["expected_counts"]["random"]["train"] += 1
    with pytest.raises(ValueError, match="expected_counts observed"):
        prepare.validate(config)


@pytest.mark.parametrize("name,mutate,message", [
    ("duplicate pair", lambda tag, rows: rows + [rows[0]] if tag == "random" else rows, "occurs twice"),
    ("rna axis not disjoint", lambda tag, rows: [(r, l, "valid" if (tag == "rna" and (r, l) == (0, 0)) else s) for r, l, s in rows],
     "meant to keep the rna axis disjoint"),
    ("ligand axis not disjoint", lambda tag, rows: [(r, l, "valid" if (tag == "mol" and (r, l) == (0, 0)) else s) for r, l, s in rows],
     "meant to keep the ligand axis disjoint"),
    ("both not a subset", lambda tag, rows: rows[:-1] + [(0, 11, "test")] if tag == "both" else rows, "absent from the random CSV|disjoint"),
    ("missing pair", lambda tag, rows: rows[:-1] if tag == "mol" else rows, "different pair sets"),
])
def test_validate_refuses_broken_split_files(tmp_path, name, mutate, message):
    config = helpers.synthetic_config(tmp_path)
    helpers.write_release(Path(config["source_root"]) / "raw" / "extracted", mutate=mutate)
    _seal(config)
    with pytest.raises(ValueError, match=message):
        prepare.validate(config)


def _rewrite_csv(config, tag, edit):
    path = rel.csv_path(config, tag)
    rows = path.read_text().splitlines()
    path.write_text("\n".join(edit(rows)) + "\n")
    _seal(config)


@pytest.mark.parametrize("edit,message", [
    (lambda rows: [rows[0], rows[1].replace(",1.0,", ",0.5,").replace(",0.0,", ",0.5,"), *rows[2:]], "is not 0 or 1"),
    (lambda rows: [rows[0], rows[1].split(",")[0] + ",,1.0," + rows[1].split(",")[-1], *rows[2:]], "empty RNA sequence or SMILES"),
    (lambda rows: [rows[0], "GGGGGG," + ",".join(rows[1].split(",")[1:]), *rows[2:]], "not in the fasta"),
    (lambda rows: [rows[0], rows[1][:-1] + "holdout", *rows[2:]], "is not one of"),
    (lambda rows: ["rna,ligand,label", *rows[1:]], "lacks columns"),
])
def test_csv_corruption_is_refused(tree, edit, message):
    config, _ = tree
    _rewrite_csv(config, "random", edit)
    with pytest.raises(ValueError, match=message):
        prepare.validate(config)


def test_fasta_contracts(tmp_path):
    path = tmp_path / "s.fasta"
    path.write_text(">a x\nACGU\nAC\n>b\nGGGG\n")
    ids, seqs = rel.read_fasta(path)
    assert ids == ["a", "b"] and seqs["a"] == "ACGUAC"
    for text, message in [(">a\nACGU\n>a\nGGGG\n", "occurs twice"), (">a\nACGU\n>b\nACGU\n", "share a sequence"),
                          (">a\nACGX\n", "outside A, C, G, U, T"), (">a\nACGTU\n", "mixes T and U"),
                          (">a\nACGU\n>b\nACGT\n", "share a sequence"), (">a\n>b\nACGU\n", "is empty"), ("ACGU\n", "before the first header"),
                          (">\nACGU\n", "empty fasta header"), ("", "no fasta record")]:
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            rel.read_fasta(path)
    with pytest.raises(FileNotFoundError):
        rel.read_fasta(tmp_path / "missing.fasta")


def test_ligand_checks_name_unparsable_and_duplicate_spellings():
    summary = rel.check_ligands(["CCO", "CC(=O)[O-].[Na+]"])
    assert summary["fragment_counts"] == {1: 1, 2: 1} and summary["elements"]["Na"] == 1
    with pytest.raises(ValueError, match="cannot parse"):
        rel.check_ligands(["CCO", "not a smiles"])
    with pytest.raises(ValueError, match="same molecule"):
        rel.check_ligands(["CCO", "OCC"])
    with pytest.raises(ValueError, match="no heavy atom"):
        rel.check_ligands(["[H][H]"])


# ---------------------------------------------------------------------------
# RhoFold PDB reader
# ---------------------------------------------------------------------------

def read(text, tmp_path, **kwargs):
    path = tmp_path / "model.pdb"
    path.write_text(text)
    return structures.read_pdb(path, chain="A", resnames=["A", "C", "G", "U"], **kwargs)


def test_pdb_reader_parses_a_rhofold_style_model_and_counts_completeness(tmp_path):
    structure = read(helpers.pdb_text("GGCAUC", hydrogens=True), tmp_path)
    assert structure.sequence == "GGCAUC" and structure.counts["hydrogens_skipped"] == 6
    report = structures.completeness(structure)
    assert report["nucleotides_missing_backbone"] == 1 and report["missing_backbone_positions"] == [0]
    assert report["nucleotides_missing_base"] == 0 and report["unexpected_atoms_removed"] == 0
    first = {name for name, _, _ in structure.nucleotides[0].atoms}
    assert not first & {"P", "OP1", "OP2"} and "O5'" in first
    structures.check_completeness("x", report, {"max_incomplete_backbone_per_rna": 1, "backbone_gap_only_at_5prime": True})


def test_pdb_reader_counts_unexpected_atoms_and_missing_base_atoms(tmp_path):
    def mutate(index, name, record):
        if index == 4 and name == "N6":
            return None                                   # a base atom missing in an A
        if index == 5 and name == "C1'":
            return {**record, "name": "XX9"}              # an atom name outside the canonical lists
        return record

    structure = read(helpers.pdb_text("GGCAUC", atom_mutator=mutate), tmp_path)
    report = structures.completeness(structure)
    assert report["nucleotides_missing_base"] == 1 and report["base_atoms_missing"] == 1
    assert report["unexpected_atoms_removed"] == 1
    assert report["nucleotides_missing_backbone"] == 2          # the 5' end and the nucleotide that lost C1'
    with pytest.raises(ValueError, match="lack backbone atoms"):
        structures.check_completeness("x", report, {"max_incomplete_backbone_per_rna": 1, "backbone_gap_only_at_5prime": True})
    with pytest.raises(ValueError, match="only the 5' nucleotide"):
        structures.check_completeness("x", {**report, "missing_backbone_positions": [3]},
                                      {"max_incomplete_backbone_per_rna": 1, "backbone_gap_only_at_5prime": True})
    with pytest.raises(ValueError, match="lack base atoms"):
        structures.check_dataset_completeness({"x": report}, {"max_incomplete_base_nucleotides": 0, "max_unexpected_atoms": 5})
    with pytest.raises(ValueError, match="unexpected names"):
        structures.check_dataset_completeness({"x": {**report, "nucleotides_missing_base": 0}},
                                              {"max_incomplete_base_nucleotides": 0, "max_unexpected_atoms": 0})


@pytest.mark.parametrize("edit,message", [
    (lambda t: t.replace("ATOM  ", "HETATM", 1), "HETATM"),
    (lambda t: t.replace(" A   1 ", " B   1 ", 1), "chain 'B'"),
    (lambda t: t.replace("\nTER", "\nMODEL        1\nMODEL        2\nTER"), "more than one MODEL"),
    (lambda t: t.replace("  G A   2", "  X A   2", 1), "residue name 'X'"),
    (lambda t: t.replace("          O\n", "           \n", 1), "no element column|shorter"),
    (lambda t: "REMARK ok\nTER\nEND\n", "no ATOM record"),
    (lambda t: t.replace("\nTER", "\nSURPRISE x\nTER"), "unexpected record 'SURPRI'"),
])
def test_pdb_reader_refuses_unexpected_shapes(tmp_path, edit, message):
    with pytest.raises(ValueError, match=message):
        read(edit(helpers.pdb_text("GGCAUC")), tmp_path)


def test_pdb_reader_refuses_altlocs_and_residue_name_changes_and_duplicate_atoms(tmp_path):
    with pytest.raises(ValueError, match="alternate location"):
        read(helpers.pdb_text("GGCAUC", atom_mutator=lambda i, n, r: {**r, "altloc": "B"} if (i, n) == (2, "C4'") else r), tmp_path)
    with pytest.raises(ValueError, match="changes its name"):
        read(helpers.pdb_text("GGCAUC", atom_mutator=lambda i, n, r: {**r, "resname": "A"} if (i, n) == (2, "C4'") else r), tmp_path)
    with pytest.raises(ValueError, match="duplicated atom names"):
        read(helpers.pdb_text("GGCAUC", atom_mutator=lambda i, n, r: {**r, "name": "C5'"} if (i, n) == (2, "C4'") else r), tmp_path)


def test_rna_graph_of_a_structure_has_the_fixed_slot_layout(tmp_path):
    structure = read(helpers.pdb_text("GGCAUC"), tmp_path)
    compact = structures.build_rna_sample(structure, "RNA_T")
    assert compact.mol_id == "RNA_T" and int(compact.block_idx.max()) + 1 == 6
    assert list(compact.block_symbols) == list("GGCAUC")
    assert compact.downstream_masked_block.dtype == torch.bool and not bool(compact.downstream_masked_block.any())


# ---------------------------------------------------------------------------
# Process: entities, pair tables, the ProcessedPairs loader
# ---------------------------------------------------------------------------

@pytest.fixture()
def processed(tree, monkeypatch):
    config, _ = tree
    original = common.load_task_config
    synthetic = {key: config[key] for key in ("rnas", "ligands", "pairs", "positives", "expected_counts",
                                              "expected_positives", "pinned", "structure")}

    def load_with_synthetic_pins(*args, **kwargs):
        """The registry surface of the probe reads task.yaml; the synthetic release has its own pins."""
        return {**original(*args, **kwargs), **synthetic}

    monkeypatch.setattr(common, "load_task_config", load_with_synthetic_pins)
    assert prepare.build_processed(config, config_path=CONFIG_PATH, workers=1) == 0
    return config


def test_process_writes_entities_pair_tables_and_provenance(processed):
    config = processed
    entities = common.entities_dir(config)
    assert sorted(p.name for p in entities.iterdir()) == ["ligand.pt", "qc_entities.json", "qc_ligand.tsv", "qc_rna.tsv",
                                                          "rna.pt"]
    qc = json.loads((entities / "qc_entities.json").read_text())
    assert qc["rna"]["rnas"] == 6 and qc["ligand"]["ligands"] == 12 and qc["ligand"]["flags"]["multi_fragment"] == 1
    assert sum(qc["ligand"]["embedding"].values()) == 12 and qc["rna"]["totals"]["nucleotides_missing_backbone"] == 6
    for tag in config["split_tags"]:
        for split in config["splits"]:
            pairs = common.ProcessedPairs(common.processed_dir(config, tag) / f"{split}.pt")
            assert len(pairs) == config["expected_counts"][tag][split]
            assert int(pairs.labels.sum()) == config["expected_positives"][tag][split]
            assert pairs.split_tag == tag and pairs.split == split and pairs.labels.shape == (len(pairs), 1)
            summary = json.loads((common.processed_dir(config, tag) / f"qc_{split}.json").read_text())
            assert summary["pairs"] == len(pairs) and ("prior_baselines" in summary) == (split != "train")
    runs = json.loads(common.task_paths(config)["provenance"].read_text())["runs"]
    kinds = [run["kind"] for run in runs]
    assert kinds.count("process_entities") == 1 and kinds.count("process") == 4


def test_processed_pairs_expose_entity_views_and_pair_ids(processed):
    config = processed
    pairs = common.ProcessedPairs(common.processed_dir(config, "both") / "test.pt")
    assert len(pairs) == 2 and sorted(pairs.ids) == sorted(
        f"RNA_F|{sorted(helpers.SMILES).index(helpers.SMILES[l])}" for l in helpers.TEST_LIGANDS)
    assert len(pairs.rna_view) == 1 and len(pairs.ligand_view) == 2 and list(pairs.rna_position) == [0, 0]
    assert pairs.PAIR and list(pairs.sample_chain) == [0, 1]
    rna = np.arange(3, dtype=np.float32).reshape(1, 3)
    ligand = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    features = pairs.pair_embeddings(rna, ligand)
    assert features.shape == (2, 9) and np.allclose(features[1], [0, 1, 2, 4, 5, 6, 0, 5, 12])
    assert pairs.rna_view.chain_embeddings(rna).shape == (1, 3)
    with pytest.raises(ValueError, match="expected 1 entity embeddings"):
        pairs.rna_view.chain_embeddings(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="one shape"):
        common.pair_features(np.zeros((2, 3)), np.zeros((2, 4)))


def test_ligand_entities_keep_salts_and_heavy_atoms_only(processed):
    config = processed
    entities = common.load_entities(common.entities_dir(config))
    index = entities.smiles.index("CC(=O)[O-].[Na+]")
    ligand = entities.ligand(index)
    assert sorted(ligand.elements) == ["C", "C", "Na", "O", "O"] and ligand.positions.shape == (5, 3)
    assert "H" not in {e for i in range(len(entities.smiles)) for e in entities.ligand(i).elements}
    assert entities.smiles == sorted(entities.smiles)


def test_process_prior_baselines_match_a_manual_lookup(processed):
    config = processed
    summary = json.loads((common.processed_dir(config, "random") / "qc_test.json").read_text())
    train = common.ProcessedPairs(common.processed_dir(config, "random") / "train.pt")
    test = common.ProcessedPairs(common.processed_dir(config, "random") / "test.pt")
    scores, unseen = baselines.rate_lookup_scores(train.rna_index, train.labels[:, 0], test.rna_index)
    expected = M.evaluate_pair_classification(test.labels[:, 0], scores)
    block = summary["prior_baselines"]["rna_rate_lookup"]
    assert block["roc_auc"] == pytest.approx(expected["roc_auc"]) and block["unseen_pairs"] == int(unseen.sum()) == 0
    rna_split = common.ProcessedPairs(common.processed_dir(config, "rna") / "test.pt")
    unseen_block = json.loads((common.processed_dir(config, "rna") / "qc_test.json").read_text())["prior_baselines"]
    assert unseen_block["rna_rate_lookup"]["unseen_pairs"] == len(rna_split) and unseen_block["rna_rate_lookup"]["roc_auc"] == 0.5


def test_process_refuses_to_overwrite_and_writes_nothing_new(processed):
    config = processed
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        prepare.build_processed(config, config_path=CONFIG_PATH, workers=1)
    with pytest.raises(ValueError, match="unknown split tags"):
        prepare.build_processed(config, config_path=CONFIG_PATH, tags=["nope"])


def test_process_dry_run_writes_nothing(tree):
    config, _ = tree
    assert prepare.build_processed(config, config_path=CONFIG_PATH, dry_run=True) == 0
    assert not common.task_paths(config)["processed"].exists()


def test_process_counts_a_failed_embedding_instead_of_dropping_the_ligand(tree, monkeypatch):
    config, _ = tree
    real = prepare.generate_conformer

    def failing(smiles, *, config, where):
        if smiles == "CCBr":
            heavy, _positions, total, _status, _mmff = real(smiles, config=config, where=where)
            return heavy, np.zeros((len(heavy), 3), np.float32), total, "failed_2d_fallback", "skipped_2d_fallback"
        return real(smiles, config=config, where=where)

    monkeypatch.setattr(prepare, "generate_conformer", failing)
    prepare.build_processed(config, config_path=CONFIG_PATH, workers=1)
    qc = json.loads((common.entities_dir(config) / "qc_entities.json").read_text())["ligand"]
    assert qc["embedding"]["failed_2d_fallback"] == 1 and qc["flags"]["flat_conformer"] == 1
    assert len(qc["embedding_failed_indices"]) == 1
    assert common.load_entities(common.entities_dir(config)).ligand_payload["smiles"].__len__() == 12


def test_loader_refuses_changed_entities_and_corrupt_tables(processed):
    config = processed
    path = common.processed_dir(config, "random") / "valid.pt"
    payload = torch.load(path, weights_only=False)

    def rewrite(**changes):
        torch.save({**payload, **changes}, path)

    rewrite(labels=torch.full_like(payload["labels"], 0.5))
    with pytest.raises(ValueError, match="labels must be 0 or 1"):
        common.ProcessedPairs(path)
    rewrite(rna_index=payload["rna_index"] + 100)
    with pytest.raises(ValueError, match="RNA index outside"):
        common.ProcessedPairs(path)
    rewrite(ligand_index=payload["ligand_index"].clone().fill_(0), rna_index=payload["rna_index"].clone().fill_(0))
    with pytest.raises(ValueError, match="occurs twice"):
        common.ProcessedPairs(path)
    rewrite(split_tag="rna")
    with pytest.raises(ValueError, match="lies under"):
        common.ProcessedPairs(path)
    rewrite(schema={**payload["schema"], "revision": "v0"})
    with pytest.raises(ValueError, match="revision"):
        common.ProcessedPairs(path)
    rewrite(schema={**payload["schema"], "entities_sha256": {"rna": "0" * 64, "ligand": "0" * 64}})
    with pytest.raises(ValueError, match="entity files"):
        common.ProcessedPairs(path)
    torch.save({k: v for k, v in payload.items() if k != "labels"}, path)
    with pytest.raises(ValueError, match="lacks 'labels'"):
        common.ProcessedPairs(path)
    torch.save(payload, path)
    common.ProcessedPairs(path)
    ligand_file = common.entities_dir(config) / "ligand.pt"
    ligand = torch.load(ligand_file, weights_only=False)
    ligand["smiles"] = ligand["smiles"][::-1]
    torch.save(ligand, ligand_file)
    with pytest.raises(ValueError, match="entity files"):
        common.ProcessedPairs(path)


def test_rna_entity_samples_decode_like_the_training_loader(processed):
    entities = common.load_entities(common.entities_dir(processed))
    assert entities.rna_ids == list(helpers.RNA_SEQUENCES)
    compact = entities.rna_payload["samples"][0]
    assert list(compact.block_symbols) == list(helpers.RNA_SEQUENCES["RNA_A"])
    assert entities.rna_schema["domain"] == "rna"


# ---------------------------------------------------------------------------
# Metric, baselines, embed pair branch, probe
# ---------------------------------------------------------------------------

def test_pair_metric_matches_sklearn_and_refuses_one_class():
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(1)
    labels = (rng.random(200) < 0.2).astype(int)
    scores = rng.random(200) + labels * 0.3
    block = M.evaluate_pair_classification(labels.reshape(-1, 1), scores)
    assert block["roc_auc"] == pytest.approx(roc_auc_score(labels, scores))
    assert block["prc_auc"] == pytest.approx(average_precision_score(labels, scores))
    assert (block["pairs"], block["positives"]) == (200, int(labels.sum()))
    for bad_labels, bad_scores, message in [(np.zeros(5), np.arange(5.0), "ROC-AUC needs both classes"),
                                            (np.ones(5), np.arange(5.0), "ROC-AUC needs both classes"),
                                            ([0, 1, 2], [0.1, 0.2, 0.3], "0 or 1"),
                                            ([0, 1], [0.1, np.nan], "NaN or inf"), ([0, 1], [0.1], "equal non-empty")]:
        with pytest.raises(ValueError, match=message):
            M.evaluate_pair_classification(bad_labels, bad_scores)


def test_rate_lookup_baseline_and_feature_blocks():
    scores, unseen = baselines.rate_lookup_scores(np.array([0, 0, 1, 1, 1]), np.array([1, 0, 0, 0, 1]), np.array([0, 1, 2]))
    assert scores == pytest.approx([0.5, 1 / 3, 0.4]) and list(unseen) == [False, False, True]
    block = baselines.rate_lookup_baseline(np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0]), np.array([5, 6]), np.array([0, 1]))
    assert block["roc_auc"] == 0.5 and block["unseen_pairs"] == 2
    undefined = baselines.rate_lookup_baseline(np.array([0, 1]), np.array([0, 1]), np.array([0, 1]), np.array([1, 1]))
    assert "undefined" in undefined and undefined["pairs"] == 2
    columns = baselines.block_columns(9)
    assert (columns["rna"], columns["ligand"]) == (slice(0, 3), slice(3, 6))
    with pytest.raises(ValueError, match="3 equal blocks"):
        baselines.block_columns(10)
    with pytest.raises(ValueError, match="non-empty"):
        baselines.rate_lookup_scores(np.array([], dtype=int), np.array([]), np.array([0]))


def test_geometry_domains_of_the_pair_modality_need_rna_and_the_small_molecule_flag():
    from downstream.common import encoder

    assert encoder.geometry_domains("rna_small_molecule") == ("rna", "protein")
    assert encoder.geometry_domains("rna") == ("rna",) and encoder.geometry_domains("small_molecule") == ("protein",)


def test_finetune_refuses_pair_tasks_loudly():
    from downstream import finetune

    with pytest.raises(NotImplementedError, match="pair tasks"):
        finetune.check_args(finetune.argparse.ArgumentParser(), finetune.argparse.Namespace(task="rnalig_robin"))
    parser = finetune.build_parser() if hasattr(finetune, "build_parser") else None
    if parser is not None:
        args = parser.parse_args(["--task", "rnalig_robin", "--model", "x"])
        with pytest.raises(NotImplementedError, match="pair tasks"):
            finetune.run(args)


def _stub_entity_embeddings(monkeypatch, dim=4):
    """``embed_split_mind`` replaced by a deterministic vector per entity (a function of the entity index)."""
    from downstream import embed

    def fake(model, view, device, *, seed, poolings, max_atoms):
        base = {mode: np.stack([np.sin(np.arange(1, dim + 1) * (1 + int(e)) + k) for e in view.indices]).astype(np.float32)
                for k, mode in enumerate(poolings)}
        return base

    monkeypatch.setattr(embed, "embed_split_mind", fake)
    return embed


def test_embed_pair_split_builds_the_r_l_rl_features(processed, monkeypatch):
    embed = _stub_entity_embeddings(monkeypatch)
    pairs = common.ProcessedPairs(common.processed_dir(processed, "mol") / "test.pt")
    arrays, extra = embed.embed_pair_split(None, pairs, "cpu", seed=0, poolings=["mean_atoms"], max_atoms=100)
    features = arrays["mean_atoms"]
    assert features.shape == (len(pairs), 12)
    rna_vec = np.sin(np.arange(1, 5) * (1 + int(pairs.rna_index[0])))
    lig_vec = np.sin(np.arange(1, 5) * (1 + int(pairs.ligand_index[0])))
    assert np.allclose(features[0], np.concatenate([rna_vec, lig_vec, rna_vec * lig_vec]), atol=1e-6)
    assert list(extra) == ["pair_rna_index", "pair_ligand_index"] and len(extra["pair_rna_index"]) == len(pairs)


def test_embed_refuses_a_pair_task_without_a_valid_split_tag():
    from downstream import embed

    for argv in (["--task", "rnalig_robin", "--model", "x"], ["--task", "rnalig_robin", "--model", "x", "--split-tag", "nope"]):
        with pytest.raises(SystemExit):
            embed.main(argv)


def write_pair_embeddings(config, outputs, monkeypatch, model_id="snap"):
    """The embedding files ``downstream.embed`` writes for every split tag (stubbed encoder, real processed data)."""
    import hashlib as _hashlib

    from downstream.common.registry import embeddings_path
    from ledger_helpers import SHA_A, card

    embed = _stub_entity_embeddings(monkeypatch)
    card(outputs, model_id, SHA_A)
    for tag in config["split_tags"]:
        for split in config["splits"]:
            source = common.processed_dir(config, tag) / f"{split}.pt"
            pairs = common.ProcessedPairs(source)
            arrays, extra = embed.embed_pair_split(None, pairs, "cpu", seed=0, poolings=["mean_atoms"], max_atoms=100)
            out = embeddings_path(config["task"], model_id, f"{tag}.{split}", root=outputs)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, chains=np.array(pairs.chains), labels=pairs.labels, emb_mean_atoms=arrays["mean_atoms"], **extra)
            out.with_suffix(".json").write_text(json.dumps({
                "task": config["task"], "split": split, "split_tag": tag, "model_id": model_id, "snapshot": model_id,
                "sha256": SHA_A, "random_init": False, "processed": str(source), "poolings": ["mean_atoms"], "chains": len(pairs),
                "processed_sha256": _hashlib.sha256(source.read_bytes()).hexdigest(), "git": "test",
                "embedding_sha256": _hashlib.sha256(out.read_bytes()).hexdigest(),
                "entities_sha256": dict(pairs.schema["entities_sha256"])}))


def test_probe_trains_pair_heads_and_stores_the_prior_baselines(processed, tmp_path, monkeypatch):
    from downstream import probe

    outputs = tmp_path / "outputs"
    write_pair_embeddings(processed, outputs, monkeypatch)
    for head in ("linear", "mlp"):
        code = probe.main(["--task", "rnalig_robin", "--model-id", "snap", "--head", head, "--split-tag", "rna",
                           "--seeds", "0", "--outputs-root", str(outputs), "--data-root", str(processed["data_root"])])
        assert code == 0
        directory = outputs / "downstream/rnalig_robin/snap" / f"{head}_probe.rna.mean_atoms" / "seed0"
        metrics = json.loads((directory / "metrics.json").read_text())
        assert metrics["kind"] == "pair_classification" and metrics["protocol"] == f"{head}_probe.rna"
        assert metrics["split_tag"] == "rna" and metrics["representation"] is None
        assert 0.0 <= metrics["test"]["all"]["roc_auc"] <= 1.0 and metrics["test"]["all"]["pairs"] == 12
        assert 0.0 <= metrics["val"]["prc_auc"] <= 1.0
        subsets = metrics["test"]["subsets"]
        assert sorted(subsets) == ["baseline_ligand_only", "baseline_ligand_rate", "baseline_rna_only", "baseline_rna_rate"]
        assert subsets["baseline_rna_rate"]["roc_auc"] == 0.5 and subsets["baseline_rna_rate"]["unseen_pairs"] == 12
        # rna split: every ligand of the test pairs occurs in train, so the ligand frequency prior is a real predictor
        assert subsets["baseline_ligand_rate"]["unseen_pairs"] == 0 and subsets["baseline_ligand_rate"]["pairs"] == 12
        assert subsets["baseline_ligand_rate"]["roc_auc"] != 0.5
        assert all("roc_auc" in block for block in subsets.values())
        predictions = np.load(directory / "predictions.npz")
        assert predictions["test_scores"].shape == (12,) and len(predictions["test_chains"]) == 12
        assert (directory / "head.pt").is_file() and (directory / "run.log").read_text().count("[baseline_rna_only]") > 0
    with pytest.raises(SystemExit):   # the split tag is required
        probe.main(["--task", "rnalig_robin", "--model-id", "snap", "--head", "linear", "--outputs-root", str(outputs)])
    with pytest.raises(SystemExit):
        probe.main(["--task", "rnalig_robin", "--model-id", "snap", "--head", "linear", "--split-tag", "nope",
                    "--outputs-root", str(outputs)])


def test_pair_ranking_uses_logits_so_saturated_probabilities_do_not_tie(tmp_path):
    from downstream import probe
    from downstream.common.metrics import evaluate_pair_classification

    head = torch.nn.Linear(1, 1, bias=False)
    head.weight.data.fill_(1.0)
    features = torch.tensor([[20.0], [40.0]])
    labels = np.array([0.0, 1.0])
    scores = probe.predict(head, features, kind="pair_classification")
    assert scores.dtype == np.float64 and scores.tolist() == [20.0, 40.0]
    assert evaluate_pair_classification(labels, scores)["roc_auc"] == 1.0
    saturated = torch.sigmoid(head(features)).detach().squeeze(-1).numpy()          # the former float32 convention
    assert saturated[0] == saturated[1] and evaluate_pair_classification(labels, saturated)["roc_auc"] == 0.5
    assert probe.validation_score("pair_classification", labels.reshape(-1, 1), scores.reshape(-1, 1)) == 1.0
    path = tmp_path / "predictions.npz"
    probe.save_predictions(path, "pair_classification", test_chains={"test": ["a", "b"]}, test_labels={"test": labels},
                           test_scores={"test": scores}, val_scores=scores)
    saved = np.load(path)
    assert saved["test_logits"].tolist() == [20.0, 40.0] and saved["valid_logits"].tolist() == [20.0, 40.0]
    assert saved["test_scores"].dtype == np.float32 and saved["test_scores"][0] == saved["test_scores"][1] == 1.0


def test_probe_pair_scores_loss_and_validation_rule():
    from downstream import probe

    assert np.allclose(probe.output_scores(torch.zeros(3, 1), kind="pair_classification"), 0.0)   # logits, not probabilities
    assert probe.output_scores(torch.zeros(3, 1), kind="pair_classification").shape == (3,)
    assert isinstance(probe.build_loss("pair_classification", {}), torch.nn.BCEWithLogitsLoss)
    with pytest.raises(ValueError, match="bce loss only"):
        probe.build_loss("pair_classification", {"loss": "mse"})
    labels = np.array([[0.0], [1.0], [1.0], [0.0]], np.float32)
    assert probe.validation_score("pair_classification", labels, np.array([0.1, 0.9, 0.8, 0.2])) == 1.0
    assert probe.validation_score("pair_classification", np.zeros((3, 1), np.float32), np.array([0.1, 0.2, 0.3])) == -np.inf
    assert probe.validation_label("pair_classification", 0.7) == ("val_roc_auc", 0.7)
    with pytest.raises(ValueError, match="both classes"):
        probe.evaluate_task("pair_classification", {}, train_labels=labels, val_labels=np.zeros((3, 1)),
                            val_scores=np.array([0.1, 0.2, 0.3]), test_labels={"test": labels},
                            test_scores={"test": np.array([0.1, 0.9, 0.8, 0.2])}, subsets={})


# ---------------------------------------------------------------------------
# Ledger, catalog, report and run_all integration
# ---------------------------------------------------------------------------

def test_catalog_declares_the_four_split_protocols_and_both_metrics():
    from downstream import ledger

    catalog = ledger.load_catalog()
    for name in RNALIG_TASKS:
        spec = catalog["tasks"][name]
        assert spec["kind"] == "pair_classification" and spec["family"] == "rna_ligand"
        assert spec["required_protocols"] == [f"mlp_probe.{t}" for t in ("random", "rna", "mol", "both")]
        assert {(c["subset"], c["metric"]) for c in spec["required"]} == {
            ("all", "roc_auc"), ("all", "prc_auc"), ("baseline_rna_rate", "roc_auc"), ("baseline_ligand_rate", "roc_auc")}
        assert [c["subset"] for c in spec["summary_context"]] == ["baseline_rna_rate", "baseline_ligand_rate"]
        assert spec["summary_protocol"] == "mlp_probe.random" and spec["primary"]["metric"] == "roc_auc"


def test_catalog_refuses_protocol_split_tags_that_do_not_match_the_protocols(tmp_path):
    import yaml

    from downstream import ledger

    values = yaml.safe_load(ledger.CATALOG_PATH.read_text())
    values["tasks"]["rnalig_robin"]["protocol_split_tags"] = ["random", "rna"]
    path = tmp_path / "catalog.yaml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="protocol_split_tags"):
        ledger.load_catalog(path)


def test_run_all_expands_tag_units_and_refuses_pair_finetuning(monkeypatch):
    from downstream import ledger, run_all

    units, explicit = run_all.expand_tasks("rnalig_robin,ec", ledger.load_catalog())
    assert explicit and [u.key for u in units if u.task == "rnalig_robin"] == [f"rnalig_robin.{t}" for t in ("random", "rna", "mol", "both")]
    assert all(u.tagged and u.representation is None for u in units if u.task == "rnalig_robin")
    assert run_all.Unit("npass_ptp1b", "seed0").protocol("mlp") == "mlp_probe"       # per-seed splits: no tag in the protocol
    assert run_all.Unit("lba", "identity30", "joint").protocol("linear") == "linear_probe.identity30.joint"
    plan = {"failed": [], "finetune": [], "finetune_done": []}
    run_all._plan_finetune(plan, units[-1], {"kind": "pair_classification", "processed": {}}, None, seeds=[0], outputs_root=None)
    assert plan["failed"] and "not implemented" in plan["failed"][0][1]


@pytest.fixture()
def pair_results(processed, tmp_path, monkeypatch):
    """Probe results of the synthetic snapshot for all four tags (mlp head, seeds 0 and 1) and the ledger of them."""
    from downstream import ledger, probe
    outputs = tmp_path / "outputs"
    write_pair_embeddings(processed, outputs, monkeypatch)
    for tag in processed["split_tags"]:
        probe.main(["--task", "rnalig_robin", "--model-id", "snap", "--head", "mlp", "--split-tag", tag, "--seeds", "0", "1",
                    "--outputs-root", str(outputs), "--data-root", str(processed["data_root"])])
    root = tmp_path / "results"
    ledger.ingest(root, outputs_root=outputs)
    return root, outputs


def test_ledger_ingests_pair_results_with_the_split_tag_and_baseline_rows(pair_results):
    from downstream import ledger

    root, _ = pair_results
    rows = [r for r in ledger.read_records(root, "measurements") if r["task"] == "rnalig_robin"]
    assert {r["protocol_id"] for r in rows} == {f"mlp_probe.{t}" for t in ("random", "rna", "mol", "both")}
    assert {r["split_tag"] for r in rows} == {"random", "rna", "mol", "both"} and {r["representation"] for r in rows} == {None}
    cells = {(r["eval_split"], r["subset"], r["metric"]) for r in rows}
    assert {("test", "all", "roc_auc"), ("test", "all", "prc_auc"), ("val", "all", "roc_auc"),
            ("test", "baseline_rna_rate", "roc_auc"), ("test", "baseline_ligand_only", "prc_auc"),
            ("test", "baseline_rna_only", "roc_auc")} <= cells
    primary = [r for r in rows if r["is_primary"]]
    assert primary and {r["metric"] for r in primary} == {"roc_auc"}
    row = next(r for r in rows if (r["eval_split"], r["subset"], r["metric"], r["run_seed"], r["protocol_id"])
               == ("test", "all", "roc_auc", 0, "mlp_probe.random"))
    assert row["n_samples"] == 14 and row["task_family"] == "rna_ligand" and row["data_revision"] == "v1"
    assert row["context"]["positives"] == 4 and row["direction"] == "higher"
    unseen = next(r for r in rows if (r["subset"], r["protocol_id"], r["metric"]) == ("baseline_rna_rate", "mlp_probe.rna", "roc_auc"))
    assert unseen["value"] == 0.5 and unseen["context"]["unseen_pairs"] == 12


def test_reports_show_baselines_missing_cells_and_split_matched_literature(pair_results):
    from downstream import ledger_report

    root, _ = pair_results
    root.joinpath("literature").mkdir()
    header = ",".join(ledger_report.LITERATURE_COLUMNS)

    def line(tag, value):
        return (f'rnalig_robin,Paper,ModelX,roc_auc,test,all,{value},,fraction,"end-to-end",,'
                f'"split_tag={tag}; single seed",p.pdf,3,Table 3')

    root.joinpath("literature", "literature.csv").write_text("\n".join([header, line("random", 0.71), line("rna", 0.62)]) + "\n")
    state = ledger_report.load_state(root)
    text, _ = ledger_report.task_report(state, "rnalig_robin")
    assert text.count("### Setting") == 4 and "baseline_rna_rate" in text and "baseline_ligand_only" in text
    random_section = text.split("### Setting")[1:]
    by_tag = {("random" if "split_tag=random" in s else "rna" if "split_tag=rna" in s else "other"): s for s in random_section}
    assert "0.71 fraction (ModelX" in by_tag["random"] and "0.62" not in by_tag["random"]
    assert "0.62 fraction (ModelX" in by_tag["rna"]
    mol = next(s for s in random_section if "split_tag=mol" in s)
    assert "ModelX" not in mol
    assert ledger_report.missing_cells(state, ["snap"], ["rnalig_robin"]) == []
    missing = ledger_report.missing_cells(state, ["other_model"], ["rnalig_robin"])
    assert len(missing) == 4 * 4 and {m["metric"] for m in missing} == {"roc_auc", "prc_auc"}
    assert {m["subset"] for m in missing} == {"all", "baseline_rna_rate", "baseline_ligand_rate"}
    assert {m["protocol_id"] for m in missing} == {f"mlp_probe.{t}" for t in ("random", "rna", "mol", "both")}
    assert all(m["category"] == "MISSING:model-not-in-ledger" for m in missing)
    assert "SPLIT_TAG=" in ledger_report._hint("rnalig_robin", "snap", "mlp_probe.rna", "MISSING:not-run")
    summary = ledger_report.summary_page(state, ["snap"])
    assert "rnalig_robin" in summary and "0.71 fraction (ModelX" in summary
    row = next(line for line in summary.splitlines() if line.startswith("| rnalig_robin |"))
    assert "[RNA-rate prior:" in row and "[ligand-rate prior:" in row and "tasks/rnalig_robin.md" in row


def test_ledger_compare_declares_pair_tasks_without_a_bootstrap():
    from downstream import ledger_compare

    assert ledger_compare.metric_fn("pair_classification", "roc_auc", np.array([0, 1]), np.array([0.1, 0.9])) is None


def test_make_targets_select_the_rnalig_module_and_task_lists():
    import re
    import subprocess

    def make(*args):
        out = subprocess.run(["make", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout
        return " ".join(out.replace("\\\n", " ").split())

    tasks = ",".join(RNALIG_TASKS)
    assert re.search(r"^RNALIG_TASKS := (\S+)$", (REPO / "Makefile").read_text(), re.M).group(1) == tasks
    assert f"--tasks {tasks} " in make("-n", "ds-run", "MODEL=m", "GPU=0", "PLAN=1", "TASKS=rnalig")
    assert f"--tasks {tasks},ec " in make("-n", "ds-run", "MODEL=m", "GPU=0", "PLAN=1", "TASKS=rnalig,ec")
    assert "downstream.tasks.rnalig.prepare download --task rnalig_robin" in make("-n", "ds-download", "TASK=rnalig_robin")
    assert "downstream.tasks.rnalig.prepare process --task rnalig --workers 4" in make("-n", "ds-process", "TASK=rnalig", "WORKERS=4")
    assert "downstream.tasks.rnalig.prepare validate --task rnalig_biosensor" in make("-n", "ds-validate", "TASK=rnalig_biosensor")
    assert "SPLIT_TAG=random|rna|mol|both" in make("help")
    embed = make("-n", "ds-embed", "TASK=rnalig_robin", "MODEL=m", "GPU=0", "SPLIT_TAG=rna")
    assert "--task rnalig_robin" in embed and "--split-tag rna" in embed


def test_a_release_that_writes_sequences_with_t_is_read_as_rna(tmp_path, capsys):
    """The Biosensor files spell the sequences in the DNA alphabet while the models name the residues A, C, G, U."""
    config = helpers.synthetic_config(tmp_path)
    extracted = Path(config["source_root"]) / "raw" / "extracted"
    helpers.write_release(extracted)
    base = extracted / "Robin"
    fasta = base / "sequences.fasta"
    fasta.write_text(fasta.read_text().replace("U", "T"))
    for path in base.glob("Robin_*.csv"):
        lines = path.read_text().splitlines()
        path.write_text("\n".join([lines[0]] + [line.split(",", 1)[0].replace("U", "T") + "," + line.split(",", 1)[1]
                                                 for line in lines[1:]]) + "\n")
    _seal(config)
    assert prepare.validate(config) == 0
    out = capsys.readouterr().out
    assert json.loads(out[:out.rindex("}") + 1])["sequences_written_with_t"] == 6
    prepare.build_processed(config, config_path=CONFIG_PATH, workers=1)
    entities = common.load_entities(common.entities_dir(config))
    assert entities.rna_payload["sequences"] == list(helpers.RNA_SEQUENCES.values())
    fasta.write_text(fasta.read_text().replace(helpers.RNA_SEQUENCES["RNA_A"].replace("U", "T"), "GGCATU"))
    with pytest.raises(ValueError, match="mixes T and U"):
        rel.read_fasta(fasta)


# ---------------------------------------------------------------------------
# Embed -> probe checks: the files are found by name, so their content must prove where they come from
# ---------------------------------------------------------------------------

def _probe_args(processed, outputs, tag="rna", head="linear"):
    return ["--task", "rnalig_robin", "--model-id", "snap", "--head", head, "--split-tag", tag, "--seeds", "0",
            "--outputs-root", str(outputs), "--data-root", str(processed["data_root"])]


def _embedding_files(outputs, tag, split):
    from downstream.common.registry import embeddings_path

    npz = embeddings_path("rnalig_robin", "snap", f"{tag}.{split}", root=outputs)
    return npz, npz.with_suffix(".json")


def _reseal(npz):
    """Record the digest of the current bytes of ``npz`` in its sidecar (content checks are then tested on their own)."""
    import hashlib

    _rewrite_json(npz.with_suffix(".json"), embedding_sha256=hashlib.sha256(npz.read_bytes()).hexdigest())


def _rewrite_npz(npz, *, seal=True, **changes):
    with np.load(npz) as data:
        arrays = {key: data[key] for key in data}
    arrays.update(changes)
    np.savez(npz, **arrays)
    if seal:
        _reseal(npz)


@pytest.fixture()
def embedded(processed, tmp_path, monkeypatch):
    outputs = tmp_path / "outputs"
    write_pair_embeddings(processed, outputs, monkeypatch)
    return processed, outputs


def test_probe_accepts_the_matching_embeddings_and_records_the_embedding_audit(embedded):
    from downstream import probe

    config, outputs = embedded
    assert probe.main(_probe_args(config, outputs)) == 0
    saved = json.loads((outputs / "downstream/rnalig_robin/snap/linear_probe.rna.mean_atoms/seed0/config.json").read_text())
    assert saved["pair_embedding_check"]["split_tag"] == "rna" and sorted(saved["pair_embedding_check"]["splits"]) == ["test", "train", "valid"]


def test_probe_refuses_test_pairs_copied_into_the_train_file(embedded):
    """The leak that used to pass: train = a copy of the test embedding, with the test sidecar copied along."""
    from downstream import probe

    config, outputs = embedded
    (train_npz, train_json), (test_npz, test_json) = _embedding_files(outputs, "rna", "train"), _embedding_files(outputs, "rna", "test")
    train_npz.write_bytes(test_npz.read_bytes())
    train_json.write_text(test_json.read_text())
    with pytest.raises(Exception, match="split|pairs|ids|processed"):
        probe.main(_probe_args(config, outputs))
    assert not list((outputs / "downstream/rnalig_robin/snap").glob("linear_probe*"))


@pytest.mark.parametrize("name,edit,message", [
    ("sidecar of another tag", lambda c, o, r: _rewrite_json(r["train"][1], split_tag="mol"), "disagrees with the request"),
    ("sidecar of another split", lambda c, o, r: _rewrite_json(r["train"][1], split="test"), "disagrees with the request"),
    ("sidecar of another task", lambda c, o, r: _rewrite_json(r["valid"][1], task="rnalig_biosensor"), "disagrees with the request"),
    ("another model", lambda c, o, r: _rewrite_json(r["valid"][1], model_id="other"), "disagrees with the request"),
    ("changed processed hash", lambda c, o, r: _rewrite_json(r["test"][1], processed_sha256="0" * 64), "changed since"),
    ("other checkpoint", lambda c, o, r: _rewrite_json(r["test"][1], sha256="c" * 64), "different checkpoints"),
    ("other entity files", lambda c, o, r: _rewrite_json(r["test"][1], entities_sha256={"rna": "0" * 64, "ligand": "0" * 64}),
     "built against entity files"),
    ("old sidecar without provenance", lambda c, o, r: _drop_json(r["test"][1], "entities_sha256"), "sidecar lacks"),
    ("truncated rows", lambda c, o, r: _truncate(r["train"][0]), "pair ids differ|embedding rows"),
    ("swapped labels", lambda c, o, r: _rewrite_npz(r["valid"][0], labels=1 - np.load(r["valid"][0])["labels"]), "labels differ"),
    ("permuted RNA index", lambda c, o, r: _rewrite_npz(r["train"][0], pair_rna_index=np.roll(np.load(r["train"][0])["pair_rna_index"], 1)),
     "pair_rna_index differs"),
    ("permuted ligand index", lambda c, o, r: _rewrite_npz(r["train"][0], pair_ligand_index=np.load(r["train"][0])["pair_ligand_index"][::-1].copy()),
     "pair_ligand_index differs"),
    ("reordered ids", lambda c, o, r: _rewrite_npz(r["train"][0], chains=np.load(r["train"][0])["chains"][::-1].copy()), "pair ids differ"),
])
def test_probe_refuses_embeddings_that_do_not_match_their_processed_split(embedded, name, edit, message):
    from downstream import probe

    config, outputs = embedded
    files = {split: _embedding_files(outputs, "rna", split) for split in ("train", "valid", "test")}
    edit(config, outputs, files)
    with pytest.raises(ValueError, match=message):
        probe.main(_probe_args(config, outputs))
    assert not list((outputs / "downstream/rnalig_robin/snap").glob("linear_probe*"))


def _rewrite_json(path, **changes):
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


def _drop_json(path, key):
    record = json.loads(path.read_text())
    del record[key]
    path.write_text(json.dumps(record))


def _truncate(npz, *, seal=True):
    with np.load(npz) as data:
        arrays = {key: (data[key][:-1] if data[key].ndim and data[key].shape[0] == len(data["chains"]) else data[key])
                  for key in data}
    np.savez(npz, **arrays)
    if seal:
        _reseal(npz)


@pytest.mark.parametrize("name,edit,message", [
    ("features reversed, digest not updated",
     lambda r: _rewrite_npz(r[0], seal=False, emb_mean_atoms=np.load(r[0])["emb_mean_atoms"][::-1].copy()), "differs from the digest"),
    ("truncated file, digest not updated", lambda r: _truncate(r[0], seal=False), "differs from the digest"),
    ("no digest recorded", lambda r: _drop_json(r[1], "embedding_sha256"), "no digest was recorded"),
    ("non-finite features",
     lambda r: _rewrite_npz(r[0], emb_mean_atoms=np.full_like(np.load(r[0])["emb_mean_atoms"], np.nan)), "non-finite"),
    ("feature vector instead of a matrix",
     lambda r: _rewrite_npz(r[0], emb_mean_atoms=np.load(r[0])["emb_mean_atoms"][:, 0].copy()), "float matrix"),
    ("integer features",
     lambda r: _rewrite_npz(r[0], emb_mean_atoms=np.load(r[0])["emb_mean_atoms"].astype(np.int64)), "float matrix"),
    ("pooling not named by the sidecar", lambda r: _rewrite_json(r[1], poolings=["max_atoms"]), "poolings"),
])
def test_probe_validates_the_feature_bytes_it_consumes(embedded, name, edit, message):
    from downstream import probe

    config, outputs = embedded
    edit(_embedding_files(outputs, "rna", "train"))
    with pytest.raises(ValueError, match=message):
        probe.main(_probe_args(config, outputs))
    assert not list((outputs / "downstream/rnalig_robin/snap").glob("linear_probe*"))


def test_probe_reads_the_features_from_the_verified_bytes(embedded, monkeypatch):
    """The arrays fitted are the ones read once and digested; the file is not opened a second time for features."""
    from downstream import probe

    config, outputs = embedded
    opened = []
    real = np.load

    def counting(path, *args, **kwargs):
        opened.append(str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(probe.np, "load", counting)
    assert probe.main(_probe_args(config, outputs)) == 0
    assert not [p for p in opened if p.endswith(".npz")]


def _sidecar_edit(outputs, **changes):
    for split in ("train", "valid", "test"):
        _rewrite_json(_embedding_files(outputs, "rna", split)[1], **changes)


@pytest.mark.parametrize("changes,message", [
    ({"sha256": "c" * 64}, "checkpoint sha256"),
    ({"snapshot": "other"}, "snapshot 'other'"),
    ({"random_init": True, "init_fingerprint": "f" * 8}, "random_init"),
    ({"init_fingerprint": "f" * 8}, "random-initialization fields"),
])
def test_probe_binds_the_sidecar_checkpoint_to_the_requested_snapshot(embedded, changes, message):
    from downstream import probe

    config, outputs = embedded
    _sidecar_edit(outputs, **changes)
    with pytest.raises(ValueError, match=message):
        probe.main(_probe_args(config, outputs))
    assert not list((outputs / "downstream/rnalig_robin/snap").glob("linear_probe*"))


def test_probe_refuses_a_pair_embedding_whose_snapshot_card_is_missing(embedded):
    from downstream import probe

    config, outputs = embedded
    (outputs / "models/snap/card.json").unlink()
    with pytest.raises(FileNotFoundError):
        probe.main(_probe_args(config, outputs))


def test_model_identity_follows_the_explicit_init_mode():
    from downstream.tasks.rnalig import embedding_check as ec

    assert ec.model_identity("snap", random_init=False) == "snap"
    assert ec.model_identity("snap.random_init", random_init=False) == "snap.random_init"
    assert ec.model_identity("snap.random_init", random_init=True) == "snap"
    assert ec.model_identity("snap.random_init_s7", random_init=True, init_seed=7) == "snap"
    assert ec.model_identity("x.random_init.random_init", random_init=True) == "x.random_init"
    for model_id, seed in (("snap.random_initx", 0), ("snap.random_init", 7), (".random_init", 0), ("snap", 0)):
        with pytest.raises(ec.EmbeddingCheckError, match="not a random-init id"):
            ec.model_identity(model_id, random_init=True, init_seed=seed)
    with pytest.raises(ec.EmbeddingCheckError, match="needs the random-init mode"):
        ec.model_identity("snap", random_init=False, init_seed=3)
    record = {"snapshot": "snap", "sha256": "a" * 64, "random_init": True, "init_seed": 7, "init_fingerprint": "f"}
    request = dict(model_id="snap.random_init_s7", sha256="a" * 64, random_init=True, init_seed=7)
    assert ec.checkpoint_problem(record, **request) is None
    assert "seed" in ec.checkpoint_problem({**record, "init_seed": 8}, **request)
    assert "fingerprint" in ec.checkpoint_problem({k: v for k, v in record.items() if k != "init_fingerprint"}, **request)
    control = {**record, "init_seed": 0}
    assert "explicit random-init mode" in ec.checkpoint_problem(control, model_id="snap.random_init", sha256="a" * 64,
                                                                random_init=False)


def _as_random_control(outputs, model_id, snapshot):
    for tag in ("random", "rna", "mol", "both"):
        for split in ("train", "valid", "test"):
            from downstream.common.registry import embeddings_path

            sidecar = embeddings_path("rnalig_robin", model_id, f"{tag}.{split}", root=outputs).with_suffix(".json")
            _rewrite_json(sidecar, snapshot=snapshot, random_init=True, init_seed=0, init_fingerprint="f" * 16)


def test_probe_resolves_a_pretrained_snapshot_named_like_a_control_by_the_explicit_mode(processed, tmp_path, monkeypatch):
    from downstream import probe
    from ledger_helpers import SHA_A, card

    outputs = tmp_path / "outputs"
    name = "literal.random_init"
    write_pair_embeddings(processed, outputs, monkeypatch, model_id=name)
    args = [*_probe_args(processed, outputs)]
    args[args.index("--model-id") + 1] = name
    assert probe.main(args) == 0
    control = name + ".random_init"
    write_pair_embeddings(processed, outputs, monkeypatch, model_id=control)
    _as_random_control(outputs, control, name)
    card(outputs, name, SHA_A)
    control_args = [*_probe_args(processed, outputs)]
    control_args[control_args.index("--model-id") + 1] = control
    with pytest.raises(ValueError, match="explicit random-init mode"):
        probe.main(control_args)
    assert probe.main([*control_args, "--random-init"]) == 0
    saved = json.loads(next((outputs / "downstream/rnalig_robin" / control).glob("linear_probe*/seed0/config.json"))
                       .read_text())
    assert saved["args"]["random_init"] is True and saved["embeddings"]["train"]["snapshot"] == name
    with pytest.raises(FileNotFoundError, match="'literal'"):  # the control of a snapshot 'literal' that does not exist
        probe.main([*args, "--random-init"])
    with pytest.raises(SystemExit):
        probe.main([*args, "--init-seed", "3"])


def test_probe_audits_the_sidecar_generation_whose_bytes_it_verified(embedded, monkeypatch):
    """A sidecar replaced after the bytes were verified must not reach the audit or the saved run config."""
    from downstream import probe
    from downstream.tasks.rnalig import embedding_check

    config, outputs = embedded
    npz, sidecar = _embedding_files(outputs, "rna", "train")
    verified_digest = json.loads(sidecar.read_text())["embedding_sha256"]
    original = embedding_check.load_verified

    def verify_then_replace(path, record):
        arrays = original(path, record)
        if Path(path) == npz:
            _rewrite_json(sidecar, embedding_sha256="f" * 64)
        return arrays

    monkeypatch.setattr(embedding_check, "load_verified", verify_then_replace)
    assert probe.main(_probe_args(config, outputs)) == 0
    saved = json.loads(next((outputs / "downstream/rnalig_robin/snap").glob("linear_probe*/seed0/config.json")).read_text())
    assert saved["embeddings"]["train"]["embedding_sha256"] == verified_digest
    assert saved["pair_embedding_check"]["splits"]["train"]["embedding_sha256"] == verified_digest


def test_embed_records_the_feature_digest_and_the_probe_accepts_the_published_set(processed, tmp_path, monkeypatch):
    """``downstream.embed`` on a pair task (stubbed encoder, CUDA check bypassed) writes digest, poolings and checkpoint hash."""
    import hashlib

    from downstream import embed, probe
    from ledger_helpers import card

    outputs = tmp_path / "outputs"
    (outputs / "models" / "snap").mkdir(parents=True)
    (outputs / "models" / "snap" / "model.ckpt").write_bytes(b"synthetic checkpoint")
    sha = hashlib.sha256(b"synthetic checkpoint").hexdigest()
    card(outputs, "snap", sha)
    _stub_entity_embeddings(monkeypatch)
    monkeypatch.setattr(embed.mind_encoder, "load_mind_encoder", lambda *args, **kwargs: object())
    monkeypatch.setattr(embed, "enable_deterministic_algorithms", lambda: None)
    assert embed.main(["--task", "rnalig_robin", "--model", "snap", "--split-tag", "rna", "--device", "cuda:0",
                       "--outputs-root", str(outputs), "--data-root", str(processed["data_root"])]) == 0
    for split in ("train", "valid", "test"):
        npz, sidecar = _embedding_files(outputs, "rna", split)
        record = json.loads(sidecar.read_text())
        assert record["embedding_sha256"] == hashlib.sha256(npz.read_bytes()).hexdigest()
        assert record["sha256"] == sha and record["snapshot"] == "snap" and record["poolings"]
    assert probe.main(_probe_args(processed, outputs)) == 0


def _planner_state(config, outputs, model_sha="a" * 64):
    from downstream import run_all
    from downstream.run_all import ModelPlan, Unit

    unit = Unit("rnalig_robin", "rna", tagged=True)
    splits = ["train", "valid", "test"]
    info = {"modality": "rna_small_molecule", "kind": "pair_classification", "splits": splits, "replicated": False,
            "pooling": "mean_atoms", "processed": {s: common.processed_dir(config, "rna") / f"{s}.pt" for s in splits}}
    model = ModelPlan("snap", "snap", model_sha, ["rna", "unimol"], "snapshot exists")
    return run_all.plan_units([unit], True, model, heads=["linear"], seeds=[0], outputs_root=outputs,
                              describe=lambda u: info)


def test_planner_counts_an_embedding_as_done_only_for_the_requested_checkpoint_and_the_recorded_bytes(embedded):
    config, outputs = embedded
    plan = _planner_state(config, outputs)
    assert len(plan["embed_done"]) == 1 and not plan["failed"]
    bad = _planner_state(config, outputs, model_sha="b" * 64)
    assert not bad["embed_done"] and "checkpoint sha256" in bad["failed"][0][1]
    _truncate(_embedding_files(outputs, "rna", "train")[0], seal=False)
    truncated = _planner_state(config, outputs)
    assert not truncated["embed_done"] and "differs from the digest" in truncated["failed"][0][1]


def test_planner_refuses_a_cached_pair_embedding_with_other_entity_files(embedded):
    config, outputs = embedded
    _rewrite_json(_embedding_files(outputs, "rna", "train")[1], entities_sha256={"rna": "1" * 64, "ligand": "2" * 64})
    plan = _planner_state(config, outputs)
    assert not plan["embed_done"] and "built against entity files" in plan["failed"][0][1]


def test_planner_takes_the_init_mode_from_the_model_plan_not_the_name(embedded, monkeypatch):
    from downstream import run_all
    from downstream.run_all import ModelPlan, Unit

    config, outputs = embedded
    name = "literal.random_init"
    write_pair_embeddings(config, outputs, monkeypatch, model_id=name)
    unit = Unit("rnalig_robin", "rna", tagged=True)
    splits = ["train", "valid", "test"]
    info = {"modality": "rna_small_molecule", "kind": "pair_classification", "splits": splits, "replicated": False,
            "pooling": "mean_atoms", "processed": {s: common.processed_dir(config, "rna") / f"{s}.pt" for s in splits}}

    def plan(model):
        return run_all.plan_units([unit], True, model, heads=["linear"], seeds=[0], outputs_root=outputs,
                                  describe=lambda u: info)

    pretrained = ModelPlan(name, name, "a" * 64, ["rna", "unimol"], "snapshot exists")
    assert plan(pretrained)["embed_done"] == [unit]
    control_of_literal = ModelPlan("literal", name, "a" * 64, ["rna", "unimol"], "snapshot exists", random_init=True)
    refused = plan(control_of_literal)
    assert not refused["embed_done"] and "random_init is False in the sidecar" in refused["failed"][0][1]


def test_embedding_check_disjointness_and_overlap_checks_are_enforced_before_fitting(processed):
    from downstream.tasks.rnalig import embedding_check

    rna = {"train": np.array([0, 1]), "valid": np.array([2]), "test": np.array([3])}
    ligand = {"train": np.array([0, 1]), "valid": np.array([0]), "test": np.array([2])}
    embedding_check.check_disjoint(processed, "rna", rna, ligand)
    with pytest.raises(embedding_check.EmbeddingCheckError, match="rna entities occur in both train and test"):
        embedding_check.check_disjoint(processed, "rna", {**rna, "test": np.array([1])}, ligand)
    with pytest.raises(embedding_check.EmbeddingCheckError, match="ligand entities occur in both train and valid"):
        embedding_check.check_disjoint(processed, "mol", rna, ligand)
    with pytest.raises(embedding_check.EmbeddingCheckError, match="pairs occur in both"):
        embedding_check.check_disjoint(processed, "random", {"train": np.array([0]), "test": np.array([0])},
                               {"train": np.array([5]), "test": np.array([5])})


def test_runner_refuses_a_cached_pair_embedding_that_belongs_to_another_tag_or_data(embedded):
    from downstream.tasks.rnalig import embedding_check

    config, outputs = embedded
    npz, sidecar = _embedding_files(outputs, "mol", "test")
    record = json.loads(sidecar.read_text())
    processed_file = common.processed_dir(config, "mol") / "test.pt"
    kwargs = dict(task="rnalig_robin", tag="mol", split="test", model_id="snap", processed_file=processed_file)
    assert embedding_check.sidecar_problem(record, **kwargs) is None
    assert "disagrees" in embedding_check.sidecar_problem({**record, "split_tag": "rna"}, **kwargs)
    other = common.processed_dir(config, "rna") / "test.pt"
    assert "built from" in embedding_check.sidecar_problem(record, **{**kwargs, "processed_file": other})
    assert "changed since" in embedding_check.sidecar_problem({**record, "processed_sha256": "1" * 64}, **kwargs)


def test_ledger_refuses_results_whose_tag_protocol_and_embeddings_disagree(pair_results):
    from downstream import ledger

    root, outputs = pair_results
    metrics_path = outputs / "downstream/rnalig_robin/snap/mlp_probe.rna.mean_atoms/seed0/metrics.json"
    catalog = ledger.load_catalog()
    original = metrics_path.read_text()
    metrics_path.write_text(json.dumps({**json.loads(original), "split_tag": "mol"}))
    with pytest.raises(ValueError, match="fixed split tags"):
        ledger.flatten_run(metrics_path, catalog, outputs)
    metrics_path.write_text(original)
    config_path = metrics_path.with_name("config.json")
    config_text = config_path.read_text()
    config = json.loads(config_text)
    config["embeddings"]["test"]["split_tag"] = "random"
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="embedding record"):
        ledger.flatten_run(metrics_path, catalog, outputs)
    config_path.write_text(config_text)
    rows, _ = ledger.flatten_run(metrics_path, catalog, outputs)
    assert rows


def _flatten_with(pair_results, edit):
    """``flatten_run`` of the mlp/rna seed 0 result after ``edit(config)`` on its config.json."""
    from downstream import ledger

    _, outputs = pair_results
    metrics_path = outputs / "downstream/rnalig_robin/snap/mlp_probe.rna.mean_atoms/seed0/metrics.json"
    config_path = metrics_path.with_name("config.json")
    original = config_path.read_text()
    config = json.loads(original)
    edit(config)
    config_path.write_text(json.dumps(config))
    try:
        return ledger.flatten_run(metrics_path, ledger.load_catalog(), outputs)
    finally:
        config_path.write_text(original)


def _copy_test_record_into_train(config):
    config["embeddings"]["train"] = dict(config["embeddings"]["test"])
    config["pair_embedding_check"]["splits"]["train"] = dict(config["pair_embedding_check"]["splits"]["test"])


def test_ledger_accepts_the_audited_pair_result_and_refuses_one_without_its_record(pair_results):
    rows, _ = _flatten_with(pair_results, lambda config: None)
    assert rows and not any("pair_embedding_digest" in row["missing_provenance"] for row in rows)
    with pytest.raises(ValueError, match="has none"):
        _flatten_with(pair_results, lambda config: config.pop("pair_embedding_check"))


@pytest.mark.parametrize("name,edit,message", [
    ("train record copied from test, audit kept", _copy_test_record_into_train, "built from|for split"),
    ("train record copied from test, audit removed",
     lambda c: (_copy_test_record_into_train(c), c.pop("pair_embedding_check")), "has none"),
    ("train record claims the test split",
     lambda c: c["embeddings"]["train"].update(split="test"), "for split 'test'"),
    ("processed basename of another split",
     lambda c: c["embeddings"]["train"].update(processed=c["embeddings"]["train"]["processed"].replace("train.pt", "test.pt")),
     "built from 'test.pt'"),
    ("a split missing from both records",
     lambda c: (c["embeddings"].pop("valid"), c["pair_embedding_check"]["splits"].pop("valid")), "exactly"),
    ("an extra split", lambda c: c["embeddings"].update(extra=dict(c["embeddings"]["test"])), "exactly"),
    ("audit of another tag", lambda c: c["pair_embedding_check"].update(split_tag="mol"), "not for this result"),
    ("audit of another checkpoint", lambda c: c["pair_embedding_check"].update(checkpoint_sha256="d" * 64), "checkpoint sha256"),
    ("processed hash differs from the audit",
     lambda c: c["embeddings"]["test"].update(processed_sha256="e" * 64), "processed file hash"),
    ("feature digest differs from the audit",
     lambda c: c["embeddings"]["test"].update(embedding_sha256="e" * 64), "feature digest"),
    ("audit names another processed file",
     lambda c: c["pair_embedding_check"]["splits"]["test"].update(processed_file="train.pt"), "audit names processed file"),
    ("two splits share one embedding file",
     lambda c: (c["embeddings"]["train"].update(embedding_sha256=c["embeddings"]["test"]["embedding_sha256"]),
                c["pair_embedding_check"]["splits"]["train"].update(embedding_sha256=c["embeddings"]["test"]["embedding_sha256"])),
     "share one embedding_sha256"),
])
def test_ledger_refuses_pair_results_whose_records_disagree_with_the_audit(pair_results, name, edit, message):
    with pytest.raises(ValueError, match=message):
        _flatten_with(pair_results, edit)


def _set_audit_field(config, field, value, splits=("test",)):
    for split in splits:
        config["pair_embedding_check"]["splits"][split][field] = value


@pytest.mark.parametrize("name,edit,message", [
    ("audit feature digests set to null with records lacking theirs",
     lambda c: [(_set_audit_field(c, "embedding_sha256", None, PAIR_SPLIT_NAMES), c["embeddings"][s].pop("embedding_sha256"))
                for s in PAIR_SPLIT_NAMES], "embedding_sha256 None is not a SHA-256"),
    ("record feature digest missing", lambda c: c["embeddings"]["test"].pop("embedding_sha256"), "feature digest"),
    ("processed digest not hexadecimal",
     lambda c: (_set_audit_field(c, "processed_sha256", "x" * 64), c["embeddings"]["test"].update(processed_sha256="x" * 64)),
     "processed_sha256 'x+' is not a SHA-256"),
    ("processed digests null in audit and record",
     lambda c: (_set_audit_field(c, "processed_sha256", None), c["embeddings"]["test"].update(processed_sha256=None)),
     "processed_sha256 None is not a SHA-256"),
    ("zero pairs", lambda c: (_set_audit_field(c, "pairs", 0), c["embeddings"]["test"].update(chains=0)),
     "pair count 0 is not a positive integer"),
    ("boolean pair count", lambda c: (_set_audit_field(c, "pairs", True), c["embeddings"]["test"].update(chains=True)),
     "pair count True is not a positive integer"),
    ("one split of the legacy shape", lambda c: [c["pair_embedding_check"]["splits"]["test"].pop(f)
                                                 for f in ("embedding_sha256", "processed_file")], "split entries have fields"),
    ("audit without the processed file name only",
     lambda c: [c["pair_embedding_check"]["splits"][s].pop("processed_file") for s in PAIR_SPLIT_NAMES],
     "split entries have fields"),
    ("audit with an unknown field", lambda c: _set_audit_field(c, "note", "x", PAIR_SPLIT_NAMES), "split entries have fields"),
])
def test_ledger_refuses_a_current_pair_audit_without_real_digests_and_counts(pair_results, name, edit, message):
    with pytest.raises(ValueError, match=message):
        _flatten_with(pair_results, edit)


PAIR_SPLIT_NAMES = ("train", "valid", "test")


def test_ledger_lists_a_pair_audit_without_feature_digests_as_missing_provenance(pair_results):
    def legacy(config):
        for entry in config["pair_embedding_check"]["splits"].values():
            entry.pop("embedding_sha256"), entry.pop("processed_file")

    rows, _ = _flatten_with(pair_results, legacy)
    assert rows and all("pair_embedding_digest" in row["missing_provenance"] for row in rows)


def test_processed_split_must_name_its_own_split_and_derive_its_ids_from_the_entity_tables(processed):
    path = common.processed_dir(processed, "random") / "valid.pt"
    payload = torch.load(path, weights_only=False)
    torch.save({**payload, "split": "test"}, path)
    with pytest.raises(ValueError, match="holds split 'test'"):
        common.ProcessedPairs(path)
    forged = list(payload["ids"])
    forged[0] = "FORGED|0"
    torch.save({**payload, "ids": forged}, path)
    with pytest.raises(ValueError, match="pair id 'FORGED\\|0' at row 0"):
        common.ProcessedPairs(path)
    torch.save(payload, path)
    assert len(common.ProcessedPairs(path)) == len(payload["ids"])


# ---------------------------------------------------------------------------
# Reporting (downstream.report) and global scheduling
# ---------------------------------------------------------------------------

def test_task_report_handles_pair_probe_results_with_the_prior_baselines(pair_results):
    from downstream import report

    root, outputs = pair_results
    rows = report.collect("rnalig_robin", outputs)
    assert [row["protocol"] for row in rows] == [f"mlp_probe.{t}.mean_atoms" for t in ("both", "mol", "random", "rna")]
    row = next(r for r in rows if r["protocol"].startswith("mlp_probe.rna"))
    assert row["kind"] == "pair_classification" and row["seeds"] == [0, 1] and row["test_pairs"] == [12]
    assert sorted(row["baselines"]) == ["baseline_ligand_only", "baseline_ligand_rate", "baseline_rna_only", "baseline_rna_rate"]
    assert row["baselines"]["baseline_rna_rate"]["unseen_pairs"] == [12] and row["baselines"]["baseline_ligand_rate"]["roc_auc"]
    text = report.to_markdown("rnalig_robin", rows)
    assert "ligand rate ROC-AUC (unseen pairs)" in text and "RNA rate ROC-AUC (unseen pairs)" in text
    assert "mlp_probe.rna.mean_atoms" in text and "No confidence interval" in text
    assert report.main(["--task", "rnalig_robin", "--outputs-root", str(outputs)]) == 0
    assert (outputs / "downstream/rnalig_robin/results.md").read_text() == text
    assert json.loads((outputs / "downstream/rnalig_robin/results.json").read_text())["rows"][0]["kind"] == "pair_classification"


def test_task_report_refuses_pair_results_without_the_prior_baselines(pair_results):
    from downstream import report

    root, outputs = pair_results
    path = next((outputs / "downstream/rnalig_robin/snap").glob("mlp_probe.rna.*/seed0/metrics.json"))
    metrics = json.loads(path.read_text())
    del metrics["test"]["subsets"]["baseline_ligand_rate"]
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="lacks the prior baseline 'baseline_ligand_rate'"):
        report.collect("rnalig_robin", outputs)


def _pair_planning(tmp_path, *, heads, explicit):
    from downstream import run_all
    from downstream.run_all import ModelPlan, Unit

    units = [Unit("rnalig_robin", tag, tagged=True) for tag in ("random", "rna")]
    info = {"modality": "rna_small_molecule", "kind": "pair_classification", "splits": ["train"], "replicated": False,
            "pooling": "mean_atoms", "finetune_pooling": "mean_atoms", "finetune": {"epochs": 1, "head": "mlp", "pooling": "mean_atoms"},
            "finetune_seconds": 1.0, "processed": {"train": tmp_path / "missing.pt"}}
    model = ModelPlan("m", "m", "0" * 64, ["rna", "unimol"], "snapshot exists")
    plan = run_all.plan_units(units, explicit, model, heads=heads, seeds=[0], outputs_root=tmp_path, describe=lambda unit: info)
    return run_all, units, model, plan


def test_global_runs_skip_unsupported_pair_finetuning_instead_of_failing(tmp_path):
    for heads, remaining in ((["finetune"], 0), (["linear", "mlp", "finetune"], 2)):
        run_all, units, model, plan = _pair_planning(tmp_path, heads=heads, explicit=False)
        assert len(plan["mode_skips"]) == 2 and "unsupported mode" in plan["mode_skips"][0][1]
        assert not [f for f in plan["failed"] if "finetune" in f[0]]
        assert len(plan["units"]) == remaining and plan["finetune"] == [] and plan["finetune_done"] == []
        text = run_all.plan_text(model, plan, outputs_root=tmp_path, results_root=None, gpus=["0"], per_gpu=1, probe_jobs=1,
                                 heads=heads, seeds=[0])
        assert "Skipped (unsupported mode):" in text and "SKIPPED  rnalig_robin.random" in text


def test_summary_shows_no_finetune_row_for_units_skipped_as_unsupported(pair_results):
    from downstream import run_all
    from downstream.run_all import ModelPlan, Unit

    root, outputs = pair_results
    config = common.load_task_config(dataset="robin")
    unit = Unit("rnalig_robin", "rna", tagged=True)
    info = {"modality": "rna_small_molecule", "kind": "pair_classification", "splits": ["train"], "replicated": False,
            "pooling": "mean_atoms", "processed": {"train": outputs / "absent.pt"}}
    model = ModelPlan("snap", "snap", "a" * 64, ["rna", "unimol"], "snapshot exists")
    heads = ["mlp", "finetune"]
    plan = run_all.plan_units([unit], False, model, heads=heads, seeds=[0, 1], outputs_root=outputs, describe=lambda u: info)
    assert plan["mode_skips"] and plan["units"] == [unit]
    text, _ = run_all.summary(root, model, plan, heads, [])
    table = [line for line in text.splitlines() if line.startswith("| rnalig_robin")]
    assert any("mlp_probe.rna" in line for line in table)
    assert not [line for line in table if "finetune" in line.split("|")[2]]
    assert any("SKIPPED: unsupported mode" in line for line in table)


def test_a_named_pair_task_with_finetune_is_an_explicit_error(tmp_path):
    run_all, units, model, plan = _pair_planning(tmp_path, heads=["linear", "mlp", "finetune"], explicit=True)
    assert plan["mode_skips"] == [] and len(plan["units"]) == 2
    assert len([f for f in plan["failed"] if f[0].startswith("finetune") and "not implemented" in f[1]]) == 2


def test_probe_only_global_runs_do_not_mention_unsupported_modes(tmp_path):
    run_all, units, model, plan = _pair_planning(tmp_path, heads=["linear", "mlp"], explicit=False)
    assert plan["mode_skips"] == [] and len(plan["units"]) == 2


def test_pair_tasks_declare_why_no_paired_interval_exists():
    from downstream import ledger_compare

    reason = ledger_compare._ci_reason({"eval_split": "test", "subset": "all"}, {"kind": "pair_classification"})
    assert "share RNAs and ligands" in reason


def test_pdb_reader_checks_the_5prime_gap_residue_order_and_closing_records(tmp_path):
    text = helpers.pdb_text("GGCAUC")
    structure = read(text, tmp_path)
    report = structures.completeness(structure)
    assert report["first_nucleotide_missing_backbone"] == ["P", "OP1", "OP2"]
    qc = {"max_incomplete_backbone_per_rna": 1, "backbone_gap_only_at_5prime": True}
    structures.check_completeness("x", report, qc)
    with pytest.raises(ValueError, match="only the phosphate group"):
        structures.check_completeness("x", {**report, "first_nucleotide_missing_backbone": ["O5'"]}, qc)
    swap = {"   2": "   3", "   3": "   2"}
    reordered = "\n".join(line[:22] + swap.get(line[22:26], line[22:26]) + line[26:] if line.startswith("ATOM") else line
                          for line in text.splitlines()) + "\n"
    with pytest.raises(ValueError, match="increasing order"):
        read(reordered, tmp_path)
    second_chain = text.replace("TER\nEND", "TER\n" + "\n".join(text.splitlines()[:3]) + "\nEND")
    with pytest.raises(ValueError, match="after TER"):
        read(second_chain, tmp_path)
