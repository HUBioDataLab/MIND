"""Download, validate and process the RNA-ligand tasks (data-processing CLI, run only on explicit request).

    python -m downstream.tasks.rnalig.prepare download --task rnalig_robin [--data-root DIR]
    python -m downstream.tasks.rnalig.prepare validate --task rnalig_robin|rnalig_biosensor|rnalig
    python -m downstream.tasks.rnalig.prepare process  --task rnalig_robin|rnalig_biosensor|rnalig [--workers N]

``download`` fetches the pinned ``data.tar.gz`` of the GerNA-Bind release into the SHARED ``<source_root>/raw`` (one copy
for both tasks). A new download is written to ``data.tar.gz.partial`` under a lock file and gets its final name only after
size, md5 and sha256 verified; a file already there is checked, never fetched again. The archive is read in ONE streaming
pass that extracts only the allowlisted members (CSVs, fasta, relaxed PDB models, logs) into a staging directory next to
a ``MANIFEST.json`` (size and sha256 of every extracted file, read from the verified archive) and the member list
``archive_members.tsv``; the staging directory becomes ``raw/extracted`` by one rename. Every other member is skipped
without being extracted or loaded: the archive also holds pickles and checkpoints, and a pickle runs code when loaded. A
link, a special file or a path leaving the destination stops the run. An existing ``extracted`` tree is checked against its
manifest (rebuilt from the archive when only the manifest is missing) and must match it file by file. The canonical
digest of the manifest is pinned in task.yaml (``source_file.manifest_sha256``): ``download`` (reuse and rebuild),
``validate`` and ``process`` all refuse a manifest that differs from it, so editing a file and its manifest entry together
is detected. Fetch, extraction, recovery and the download provenance record run under one advisory lock
(``raw/.release.lock``, ``flock``, dropped when the process ends); a second caller, ``--recover`` included, is refused while
a live process holds it. ``--recover`` removes the leftovers of an interrupted download or extraction.
``--rebuild-manifest`` replaces an invalid or half-written manifest of an existing tree, after the archive and every file
of the tree verified against the pins. A record goes to ``<source_root>/provenance.json``. ``--task`` only selects the config.

``validate`` reads the extracted data without writing and checks every contract listed in ``release.py`` and
``structures.py`` (CSV schema and labels, pair sets of the four files, the disjoint entity axes of each split tag, fasta,
PDB sequences and completeness, ligand SMILES) and prints the observed counts. A data set whose counts are not pinned in
task.yaml prints the block to paste there and exits 1.

``process`` runs the same checks, then writes ``<data_root>/processed/entities/<revision>/{rna,ligand}.pt`` (one compact
RNA graph per RNA, one RDKit conformer per SMILES) and, for every split tag, ``processed/<tag>/<revision>/{train,valid,test}.pt``
pair tables with ``qc_<split>.json/.tsv`` and a record in ``<data_root>/provenance.json``. It refuses to overwrite and
raises before writing anything when a target exists. A ligand whose embedding fails is kept (flat 2-D coordinates),
flagged and counted.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import yaml

from data_loading.atom_position_vocab import RARE_ATOMIC_NUMBER
from data_loading.cache_to_pyg import element_to_atomic_number
from downstream.common import rna_graph as rg
from downstream.common.prepare_spec import Archive, DownloadSpec, disk_estimate
from downstream.common.provenance import append_run, record_process_run
from downstream.common.registry import git_commit, sha256_file, write_text_atomic
from downstream.tasks.npass.common import generate_conformer
from downstream.tasks.rnalig import common, release as rel, structures
from downstream.tasks.rnalig.baselines import rate_lookup_baseline

ALL = "rnalig"
CHUNK = 64
COPY_BLOCK = 1 << 20


# ---------------------------------------------------------------------------
# Download: one streaming pass over the archive, allowlisted members only
# ---------------------------------------------------------------------------

def allowlist(configs: Sequence[dict]) -> List[re.Pattern]:
    """Member-name patterns of everything ``download`` may extract (relative to the archive root, ``data/...``).

    Derived from ``archive_layout``: per data set the fasta, the four CSVs, and per RNA directory the relaxed model
    and the log. A pickle, checkpoint, array file or script can never match, which ``extracted_name`` asserts.
    """
    patterns = []
    for config in configs:
        layout = config["archive_layout"]
        base = f"{re.escape(layout['prefix'])}/{re.escape(config['dir'])}"
        patterns.append(re.compile(f"^{base}/{re.escape(layout['fasta'])}$"))
        for tag in config["split_tags"]:
            name = layout["csv"].format(dir=config["dir"], csv=config["csv_names"][tag])
            patterns.append(re.compile(f"^{base}/{re.escape(name)}$"))
        for name in (layout["structure_file"], layout["log_file"]):
            patterns.append(re.compile(f"^{base}/{re.escape(layout['structure_dir'])}/[^/]+/{re.escape(name)}$"))
    return patterns


def extracted_name(member: str, patterns: Sequence[re.Pattern], prefix: str) -> Optional[str]:
    """Path below ``extracted/`` of an allowlisted member (``data/`` stripped), None for any other member."""
    if not any(pattern.match(member) for pattern in patterns):
        return None
    relative = member[len(prefix) + 1:]
    if PurePosixPath(relative).suffix in (".pkl", ".pickle", ".pt", ".pth", ".npz", ".npy", ".py", ".ipynb"):
        raise RuntimeError(f"allowlist matched {member!r}, which is not a data file the task may read")
    return relative


def _digest_block(source, sink=None) -> tuple:
    """``(bytes, sha256)`` of a binary stream read in blocks; the blocks go to ``sink`` when one is given."""
    sha, count = hashlib.sha256(), 0
    for block in iter(lambda: source.read(COPY_BLOCK), b""):
        sha.update(block)
        count += len(block)
        if sink is not None:
            sink.write(block)
    return count, sha.hexdigest()


def extract_allowlisted(archive: Path, destination: Optional[Path], configs: Sequence[dict]) -> dict:
    """Stream ``archive`` once, digest every allowlisted regular file and, with a ``destination``, write it there.

    Returns the audit record: ``members`` (name, bytes, action), ``files`` (path below ``extracted/`` -> bytes and sha256 of
    the content read from the archive) and counts. ``destination=None`` only digests (used to rebuild the manifest of an
    existing tree from the pinned archive). Raises on a link or special member anywhere in the archive, on an absolute
    or ``..`` path, on a duplicated allowlisted member, and when a copied size differs from the header.
    """
    patterns, prefix = allowlist(configs), configs[0]["archive_layout"]["prefix"]
    root = Path(destination).resolve() if destination is not None else None
    members: List[tuple] = []
    files: Dict[str, dict] = {}
    skipped, extracted, seen = Counter(), 0, set()
    with tarfile.open(archive, mode="r|gz") as handle:
        for member in handle:
            name = member.name.rstrip("/")
            parts = PurePosixPath(name).parts
            if name.startswith("/") or ".." in parts:
                raise RuntimeError(f"{archive}: member {member.name!r} has an absolute path or leaves the archive root")
            kind = ("link" if member.islnk() else "symbolic link" if member.issym() else "character device" if member.ischr()
                    else "block device" if member.isblk() else "fifo" if member.isfifo() else None)
            if kind is not None:
                raise RuntimeError(f"{archive}: member {member.name!r} is a {kind}")
            if member.isdir():
                continue
            if not member.isfile():
                raise RuntimeError(f"{archive}: member {member.name!r} is neither a file nor a directory")
            relative = extracted_name(name, patterns, prefix)
            if relative is None:
                skipped[PurePosixPath(name).suffix or "(no suffix)"] += 1
                members.append((name, member.size, "skipped"))
                continue
            if name in seen:
                raise RuntimeError(f"{archive}: allowlisted member {name!r} occurs twice")
            seen.add(name)
            source = handle.extractfile(member)
            if root is None:
                written, digest = _digest_block(source)
            else:
                target = (root / relative).resolve()
                if root not in target.parents:
                    raise RuntimeError(f"{archive}: member {member.name!r} would be written outside {destination}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with open(target, "wb") as out:
                    written, digest = _digest_block(source, out)
            if written != member.size:
                raise RuntimeError(f"{archive}: member {member.name!r} copied {written} bytes, header says {member.size}")
            files[relative] = {"bytes": written, "sha256": digest}
            extracted += 1
            members.append((name, member.size, "extracted"))
    return {"members": members, "files": files, "extracted_files": extracted,
            "skipped_by_suffix": dict(sorted(skipped.items()))}


def check_extraction(config: dict, tree: Path) -> dict:
    """Presence of the data set's fasta, four CSVs and one relaxed model per fasta RNA below ``tree/<Dir>``."""
    base = Path(tree) / config["dir"]
    layout = config["archive_layout"]
    names = [layout["fasta"]] + [layout["csv"].format(dir=config["dir"], csv=config["csv_names"][tag])
                                 for tag in config["split_tags"]]
    missing = [str(base / name) for name in names if not (base / name).is_file()]
    if missing:
        raise RuntimeError(f"extraction lacks {missing}")
    ids, _ = rel.read_fasta(base / layout["fasta"])
    models = sorted(p.parent.name for p in (base / layout["structure_dir"]).glob(f"*/{layout['structure_file']}")
                    if p.is_file() and not p.is_symlink())
    if sorted(ids) != models:
        raise RuntimeError(f"{config['dir']}: fasta ids and relaxed models differ (fasta only "
                           f"{sorted(set(ids) - set(models))[:5]}, models only {sorted(set(models) - set(ids))[:5]})")
    if len(ids) != int(config["rnas"]):
        raise RuntimeError(f"{config['dir']}: {len(ids)} RNAs, task.yaml pins {config['rnas']}")
    return {"rnas": len(ids), "relaxed_models": len(models)}


# ---------------------------------------------------------------------------
# Extraction manifest: what the pinned archive holds, file by file
# ---------------------------------------------------------------------------

MANIFEST_FORMAT = "rnalig_extraction_v1"
MANIFEST_NAME = "MANIFEST.json"
MEMBERS_NAME = "archive_members.tsv"
METADATA_FILES = (MANIFEST_NAME, MEMBERS_NAME, MANIFEST_NAME + ".partial")


def build_manifest(spec: dict, configs: Sequence[dict], files: Dict[str, dict], archive_sha256: str) -> dict:
    """The manifest of an extraction: the pinned archive's identity and the digest of every extracted file.

    It is derived only from content read out of an archive whose size, md5 and sha256 were verified against the pins,
    so a later check of the files against it is a check against the pinned archive.
    """
    return {"format": MANIFEST_FORMAT,
            "archive": {"bytes": int(spec["bytes"]), "md5": spec["md5"], "sha256": archive_sha256},
            "datasets": [c["dir"] for c in configs], "allowlist": [p.pattern for p in allowlist(configs)],
            "files": {name: files[name] for name in sorted(files)}}


def manifest_digest(manifest: dict) -> str:
    """Canonical digest of a manifest (sorted keys, compact separators), the value task.yaml pins."""
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_manifest(root: Path) -> dict:
    path = Path(root) / MANIFEST_NAME
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"{path} not found: this extraction is not bound to the pinned archive; run "
                                "`make ds-download TASK=<rnalig task>` (it rebuilds the manifest from the archive)")
    try:
        manifest = json.loads(path.read_text())
    except ValueError as exc:
        raise ValueError(f"{path} is not valid JSON ({exc}); an interrupted write can leave this. Rebuild it from the "
                         "verified archive with `download --rebuild-manifest`") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != MANIFEST_FORMAT or not isinstance(
            manifest.get("files"), dict):
        raise ValueError(f"{path}: not a {MANIFEST_FORMAT} manifest")
    return manifest


def verify_extracted(root: Path, manifest: dict, spec: dict) -> dict:
    """Check the extracted tree against ``manifest`` and the manifest against the pins of task.yaml; raises on any difference.

    The manifest must name the pinned archive (bytes, md5 and, when pinned, sha256) and its canonical digest must equal
    the ``manifest_sha256`` pinned in the release definition. The tree must hold exactly the manifest's
    files (plus the two metadata files), each a regular file that is not a link, inside ``root``, with the recorded size and
    sha256. Returns the number of files and their total bytes.
    """
    root = Path(root)
    archive = manifest["archive"]
    if archive.get("bytes") != int(spec["bytes"]) or archive.get("md5") != spec["md5"] or (
            spec.get("sha256") is not None and archive.get("sha256") != spec["sha256"]):
        raise RuntimeError(f"{root}: the manifest describes another archive ({archive}) than the pinned one "
                           f"(bytes {spec['bytes']}, md5 {spec['md5']}, sha256 {spec.get('sha256')})")
    pinned = spec.get("manifest_sha256")
    if not pinned:
        raise RuntimeError(f"{root}: the release definition pins no manifest_sha256, so the manifest cannot be trusted")
    if manifest_digest(manifest) != pinned:
        raise RuntimeError(f"{root}: the manifest digest {manifest_digest(manifest)} differs from the pinned {pinned}; it does "
                           "not describe the pinned release (rebuild it with `download --rebuild-manifest` if the tree is intact)")
    resolved = root.resolve()
    present = {}
    for directory, folders, names in os.walk(root, followlinks=False):
        for folder in folders:
            if os.path.islink(os.path.join(directory, folder)):
                raise RuntimeError(f"{os.path.join(directory, folder)} is a symbolic link inside the extraction")
        for name in names:
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file() or resolved not in path.resolve().parents:
                raise RuntimeError(f"{path} is not a regular file inside {root}")
            relative = path.relative_to(root).as_posix()
            if relative not in METADATA_FILES:
                present[relative] = path
    expected = manifest["files"]
    if set(present) != set(expected):
        raise RuntimeError(f"{root}: files differ from the manifest (missing {sorted(set(expected) - set(present))[:5]}, "
                           f"unexpected {sorted(set(present) - set(expected))[:5]})")
    total = 0
    for relative, path in sorted(present.items()):
        with open(path, "rb") as handle:
            size, digest = _digest_block(handle)
        entry = expected[relative]
        if size != entry["bytes"] or digest != entry["sha256"]:
            raise RuntimeError(f"{path}: content differs from the pinned archive (manifest {entry['bytes']} bytes "
                               f"sha256 {entry['sha256']}, found {size} bytes sha256 {digest})")
        total += size
    return {"files": len(present), "bytes": total}


def verify_release(config: dict) -> dict:
    """Verify the extraction a task is about to read (``validate`` and ``process`` call this first)."""
    paths = common.task_paths(config)
    return verify_extracted(paths["extracted"], read_manifest(paths["extracted"]), config["source_file"])


# ---------------------------------------------------------------------------
# Archive: staged until its pins verify, one writer at a time
# ---------------------------------------------------------------------------

TIMEOUT = 120


def _download_to(url: str, path: Path) -> None:
    """Stream ``url`` into ``path`` (network)."""
    import requests

    with requests.get(url, stream=True, timeout=TIMEOUT) as response:
        if response.status_code != 200:
            raise RuntimeError(f"{url}: HTTP {response.status_code}")
        with open(path, "wb") as handle:
            for block in response.iter_content(COPY_BLOCK):
                handle.write(block)


def file_digests(path: Path) -> dict:
    """Size, md5 and sha256 of a file in one pass."""
    md5, sha, size = hashlib.md5(), hashlib.sha256(), 0
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(COPY_BLOCK), b""):
            md5.update(block)
            sha.update(block)
            size += len(block)
    return {"bytes": size, "md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def check_pins(path: Path, spec: dict, earlier_sha256: Optional[str]) -> dict:
    """Size, md5 and the known sha256 values of ``path`` against the pins; raises on any difference."""
    found = file_digests(path)
    if found["bytes"] != int(spec["bytes"]):
        raise RuntimeError(f"{path}: {found['bytes']} bytes, pinned {spec['bytes']}")
    if found["md5"] != spec["md5"]:
        raise RuntimeError(f"{path}: md5 {found['md5']} != pinned {spec['md5']}")
    for known in (spec.get("sha256"), earlier_sha256):
        if known is not None and found["sha256"] != known:
            raise RuntimeError(f"{path}: sha256 {found['sha256']} != {known} (pinned or recorded by an earlier download)")
    return found


LOCK_NAME = ".release.lock"


class ReleaseLock:
    """One process at a time may fetch, extract, recover or record the release: an exclusive ``flock`` on a lock file.

    The kernel drops the lock when the process ends, so a killed holder never blocks a later run, and a live holder is
    never displaced (recovery needs the lock too, so it cannot remove the staging of a running extraction).
    """

    def __init__(self, directory: Path):
        self.path = Path(directory) / LOCK_NAME
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.seek(0)
            holder = handle.read().strip() or "unknown"
            handle.close()
            raise RuntimeError(f"{self.path} is locked by a running process (pid {holder}): another download, extraction or "
                               "recovery is in progress; wait for it") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()))
        handle.flush()
        self.handle = handle
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.handle, fcntl.LOCK_UN)
        self.handle.close()
        self.handle = None


def fetch_archive(spec: dict, target: Path, earlier_sha256: Optional[str]) -> dict:
    """The pinned archive at ``target``: verified when present, else downloaded to ``<target>.partial``, verified there and
    only then published under its final name (a failed pin check leaves nothing behind). The caller holds the release lock."""
    if target.exists():
        return {"downloaded": False, **check_pins(target, spec, earlier_sha256)}
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        raise RuntimeError(f"{partial} exists from an interrupted download; rerun with --recover to remove it")
    try:
        _download_to(spec["url"], partial)
        found = check_pins(partial, spec, earlier_sha256)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, target)
    return {"downloaded": True, **found}


def recover(config: dict) -> list:
    """Remove the leftovers of an interrupted download or extraction (staging directory, partial archive).

    The caller holds the release lock, so no live process is using them.
    """
    paths = common.task_paths(config)
    archive = paths["raw"] / config["source_file"]["name"]
    removed = []
    for path in (archive.with_name(archive.name + ".partial"),):
        if path.exists():
            path.unlink()
            removed.append(str(path))
    staging = paths["raw"] / "extracted.partial"
    if staging.exists():
        shutil.rmtree(staging)
        removed.append(str(staging))
    return removed


def _previous_archive_sha256(provenance: Path) -> Optional[str]:
    if not provenance.exists():
        return None
    seen = {run["archive"]["sha256"] for run in json.loads(provenance.read_text()).get("runs", [])
            if run.get("kind") == "download" and "archive" in run}
    if len(seen) > 1:
        raise RuntimeError(f"{provenance}: earlier downloads recorded different archive sha256 values {sorted(seen)}")
    return next(iter(seen), None)


def _dataset_configs(config: dict) -> List[dict]:
    """The flattened configs of every data set of the family (the archive is shared by all of them)."""
    return [common.load_task_config(common.TASK_YAML, data_root=None, dataset=name) | {
        "source_root": config["source_root"]} for name in common.TASK_OF_DATASET]


def _write_generation(partial: Path, manifest: dict, audit: dict) -> None:
    write_text_atomic(partial / MANIFEST_NAME, json.dumps(manifest, indent=1))
    with open(partial / MEMBERS_NAME, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("member", "bytes", "action"))
        writer.writerows(audit["members"])


def download(config: dict, *, recover_first: bool = False, rebuild_manifest: bool = False) -> dict:
    """``_download_locked`` under the release lock (a second caller is refused while the first one runs)."""
    with ReleaseLock(common.task_paths(config)["raw"]):
        return _download_locked(config, recover_first=recover_first, rebuild_manifest=rebuild_manifest)


def _download_locked(config: dict, *, recover_first: bool, rebuild_manifest: bool) -> dict:
    """Fetch (unless present), verify and extract the allowlisted members; returns the fields of the provenance record.

    The extraction is staged in ``raw/extracted.partial`` with its manifest and member list and published by one rename
    to ``raw/extracted``: a visible ``extracted`` always carries the manifest that binds it to the pinned archive. An
    existing tree is verified against that manifest (rebuilt from the archive when it is missing, or on request when it
    is invalid); the manifest must equal the digest pinned in task.yaml, and it is written by a temporary sibling and a rename.
    """
    spec, paths = config["source_file"], common.task_paths(config)
    removed = recover(config) if recover_first else []
    target = paths["raw"] / spec["name"]
    fetched = fetch_archive(spec, target, _previous_archive_sha256(paths["source_provenance"]))
    configs = _dataset_configs(config)
    root = paths["extracted"]
    record = {"archive": {"path": str(target), "bytes": fetched["bytes"], "md5": fetched["md5"],
                          "sha256": fetched["sha256"], "downloaded": fetched["downloaded"],
                          "sha256_first_recorded": _previous_archive_sha256(paths["source_provenance"]) is None,
                          "url": spec["url"], "record": spec["record"]},
              "allowlist": [p.pattern for p in allowlist(configs)], "datasets": [c["dir"] for c in configs],
              "recovered": removed}
    present = [c["dir"] for c in configs if (root / c["dir"]).exists()]
    if present:
        if len(present) != len(configs):
            raise RuntimeError(f"extracted trees exist for {present} but not for all of "
                               f"{sorted(c['dir'] for c in configs)}; extraction never overwrites: move them aside and rerun")
        if (root / MANIFEST_NAME).exists() and not rebuild_manifest:
            manifest, how = read_manifest(root), "kept existing trees (verified against the manifest)"
        else:  # no (or an invalid) manifest: rebuild it from the pinned archive and require the tree to match it
            audit = extract_allowlisted(target, None, configs)
            manifest = build_manifest(spec, configs, audit["files"], fetched["sha256"])
            verify_extracted(root, manifest, {**spec, "sha256": fetched["sha256"]})
            write_text_atomic(root / MANIFEST_NAME, json.dumps(manifest, indent=1))
            how = "kept existing trees (manifest rebuilt from the archive; every file matches it)"
        record.update(extraction=how, verified=verify_extracted(root, manifest, {**spec, "sha256": fetched["sha256"]}),
                      checked={c["dir"]: check_extraction(c, root) for c in configs},
                      manifest_sha256=sha256_file(root / MANIFEST_NAME))
        return record
    if rebuild_manifest:
        raise RuntimeError(f"--rebuild-manifest needs the extracted trees under {root}; none exists (plain `download` extracts)")
    partial = paths["raw"] / "extracted.partial"
    if partial.exists():
        raise RuntimeError(f"{partial} exists from an interrupted extraction; inspect it, or rerun with --recover to remove it")
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(f"{root} exists, is not empty and holds none of the data sets; move it aside and rerun")
    partial.mkdir()
    audit = extract_allowlisted(target, partial, configs)
    manifest = build_manifest(spec, configs, audit["files"], fetched["sha256"])
    checked = {c["dir"]: check_extraction(c, partial) for c in configs}
    _write_generation(partial, manifest, audit)
    verified = verify_extracted(partial, manifest, {**spec, "sha256": fetched["sha256"]})
    os.replace(partial, root)          # the tree, its manifest and the member list appear together
    record.update(extraction="streamed", extracted_files=audit["extracted_files"],
                  skipped_by_suffix=audit["skipped_by_suffix"], archive_members=len(audit["members"]),
                  archive_members_tsv=str(root / MEMBERS_NAME), verified=verified, checked=checked,
                  manifest_sha256=sha256_file(root / MANIFEST_NAME))
    return record


def download_spec(config: dict) -> DownloadSpec:
    """The shared archive and both extracted trees (``ds-prepare``); every ``rnalig_*`` task has the same spec."""
    spec, paths = config["source_file"], common.task_paths(config)
    archive = Archive(paths["raw"] / spec["name"], spec["url"], int(spec["bytes"]), md5=spec["md5"],
                      sha256=spec.get("sha256"))
    dirs = [entry["dir"] for entry in common._read_yaml(common.TASK_YAML)["datasets"].values()]
    outputs = tuple(paths["extracted"] / name for name in dirs) + (paths["extracted"] / MANIFEST_NAME,)
    return DownloadSpec((archive,), outputs, extracted_gib=disk_estimate(config, "extracted"))


def cli_args(step: str, *, task: str, workers: int, threads: int) -> list:
    return ["--task", task] + (["--workers", str(workers)] if step == "process" else [])


# ---------------------------------------------------------------------------
# Reading and checking one data set
# ---------------------------------------------------------------------------

def read_structures(config: dict, release: rel.Release) -> Dict[str, structures.Structure]:
    """Every RNA's relaxed model, parsed and checked against the fasta sequence and the QC limits."""
    out, reports = {}, {}
    for rna_id in release.rna_ids:
        structure = structures.read_pdb(rel.structure_path(config, rna_id), chain=config["structure"]["chain"],
                                        resnames=config["structure"]["resnames"])
        if structure.sequence != rel.to_rna(release.sequences[rna_id]):
            raise ValueError(f"{structure.path}: model sequence ({len(structure.sequence)} nt) differs from the fasta "
                             f"sequence of {rna_id} ({len(release.sequences[rna_id])} nt, T read as U)")
        if len(structure.nucleotides) < int(config["structure"]["min_nucleotides"]):
            raise ValueError(f"{structure.path}: {len(structure.nucleotides)} nucleotides, at least "
                             f"{config['structure']['min_nucleotides']} are required")
        reports[rna_id] = structures.completeness(structure)
        structures.check_completeness(rna_id, reports[rna_id], config["qc"])
        out[rna_id] = structure
    structures.check_dataset_completeness(reports, config["qc"])
    return out


def single_sequence_logs(config: dict, release: rel.Release) -> dict:
    """Count of RhoFold+ logs that say the model ran in single-sequence mode (the weakest RhoFold setting)."""
    layout, found, single = config["archive_layout"], 0, 0
    for rna_id in release.rna_ids:
        path = rel.dataset_root(config) / layout["structure_dir"] / rna_id / layout["log_file"]
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found")
        found += 1
        single += "single sequence only" in path.read_text(errors="replace")
    return {"logs": found, "single_sequence": single}


def load_checked(config: dict) -> tuple:
    """``(release, stats, totals, ligand summary)`` after the extraction was verified against the pinned archive and every
    CSV, fasta and SMILES contract has been checked."""
    verify_release(config)
    release = rel.load_release(config)
    stats = rel.check_tables(config, release.tables)
    totals = rel.check_totals(config, release)
    ligands = rel.check_ligands(release.ligand_smiles)
    return release, stats, totals, ligands


def validate(config: dict) -> int:
    """Read-only check of the extracted data set; exit code 1 when its counts are not pinned (everything else raises)."""
    release, stats, totals, ligands = load_checked(config)
    parsed = read_structures(config, release)
    reports = {name: structures.completeness(structure) for name, structure in parsed.items()}
    lengths = [report["nucleotides"] for report in reports.values()]
    summary = {
        "task": config["task"], "totals": totals, "per_tag": stats, "ligands": ligands,
        "sequences_written_with_t": int(sum("T" in sequence for sequence in release.sequences.values())),
        "rna_nucleotides": {"min": int(min(lengths)), "median": float(np.median(lengths)), "max": int(max(lengths))},
        "structure_totals": structures.check_dataset_completeness(reports, config["qc"]),
        "rhofold_logs": single_sequence_logs(config, release),
    }
    print(json.dumps(summary, indent=1))
    if not config["pinned"]:
        print(f"\n{config['task']}: counts are NOT pinned. Observed values to paste into task.yaml "
              f"(datasets.{config['dataset']}; also set positives: {totals['positives']}):\n")
        print(yaml.safe_dump(rel.observed_pins(stats), default_flow_style=None, sort_keys=False))
        return 1
    rel.check_pins(config, stats)
    print(f"{config['task']}: observed counts equal the pins of task.yaml")
    return 0


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------

def _conformer_chunk(arguments: tuple) -> list:
    smiles, offset, conformer = arguments
    return [generate_conformer(text, config={"conformer": conformer}, where=f"ligand {offset + i} ({text})")
            for i, text in enumerate(smiles)]


def build_ligands(config: dict, smiles: Sequence[str], workers: int) -> dict:
    """The ligand entity payload: heavy atoms and coordinates of one conformer per SMILES, flags and statuses."""
    jobs = [(list(smiles[start:start + CHUNK]), start, config["conformer"]) for start in range(0, len(smiles), CHUNK)]
    if workers == 1:
        parts = [_conformer_chunk(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_conformer_chunk, jobs))
    built = [item for part in parts for item in part]
    if len(built) != len(smiles):
        raise ValueError(f"{len(built)} conformers for {len(smiles)} SMILES")
    threshold = int(config["ligand"]["report_atom_threshold"])
    elements = [item[0] for item in built]
    table = sorted({e for symbols in elements for e in symbols})
    index_of = {e: i for i, e in enumerate(table)}
    offsets = np.concatenate(([0], np.cumsum([len(symbols) for symbols in elements]))).astype(np.int64)
    flags = {
        "flat_conformer": [item[3] == "failed_2d_fallback" for item in built],
        "rare_element": [any(element_to_atomic_number(e) == RARE_ATOMIC_NUMBER for e in symbols) for symbols in elements],
        "multi_fragment": ["." in text for text in smiles],
        "single_heavy_atom": [len(symbols) == 1 for symbols in elements],
        "over_threshold_heavy_atoms": [len(symbols) > threshold for symbols in elements],
    }
    conformer = Counter(item[3] for item in built)
    mmff = Counter(item[4] for item in built)
    qc = {"ligands": len(smiles), "heavy_atoms_total": int(offsets[-1]),
          "embedding": {name: int(conformer.get(name, 0)) for name in common.CONFORMER_STATUS},
          "mmff": {name: int(mmff.get(name, 0)) for name in common.MMFF_STATUS},
          "flags": {name: int(sum(values)) for name, values in flags.items()},
          "embedding_failed_indices": [i for i, item in enumerate(built) if item[3] == "failed_2d_fallback"],
          "mmff_not_converged_indices": [i for i, item in enumerate(built) if item[4] == "not_converged"],
          "mmff_no_parameters_indices": [i for i, item in enumerate(built) if item[4] == "no_parameters"],
          "conformer_policy": f"ETKDGv3 seed {config['conformer']['seed']} + {config['conformer']['mmff_variant']} "
                              "(1 conformer; 2-D fallback on embedding failure), hydrogens dropped, all fragments kept"}
    return {
        "format": common.LIGAND_FORMAT, "dataset": config["dataset"], "revision": config["processed_revision"],
        "smiles": list(smiles), "atom_offsets": torch.from_numpy(offsets),
        "atom_element_index": torch.tensor([index_of[e] for symbols in elements for e in symbols], dtype=torch.uint8),
        "element_table": table,
        "atom_positions": torch.from_numpy(np.concatenate([item[1] for item in built]).astype(np.float32)),
        "flags": {name: torch.tensor(values, dtype=torch.bool) for name, values in flags.items()},
        "conformer_status": [item[3] for item in built], "mmff_status": [item[4] for item in built], "qc": qc,
    }


def build_rnas(config: dict, release: rel.Release) -> dict:
    """The RNA entity payload: one compact RNA graph per fasta RNA (the training builder's routine) and its QC."""
    parsed = read_structures(config, release)
    schema = rg.edge_free_schema({"builder": "downstream.tasks.rnalig.prepare", "source": config["source_name"],
                                  "dataset": config["dataset"], "revision": config["processed_revision"],
                                  "missing_atoms": config["structure"]["missing_atoms"]})
    samples, rows = [], []
    for rna_id in release.rna_ids:
        structure = parsed[rna_id]
        sample = structures.build_rna_sample(structure, rna_id)
        report = structures.completeness(structure)
        listed = ("missing_backbone_positions", "first_nucleotide_missing_backbone")
        rows.append({"rna": rna_id, **{k: v for k, v in report.items() if k not in listed},
                     "missing_backbone_positions": ",".join(map(str, report["missing_backbone_positions"])),
                     "first_nucleotide_missing_backbone": ",".join(report["first_nucleotide_missing_backbone"]),
                     "stored_nodes": int(sample.z.numel())})
        samples.append(sample)
    totals = structures.check_dataset_completeness({row["rna"]: row for row in rows}, config["qc"])
    qc = {"rnas": len(rows), "totals": totals, "stored_nodes_total": int(sum(row["stored_nodes"] for row in rows)),
          "nucleotides": {"min": int(min(r["nucleotides"] for r in rows)),
                          "median": float(np.median([r["nucleotides"] for r in rows])),
                          "max": int(max(r["nucleotides"] for r in rows))},
          "rows": rows, "structure_policy": config["structure"]}
    return {"format": common.RNA_FORMAT, "schema": schema, "dataset": config["dataset"],
            "revision": config["processed_revision"], "ids": list(release.rna_ids),
            "sequences": [rel.to_rna(release.sequences[i]) for i in release.rna_ids], "samples": samples, "qc": qc}


def _save_atomic(payload: dict, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    torch.save(payload, partial)
    partial.replace(target)


def _write_tsv(path: Path, rows: Sequence[dict], columns: Sequence[str]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Pair tables
# ---------------------------------------------------------------------------

def split_summary(config: dict, tag: str, split: str, table: rel.PairTable, rna_of: Dict[str, int],
                  ligand_of: Dict[str, int]) -> tuple:
    """QC summary of one split (counts, entity overlap with train, train rate of the evaluated RNAs, prior baselines)
    and the per-RNA rows of its TSV."""
    train_mask, mask = table.mask(config["splits"][0]), table.mask(split)
    rows = np.flatnonzero(mask)
    rna = np.array([rna_of[table.rna[i]] for i in rows])
    ligand = np.array([ligand_of[table.smiles[i]] for i in rows])
    labels = table.label[rows].astype(np.float64)
    train_rows = np.flatnonzero(train_mask)
    train_rna = np.array([rna_of[table.rna[i]] for i in train_rows])
    train_ligand = np.array([ligand_of[table.smiles[i]] for i in train_rows])
    train_labels = table.label[train_rows].astype(np.float64)
    summary = {
        "task": config["task"], "split_tag": tag, "split": split, "pairs": int(len(rows)), "positives": int(labels.sum()),
        "positive_rate": round(float(labels.mean()), 6), "rnas": int(len(set(rna.tolist()))),
        "ligands": int(len(set(ligand.tolist()))),
        "share_pairs_rna_in_train": round(float(np.isin(rna, train_rna).mean()), 6),
        "share_pairs_ligand_in_train": round(float(np.isin(ligand, train_ligand).mean()), 6),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if split != config["splits"][0]:
        summary["prior_baselines"] = {
            "rna_rate_lookup": rate_lookup_baseline(train_rna, train_labels, rna, labels),
            "ligand_rate_lookup": rate_lookup_baseline(train_ligand, train_labels, ligand, labels),
            "note": "score = train positive rate of the pair's RNA (or ligand); an entity absent from train gets the "
                    "global train rate (unseen_pairs counts those pairs)"}
    per_rna = []
    for name in sorted(set(table.rna[i] for i in rows)):
        sel = np.array([table.rna[i] == name for i in rows])
        train_sel = train_rna == rna_of[name]
        per_rna.append({"rna": name, "pairs": int(sel.sum()), "positives": int(labels[sel].sum()),
                        "positive_rate": round(float(labels[sel].mean()), 6), "in_train": bool(train_sel.any()),
                        "train_pairs": int(train_sel.sum()),
                        "train_positive_rate": round(float(train_labels[train_sel].mean()), 6) if train_sel.any() else ""})
    return summary, per_rna


def pair_payload(config: dict, tag: str, split: str, table: rel.PairTable, release: rel.Release, schema: dict,
                 summary: dict) -> dict:
    ligand_of = release.ligand_index
    rna_of = {name: i for i, name in enumerate(release.rna_ids)}
    rows = np.flatnonzero(table.mask(split))
    rna = [rna_of[table.rna[i]] for i in rows]
    ligand = [ligand_of[table.smiles[i]] for i in rows]
    expected = config["expected_counts"][tag][split]
    if len(rows) != expected:
        raise ValueError(f"{config['task']} {tag}/{split}: {len(rows)} pairs, task.yaml pins {expected}")
    return {"schema": schema, "kind": common.KIND, "task": config["task"], "dataset": config["dataset"], "split": split,
            "split_tag": tag, "ids": [f"{release.rna_ids[r]}|{l}" for r, l in zip(rna, ligand)],
            "rna_index": torch.tensor(rna, dtype=torch.long), "ligand_index": torch.tensor(ligand, dtype=torch.long),
            "labels": torch.from_numpy(table.label[rows].astype(np.float32)), "qc": summary}


def build_processed(config: dict, *, config_path: Path, workers: int = 1, tags: Optional[Sequence[str]] = None,
                    dry_run: bool = False) -> int:
    """Process one data set: entities, then the pair tables of the requested tags (default: all); returns 0."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    common.require_pins(config)
    tags = list(tags or config["split_tags"])
    unknown = [tag for tag in tags if tag not in config["split_tags"]]
    if unknown:
        raise ValueError(f"unknown split tags {unknown}; {config['task']} has {config['split_tags']}")
    entity_dir = common.entities_dir(config)
    targets = [entity_dir / "rna.pt", entity_dir / "ligand.pt"] + [
        common.processed_dir(config, tag) / f"{split}.pt" for tag in tags for split in config["splits"]]
    existing = [p for p in targets if p.exists()]
    if existing and not dry_run:
        raise FileExistsError(f"refusing to overwrite {existing[0]} ({len(existing)} existing file(s)); nothing was written")
    started = datetime.now(timezone.utc).isoformat()
    release, stats, totals, ligand_check = load_checked(config)
    manifest_sha256 = sha256_file(common.task_paths(config)["extracted"] / MANIFEST_NAME)
    rel.check_pins(config, stats)
    rna_payload = build_rnas(config, release)
    ligand_payload = build_ligands(config, release.ligand_smiles, workers)
    print(json.dumps({"rna": {k: v for k, v in rna_payload["qc"].items() if k not in ("rows", "structure_policy")},
                      "ligand": ligand_payload["qc"], "totals": totals}, indent=1), flush=True)
    if dry_run:
        return 0
    _save_atomic(rna_payload, entity_dir / "rna.pt")
    _save_atomic(ligand_payload, entity_dir / "ligand.pt")
    _write_tsv(entity_dir / "qc_rna.tsv", rna_payload["qc"]["rows"],
               [k for k in rna_payload["qc"]["rows"][0]])
    _write_tsv(entity_dir / "qc_ligand.tsv", [
        {"index": i, "smiles": s, "heavy_atoms": int(ligand_payload["atom_offsets"][i + 1] - ligand_payload["atom_offsets"][i]),
         "flags": ",".join(name for name in common.LIGAND_FLAGS if bool(ligand_payload["flags"][name][i])),
         "embedding": ligand_payload["conformer_status"][i], "mmff": ligand_payload["mmff_status"][i]}
        for i, s in enumerate(release.ligand_smiles)], ("index", "smiles", "heavy_atoms", "flags", "embedding", "mmff"))
    entity_sha = {"rna": sha256_file(entity_dir / "rna.pt"), "ligand": sha256_file(entity_dir / "ligand.pt")}
    (entity_dir / "qc_entities.json").write_text(json.dumps(
        {"rna": {k: v for k, v in rna_payload["qc"].items() if k != "rows"}, "ligand": ligand_payload["qc"],
         "totals": totals, "ligand_check": ligand_check, "sha256": entity_sha}, indent=1))
    paths = common.task_paths(config)
    append_run(paths["provenance"], {
        "kind": "process_entities", "command": " ".join(sys.argv), "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(), "git": git_commit(), "config": str(config_path),
        "config_sha256": sha256_file(config_path), "entities_dir": str(entity_dir), "outputs_sha256": entity_sha,
        "inputs_sha256": {str(p): sha256_file(p) for p in [rel.fasta_path(config)] + [
            rel.csv_path(config, t) for t in config["split_tags"]]},
        "extraction_manifest_sha256": manifest_sha256,   # binds every input file, the relaxed models included, to the archive
        "dataset": config["dataset"], "task": config["task"], "workers": workers})
    rna_of = {name: i for i, name in enumerate(release.rna_ids)}
    for tag in tags:
        out_dir = common.processed_dir(config, tag)
        schema = {"format": common.PAIR_SCHEMA_FORMAT, "revision": config["processed_revision"],
                  "dataset": config["dataset"], "split_tag": tag, "entities_sha256": entity_sha,
                  "pair_feature": list(config["pair_feature"]), "source": config["source_name"],
                  "csv": rel.csv_path(config, tag).name, "rdkit": _rdkit_version()}
        table = release.tables[tag]
        for split in config["splits"]:
            summary, per_rna = split_summary(config, tag, split, table, rna_of, release.ligand_index)
            payload = pair_payload(config, tag, split, table, release, schema, summary)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"qc_{split}.json").write_text(json.dumps(summary, indent=1))
            _write_tsv(out_dir / f"qc_{split}.tsv", per_rna, ("rna", "pairs", "positives", "positive_rate", "in_train",
                                                              "train_pairs", "train_positive_rate"))
            _save_atomic(payload, out_dir / f"{split}.pt")
            print(f"[{tag}/{split}] wrote {out_dir / f'{split}.pt'} ({summary['pairs']} pairs, {summary['positives']} positive)",
                  flush=True)
        record_process_run(
            paths["provenance"], started_utc=started, config_path=config_path, processed_dir=out_dir,
            splits=list(config["splits"]), exit_code=0, inputs=[rel.csv_path(config, tag)],
            extra={"dataset": config["dataset"], "task": config["task"], "split_tag": tag, "entities_sha256": entity_sha,
                   "policy": {"structure": config["structure"], "conformer": config["conformer"],
                              "ligand": config["ligand"], "pair_feature": config["pair_feature"],
                              "pairs_dropped": 0, "ligands_dropped": 0},
                   "rdkit": _rdkit_version()})
    return 0


def _rdkit_version() -> str:
    import rdkit

    return str(rdkit.__version__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("download", "validate", "process"))
    parser.add_argument("--task", required=True, choices=sorted(common.DATASET_OF_TASK) + [ALL])
    parser.add_argument("--config", type=Path, default=common.TASK_YAML)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8, help="process: processes generating ligand conformers")
    parser.add_argument("--tags", nargs="+", default=None, help="process: split tags to write (default: every tag)")
    parser.add_argument("--recover", action="store_true",
                        help="download: first remove the leftovers of an interrupted download or extraction "
                             "(partial archive, lock file, staging directory)")
    parser.add_argument("--rebuild-manifest", action="store_true",
                        help="download: replace an invalid or half-written MANIFEST.json of an existing tree, after the "
                             "archive and every file verified against the pins")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if (args.recover or args.rebuild_manifest) and args.command != "download":
        parser.error("--recover and --rebuild-manifest apply to `download` only")
    if args.task == ALL and (args.data_root is not None or args.command == "download"):
        parser.error("--task rnalig takes neither --data-root nor `download` (one shared download: use any rnalig_* task)")
    tasks = sorted(common.DATASET_OF_TASK) if args.task == ALL else [args.task]
    code = 0
    for task in tasks:
        config = common.load_task_config(args.config, data_root=args.data_root, dataset=common.DATASET_OF_TASK[task])
        print(f"== {task}", flush=True)
        if args.command == "download":
            started = datetime.now(timezone.utc).isoformat()
            with ReleaseLock(common.task_paths(config)["raw"]):    # the record is part of the serialised release step
                result = _download_locked(config, recover_first=args.recover, rebuild_manifest=args.rebuild_manifest)
                record = {"command": " ".join(sys.argv), "kind": "download", "started_utc": started,
                          "finished_utc": datetime.now(timezone.utc).isoformat(), "config": str(args.config),
                          "config_sha256": sha256_file(args.config), "git": git_commit(), **result}
                append_run(common.task_paths(config)["source_provenance"], record)
            print(json.dumps({k: v for k, v in record.items() if k != "allowlist"}, indent=1))
            return 0
        if args.command == "validate":
            code = max(code, validate(config))
        else:
            code = max(code, build_processed(config, config_path=args.config, workers=args.workers, tags=args.tags))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
