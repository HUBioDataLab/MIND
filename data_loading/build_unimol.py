#!/usr/bin/env python3
"""Build the UniMol pretraining chunks from the raw Uni-Mol ligand LMDB shards in one recorded command.

Raw LMDB shards -> record filters -> molecule-level train/val/test assignment -> chunk plan ->
PS_300 tokenization and graph conversion -> stored-edge chunks, followed by a completeness check
that fails the run when the books do not close.

Rows. Each shard is read in LMDB key order (byte-wise); rows are numbered through the shards in
the order of ``--input``, so the id of a row is ``unimol_<row>``. Only the first conformer of a
row is used and hydrogens are dropped before tokenization. A row that cannot be decoded (not a
restricted pickle, missing ``atoms``/``coordinates``/``smi``, wrong shape, non-finite
coordinates) aborts the build with the shard and row; it is never filtered silently.

Splits. A split is assigned per molecule (SHA-256 of ``salt:key``, ``--molecule-key``; the
default key is the SMILES string, so rows that share a SMILES share a split). Inside each split
the rows are shuffled with ``--shuffle-seed`` and cut into ``ceil(n / --chunk-size)`` balanced
chunks. The assignment never depends on the row position.

Filters (``FILTER_VERSION``, evaluated in this order, a rejected row is counted under its first
reason): no conformer; fewer than ``--min-heavy-atoms`` heavy atoms; identical coordinates for all
heavy atoms (two or more heavy atoms).

Conversion failures. A row that passes the filters but fails tokenization or graph conversion is
dropped from its chunk and recorded with its id and reason in the chunk metadata and in
``<dest>_failures.csv``. A chunk aborts the run when its failure fraction exceeds
``--max-failure-fraction``.

Books. ``raw rows = rejected + failed + built`` must hold exactly, the number of chunk
directories must equal the plan, and the built plus failed rows of every chunk must be exactly its
planned rows. ``--verify-only`` re-runs that check from the files.

Provenance. The manifest records the command, git revision, the parameters, per shard the entry
count, byte size and a content digest of every key/value pair (plus the file SHA-256 with
``--hash-files``), the tokenizer vocabulary hash, a hash of the conversion source files
(``CONVERSION_SOURCES``), the library versions, the plan hash and the counts. Every chunk sidecar
records the same identity, the git revision that wrote it and the SHA-256 of its ``.pt`` payload.

Layout. Chunks are written as ``<dest>_<split>_chunk_NNN/processed/`` in the stored-edge layout
shared with the COCONUT builder, with its metadata sidecar. Writes are atomic (a staging directory
of the writer, then rename) and existing chunks are never rewritten. One build per destination
prefix holds ``<dest>_build.lock``. A restart resumes only when the recorded identity (inputs,
parameters, plan, tokenizer, conversion sources and library versions) is identical and every
chunk already present records that identity. A complete prefix is never rebuilt or resumed:
``--verify-only`` checks it.

Verification (``--verify-only`` and the end of every build) checks the plan against its recorded
hash, that plan and rejected ids cover every raw row exactly once, plan positions, the books of
every chunk, the payload digest of every chunk and the build identity recorded in every chunk.

The source LMDB files must stay unchanged during a build. The scan records a digest of every row; the
conversion recomputes it from the bytes it reads and aborts when a row differs. A rebuild after a change
starts from a new scan and so records the new content digest.

Example (detached, survives logout):
    setsid nohup python -u -m data_loading.build_unimol --input <train.lmdb> [<valid.lmdb>] \\
        --dest-prefix <MIND_DATA_ROOT>/small_molecules/unimol/unimol_full --workers 32 > build.log 2>&1 &
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

# CPU-only tool: hide GPUs so forked workers never initialize CUDA.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import torch

from data_loading import build_coconut as shared
from data_loading.build_edge_free_chunks import (
    SPLITS,
    _format_seconds,
    _git_sha,
    _sha256,
    assign_split,
    chunk_directory,
)
from data_loading.unimol_lmdb import (
    decode_record,
    iter_rows,
    open_shard,
    shard_range_starts,
)

BuildVerificationError = shared.BuildVerificationError

BUILDER = "data_loading.build_unimol"
FILTER_VERSION = "unimol-filter-v1"
LAYOUT = shared.LAYOUT
TOKENIZER_NAME = "PS_300"
DEFAULT_MIN_HEAVY_ATOMS = 1
DEFAULT_CHUNK_SIZE = 95000  # about 200 chunks for the full ligand set
DEFAULT_RANGE_ROWS = 200000
ROW_ID_FORMAT = "unimol_{row}"
# Source files whose code decides the content of a chunk (relative to the repository root).
CONVERSION_SOURCES = (
    "data_loading/build_unimol.py", "data_loading/build_coconut.py", "data_loading/build_edge_free_chunks.py",
    "data_loading/unimol_lmdb.py", "data_loading/cache_to_pyg.py", "data_loading/atom_position_vocab.py",
    "data_loading/data_types.py", "data_loading/create_chunk_metadata.py", "data_loading/ps_tokenizer/*.py",
)
# Fields of a chunk's build record that must equal the current build to reuse or certify the chunk.
CHUNK_IDENTITY_FIELDS = ("builder", "filter_version", "split_salt", "molecule_key", "shard_content_sha256",
                         "plan_sha256", "code_sha256", "versions")

KEPT = shared.KEPT
REASON_NAMES = {1: "no_conformer", 2: "too_few_heavy_atoms", 3: "degenerate_coordinates"}
REJECTED_SPLIT = shared.REJECTED_SPLIT


def row_id(row: int) -> str:
    return ROW_ID_FORMAT.format(row=row)


def row_of_id(mol_id: str) -> int:
    prefix = ROW_ID_FORMAT.format(row="")
    if not mol_id.startswith(prefix) or not mol_id[len(prefix):].isdigit():
        raise ValueError(f"{mol_id!r} is not a row id of the form {ROW_ID_FORMAT!r}")
    return int(mol_id[len(prefix):])


# ---------------------------------------------------------------------------
# Row classification (pure function on one decoded row)
# ---------------------------------------------------------------------------

def classify_row(record, *, min_heavy_atoms: int) -> tuple[int, int]:
    """Return ``(heavy_atoms, reason)`` for a decoded row; ``reason`` is ``KEPT`` or a key of ``REASON_NAMES``."""
    heavy = record.heavy_indices
    if record.coordinates is None:
        return len(heavy), 1
    if len(heavy) < min_heavy_atoms:
        return len(heavy), 2
    if len(heavy) >= 2 and not np.ptp(record.coordinates[heavy], axis=0).any():
        return len(heavy), 3
    return len(heavy), KEPT


def molecule_key_of(record, row: int, molecule_key: str) -> bytes:
    if molecule_key == "smiles":
        return record.smiles.encode("utf-8")
    return row_id(row).encode("utf-8")


# ---------------------------------------------------------------------------
# Scan: one pass over the shards, parallel over row ranges
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RowRange:
    shard: int
    first_row: int      # global row of the first row of the range
    start_key: bytes
    rows: int


def plan_row_ranges(shards: Sequence[Path], range_rows: int, max_records: Optional[int]):
    """Ranges that cover the rows of all shards in order; returns ``(ranges, shard_entries)``."""
    ranges: list[RowRange] = []
    entries: list[int] = []
    offset = 0
    for index, path in enumerate(shards):
        limit = None if max_records is None else max_records - offset
        if limit is not None and limit <= 0:
            break
        starts, count = shard_range_starts(path, range_rows, limit)
        for number, key in enumerate(starts):
            ranges.append(RowRange(index, offset + number * range_rows, key,
                                   min(range_rows, count - number * range_rows)))
        entries.append(count)
        offset += count
    if offset == 0:
        raise ValueError("the input shards hold no rows")
    return ranges, entries


def row_hash(key: bytes, raw: bytes) -> int:
    """64-bit digest of one LMDB row; the conversion recomputes it from the bytes it actually reads."""
    digest = hashlib.blake2b(len(key).to_bytes(4, "big") + key + raw, digest_size=8)
    return int.from_bytes(digest.digest(), "big")


def scan_range(task: tuple) -> dict:
    """Decode and classify every row of one range; returns column arrays in row order."""
    (path, shard, first_row, start_key, rows, salt, fractions, molecule_key, min_heavy_atoms) = task
    keys, heavies, reasons, molecules, splits, row_hashes = [], [], [], [], [], []
    digest = hashlib.blake2b(digest_size=16)
    split_of_key: dict[bytes, tuple[int, int]] = {}
    for local, (key, raw) in enumerate(iter_rows(Path(path), start_key, rows)):
        row = first_row + local
        digest.update(len(key).to_bytes(4, "big") + key + len(raw).to_bytes(8, "big") + raw)
        row_hashes.append(row_hash(key, raw))
        try:
            record = decode_record(raw)
        except ValueError as exc:
            raise ValueError(f"{path} row {row} (key {key!r}): {exc}") from None
        heavy, reason = classify_row(record, min_heavy_atoms=min_heavy_atoms)
        if reason == KEPT:
            mol_key = molecule_key_of(record, row, molecule_key)
            if mol_key not in split_of_key:
                label = assign_split(mol_key.decode("utf-8"), salt, fractions)
                split_of_key[mol_key] = (SPLITS.index(label), shared.molecule_hash(mol_key))
            split_code, molecule = split_of_key[mol_key]
        else:
            split_code, molecule = REJECTED_SPLIT, 0
        keys.append(key)
        heavies.append(heavy)
        reasons.append(reason)
        molecules.append(molecule)
        splits.append(split_code)
    return {
        "key": keys, "heavy": np.array(heavies, dtype=np.int16), "reason": np.array(reasons, dtype=np.uint8),
        "molecule": np.array(molecules, dtype=np.uint64), "split": np.array(splits, dtype=np.uint8),
        "row_hash": np.array(row_hashes, dtype=np.uint64), "shard": shard, "digest": digest.hexdigest(),
    }


@dataclass
class ScanResult:
    """Per-row columns, indexed by the global row."""

    shard: np.ndarray       # int16, index into the input shards
    key: np.ndarray         # bytes, LMDB key
    heavy: np.ndarray
    reason: np.ndarray
    molecule: np.ndarray
    split: np.ndarray
    row_hash: np.ndarray    # uint64, digest of the scanned (key, value) bytes; conversion verifies it per row
    shard_entries: list[int]
    shard_digests: list[str]

    @property
    def num_records(self) -> int:
        return int(self.shard.size)

    @property
    def conformer(self) -> np.ndarray:
        """Index of the conformer used for every row (the first)."""
        return np.zeros(self.num_records, dtype=np.int32)


def scan_shards(
    shards: Sequence[Path], *, salt: str, fractions: Sequence[float], molecule_key: str,
    min_heavy_atoms: int, workers: int, range_rows: int, max_records: Optional[int],
) -> ScanResult:
    ranges, entries = plan_row_ranges(shards, range_rows, max_records)
    tasks = [
        (str(shards[r.shard]), r.shard, r.first_row, r.start_key, r.rows, salt, tuple(fractions),
         molecule_key, min_heavy_atoms)
        for r in ranges
    ]
    parts: list[dict] = []
    total = sum(entries)
    count = 0
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for part in shared.ordered_bounded_map(executor, scan_range, tasks, window=2 * workers):
            parts.append(part)
            count += part["heavy"].size
            print(f"  scanned {count:,}/{total:,} rows, {_format_seconds(time.monotonic() - started)}", flush=True)
    if count != total:
        raise ValueError(f"scanned {count} rows but the shards hold {total}")
    key_width = max(len(key) for part in parts for key in part["key"])
    columns = {
        "key": np.array([key for part in parts for key in part["key"]], dtype=f"S{key_width}"),
        "shard": np.concatenate([np.full(part["heavy"].size, part["shard"], dtype=np.int16) for part in parts]),
    }
    for name in ("heavy", "reason", "molecule", "split", "row_hash"):
        columns[name] = np.concatenate([part[name] for part in parts])
    shard_digests = []
    for index in range(len(entries)):
        joined = "".join(part["digest"] for part in parts if part["shard"] == index)
        shard_digests.append(hashlib.sha256(joined.encode("ascii")).hexdigest())
    return ScanResult(shard_entries=entries, shard_digests=shard_digests, **columns)


def reason_counts(scan: ScanResult) -> dict[str, int]:
    counts = Counter(scan.reason.tolist())
    return {name: int(counts.get(code, 0)) for code, name in REASON_NAMES.items()}


def rejected_csv_bytes(scan: ScanResult) -> bytes:
    rejected = np.flatnonzero(scan.reason != KEPT)
    frame = pd.DataFrame({
        "record": rejected,
        "reason": [REASON_NAMES[code] for code in scan.reason[rejected].tolist()],
        "heavy_atoms": scan.heavy[rejected],
    })
    return frame.to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Conversion: decoded row -> PS_300 fragments -> universal molecule -> graph
# ---------------------------------------------------------------------------

def tokenize_row(record, tokenize_3d):
    """``(fragments, atom_groups)`` of the heavy atoms of a decoded row (first conformer, H removed)."""
    heavy = record.heavy_indices
    atoms = [record.atoms[index] for index in heavy]
    coordinates = [tuple(float(value) for value in record.coordinates[index]) for index in heavy]
    return tokenize_3d(atoms=atoms, coords=coordinates, smiles=record.smiles, bonds=None)


def universal_molecule(record, fragments, atom_groups, mol_id: str):
    """Fragment blocks in tokenizer order; the atom groups must partition the heavy atoms."""
    from data_loading.data_types import UniversalAtom, UniversalBlock, UniversalMolecule

    heavy = record.heavy_indices
    flat = sorted(index for group in atom_groups for index in group)
    if flat != list(range(len(heavy))):
        raise ValueError(f"tokenizer atom groups are not a partition of the {len(heavy)} heavy atoms")
    blocks = []
    for block_idx, (fragment, group) in enumerate(zip(fragments, atom_groups)):
        atoms = [
            UniversalAtom(
                element=record.atoms[heavy[index]],
                position=tuple(float(value) for value in record.coordinates[heavy[index]]),
                pos_code="sm", block_idx=block_idx, atom_idx_in_block=position, entity_idx=0,
            )
            for position, index in enumerate(group)
        ]
        blocks.append(UniversalBlock(symbol=fragment, atoms=atoms))
    return UniversalMolecule(id=mol_id, dataset_type="unimol", blocks=blocks, properties={})


class RowConverter:
    """Raw LMDB value to a stored-edge graph; one instance per process."""

    def __init__(self):
        from rdkit import RDLogger

        from data_loading.cache_to_pyg import OptimizedUniversalDataset
        from data_loading.ps_tokenizer.tokenize_3d import TOKENIZER, tokenize_3d

        torch.set_num_threads(1)
        RDLogger.DisableLog("rdApp.*")
        TOKENIZER.load(TOKENIZER_NAME)
        self._tokenize_3d = tokenize_3d
        # Config-only converter, as in cache_to_pyg._init_conversion_worker.
        converter = object.__new__(OptimizedUniversalDataset)
        converter.molecule_max_atoms = None
        converter.cutoff_distance = shared.EDGE_CUTOFF
        converter.max_neighbors = shared.EDGE_MAX_NEIGHBORS
        converter.pre_filter = None
        converter.pre_transform = None
        self._converter = converter

    def convert(self, row: int, raw: bytes):
        """Return ``(Data, None)`` or ``(None, reason)``."""
        try:
            record = decode_record(raw)
        except ValueError as exc:
            return None, f"record: {exc}"[:200]
        try:
            fragments, atom_groups = tokenize_row(record, self._tokenize_3d)
        except Exception as exc:  # recorded per row and bounded by --max-failure-fraction
            return None, f"tokenization error: {type(exc).__name__}: {exc}"[:200]
        try:
            molecule = universal_molecule(record, fragments, atom_groups, row_id(row))
            return self._converter._create_pyg_data_object(molecule), None
        except Exception as exc:
            return None, f"graph conversion: {type(exc).__name__}: {exc}"[:200]


_WORKER: Optional[tuple] = None


def _init_chunk_worker(shard_paths: list[str]) -> None:
    global _WORKER
    _WORKER = (RowConverter(), shard_paths, {})


def _read_raw(shard_paths: list[str], handles: dict, shard: int, key: bytes) -> bytes:
    if shard not in handles:
        env = open_shard(Path(shard_paths[shard]))
        handles[shard] = (env, env.begin())
    raw = handles[shard][1].get(key)
    if raw is None:
        raise KeyError(f"{shard_paths[shard]}: key {key!r} not found")
    return bytes(raw)


def build_chunk(task: tuple) -> dict:
    """Convert and write one planned chunk; returns its counts and failures."""
    chunk_dir_text, split, chunk, rows, max_failure_fraction, source = task
    converter, shard_paths, handles = _WORKER
    chunk_dir = Path(chunk_dir_text)
    started = time.monotonic()
    samples, built_records, failures = [], [], []
    # Plan order is shuffled; read in (shard, key) order, convert in plan order.
    raw = {}
    for position, row, shard, key, expected in sorted(rows, key=lambda item: (item[2], item[3])):
        value = _read_raw(shard_paths, handles, shard, key)
        if row_hash(key, value) != expected:
            raise RuntimeError(f"{shard_paths[shard]}: row {row} (key {key!r}) changed between the scan and the "
                               "conversion; the source must stay immutable during a build")
        raw[position] = (row, value)
    for position in sorted(raw):
        row, value = raw[position]
        sample, reason = converter.convert(row, value)
        if sample is None:
            failures.append({"record": row, "id": row_id(row), "reason": reason})
        else:
            samples.append(sample)
            built_records.append(row)
    if len(failures) > max_failure_fraction * len(rows):
        raise RuntimeError(
            f"{chunk_dir.name}: {len(failures)}/{len(rows)} rows failed conversion "
            f"(> {max_failure_fraction:.4%}); first: {failures[:3]}"
        )
    written = shared.write_stored_edge_chunk(
        samples, chunk_dir, record_ids=built_records,
        extra_metadata={
            "split": split, "chunk": chunk, "planned_records": len(rows), "failures": failures,
            "unimol_build": dict(source, layout=LAYOUT),
        },
    )
    return {
        "split": split, "chunk": chunk, "planned": len(rows), "built": len(samples),
        "failed": len(failures), "bytes": written["bytes"], "seconds": time.monotonic() - started,
    }


def chunk_tasks(plan: pd.DataFrame, scan: ScanResult, dest_prefix: Path, *,
                max_failure_fraction: float, source: dict, skip_existing: bool = True) -> list[tuple]:
    tasks = []
    for (split, chunk), group in plan.groupby(["split", "chunk"], sort=True):
        chunk_dir = chunk_directory(dest_prefix, split, int(chunk))
        if skip_existing and chunk_dir.exists():
            continue
        group = group.sort_values("position")
        rows = [
            (int(position), int(row), int(scan.shard[row]), bytes(scan.key[row]), int(scan.row_hash[row]))
            for position, row in zip(group["position"], group["record"])
        ]
        tasks.append((str(chunk_dir), split, int(chunk), rows, max_failure_fraction, source))
    return tasks


def existing_chunk_problems(plan: pd.DataFrame, dest_prefix: Path, source: dict) -> list[str]:
    """Chunks already present whose recorded build identity differs from ``source``."""
    problems = []
    for split, chunk in plan.groupby(["split", "chunk"], sort=True).groups:
        chunk_dir = chunk_directory(dest_prefix, split, int(chunk))
        if not chunk_dir.exists():
            continue
        sidecars = list((chunk_dir / "processed").glob("*_metadata.json"))
        if len(sidecars) != 1:
            problems.append(f"{chunk_dir.name}: expected one metadata sidecar, found {len(sidecars)}")
            continue
        recorded = json.loads(sidecars[0].read_text()).get("unimol_build") or {}
        wrong = sorted(key for key in CHUNK_IDENTITY_FIELDS if recorded.get(key) != source[key])
        if wrong:
            problems.append(f"{chunk_dir.name}: written with different {wrong}")
    return problems


# ---------------------------------------------------------------------------
# Completeness check
# ---------------------------------------------------------------------------

def expected_chunk_source(manifest: dict) -> dict:
    """The chunk build identity the manifest of a build implies (``CHUNK_IDENTITY_FIELDS``)."""
    try:
        return {
            "builder": manifest["builder"], "filter_version": manifest["filter_version"],
            "split_salt": manifest["parameters"]["split_salt"], "molecule_key": manifest["parameters"]["molecule_key"],
            "shard_content_sha256": [shard["content_sha256"] for shard in manifest["inputs"]["shards"]],
            "plan_sha256": manifest["plan_sha256"], "code_sha256": manifest["code"]["sha256"],
            "versions": manifest["versions"],
        }
    except (KeyError, TypeError) as exc:
        raise BuildVerificationError(f"the build manifest lacks the build identity field {exc}") from None


def verify_build(dest_prefix: Path, *, max_failure_fraction: Optional[float] = None) -> dict:
    """Check the finished build against its plan, row books, chunk payloads and identity; raise on any gap."""
    manifest_path = Path(f"{dest_prefix}_build_manifest.json")
    if not manifest_path.exists():
        raise BuildVerificationError(f"{manifest_path} not found")
    return shared.verify_build(
        dest_prefix, max_failure_fraction=max_failure_fraction, reason_names=REASON_NAMES, label="UniMol",
        require_payload_digest=True, source_key="unimol_build",
        expected_source=expected_chunk_source(json.loads(manifest_path.read_text())),
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _parameters(args: argparse.Namespace) -> dict:
    return {
        "split_salt": args.split_salt, "split_fractions": list(args.split_fractions),
        "shuffle_seed": args.shuffle_seed, "molecule_key": args.molecule_key,
        "chunk_size": args.chunk_size, "min_heavy_atoms": args.min_heavy_atoms,
        "max_failure_fraction": args.max_failure_fraction, "max_records": args.max_records,
        "scan_range_rows": args.scan_range_rows, "conformer": "first", "hydrogens": "dropped",
        "edge_cutoff": shared.EDGE_CUTOFF, "edge_max_neighbors": shared.EDGE_MAX_NEIGHBORS,
    }


def code_identity() -> dict:
    """SHA-256 over the conversion source files (``CONVERSION_SOURCES``), path and content of each."""
    root = Path(__file__).resolve().parents[1]
    files = sorted({path for pattern in CONVERSION_SOURCES for path in root.glob(pattern)})
    missing = [pattern for pattern in CONVERSION_SOURCES if not list(root.glob(pattern))]
    if missing:
        raise FileNotFoundError(f"conversion sources not found under {root}: {missing}")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(4, "big") + relative + len(content).to_bytes(8, "big") + content)
    return {"sha256": digest.hexdigest(), "files": [path.relative_to(root).as_posix() for path in files]}


def library_versions() -> dict:
    import lmdb
    import torch_cluster

    return dict(shared._versions(), lmdb=lmdb.__version__, torch_cluster=torch_cluster.__version__)


def _input_records(shards: Sequence[Path], scan: ScanResult, hash_files: bool) -> list[dict]:
    records = []
    for index, path in enumerate(shards[:len(scan.shard_entries)]):
        records.append({
            "file": path.name, "rows": scan.shard_entries[index], "bytes": path.stat().st_size,
            "content_sha256": scan.shard_digests[index],
            "file_sha256": _sha256(path) if hash_files else None,
        })
    return records


def run_build(args: argparse.Namespace) -> int:
    """Build under the exclusive lock of the destination prefix (one writer per prefix)."""
    manifest_path = Path(f"{args.dest_prefix}_build_manifest.json")
    lock = shared.lock_prefix(args.dest_prefix)
    try:
        if manifest_path.exists() and json.loads(manifest_path.read_text()).get("status") == "complete":
            raise ValueError(
                f"{manifest_path} records a complete build; check it with --verify-only, or choose a new "
                "--dest-prefix to build again"
            )
        for path in shared.remove_stale_staging(args.dest_prefix):
            print(f"Removed the staging directory of an interrupted writer: {path}", flush=True)
        return _run_build_locked(args, manifest_path)
    finally:
        lock.close()


def _run_build_locked(args: argparse.Namespace, manifest_path: Path) -> int:
    dest_prefix: Path = args.dest_prefix
    started_utc = datetime.now(timezone.utc).isoformat()
    print(f"UniMol build started {started_utc}", flush=True)
    print(f"  command: {' '.join(sys.argv)}", flush=True)
    dest_prefix.parent.mkdir(parents=True, exist_ok=True)

    print("[1/4] scanning rows and applying filters", flush=True)
    scan = scan_shards(
        args.input, salt=args.split_salt, fractions=args.split_fractions, molecule_key=args.molecule_key,
        min_heavy_atoms=args.min_heavy_atoms, workers=args.workers, range_rows=args.scan_range_rows,
        max_records=args.max_records,
    )
    reasons = reason_counts(scan)
    kept = int((scan.reason == KEPT).sum())
    print(f"  raw {scan.num_records:,}, rejected {scan.num_records - kept:,} {reasons}, kept {kept:,}", flush=True)
    if kept == 0:
        raise ValueError("no row passed the filters")

    print("[2/4] planning molecule-level splits and chunks", flush=True)
    plan = shared.build_plan(scan, chunk_size=args.chunk_size, shuffle_seed=args.shuffle_seed)
    plan_bytes = shared.plan_csv_gz_bytes(plan)
    shared.write_once_or_match(Path(f"{dest_prefix}_plan.csv.gz"), plan_bytes)
    shared.write_once_or_match(Path(f"{dest_prefix}_rejected.csv"), rejected_csv_bytes(scan))

    parameters = _parameters(args)
    code = code_identity()
    versions = library_versions()
    plan_sha256 = hashlib.sha256(plan_bytes).hexdigest()
    identity = {
        "builder": BUILDER, "filter_version": FILTER_VERSION, "layout": LAYOUT,
        "inputs": {"shards": _input_records(args.input, scan, args.hash_files)},
        "parameters": parameters,
        "tokenizer": {"name": TOKENIZER_NAME, "vocab_sha256": shared._tokenizer_sha256()},
        "code": code, "versions": versions,
        "plan_sha256": plan_sha256,
        "counts": {
            "raw_records": scan.num_records, "rejected_by_reason": reasons,
            "rejected_records": scan.num_records - kept, "kept_records": kept,
        },
    }
    source = {
        "filter_version": FILTER_VERSION, "split_salt": args.split_salt, "molecule_key": args.molecule_key,
        "shard_content_sha256": scan.shard_digests, "builder": BUILDER, "git_sha": _git_sha(),
        "plan_sha256": plan_sha256, "code_sha256": code["sha256"], "versions": versions,
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        differing = sorted(key for key in identity if previous.get(key) != identity[key])
        if differing:
            raise ValueError(f"{manifest_path} was written by a different build (differs in {differing}); "
                             "refusing to mix builds")
        problems = existing_chunk_problems(plan, dest_prefix, source)
        if problems:
            raise ValueError(f"chunks of {dest_prefix} were written by a different build; refusing to resume:\n  "
                             + "\n  ".join(problems[:20]))
        print("  resuming a started build with an identical plan", flush=True)
    else:
        shared._atomic_json(manifest_path, dict(
            identity, status="started", started_utc=started_utc, git_sha=_git_sha(),
            command=" ".join(sys.argv),
        ))

    tasks = chunk_tasks(plan, scan, dest_prefix, max_failure_fraction=args.max_failure_fraction, source=source)
    total_chunks = plan.groupby(["split", "chunk"]).ngroups
    print(
        f"[3/4] converting {len(tasks)} chunks ({total_chunks - len(tasks)} already complete) "
        f"with {args.workers} workers",
        flush=True,
    )
    started = time.monotonic()
    done_records = written = 0
    total_records = sum(len(task[3]) for task in tasks)
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_chunk_worker,
        initargs=([str(path) for path in args.input],),
    ) as executor:
        for number, result in enumerate(
            shared.ordered_bounded_map(executor, build_chunk, tasks, window=args.workers), start=1
        ):
            done_records += result["planned"]
            written += result["bytes"]
            elapsed = time.monotonic() - started
            eta = (total_records - done_records) / max(done_records / max(elapsed, 1e-9), 1e-9)
            print(
                f"  [{number}/{len(tasks)}] {result['split']} chunk {result['chunk']:03d}: "
                f"{result['built']:,} built, {result['failed']} failed, {result['seconds']:.0f}s | "
                f"{100.0 * done_records / max(total_records, 1):5.1f}% | elapsed {_format_seconds(elapsed)} | "
                f"ETA {_format_seconds(eta)} | {written / 1e9:.1f} GB",
                flush=True,
            )

    print("[4/4] completeness check", flush=True)
    previous = json.loads(manifest_path.read_text())
    try:
        report = verify_build(dest_prefix)
    except BuildVerificationError as exc:
        shared._atomic_json(manifest_path, dict(previous, status="failed_verification", error=str(exc)))
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr, flush=True)
        return 1
    failures = pd.DataFrame(report.pop("failures"), columns=["split", "chunk", "record", "id", "reason"])
    shared.write_once_or_match(Path(f"{dest_prefix}_failures.csv"), failures.to_csv(index=False).encode("utf-8"))
    shared._atomic_json(manifest_path, dict(
        previous, status="complete", finished_utc=datetime.now(timezone.utc).isoformat(),
        build=report, failures_file=Path(f"{dest_prefix}_failures.csv").name,
        failed_ids_by_reason=dict(Counter(failures["reason"].str.split(":").str[0])),
    ))
    print(
        f"Done: raw {report['raw_records']:,} = rejected {report['rejected']:,} + failed "
        f"{report['failed']:,} + built {report['built']:,}; {report['chunks_built']} chunks, "
        f"{report['pt_bytes'] / 1e9:.1f} GB, {_format_seconds(time.monotonic() - started)} conversion.",
        flush=True,
    )
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, nargs="+",
                        help="Uni-Mol ligand LMDB shards in row order, for example train.lmdb [valid.lmdb]")
    parser.add_argument("--dest-prefix", required=True, type=Path,
                        help="new prefix; writes <prefix>_<split>_chunk_NNN and <prefix>_* records")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="upper bound of rows per chunk")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--split-salt", default="mind-unimol-split-v1")
    parser.add_argument("--split-fractions", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--molecule-key", choices=("smiles", "row"), default="smiles",
                        help="what identifies a molecule for the split; rows with the same key share a split")
    parser.add_argument("--min-heavy-atoms", type=int, default=DEFAULT_MIN_HEAVY_ATOMS)
    parser.add_argument("--max-failure-fraction", type=float, default=0.02,
                        help="abort when a chunk, or the whole build, exceeds this failure fraction")
    parser.add_argument("--max-records", type=int, default=None,
                        help="probe only: use the first N rows (recorded in the manifest)")
    parser.add_argument("--scan-range-rows", type=int, default=DEFAULT_RANGE_ROWS,
                        help="rows per scan task; part of the recorded content digest")
    parser.add_argument("--hash-files", action="store_true", help="also record the SHA-256 of each LMDB file")
    parser.add_argument("--verify-only", action="store_true",
                        help="re-run the completeness check of an existing build (the only use of a complete prefix)")
    args = parser.parse_args(argv)
    if abs(sum(args.split_fractions) - 1.0) > 1e-9 or min(args.split_fractions) < 0:
        parser.error(f"--split-fractions must be non-negative and sum to 1: {args.split_fractions}")
    if args.workers < 1 or args.chunk_size < 1 or args.scan_range_rows < 1 or args.min_heavy_atoms < 0:
        parser.error("--workers, --chunk-size and --scan-range-rows must be positive and --min-heavy-atoms non-negative")
    if not 0.0 <= args.max_failure_fraction < 1.0:
        parser.error("--max-failure-fraction must be in [0, 1)")
    if args.max_records is not None and args.max_records < 1:
        parser.error("--max-records must be positive")
    if not args.verify_only:
        if not args.input:
            parser.error("--input is required unless --verify-only is given")
        missing = [str(path) for path in args.input if not path.is_file()]
        if missing:
            parser.error(f"input not found: {missing}")
        if len({path.resolve() for path in args.input}) != len(args.input):
            parser.error("--input lists the same file twice")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.verify_only:
        lock = shared.lock_prefix(args.dest_prefix, shared=True)
        try:
            report = verify_build(args.dest_prefix)
        finally:
            if lock is not None:
                lock.close()
        print(f"Verification passed: raw {report['raw_records']:,} = rejected {report['rejected']:,} + "
              f"failed {report['failed']:,} + built {report['built']:,}; {report['chunks_built']} chunks.")
        return 0
    return run_build(args)


if __name__ == "__main__":
    raise SystemExit(main())
