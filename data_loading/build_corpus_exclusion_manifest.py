#!/usr/bin/env python3
"""Write one corpus-exclusion manifest from the decontamination audit outputs.

The manifest lists, per pretraining domain, the exact ``mol_id`` strings (as stored in
the ``*_metadata.json`` of the chunks) of graphs that must be kept out of training,
validation and test because they overlap a downstream validation or test target.

Inputs (all read-only; every path is a required argument):

* protein: sequence-screen hit tables (``query_seq, chain_id, split, identity, coverage,
  kind``) with the matching query tables (``task, split, role, id, seq``). A chain is
  excluded when a validation or test query hits it with identity >= 0.80 at coverage >= 0.90.
  Two screens are combined: the downstream-task screen and the protein-ligand screen.
* RNA: the chain-level exclusion list (variant ``B``, JSON). Removal is at PDB-entry level:
  every chain of a listed entry is excluded, because the corpus splits by PDB entry.
* COCONUT: molecules whose full InChIKey equals the InChIKey of a downstream validation or
  test molecule. Every conformer record of such a molecule is planned for exclusion; only the
  records that exist in chunks (``coconut_<record>``) are listed, the others must be
  recorded build failures in the chunk metadata (they appear in the counts only).
* UniMol (optional, needs chunks that store ``mol_id = unimol_<record>``): molecules whose
  InChIKey connectivity block (the first 14 characters, which ignores stereochemistry,
  isotopes and charge) equals that of a downstream validation or test molecule. The
  SMILES of every planned molecule is looked up by the plan's molecule hash
  (blake2b-64 of the SMILES) in a SMILES list, its InChIKey is computed with RDKit, and
  every planned record of a matched molecule is verified: it is either a built record in
  the chunk metadata or a recorded failure of its planned chunk. Only the built records are
  listed; the failed ones appear in the counts only. A salt or mixture is matched only
  when its whole-molecule InChIKey agrees (no salt stripping). Analogues (different
  molecules) are not excluded.

The downstream molecule table is the reference of both molecule sections. The generator refuses
a table that does not cover every active downstream task with a small-molecule side (see
``check_downstream_task_coverage``) and records the covered scope in the manifest.

The manifest is bound to the chunk metadata (and, for UniMol, the build manifest and plan) it was generated for: a
changed or rebuilt corpus requires regenerating the manifest, and the loader refuses a manifest of another build.

Chunk metadata is read (never the chunk tensors) to map each id to the string the loader
sees and to count the corpus. Chunk directories follow the loader rule
``<prefix>_<split>_chunk_*``. The output is deterministic for identical inputs and
arguments (``--date`` is an argument, not the clock), is refused when it already exists,
and any id that cannot be mapped, any duplicate and any unexpected input format stops the
run with an error.

Example:
    python -m data_loading.build_corpus_exclusion_manifest --output <new manifest .json> \\
        --date <YYYY-MM-DD> --protein-chunk-prefix <data>/proteins/processed_14atom_1m_edgefree \\
        --protein-screen-hits <hits.tsv.gz> --protein-screen-queries <queries.tsv> \\
        --protein-lba-hits <lba_hits.tsv.gz> --protein-lba-queries <lba_queries.tsv> \\
        --rna-chunk-prefix <data>/rna/processed_23slot_full_edgefree --rna-exclusion-list <list.json> \\
        --coconut-chunk-prefix <data>/metabolites/coconut_full --coconut-downstream-molecules <mols.tsv> \\
        --coconut-molecule-keys <molecule_keys.tsv> --coconut-plan <plan.csv.gz> \\
        [--unimol-chunk-prefix <data>/small_molecules/unimol/<build prefix> \\
         --unimol-plan <build prefix>_plan.csv.gz --unimol-smiles <smiles list, one per line, optionally .gz> \\
         --unimol-downstream-molecules <mols.tsv> [--unimol-work-dir <dir>] [--unimol-workers N]]

Before a UniMol build is finished, the UniMol part alone can be checked on the plan; this writes
a report (never a manifest) and reads no chunk:
    python -m data_loading.build_corpus_exclusion_manifest --unimol-plan-report <new report .json> \\
        --unimol-plan <plan.csv.gz> --unimol-smiles <smiles list> --unimol-downstream-molecules <mols.tsv>
"""

from __future__ import annotations

import argparse
import csv
import datetime
import gzip
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from data_loading.chunk_names import is_staging_chunk_dir
from data_loading.corpus_exclusions import metadata_digest_line

SCHEMA = "mind_corpus_exclusions_v1"
SPLITS = ("train", "val", "test")

# Domain keys of the manifest: the dataset_type names of the chunk metadata, which are
# also the domain names of the multi-domain loader (config keys 'pdb' / 'metabolite'
# map to 'protein' / 'coconut' in core.train_pretrain.METADATA_DOMAIN_NAMES).
PROTEIN = "protein"
RNA = "rna"
COCONUT = "coconut"
UNIMOL = "unimol"
UNIMOL_ID_FORMAT = "unimol_{record}"
UNIMOL_MATCH_LEVEL = "connectivity (first 14 characters of the InChIKey)"
UNIMOL_REPORT_SCHEMA = "mind_unimol_plan_check_v1"

IDENTITY_MIN = 0.80
COVERAGE_MIN = 0.90
_TOL = 1e-12
ALLOWED_QUERY_ROLES = ("val", "test")
# Downstream tables name their validation split 'valid'.
DOWNSTREAM_EXCLUDED_SPLITS = {"valid": "val", "val": "val", "test": "test"}
RNA_VARIANT = "B"

_INCHIKEY = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
_CHUNK_NAME = re.compile(r"_chunk_(\d+)$")
_HIT_COLUMNS = ("query_seq", "chain_id", "split", "identity", "coverage", "kind")
_QUERY_COLUMNS = ("task", "split", "role", "id", "seq")
_DOWNSTREAM_COLUMNS = ("dataset", "task", "split", "smiles", "inchikey")
_MOLECULE_KEY_COLUMNS = ("record", "molecule", "split", "smiles", "num_atoms", "inchikey")
_PLAN_COLUMNS = ("record", "split", "chunk", "position", "molecule", "conformer")


class ManifestError(ValueError):
    """An input violates the contract of this generator."""


# --------------------------------------------------------------------------- files


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def _require_file(path: Path, label: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"{label}: input file not found: {path}")
    return path


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", newline="")
    return open(path, "r", newline="")


def read_table(path: Path, columns: Sequence[str], label: str, delimiter: str) -> Iterator[Tuple[int, dict]]:
    """Yield (line number, row) of a delimited table; the header must contain ``columns``."""
    with _open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        header = reader.fieldnames or []
        missing = [name for name in columns if name not in header]
        if missing:
            raise ManifestError(f"{label}: {path} lacks column(s) {missing}; header is {header}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ManifestError(f"{label}: {path} line {reader.line_num} has the wrong number of fields")
            yield reader.line_num, row


# --------------------------------------------------------------------------- protein


def load_protein_hits(hits_path: Path, queries_path: Path, label: str) -> Tuple[Dict[str, str], Dict[str, Dict[str, str]]]:
    """Chains hit by a validation/test query at the identity and coverage thresholds.

    Returns ``(chain -> corpus split, task -> {chain -> corpus split})``.
    """
    seq_tasks: Dict[str, Set[str]] = defaultdict(set)
    n_queries = 0
    for line, row in read_table(queries_path, _QUERY_COLUMNS, f"{label} queries", "\t"):
        if row["role"] not in ALLOWED_QUERY_ROLES:
            raise ManifestError(
                f"{label} queries: {queries_path} line {line}: role {row['role']!r} is not one of "
                f"{ALLOWED_QUERY_ROLES}; only validation and test targets define exclusions"
            )
        if not row["seq"] or not row["task"]:
            raise ManifestError(f"{label} queries: {queries_path} line {line}: empty task or sequence")
        seq_tasks[row["seq"]].add(row["task"])
        n_queries += 1
    if n_queries == 0:
        raise ManifestError(f"{label} queries: {queries_path} has no rows")

    chain_split: Dict[str, str] = {}
    per_task: Dict[str, Dict[str, str]] = defaultdict(dict)
    n_hits = 0
    for line, row in read_table(hits_path, _HIT_COLUMNS, f"{label} hits", "\t"):
        n_hits += 1
        if row["query_seq"] not in seq_tasks:
            raise ManifestError(
                f"{label} hits: {hits_path} line {line}: query sequence is not in the query table {queries_path}"
            )
        if row["split"] not in SPLITS:
            raise ManifestError(f"{label} hits: {hits_path} line {line}: split {row['split']!r} not in {SPLITS}")
        if not row["chain_id"]:
            raise ManifestError(f"{label} hits: {hits_path} line {line}: empty chain_id")
        try:
            identity, coverage = float(row["identity"]), float(row["coverage"])
        except ValueError as error:
            raise ManifestError(f"{label} hits: {hits_path} line {line}: non-numeric identity/coverage") from error
        if identity < IDENTITY_MIN - _TOL or coverage < COVERAGE_MIN - _TOL:
            continue
        chain = row["chain_id"]
        if chain_split.setdefault(chain, row["split"]) != row["split"]:
            raise ManifestError(f"{label} hits: chain {chain!r} appears with two splits")
        for task in seq_tasks[row["query_seq"]]:
            per_task[task][chain] = row["split"]
    if n_hits == 0:
        raise ManifestError(f"{label} hits: {hits_path} has no rows")
    return chain_split, dict(per_task)


# --------------------------------------------------------------------------- RNA


def load_rna_entry_list(path: Path) -> Tuple[Dict[str, str], Set[str]]:
    """Chain-level exclusion list (variant B): ``(chain -> split, set of PDB entries)``."""
    try:
        document = json.loads(Path(path).read_text())
    except json.JSONDecodeError as error:
        raise ManifestError(f"RNA exclusion list {path} is not valid JSON: {error}") from error
    if not isinstance(document, dict) or document.get("variant") != RNA_VARIANT:
        raise ManifestError(f"RNA exclusion list {path}: expected a JSON object with variant {RNA_VARIANT!r}")
    exclusions = document.get("exclusions")
    if not isinstance(exclusions, list) or not exclusions:
        raise ManifestError(f"RNA exclusion list {path}: 'exclusions' must be a non-empty list")
    chains: Dict[str, str] = {}
    for item in exclusions:
        if not isinstance(item, dict) or not all(key in item for key in ("chain_id", "split", "pdb_entry")):
            raise ManifestError(f"RNA exclusion list {path}: entry without chain_id/split/pdb_entry: {item!r}")
        chain, entry = item["chain_id"], item["pdb_entry"]
        if item["split"] not in SPLITS:
            raise ManifestError(f"RNA exclusion list {path}: chain {chain!r} has split {item['split']!r}")
        if chain in chains:
            raise ManifestError(f"RNA exclusion list {path}: duplicate chain {chain!r}")
        if "_" not in chain or chain.split("_", 1)[0] != entry:
            raise ManifestError(f"RNA exclusion list {path}: chain {chain!r} does not start with its pdb_entry {entry!r}")
        chains[chain] = item["split"]
    return chains, {chain.split("_", 1)[0] for chain in chains}


# --------------------------------------------------------------------------- COCONUT


# Modalities of the downstream task configs (``modality`` in each ``task.yaml``). A task whose input has a
# small-molecule side must be represented in the molecule reference table; the others are covered by the
# protein and RNA sections. A modality in neither set stops the generator, so that a new kind of task
# cannot slip past the reference silently.
MOLECULE_MODALITIES = frozenset({"small_molecule", "complex", "rna_small_molecule"})
NON_MOLECULE_MODALITIES = frozenset({"protein", "rna"})
MOLECULE_DATASET_OF_FAMILY = {"molnet": "molnet", "npass": "npass", "lba": "lba", "rnalig": "rnalig"}
REFERENCE_SPLITS = ("valid", "test")


def expected_reference_tasks() -> Dict[str, str]:
    """Reference-table task name -> dataset family, for every active downstream task with a molecule side.

    Derived from the downstream task registry: MoleculeNet and NPASS tasks appear under their own name
    (NPASS rows carry a ``/seed<N>`` suffix that is stripped before the comparison), the ATOM3D-LBA ligands
    under ``lba<identity>`` for each identity split tag, and each RNA-ligand task under ``<task>/<split tag>``.
    """
    import yaml

    from downstream.tasks import MOLNET_TASKS, NPASS_TASKS, RNALIG_TASKS, TASKS, load_task

    expected: Dict[str, str] = {}
    for name in TASKS:
        module = load_task(name)
        with open(module.TASK_YAML) as handle:
            config = yaml.safe_load(handle)
        modality = config.get("modality")
        if modality in NON_MOLECULE_MODALITIES:
            continue
        if modality not in MOLECULE_MODALITIES:
            raise ManifestError(
                f"downstream task {name!r} has modality {modality!r}, which the exclusion generator does not know; "
                f"decide whether its molecules belong in the reference table and extend MOLECULE_MODALITIES or "
                f"NON_MOLECULE_MODALITIES"
            )
        if name in MOLNET_TASKS:
            expected[name] = "molnet"
        elif name in NPASS_TASKS:
            expected[name] = "npass"
        elif name == "lba":
            for tag in config["split_tags"]:
                if not tag.startswith("identity"):
                    raise ManifestError(f"LBA split tag {tag!r} does not start with 'identity'")
                expected[f"lba{tag[len('identity'):]}"] = "lba"
        elif name in RNALIG_TASKS:
            for tag in config["split_tags"]:
                expected[f"{name}/{tag}"] = "rnalig"
        else:
            raise ManifestError(
                f"downstream task {name!r} has a molecule side but no rule names its rows in the reference table"
            )
    if not expected:
        raise ManifestError("the downstream task registry yielded no task with a molecule side")
    return expected


def check_downstream_task_coverage(cells: Dict[Tuple[str, str, str], int], path: Path) -> Dict[str, Dict[str, int]]:
    """Every active molecule task must have validation and test rows; unknown tasks are refused.

    ``cells`` maps ``(dataset, task, split)`` to a row count. Returns ``task -> {split: rows}`` (the scope that
    is recorded in the manifest).
    """
    expected = expected_reference_tasks()
    scope: Dict[str, Dict[str, int]] = {}
    for (dataset, task, split), rows in cells.items():
        base = task.split("/seed", 1)[0] if dataset == "npass" else task
        if expected.get(base) != dataset:
            raise ManifestError(
                f"downstream molecules: {path}: rows for dataset {dataset!r}, task {task!r} do not belong to any "
                f"active downstream task (registry tasks with molecules: {sorted(expected)})"
            )
        per_split = scope.setdefault(base, {})
        per_split[DOWNSTREAM_EXCLUDED_SPLITS[split]] = per_split.get(DOWNSTREAM_EXCLUDED_SPLITS[split], 0) + rows
    missing = sorted(
        f"{task}:{split}" for task in expected for split in ("val", "test") if scope.get(task, {}).get(split, 0) == 0
    )
    if missing:
        raise ManifestError(
            f"downstream molecules: {path} does not cover every active downstream task with a molecule side; "
            f"no validation/test rows for {len(missing)} (task:split) cell(s), first {missing[:8]}. A molecule "
            f"that is not in the reference table cannot be excluded from the pretraining corpus"
        )
    return {task: dict(sorted(per_split.items())) for task, per_split in sorted(scope.items())}


@dataclass
class DownstreamReference:
    """The downstream molecule table after validation: keys, rows without a key, and the covered task scope."""

    keys: Set[str]
    without_key: int
    scope: Dict[str, Dict[str, int]]


def read_downstream_reference(path: Path) -> DownstreamReference:
    keys: Set[str] = set()
    without_key = 0
    cells: Dict[Tuple[str, str, str], int] = defaultdict(int)
    for line, row in read_table(path, _DOWNSTREAM_COLUMNS, "downstream molecules", "\t"):
        if row["split"] not in DOWNSTREAM_EXCLUDED_SPLITS:
            raise ManifestError(
                f"downstream molecules: {path} line {line}: split {row['split']!r} is not one of "
                f"{sorted(DOWNSTREAM_EXCLUDED_SPLITS)}; only validation and test molecules define exclusions"
            )
        cells[(row["dataset"], row["task"], row["split"])] += 1
        key = row["inchikey"]
        if not key:
            without_key += 1
            continue
        if not _INCHIKEY.match(key):
            raise ManifestError(f"downstream molecules: {path} line {line}: malformed InChIKey {key!r}")
        keys.add(key)
    if not keys:
        raise ManifestError(f"downstream molecules: {path} yielded no InChIKey")
    return DownstreamReference(keys, without_key, check_downstream_task_coverage(cells, path))


def load_downstream_inchikeys(path: Path) -> Tuple[Set[str], int]:
    """Full InChIKeys of downstream validation/test molecules, and the number of rows without a key.

    The table must cover every active downstream task that has a small-molecule side
    (``check_downstream_task_coverage``).
    """
    reference = read_downstream_reference(path)
    return reference.keys, reference.without_key


def load_coconut_molecules(keys_path: Path, downstream_keys: Set[str]) -> Dict[str, str]:
    """Molecule hash -> corpus split for molecules whose full InChIKey is a downstream key."""
    seen: Set[str] = set()
    matched: Dict[str, str] = {}
    for line, row in read_table(keys_path, _MOLECULE_KEY_COLUMNS, "COCONUT molecule keys", "\t"):
        molecule, key = row["molecule"], row["inchikey"]
        if not molecule:
            raise ManifestError(f"COCONUT molecule keys: {keys_path} line {line}: empty molecule")
        if molecule in seen:
            raise ManifestError(f"COCONUT molecule keys: {keys_path} line {line}: duplicate molecule {molecule!r}")
        seen.add(molecule)
        if not _INCHIKEY.match(key):
            raise ManifestError(f"COCONUT molecule keys: {keys_path} line {line}: malformed InChIKey {key!r}")
        if row["split"] not in SPLITS:
            raise ManifestError(f"COCONUT molecule keys: {keys_path} line {line}: split {row['split']!r}")
        if key in downstream_keys:
            matched[molecule] = row["split"]
    return matched


def load_coconut_records(plan_path: Path, molecules: Dict[str, str]) -> Dict[str, Tuple[str, int]]:
    """All planned conformer records of the matched molecules: ``mol_id -> (split, chunk)``."""
    records: Dict[str, Tuple[str, int]] = {}
    covered: Set[str] = set()
    for line, row in read_table(plan_path, _PLAN_COLUMNS, "COCONUT plan", ","):
        molecule = row["molecule"]
        if molecule not in molecules:
            continue
        if row["split"] != molecules[molecule]:
            raise ManifestError(
                f"COCONUT plan: {plan_path} line {line}: molecule {molecule!r} is in split {row['split']!r} "
                f"but the molecule table says {molecules[molecule]!r}"
            )
        try:
            record, chunk = int(row["record"]), int(row["chunk"])
        except ValueError as error:
            raise ManifestError(f"COCONUT plan: {plan_path} line {line}: non-integer record/chunk") from error
        mol_id = f"coconut_{record}"
        if mol_id in records:
            raise ManifestError(f"COCONUT plan: {plan_path} line {line}: duplicate record {record}")
        records[mol_id] = (row["split"], chunk)
        covered.add(molecule)
    absent = sorted(set(molecules) - covered)
    if absent:
        raise ManifestError(
            f"COCONUT plan: {len(absent)} matched molecule(s) have no planned record, e.g. {absent[:3]}"
        )
    return records


# --------------------------------------------------------------------------- UniMol

# Runs in a separate interpreter per shard so that a crash inside RDKit costs one shard, not the run.
_INCHIKEY_WORKER = r'''
import os, sys
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
from rdkit.Chem import inchi
src, dst = sys.argv[1], sys.argv[2]
with open(src, encoding="utf-8") as handle, open(dst + ".tmp", "w", encoding="utf-8") as out:
    for line in handle:
        key = ""
        mol = Chem.MolFromSmiles(line.rstrip("\n"))
        if mol is not None:
            try:
                key = inchi.MolToInchiKey(mol) or ""
            except Exception:
                key = ""
        out.write(key + "\n")
os.replace(dst + ".tmp", dst)
'''
UNIMOL_SHARD_SIZE = 50_000


def _worker_identity(command: Sequence[str]) -> str:
    """Identity of the key-computing method: the worker source for the default command, else the command line."""
    if command[-1] == _INCHIKEY_WORKER:
        return hashlib.sha256(_INCHIKEY_WORKER.encode("utf-8")).hexdigest()
    return hashlib.sha256("\0".join(command).encode("utf-8")).hexdigest()


_HEX16 = re.compile(r"^[0-9a-f]{16}$")


def smiles_molecule_hash(smiles: str) -> int:
    """The plan's molecule identity: blake2b (8 bytes) of the stripped SMILES, as an integer."""
    return int.from_bytes(hashlib.blake2b(smiles.strip().encode("utf-8"), digest_size=8).digest(), "big")


@dataclass
class UnimolPlan:
    """Columns of a UniMol build plan, one entry per planned record."""

    record: "np.ndarray"
    split: "np.ndarray"       # index into SPLITS
    chunk: "np.ndarray"
    molecule: "np.ndarray"    # uint64 hash of the SMILES


def load_unimol_plan(path: Path) -> UnimolPlan:
    import numpy as np
    import pandas as pd

    try:
        frame = pd.read_csv(path, dtype={"molecule": str, "split": str})
    except (ValueError, OSError) as error:
        raise ManifestError(f"UniMol plan: {path} cannot be read as a table: {error}") from error
    missing = [name for name in _PLAN_COLUMNS if name not in frame.columns]
    if missing:
        raise ManifestError(f"UniMol plan: {path} lacks column(s) {missing}; header is {list(frame.columns)}")
    if len(frame) == 0:
        raise ManifestError(f"UniMol plan: {path} has no rows")
    for name in ("record", "chunk"):
        if not pd.api.types.is_integer_dtype(frame[name]):
            raise ManifestError(f"UniMol plan: {path} column {name!r} must hold integers")
    if frame["record"].duplicated().any():
        raise ManifestError(f"UniMol plan: {path} lists a record more than once")
    split_code = frame["split"].map({name: index for index, name in enumerate(SPLITS)})
    if split_code.isna().any():
        bad = sorted(set(frame["split"][split_code.isna()].astype(str)))[:3]
        raise ManifestError(f"UniMol plan: {path} has split value(s) {bad} outside {SPLITS}")
    if frame["molecule"].isna().any() or not frame["molecule"].str.fullmatch(_HEX16.pattern).all():
        raise ManifestError(f"UniMol plan: {path} column 'molecule' must hold 16 lowercase hex digits")
    return UnimolPlan(
        record=frame["record"].to_numpy(dtype=np.int64),
        split=split_code.to_numpy(dtype=np.uint8),
        chunk=frame["chunk"].to_numpy(dtype=np.int64),
        molecule=np.array([int(value, 16) for value in frame["molecule"]], dtype=np.uint64),
    )


def load_smiles_for_plan(path: Path, molecules: Set[int]) -> Tuple[Dict[int, str], int]:
    """Map every planned molecule hash to its SMILES; returns ``(hash -> smiles, lines read)``.

    The list may hold SMILES that are not in the plan (they are ignored). Every planned molecule must be
    found: a molecule without a SMILES cannot be compared, so the run stops instead of skipping it.
    """
    found: Dict[int, str] = {}
    lines = 0
    with _open_text(path) as handle:
        for line in handle:
            lines += 1
            smiles = line.strip()
            if not smiles:
                raise ManifestError(f"UniMol SMILES list: {path} line {lines} is empty")
            digest = smiles_molecule_hash(smiles)
            if digest not in molecules:
                continue
            if len(smiles.split()) != 1:
                raise ManifestError(f"UniMol SMILES list: {path} line {lines} holds whitespace inside a SMILES")
            if found.setdefault(digest, smiles) != smiles:
                raise ManifestError(
                    f"UniMol SMILES list: {path} line {lines}: two different SMILES share the molecule hash "
                    f"{digest:016x}; the plan cannot tell them apart"
                )
    if lines == 0:
        raise ManifestError(f"UniMol SMILES list: {path} has no lines")
    absent = sorted(molecules - set(found))
    if absent:
        raise ManifestError(
            f"UniMol SMILES list: {len(absent)} of {len(molecules)} planned molecule(s) have no SMILES in {path}, "
            f"e.g. {[f'{value:016x}' for value in absent[:3]]}; the list must contain every SMILES of the build input"
        )
    return found, lines


def _run_inchikey_shard(command: Sequence[str], src: Path, dst: Path, crashes: List[str]) -> None:
    """Write the InChIKeys of ``src`` (one SMILES per line) to ``dst``; a crashing shard is bisected."""
    result = subprocess.run([*command, str(src), str(dst)], capture_output=True)
    if result.returncode == 0:
        return
    lines = src.read_text(encoding="utf-8").split("\n")[:-1]
    if len(lines) == 1:
        crashes.append(lines[0])
        dst.write_text("\n", encoding="utf-8")
        return
    parts = 8 if len(lines) >= 8 else len(lines)
    step = -(-len(lines) // parts)
    outputs = []
    for index in range(parts):
        piece = lines[index * step:(index + 1) * step]
        if not piece:
            continue
        piece_src, piece_dst = Path(f"{src}.p{index}"), Path(f"{dst}.p{index}")
        piece_src.write_text("\n".join(piece) + "\n", encoding="utf-8")
        _run_inchikey_shard(command, piece_src, piece_dst, crashes)
        outputs.append((piece_src, piece_dst))
    dst.write_text("".join(piece_dst.read_text(encoding="utf-8") for _, piece_dst in outputs), encoding="utf-8")
    for piece_src, piece_dst in outputs:
        piece_src.unlink()
        piece_dst.unlink()


def compute_inchikeys(
    smiles: Sequence[str],
    work_dir: Path,
    workers: int,
    shard_size: int = UNIMOL_SHARD_SIZE,
    command: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[str], str]:
    """InChIKeys (empty string when RDKit gives none) in the order of ``smiles``.

    Returns ``(keys, crashing SMILES, RDKit version)``. Shards are written to ``work_dir``. A shard is
    reused only when its recorded SMILES hash, RDKit version, line count and worker identity equal the
    current ones and the recorded SHA-256 of its ``.keys`` file equals the file's content; a shard
    without a recorded keys digest (written by an older version) is recomputed. A recorded digest that
    differs from the file stops the run, because the file was changed after it was written.
    """
    import rdkit

    if workers < 1 or shard_size < 1:
        raise ManifestError("workers and shard size must be positive")
    command = list(command) if command is not None else [sys.executable, "-I", "-c", _INCHIKEY_WORKER]
    worker = _worker_identity(command)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    shards = [(index, smiles[start:start + shard_size]) for index, start in enumerate(range(0, len(smiles), shard_size))]
    crashes: List[str] = []

    def job(item: Tuple[int, Sequence[str]]) -> List[str]:
        index, part = item
        src, dst = work_dir / f"shard_{index:05d}.smi", work_dir / f"shard_{index:05d}.keys"
        meta = work_dir / f"shard_{index:05d}.json"
        text = "\n".join(part) + "\n"
        record = {"smiles_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "rdkit": rdkit.__version__,
                  "lines": len(part), "worker_sha256": worker}
        recorded = json.loads(meta.read_text()) if meta.is_file() else {}
        reusable = dst.is_file() and all(recorded.get(name) == value for name, value in record.items())
        if reusable and "keys_sha256" in recorded:
            actual = sha256_file(dst)
            if actual != recorded["keys_sha256"]:
                raise ManifestError(
                    f"InChIKey shard {dst}: content digest {actual} differs from the recorded {recorded['keys_sha256']}; "
                    f"the file changed after it was written (delete the shard or use a new work directory)"
                )
        else:
            reusable = False
        if not reusable:
            meta.unlink(missing_ok=True)
            src.write_text(text, encoding="utf-8")
            shard_crashes: List[str] = []
            _run_inchikey_shard(command, src, dst, shard_crashes)
            crashes.extend(shard_crashes)
            record["crashing_smiles"] = shard_crashes
            record["keys_sha256"] = sha256_file(dst)
            meta.write_text(json.dumps(record))
        else:
            crashes.extend(recorded.get("crashing_smiles", []))
        keys = dst.read_text(encoding="utf-8").split("\n")[:-1]
        if len(keys) != len(part):
            raise ManifestError(f"InChIKey shard {dst}: {len(keys)} keys for {len(part)} SMILES")
        return keys

    keys: List[str] = []
    with ThreadPoolExecutor(workers) as pool:
        for shard_keys in pool.map(job, shards):
            keys.extend(shard_keys)
    return keys, crashes, rdkit.__version__


@dataclass
class UnimolMatches:
    """Records of matched molecules: ``planned[mol_id] = (split, chunk)``, plus counts and provenance."""

    planned: Dict[str, Tuple[str, int]]
    counts: dict
    provenance: dict

    @property
    def ids(self) -> List[str]:
        return sorted(self.planned)


def match_unimol(
    plan_path: Path,
    smiles_path: Path,
    downstream_path: Path,
    work_dir: Path,
    workers: int,
    shard_size: int = UNIMOL_SHARD_SIZE,
    command: Optional[Sequence[str]] = None,
) -> UnimolMatches:
    """Plan records whose molecule matches a downstream validation/test molecule at connectivity level."""
    import numpy as np

    downstream_keys, without_key = load_downstream_inchikeys(downstream_path)
    downstream_connectivity = {key[:14] for key in downstream_keys}
    plan = load_unimol_plan(plan_path)
    molecules = set(np.unique(plan.molecule).tolist())
    smiles_of, lines = load_smiles_for_plan(smiles_path, molecules)
    ordered = sorted(smiles_of.items(), key=lambda item: item[1])
    keys, crashes, rdkit_version = compute_inchikeys([smiles for _, smiles in ordered], work_dir, workers,
                                                     shard_size, command)
    matched: Set[int] = set()
    exact: Set[int] = set()
    without_inchikey = 0
    for (digest, _), key in zip(ordered, keys):
        if not key:
            without_inchikey += 1
            continue
        if not _INCHIKEY.match(key):
            raise ManifestError(f"UniMol: RDKit returned a malformed InChIKey {key!r}")
        if key[:14] in downstream_connectivity:
            matched.add(digest)
            if key in downstream_keys:
                exact.add(digest)
    selected = np.flatnonzero(np.isin(plan.molecule, np.array(sorted(matched), dtype=np.uint64)))
    planned: Dict[str, Tuple[str, int]] = {}
    split_of_molecule: Dict[int, int] = {}
    for position in selected.tolist():
        mol_id = UNIMOL_ID_FORMAT.format(record=int(plan.record[position]))
        planned[mol_id] = (SPLITS[int(plan.split[position])], int(plan.chunk[position]))
        digest = int(plan.molecule[position])
        if split_of_molecule.setdefault(digest, int(plan.split[position])) != int(plan.split[position]):
            raise ManifestError(f"UniMol plan: molecule {digest:016x} is planned in more than one split")
    if not planned:
        raise ManifestError("UniMol: no planned molecule matches a downstream molecule; refusing to write an empty list")
    by_split = Counter(split for split, _ in planned.values())
    molecules_by_split = Counter(SPLITS[code] for code in split_of_molecule.values())
    counts = {
        "match_level": UNIMOL_MATCH_LEVEL,
        "downstream_inchikeys": len(downstream_keys),
        "downstream_connectivity_blocks": len(downstream_connectivity),
        "downstream_rows_without_inchikey": without_key,
        "smiles_list_lines": lines,
        "plan_records": int(plan.record.size),
        "plan_molecules": len(molecules),
        "molecules_without_inchikey": without_inchikey,
        "smiles_crashing_rdkit": len(crashes),
        "matched_molecules": len(matched),
        "matched_molecules_by_split": {split: molecules_by_split.get(split, 0) for split in SPLITS},
        "matched_molecules_full_inchikey": len(exact),
        "matched_molecules_connectivity_only": len(matched - exact),
        "planned_total": len(planned),
        "planned_by_split": {split: by_split.get(split, 0) for split in SPLITS},
    }
    provenance = {"match_level": UNIMOL_MATCH_LEVEL, "rdkit": rdkit_version, "molecule_hash": "blake2b-64 of the stripped SMILES"}
    return UnimolMatches(planned=planned, counts=counts, provenance=provenance)


def check_unimol_build(prefix: Path, plan_path: Path) -> dict:
    """The build manifest of ``prefix`` must be complete and record the plan that is used here."""
    manifest_path = Path(f"{prefix}_build_manifest.json")
    if not manifest_path.is_file():
        raise ManifestError(f"UniMol build manifest not found: {manifest_path}")
    try:
        build = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        raise ManifestError(f"{manifest_path}: not valid JSON: {error}") from error
    if build.get("status") != "complete":
        raise ManifestError(f"{manifest_path}: build status is {build.get('status')!r}, not 'complete'")
    plan_hash = sha256_file(plan_path)
    if build.get("plan_sha256") != plan_hash:
        raise ManifestError(
            f"{manifest_path}: records plan sha256 {build.get('plan_sha256')!r}, but the plan given is {plan_hash}"
        )
    return {
        "build_manifest": file_record(manifest_path),
        "plan_sha256": plan_hash,
        "code_sha256": (build.get("code") or {}).get("sha256"),
        "git_sha": build.get("git_sha"),
        "finished_utc": build.get("finished_utc"),
    }


# --------------------------------------------------------------------------- chunk metadata


class ChunkScan:
    """Metadata-level view of one domain: corpus counts and the locations of wanted ids."""

    def __init__(self, domain: str, prefix: Path):
        self.domain = domain
        self.prefix = str(prefix)
        self.samples_by_split: Counter = Counter()
        self.files = 0
        self.found: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        self.failed: Dict[str, Tuple[str, int]] = {}
        self.digest = hashlib.sha256()


def discover_chunk_dirs(prefix: Path, split: str) -> List[Path]:
    """Finished chunk directories of ``<prefix>_<split>_chunk_*`` (the loader's discovery rule)."""
    prefix = Path(prefix)
    found = sorted(prefix.parent.glob(f"{prefix.name}_{split}_chunk_*"))
    found = [path for path in found if not is_staging_chunk_dir(path)]
    for path in found:
        if not path.is_dir() or _CHUNK_NAME.search(path.name) is None:
            raise ManifestError(f"unexpected entry among the chunks of {prefix}_{split}: {path}")
    if not found:
        raise ManifestError(f"no chunk directories found for {prefix}_{split}_chunk_*")
    return found


def scan_chunk_metadata(
    domain: str,
    prefix: Path,
    wanted: Callable[[str], bool],
    check_coconut_records: bool = False,
    record_id_prefix: Optional[str] = None,
) -> ChunkScan:
    """Read every chunk metadata file of a domain; collect the ids accepted by ``wanted``.

    With ``record_id_prefix`` (``check_coconut_records`` means ``"coconut"``) every sample must
    have ``mol_id == "<prefix>_<record>"``.
    """
    record_prefix = "coconut" if check_coconut_records else record_id_prefix
    scan = ChunkScan(domain, prefix)
    for split in SPLITS:
        for chunk_dir in discover_chunk_dirs(prefix, split):
            chunk = int(_CHUNK_NAME.search(chunk_dir.name).group(1))
            metadata_files = sorted((chunk_dir / "processed").glob("*_metadata.json"))
            if len(metadata_files) != 1:
                raise ManifestError(
                    f"{chunk_dir}: expected exactly one processed/*_metadata.json, found {len(metadata_files)}"
                )
            path = metadata_files[0]
            raw = path.read_bytes()
            scan.digest.update(metadata_digest_line(chunk_dir.name, path.name, raw))
            scan.files += 1
            try:
                metadata = json.loads(raw)
            except json.JSONDecodeError as error:
                raise ManifestError(f"{path}: not valid JSON: {error}") from error
            if metadata.get("dataset_type") != domain:
                raise ManifestError(f"{path}: dataset_type {metadata.get('dataset_type')!r}, expected {domain!r}")
            if metadata.get("split") != split:
                raise ManifestError(f"{path}: split {metadata.get('split')!r}, expected {split!r} from the directory name")
            samples = metadata.get("samples")
            if not isinstance(samples, list) or metadata.get("num_samples") != len(samples):
                raise ManifestError(f"{path}: 'samples' missing or num_samples does not match its length")
            for sample in samples:
                mol_id = sample.get("mol_id") if isinstance(sample, dict) else None
                if not isinstance(mol_id, str) or not mol_id:
                    raise ManifestError(f"{path}: sample without a string mol_id: {sample!r}")
                if record_prefix is not None and mol_id != f"{record_prefix}_{sample.get('record')}":
                    raise ManifestError(f"{path}: mol_id {mol_id!r} does not match record {sample.get('record')!r}")
                if wanted(mol_id):
                    scan.found[mol_id].append((split, chunk))
            scan.samples_by_split[split] += len(samples)
            for failure in metadata.get("failures") or []:
                if isinstance(failure, dict) and isinstance(failure.get("id"), str):
                    scan.failed[failure["id"]] = (split, chunk)
    return scan


def _single_location(scan: ChunkScan, mol_id: str) -> Tuple[str, int]:
    locations = scan.found.get(mol_id, [])
    if len(locations) != 1:
        raise ManifestError(
            f"{scan.domain}: id {mol_id!r} was found {len(locations)} times in the chunk metadata under "
            f"{scan.prefix}_<split>_chunk_*; expected exactly once"
        )
    return locations[0]


def _chunk_source(scan: ChunkScan) -> dict:
    return {"prefix": scan.prefix, "metadata_files": scan.files, "metadata_digest_sha256": scan.digest.hexdigest()}


def _domain_counts(scan: ChunkScan, ids_by_split: Counter) -> dict:
    corpus = {split: scan.samples_by_split[split] for split in SPLITS}
    return {
        "excluded_by_split": {split: ids_by_split.get(split, 0) for split in SPLITS},
        "excluded_total": sum(ids_by_split.values()),
        "corpus_by_split": corpus,
        "corpus_total": sum(corpus.values()),
        "metadata_files": scan.files,
    }


# --------------------------------------------------------------------------- domains


def build_protein(args) -> Tuple[List[str], dict, dict]:
    screen_chain, screen_tasks = load_protein_hits(args.protein_screen_hits, args.protein_screen_queries, "protein screen")
    lba_chain, lba_tasks = load_protein_hits(args.protein_lba_hits, args.protein_lba_queries, "protein LBA")
    union: Dict[str, str] = dict(screen_chain)
    for chain, split in lba_chain.items():
        if union.setdefault(chain, split) != split:
            raise ManifestError(f"protein: chain {chain!r} has different splits in the two screens")
    scan = scan_chunk_metadata(PROTEIN, args.protein_chunk_prefix, union.__contains__)
    by_split: Counter = Counter()
    for chain, split in union.items():
        found_split, _ = _single_location(scan, chain)
        if found_split != split:
            raise ManifestError(f"protein: chain {chain!r} is in split {found_split!r} of the chunks but {split!r} in the hit table")
        by_split[split] += 1
    counts = _domain_counts(scan, by_split)
    counts["components"] = {
        "screen_union": len(screen_chain),
        "screen_by_task": {task: len(chains) for task, chains in sorted(screen_tasks.items())},
        "lba_union": len(lba_chain),
        "lba_by_task": {task: len(chains) for task, chains in sorted(lba_tasks.items())},
        "in_both_screen_and_lba": len(set(screen_chain) & set(lba_chain)),
        "lba_not_in_screen": len(set(lba_chain) - set(screen_chain)),
    }
    counts["planned_total"] = len(union)
    counts["present_total"] = len(union)
    counts["planned_not_in_chunks"] = 0
    counts["rule"] = {"identity_min": IDENTITY_MIN, "coverage_min": COVERAGE_MIN}
    return sorted(union), counts, _chunk_source(scan)


def build_rna(args) -> Tuple[List[str], dict, dict]:
    listed, entries = load_rna_entry_list(args.rna_exclusion_list)
    entry_of = lambda mol_id: mol_id.split("_", 1)[0]
    scan = scan_chunk_metadata(RNA, args.rna_chunk_prefix, lambda mol_id: "_" in mol_id and entry_of(mol_id) in entries)
    ids = sorted(scan.found)
    for mol_id in ids:
        _single_location(scan, mol_id)
    missing = sorted(chain for chain in listed if chain not in scan.found)
    if missing:
        raise ManifestError(f"rna: listed chain(s) not found in the chunk metadata: {missing[:5]}")
    for chain, split in listed.items():
        if scan.found[chain][0][0] != split:
            raise ManifestError(f"rna: chain {chain!r} is in split {scan.found[chain][0][0]!r} of the chunks but {split!r} in the list")
    entry_splits: Dict[str, Set[str]] = defaultdict(set)
    for mol_id in ids:
        entry_splits[entry_of(mol_id)].add(scan.found[mol_id][0][0])
    empty = sorted(entries - set(entry_splits))
    if empty:
        raise ManifestError(f"rna: listed entr(ies) without any chain in the chunks: {empty[:5]}")
    split_spanning = sorted(entry for entry, splits in entry_splits.items() if len(splits) > 1)
    if split_spanning:
        raise ManifestError(f"rna: entr(ies) spanning more than one split (the corpus splits by PDB entry): {split_spanning[:5]}")
    by_split = Counter(scan.found[mol_id][0][0] for mol_id in ids)
    counts = _domain_counts(scan, by_split)
    counts["listed_chains"] = len(listed)
    counts["listed_chains_by_split"] = dict(Counter(listed.values()))
    counts["entries"] = len(entries)
    counts["entry_level_chains"] = len(ids)
    counts["added_by_entry_expansion"] = len(ids) - len(listed)
    counts["planned_total"] = len(ids)
    counts["present_total"] = len(ids)
    counts["planned_not_in_chunks"] = 0
    return ids, counts, _chunk_source(scan)


def build_coconut(args) -> Tuple[List[str], dict, dict]:
    downstream_keys, without_key = load_downstream_inchikeys(args.coconut_downstream_molecules)
    molecules = load_coconut_molecules(args.coconut_molecule_keys, downstream_keys)
    planned = load_coconut_records(args.coconut_plan, molecules)
    scan = scan_chunk_metadata(COCONUT, args.coconut_chunk_prefix, planned.__contains__, check_coconut_records=True)
    present: List[str] = []
    absent: List[str] = []
    for mol_id, (split, chunk) in planned.items():
        if mol_id in scan.found:
            found_split, found_chunk = _single_location(scan, mol_id)
            if (found_split, found_chunk) != (split, chunk):
                raise ManifestError(
                    f"coconut: {mol_id!r} is in {found_split}/chunk {found_chunk} of the chunks but "
                    f"{split}/chunk {chunk} in the plan"
                )
            present.append(mol_id)
        elif mol_id in scan.failed and scan.failed[mol_id] == (split, chunk):
            absent.append(mol_id)
        else:
            raise ManifestError(
                f"coconut: planned record {mol_id!r} is neither in the chunk metadata nor a recorded build failure "
                f"of chunk {chunk} ({split})"
            )
    planned_by_split = Counter(split for split, _ in planned.values())
    by_split = Counter(planned[mol_id][0] for mol_id in present)
    counts = _domain_counts(scan, by_split)
    counts["matched_molecules"] = len(molecules)
    counts["matched_molecules_by_split"] = dict(Counter(molecules.values()))
    counts["downstream_inchikeys"] = len(downstream_keys)
    counts["downstream_rows_without_inchikey"] = without_key
    counts["planned_total"] = len(planned)
    counts["planned_by_split"] = {split: planned_by_split.get(split, 0) for split in SPLITS}
    counts["present_total"] = len(present)
    counts["planned_not_in_chunks"] = len(absent)
    counts["planned_not_in_chunks_by_split"] = dict(Counter(planned[mol_id][0] for mol_id in absent))
    return sorted(present), counts, _chunk_source(scan)


def build_unimol(args, work_dir: Path) -> Tuple[List[str], dict, dict, dict]:
    """UniMol ids checked against the finished build; returns ``(ids, counts, chunk source, provenance)``."""
    build = check_unimol_build(args.unimol_chunk_prefix, args.unimol_plan)
    matches = match_unimol(args.unimol_plan, args.unimol_smiles, args.unimol_downstream_molecules,
                           work_dir, args.unimol_workers)
    planned = matches.planned
    scan = scan_chunk_metadata(UNIMOL, args.unimol_chunk_prefix, planned.__contains__, record_id_prefix=UNIMOL)
    present: List[str] = []
    absent: List[str] = []
    for mol_id, (split, chunk) in planned.items():
        if mol_id in scan.found:
            found_split, found_chunk = _single_location(scan, mol_id)
            if (found_split, found_chunk) != (split, chunk):
                raise ManifestError(
                    f"unimol: {mol_id!r} is in {found_split}/chunk {found_chunk} of the chunks but "
                    f"{split}/chunk {chunk} in the plan"
                )
            present.append(mol_id)
        elif mol_id in scan.failed and scan.failed[mol_id] == (split, chunk):
            absent.append(mol_id)
        else:
            raise ManifestError(
                f"unimol: planned record {mol_id!r} is neither in the chunk metadata nor a recorded build failure "
                f"of chunk {chunk} ({split})"
            )
    by_split = Counter(planned[mol_id][0] for mol_id in present)
    counts = _domain_counts(scan, by_split)
    counts.update(matches.counts)
    counts["present_total"] = len(present)
    counts["planned_not_in_chunks"] = len(absent)
    counts["planned_not_in_chunks_by_split"] = dict(Counter(planned[mol_id][0] for mol_id in absent))
    provenance = {**matches.provenance, "build": build}
    return sorted(present), counts, _chunk_source(scan), provenance


def unimol_requested(args) -> bool:
    return getattr(args, "unimol_plan", None) is not None


# --------------------------------------------------------------------------- manifest


def build_manifest(args) -> dict:
    domains: Dict[str, dict] = {}
    counts: Dict[str, dict] = {}
    chunk_sources: Dict[str, dict] = {}
    for name, builder in ((PROTEIN, build_protein), (RNA, build_rna), (COCONUT, build_coconut)):
        ids, domain_counts, chunk_source = builder(args)
        if len(set(ids)) != len(ids):
            raise ManifestError(f"{name}: internal error, duplicate ids in the result")
        domains[name] = {"mol_ids": ids}
        counts[name] = domain_counts
        chunk_sources[name] = chunk_source
    input_paths = {
        "protein_screen_hits": args.protein_screen_hits,
        "protein_screen_queries": args.protein_screen_queries,
        "protein_lba_hits": args.protein_lba_hits,
        "protein_lba_queries": args.protein_lba_queries,
        "rna_exclusion_list": args.rna_exclusion_list,
        "coconut_downstream_molecules": args.coconut_downstream_molecules,
        "coconut_molecule_keys": args.coconut_molecule_keys,
        "coconut_plan": args.coconut_plan,
    }
    sources: Dict[str, object] = {"date": args.date}
    if unimol_requested(args):
        work_dir = getattr(args, "unimol_work_dir", None)
        if work_dir is not None:
            ids, domain_counts, chunk_source, provenance = build_unimol(args, Path(work_dir))
        else:
            with tempfile.TemporaryDirectory(prefix="unimol_inchikeys_", dir=Path(args.output).parent) as scratch:
                ids, domain_counts, chunk_source, provenance = build_unimol(args, Path(scratch))
        if len(set(ids)) != len(ids):
            raise ManifestError("unimol: internal error, duplicate ids in the result")
        domains[UNIMOL] = {"mol_ids": ids}
        counts[UNIMOL] = domain_counts
        chunk_sources[UNIMOL] = chunk_source
        sources["unimol"] = provenance
        input_paths.update({
            "unimol_plan": args.unimol_plan,
            "unimol_smiles": args.unimol_smiles,
            "unimol_downstream_molecules": args.unimol_downstream_molecules,
        })
    else:
        counts[UNIMOL] = {"excluded_total": 0, "note": "no UniMol graphs are excluded"}
    tables = {"coconut_downstream_molecules": args.coconut_downstream_molecules}
    if unimol_requested(args):
        tables["unimol_downstream_molecules"] = args.unimol_downstream_molecules
    sources["downstream_reference_scope"] = {
        name: read_downstream_reference(path).scope for name, path in sorted(tables.items())
    }
    sources["inputs"] = {name: file_record(path) for name, path in sorted(input_paths.items())}
    sources["chunk_metadata"] = chunk_sources
    return {"schema": SCHEMA, "domains": domains, "counts": counts, "sources": sources}


def render(manifest: dict) -> str:
    return json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def write_new(path: Path, text: str) -> None:
    """Create ``path``; an existing file is never overwritten."""
    try:
        handle = open(path, "x")
    except FileExistsError as error:
        raise ManifestError(f"refusing to overwrite the existing output {path}") from error
    try:
        with handle:
            handle.write(text)
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise


def print_counts(manifest: dict, stream=None) -> None:
    stream = stream or sys.stdout
    for domain, counts in manifest["counts"].items():
        stream.write(f"[{domain}]\n")
        for key, value in counts.items():
            stream.write(f"  {key}: {json.dumps(value, sort_keys=True)}\n")
    stream.write("[mol_ids written]\n")
    for domain, entry in manifest["domains"].items():
        stream.write(f"  {domain}: {len(entry['mol_ids'])}\n")


def _date(value: str) -> str:
    try:
        return datetime.date.fromisoformat(value).isoformat()
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"--date must be YYYY-MM-DD, got {value!r}") from error


def _add_unimol_inputs(parser: argparse.ArgumentParser, chunk_prefix: bool) -> None:
    if chunk_prefix:
        parser.add_argument("--unimol-chunk-prefix", type=Path, default=None,
                            help="prefix of the finished UniMol build (<prefix>_{train,val,test}_chunk_*, "
                                 "<prefix>_build_manifest.json); chunks must store mol_id = unimol_<record>")
    parser.add_argument("--unimol-plan", type=Path, default=None,
                        help="UniMol build plan (<prefix>_plan.csv.gz: record, split, chunk, position, molecule, conformer)")
    parser.add_argument("--unimol-smiles", type=Path, default=None,
                        help="SMILES list of the build input, one per line (optionally .gz); must contain every planned molecule")
    parser.add_argument("--unimol-downstream-molecules", type=Path, default=None,
                        help="downstream molecule table (dataset, task, split, smiles, inchikey)")
    parser.add_argument("--unimol-work-dir", type=Path, default=None,
                        help="directory for the InChIKey shards; given, it is kept and shards that match are reused")
    parser.add_argument("--unimol-workers", type=int, default=4, help="parallel RDKit processes (default 4)")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True, help="new manifest file; an existing file is refused")
    parser.add_argument("--date", type=_date, required=True, help="date recorded in the manifest (YYYY-MM-DD); not read from the clock so the output is reproducible")
    for name, help_text in (
        ("protein-chunk-prefix", "prefix of <prefix>_{train,val,test}_chunk_* protein chunk directories"),
        ("protein-screen-hits", "protein screen hit table (tsv, optionally .gz)"),
        ("protein-screen-queries", "query table of the protein screen"),
        ("protein-lba-hits", "protein-ligand screen hit table"),
        ("protein-lba-queries", "query table of the protein-ligand screen"),
        ("rna-chunk-prefix", "prefix of <prefix>_{train,val,test}_chunk_* RNA chunk directories"),
        ("rna-exclusion-list", "chain-level RNA exclusion list (JSON, variant B)"),
        ("coconut-chunk-prefix", "prefix of <prefix>_{train,val,test}_chunk_* COCONUT chunk directories"),
        ("coconut-downstream-molecules", "downstream molecule table (dataset, task, split, smiles, inchikey)"),
        ("coconut-molecule-keys", "COCONUT molecule table with InChIKey (record, molecule, split, smiles, num_atoms, inchikey)"),
        ("coconut-plan", "COCONUT build plan (csv, optionally .gz: record, split, chunk, position, molecule, conformer)"),
    ):
        parser.add_argument(f"--{name}", type=Path, required=True, help=help_text)
    _add_unimol_inputs(parser, chunk_prefix=True)
    args = parser.parse_args(argv)
    required = ("unimol_chunk_prefix", "unimol_plan", "unimol_smiles", "unimol_downstream_molecules")
    given = [name for name in required if getattr(args, name) is not None]
    if given and len(given) != len(required):
        parser.error("the UniMol options go together: missing "
                     + ", ".join("--" + name.replace("_", "-") for name in required if name not in given))
    if not given and args.unimol_work_dir is not None:
        parser.error("--unimol-work-dir needs the UniMol options")
    return args


def parse_plan_report_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check the UniMol part alone on a build plan: writes a report, never a manifest, reads no chunk.",
        allow_abbrev=False,
    )
    parser.add_argument("--unimol-plan-report", type=Path, required=True, help="new report file; an existing file is refused")
    parser.add_argument("--date", type=_date, required=True, help="date recorded in the report (YYYY-MM-DD)")
    _add_unimol_inputs(parser, chunk_prefix=False)
    args = parser.parse_args(argv)
    for name in ("unimol_plan", "unimol_smiles", "unimol_downstream_molecules"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")
    return args


def run(args) -> dict:
    if Path(args.output).exists():
        raise ManifestError(f"refusing to overwrite the existing output {args.output}")
    if not Path(args.output).parent.is_dir():
        raise ManifestError(f"output directory does not exist: {Path(args.output).parent}")
    names = [
        "protein_screen_hits", "protein_screen_queries", "protein_lba_hits", "protein_lba_queries",
        "rna_exclusion_list", "coconut_downstream_molecules", "coconut_molecule_keys", "coconut_plan",
    ]
    if unimol_requested(args):
        names += ["unimol_plan", "unimol_smiles", "unimol_downstream_molecules"]
    for name in names:
        _require_file(getattr(args, name), name)
    manifest = build_manifest(args)
    write_new(Path(args.output), render(manifest))
    print_counts(manifest)
    print(f"wrote {args.output}")
    return manifest


def run_plan_report(args) -> dict:
    """UniMol matching on the plan alone. The result is a report: no chunk is read, no id is verified."""
    report_path = Path(args.unimol_plan_report)
    if report_path.exists():
        raise ManifestError(f"refusing to overwrite the existing output {report_path}")
    if not report_path.parent.is_dir():
        raise ManifestError(f"output directory does not exist: {report_path.parent}")
    for name in ("unimol_plan", "unimol_smiles", "unimol_downstream_molecules"):
        _require_file(getattr(args, name), name)
    if args.unimol_work_dir is not None:
        matches = match_unimol(args.unimol_plan, args.unimol_smiles, args.unimol_downstream_molecules,
                               args.unimol_work_dir, args.unimol_workers)
    else:
        with tempfile.TemporaryDirectory(prefix="unimol_inchikeys_", dir=report_path.parent) as scratch:
            matches = match_unimol(args.unimol_plan, args.unimol_smiles, args.unimol_downstream_molecules,
                                   Path(scratch), args.unimol_workers)
    ids = matches.ids
    report = {
        "schema": UNIMOL_REPORT_SCHEMA,
        "status": "plan_only_not_a_manifest",
        "note": "Computed from the plan alone: no chunk metadata was read, so the ids are not checked against "
                "the chunks and this file cannot be used as an exclusion manifest.",
        "date": args.date,
        "counts": matches.counts,
        "ids": {"count": len(ids), "sha256_of_sorted_ids_joined_by_newline": hashlib.sha256("\n".join(ids).encode()).hexdigest()},
        "provenance": matches.provenance,
        "inputs": {name: file_record(getattr(args, name))
                   for name in ("unimol_plan", "unimol_smiles", "unimol_downstream_molecules")},
    }
    write_new(report_path, render(report))
    print(json.dumps(report["counts"], indent=1, sort_keys=True))
    print(f"wrote {report_path}")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    plan_report_mode = "--unimol-plan-report" in argv
    args = parse_plan_report_args(argv) if plan_report_mode else parse_args(argv)
    try:
        (run_plan_report if plan_report_mode else run)(args)
    except ManifestError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
