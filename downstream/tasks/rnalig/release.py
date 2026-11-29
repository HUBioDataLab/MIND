"""Reading and checking the extracted GerNA-Bind release of one data set (fasta, the four split CSVs, ligand SMILES).

Everything here is read-only. A problem raises ``ValueError`` naming the file and the offending row: the pair tables
are the label source of the task, and a silently repaired row would change a result without a trace.

The CSV ``rna`` column holds the nucleotide sequence, the RNA id comes from the fasta (sequence -> id), and the
``ligand`` column is a SMILES string that is the only ligand identity (sorted unique SMILES of the random CSV give the
ligand index).
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

NUCLEOTIDES = frozenset("ACGUT")      # a data set may write its RNA sequences with T for U (see ``to_rna``)
PIN_TOTALS = ("rnas", "ligands", "pairs", "positives")


@dataclass
class PairTable:
    """The rows of one split CSV in file order: RNA id, ligand SMILES, label (0/1) and the shipped split name."""

    tag: str
    rna: List[str]
    smiles: List[str]
    label: np.ndarray
    split: List[str]

    def __len__(self) -> int:
        return len(self.rna)

    def mask(self, split: str) -> np.ndarray:
        return np.array([name == split for name in self.split], dtype=bool)


@dataclass
class Release:
    config: dict
    rna_ids: List[str]                    # fasta order
    sequences: Dict[str, str]             # id -> sequence
    tables: Dict[str, PairTable]
    ligand_smiles: List[str]              # sorted unique SMILES of the random CSV = ligand index

    @property
    def ligand_index(self) -> Dict[str, int]:
        return {smiles: index for index, smiles in enumerate(self.ligand_smiles)}


# ---------------------------------------------------------------------------
# Paths of the extracted release
# ---------------------------------------------------------------------------

def dataset_root(config: dict) -> Path:
    return Path(config["source_root"]) / config["raw_subdir"] / "extracted" / config["dir"]


def fasta_path(config: dict) -> Path:
    return dataset_root(config) / config["archive_layout"]["fasta"]


def csv_path(config: dict, tag: str) -> Path:
    layout = config["archive_layout"]
    return dataset_root(config) / layout["csv"].format(dir=config["dir"], csv=config["csv_names"][tag])


def structure_path(config: dict, rna_id: str) -> Path:
    layout = config["archive_layout"]
    return dataset_root(config) / layout["structure_dir"] / rna_id / layout["structure_file"]


# ---------------------------------------------------------------------------
# Fasta
# ---------------------------------------------------------------------------

def to_rna(sequence: str) -> str:
    """The sequence with T written as U. Some releases spell their RNA sequences in the DNA alphabet while the structure
    files name the residues A, C, G, U; the sequence of a data set is kept as shipped (it is the key of the CSV rows) and
    compared with the structure in RNA letters."""
    return sequence.replace("T", "U")


def read_fasta(path: Path) -> Tuple[List[str], Dict[str, str]]:
    """``(ids in file order, id -> sequence)``; an id is the first word of the header line.

    Duplicated ids, duplicated sequences (the CSV maps sequence to id, so two ids with one sequence would collapse
    silently; compared in RNA letters), empty records, letters outside A, C, G, U, T and a sequence that mixes T and U
    raise. Sequences are returned as shipped.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `make ds-download TASK=<rnalig task>` first")
    ids: List[str] = []
    parts: Dict[str, List[str]] = {}
    current: Optional[str] = None
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                words = line[1:].split()
                if not words:
                    raise ValueError(f"{path} line {number}: empty fasta header")
                current = words[0]
                if current in parts:
                    raise ValueError(f"{path} line {number}: fasta id {current!r} occurs twice")
                ids.append(current)
                parts[current] = []
            elif current is None:
                raise ValueError(f"{path} line {number}: sequence before the first header")
            else:
                parts[current].append(line.upper())
    sequences = {name: "".join(chunks) for name, chunks in parts.items()}
    for name, sequence in sequences.items():
        if not sequence:
            raise ValueError(f"{path}: fasta record {name!r} is empty")
        bad = sorted(set(sequence) - NUCLEOTIDES)
        if bad:
            raise ValueError(f"{path}: fasta record {name!r} has letters {bad} outside A, C, G, U, T")
        if "T" in sequence and "U" in sequence:
            raise ValueError(f"{path}: fasta record {name!r} mixes T and U")
    if not ids:
        raise ValueError(f"{path}: no fasta record")
    counts = Counter(to_rna(sequence) for sequence in sequences.values())
    duplicated = sorted(name for name, sequence in sequences.items() if counts[to_rna(sequence)] > 1)
    if duplicated:
        raise ValueError(f"{path}: ids {duplicated} share a sequence with another id; the CSV identifies an RNA by its "
                         "sequence, so the mapping would be ambiguous")
    return ids, sequences


# ---------------------------------------------------------------------------
# Pair tables
# ---------------------------------------------------------------------------

def read_pair_table(config: dict, tag: str, id_of_sequence: Dict[str, str]) -> PairTable:
    """One split CSV: schema, labels, split names, sequence -> id, duplicate pairs; corrupt rows raise."""
    path = csv_path(config, tag)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `make ds-download TASK={config['task']}` first")
    columns = config["csv_columns"]
    rna, smiles, labels, split, seen = [], [], [], [], set()
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        absent = [name for name in columns.values() if name not in (reader.fieldnames or [])]
        if absent:
            raise ValueError(f"{path}: lacks columns {absent}; found {reader.fieldnames}")
        for number, record in enumerate(reader, start=2):
            where = f"{path} line {number}"
            sequence = (record[columns["rna"]] or "").strip().upper()
            ligand = (record[columns["ligand"]] or "").strip()
            name = (record[columns["split"]] or "").strip()
            if not sequence or not ligand:
                raise ValueError(f"{where}: empty RNA sequence or SMILES")
            if name not in config["splits"]:
                raise ValueError(f"{where}: split {name!r} is not one of {config['splits']}")
            try:
                label = float(record[columns["label"]])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{where}: label {record[columns['label']]!r} is not a number") from exc
            if label not in (0.0, 1.0):
                raise ValueError(f"{where}: label {label} is not 0 or 1")
            if sequence not in id_of_sequence:
                raise ValueError(f"{where}: the RNA sequence ({len(sequence)} nt) is not in the fasta")
            key = (sequence, ligand)
            if key in seen:
                raise ValueError(f"{where}: pair (RNA {id_of_sequence[sequence]}, SMILES {ligand!r}) occurs twice")
            seen.add(key)
            rna.append(id_of_sequence[sequence])
            smiles.append(ligand)
            labels.append(int(label))
            split.append(name)
    if not rna:
        raise ValueError(f"{path}: no rows")
    return PairTable(tag, rna, smiles, np.asarray(labels, dtype=np.int8), split)


def load_release(config: dict) -> Release:
    ids, sequences = read_fasta(fasta_path(config))
    id_of_sequence = {sequence: name for name, sequence in sequences.items()}
    tables = {tag: read_pair_table(config, tag, id_of_sequence) for tag in config["split_tags"]}
    primary = tables["random"] if "random" in tables else next(iter(tables.values()))
    return Release(config, ids, sequences, tables, sorted(set(primary.smiles)))


# ---------------------------------------------------------------------------
# Structural checks of the release
# ---------------------------------------------------------------------------

def _pairs(table: PairTable) -> Dict[Tuple[str, str], int]:
    return {(rna, smiles): int(label) for rna, smiles, label in zip(table.rna, table.smiles, table.label)}


def split_statistics(table: PairTable, splits: Sequence[str]) -> dict:
    """Pairs, positives and distinct RNAs / ligands of each split, and the entity overlap of valid and test with train."""
    stats: dict = {}
    members = {}
    for split in splits:
        mask = table.mask(split)
        rows = np.flatnonzero(mask)
        rnas = {table.rna[i] for i in rows}
        ligands = {table.smiles[i] for i in rows}
        members[split] = (rnas, ligands)
        stats[split] = {"pairs": int(mask.sum()), "positives": int(table.label[mask].sum()), "rnas": len(rnas),
                        "ligands": len(ligands)}
    train = splits[0]
    for split in splits[1:]:
        rnas, ligands = members[split]
        stats[split]["rnas_in_train"] = len(rnas & members[train][0])
        stats[split]["ligands_in_train"] = len(ligands & members[train][1])
    return stats


def check_tables(config: dict, tables: Dict[str, PairTable]) -> dict:
    """Cross-file contracts of the four CSVs; returns the observed statistics per tag."""
    splits = config["splits"]
    pair_labels = {tag: _pairs(table) for tag, table in tables.items()}
    base = pair_labels["random"]
    for tag in ("rna", "mol"):
        if set(pair_labels[tag]) != set(base):
            only_a, only_b = len(set(base) - set(pair_labels[tag])), len(set(pair_labels[tag]) - set(base))
            raise ValueError(f"{tag} CSV and random CSV hold different pair sets ({only_a} only in random, {only_b} only "
                             f"in {tag}); the release is expected to re-split one pair set")
    for tag, labels in pair_labels.items():
        wrong = [pair for pair, label in labels.items() if base.get(pair) != label]
        if wrong:
            raise ValueError(f"{tag} CSV: {len(wrong)} pairs are absent from the random CSV or carry another label "
                             f"(first {wrong[0][0]}, {wrong[0][1]!r})")
    stats = {}
    for tag, table in tables.items():
        stats[tag] = split_statistics(table, splits)
        for axis in config["disjoint_axes"][tag]:
            owner: Dict[str, str] = {}
            values = table.rna if axis == "rna" else table.smiles
            for value, split in zip(values, table.split):
                if owner.setdefault(value, split) != split:
                    raise ValueError(f"{tag} CSV: {axis} {value!r} occurs in both {owner[value]} and {split}, but this "
                                     f"split tag is meant to keep the {axis} axis disjoint")
        empty = [split for split in splits if stats[tag][split]["pairs"] == 0]
        if empty:
            raise ValueError(f"{tag} CSV: split(s) {empty} have no pair")
    return stats


def check_totals(config: dict, release: Release) -> dict:
    """Totals of the release against the pinned ones (a pin of ``null`` is reported, not checked)."""
    base = release.tables["random"]
    observed = {"rnas": len(release.rna_ids), "ligands": len(release.ligand_smiles), "pairs": len(base),
                "positives": int(base.label.sum())}
    used_rnas = len(set(base.rna))
    if used_rnas != observed["rnas"]:
        raise ValueError(f"{used_rnas} of the {observed['rnas']} fasta RNAs occur in the random CSV; every RNA must "
                         "have pairs")
    for key in PIN_TOTALS:
        pinned = config.get(key)
        if pinned is not None and int(pinned) != observed[key]:
            raise ValueError(f"{config['task']}: observed {key} = {observed[key]}, task.yaml pins {pinned}")
    return observed


def observed_pins(stats: dict) -> dict:
    """The ``expected_counts`` / ``expected_positives`` blocks of ``stats``, ready to paste into task.yaml."""
    return {"expected_counts": {tag: {split: entry["pairs"] for split, entry in per.items() if split in ("train", "valid", "test")}
                                for tag, per in stats.items()},
            "expected_positives": {tag: {split: entry["positives"] for split, entry in per.items()
                                         if split in ("train", "valid", "test")} for tag, per in stats.items()}}


def check_pins(config: dict, stats: dict) -> None:
    """Observed per-split counts and positives against task.yaml; raises on any difference or when nothing is pinned."""
    observed = observed_pins(stats)
    for key in ("expected_counts", "expected_positives"):
        pinned = config.get(key)
        if pinned is None:
            raise ValueError(f"{config['task']}: {key} is not pinned in task.yaml; run `validate`, check the printed "
                             "numbers and paste them there")
        if {tag: dict(per) for tag, per in pinned.items()} != observed[key]:
            raise ValueError(f"{config['task']}: {key} observed {observed[key]}, task.yaml pins {pinned}")


# ---------------------------------------------------------------------------
# Ligands
# ---------------------------------------------------------------------------

def check_ligands(smiles: Sequence[str]) -> dict:
    """RDKit parse of every SMILES; canonical SMILES must be unique (two spellings of one molecule would split a ligand)."""
    from rdkit import Chem

    canonical: Dict[str, str] = {}
    fragments, heavy, elements = Counter(), [], Counter()
    for text in smiles:
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            raise ValueError(f"RDKit cannot parse SMILES {text!r}")
        key = Chem.MolToSmiles(mol)
        if key in canonical:
            raise ValueError(f"SMILES {text!r} and {canonical[key]!r} are the same molecule (canonical {key!r})")
        canonical[key] = text
        count = sum(atom.GetAtomicNum() > 1 for atom in mol.GetAtoms())
        if count == 0:
            raise ValueError(f"SMILES {text!r} has no heavy atom")
        heavy.append(count)
        fragments[len(Chem.GetMolFrags(mol))] += 1
        elements.update(atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
    return {"ligands": len(smiles), "heavy_atoms": {"min": int(min(heavy)), "median": float(np.median(heavy)),
                                                    "max": int(max(heavy))},
            "fragment_counts": {int(k): int(v) for k, v in sorted(fragments.items())},
            "elements": {k: int(v) for k, v in sorted(elements.items())}}
