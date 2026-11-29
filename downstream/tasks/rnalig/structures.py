"""RhoFold+ relaxed PDB models -> RNA graphs, with the completeness counts the QC thresholds read.

The reader is a small fixed-column PDB parser for the shape of the release's files (ATOM records of one model and one
chain). It is strict: HETATM records, several models, another chain, alternate locations, an unknown residue name and
an atom without element raise. Hydrogens are dropped and counted. The missing-atom rules are the adapter rules of RSR
(``downstream.common.rna_graph``): a nucleotide without canonical backbone atoms (the 5' end has no phosphate) keeps the
atoms it has and its block is quarantined by the template mapping, a missing base atom is padded by the adapter and
counted, an atom name outside the canonical lists is removed and counted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

from downstream.common import rna_graph as rg

HYDROGEN_ELEMENTS = frozenset({"H", "D"})
IGNORED_RECORDS = ("REMARK", "CRYST1", "HEADER", "TITLE", "COMPND", "SOURCE", "AUTHOR", "CONECT", "MASTER", "ANISOU")
CLOSING_RECORDS = ("TER", "END", "ENDMDL")      # nothing may follow: a second chain or model would merge into the first
FIVE_PRIME_ABSENT = ("P", "OP1", "OP2")          # the only backbone atoms the first nucleotide may lack (5' phosphate group)


@dataclass
class Structure:
    path: str
    chain: str
    nucleotides: List[rg.NucleotideRecord]
    counts: Dict[str, int] = field(default_factory=dict)

    @property
    def sequence(self) -> str:
        return "".join(nucleotide.resname for nucleotide in self.nucleotides)


def _float(text: str, where: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"{where}: coordinate {text!r} is not a number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{where}: non-finite coordinate")
    return value


def read_pdb(path: Path, *, chain: str, resnames: Sequence[str]) -> Structure:
    """Parse one relaxed model; see the module docstring for what raises and what is counted."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    order: List[tuple] = []
    atoms: Dict[tuple, list] = {}
    names: Dict[tuple, str] = {}
    counts = {"atoms_read": 0, "hydrogens_skipped": 0, "unexpected_atoms_removed": 0}
    models, closed, last_number = 0, False, None
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            where = f"{path} line {number}"
            record = line[:6].strip()
            if record == "MODEL":
                models += 1
                if models > 1:
                    raise ValueError(f"{where}: more than one MODEL in the file")
                continue
            if record in CLOSING_RECORDS:
                closed = True
                continue
            if record == "HETATM":
                raise ValueError(f"{where}: HETATM record; the release models hold ATOM records only")
            if record != "ATOM":
                if record and record not in IGNORED_RECORDS:
                    raise ValueError(f"{where}: unexpected record {record!r}")
                continue
            if len(line.rstrip("\n")) < 54:
                raise ValueError(f"{where}: ATOM record shorter than the coordinate columns")
            if closed:
                raise ValueError(f"{where}: ATOM record after TER / END / ENDMDL (a second chain or model)")
            counts["atoms_read"] += 1
            name, altloc, resname = line[12:16].strip(), line[16].strip(), line[17:20].strip().upper()
            atom_chain, residue, insertion = line[21].strip(), line[22:26].strip(), line[26].strip()
            element = line[76:78].strip().upper() if len(line.rstrip("\n")) >= 78 else ""
            if not element:
                raise ValueError(f"{where}: atom {name!r} has no element column")
            if atom_chain != chain:
                raise ValueError(f"{where}: chain {atom_chain!r}, expected {chain!r}")
            if altloc:
                raise ValueError(f"{where}: alternate location {altloc!r} (none are expected in a RhoFold+ model)")
            if resname not in resnames:
                raise ValueError(f"{where}: residue name {resname!r} is not one of {list(resnames)}")
            if element in HYDROGEN_ELEMENTS:
                counts["hydrogens_skipped"] += 1
                continue
            key = (residue, insertion)
            if key not in atoms:
                try:
                    number = (int(residue), insertion)
                except ValueError as exc:
                    raise ValueError(f"{where}: residue number {residue!r} is not an integer") from exc
                if last_number is not None and number <= last_number:
                    raise ValueError(f"{where}: residue {residue}{insertion} does not follow residue "
                                     f"{last_number[0]}{last_number[1]} (residues must be in increasing order)")
                last_number = number
                order.append(key)
                atoms[key], names[key] = [], resname
            elif names[key] != resname:
                raise ValueError(f"{where}: residue {key} changes its name from {names[key]} to {resname}")
            x, y, z = (_float(line[start:start + 8], where) for start in (30, 38, 46))
            canonical = rg.canonical_atom_name(name)
            atoms[key].append((canonical, rg.canonical_element(element, canonical), (x, y, z)))
    if not order:
        raise ValueError(f"{path}: no ATOM record")
    nucleotides = []
    for key in order:
        known = [entry for entry in atoms[key] if entry[0] in rg.KNOWN_POSITIONS]
        counts["unexpected_atoms_removed"] += len(atoms[key]) - len(known)
        if not known:
            raise ValueError(f"{path}: residue {key} keeps no recognised atom")
        nucleotides.append(rg.NucleotideRecord(names[key], known, label=f"{chain}:{names[key]}{key[0]}{key[1]}"))
    return Structure(str(path), chain, nucleotides, counts)


def completeness(structure: Structure) -> dict:
    """Per-RNA completeness counts against the canonical atom lists (counts only; nothing is repaired)."""
    reports = [rg.nucleotide_report(nucleotide) for nucleotide in structure.nucleotides]
    return {
        "nucleotides": len(reports),
        "real_atoms": int(sum(len(nucleotide.atoms) for nucleotide in structure.nucleotides)),
        "nucleotides_missing_backbone": sum(bool(report.missing_backbone) for report in reports),
        "missing_backbone_positions": [index for index, report in enumerate(reports) if report.missing_backbone],
        "first_nucleotide_missing_backbone": list(reports[0].missing_backbone),
        "nucleotides_missing_base": sum(bool(report.missing_base) for report in reports),
        "base_atoms_missing": int(sum(len(report.missing_base) for report in reports)),
        "terminal_atoms": int(sum(len(report.terminal) for report in reports)),
        **structure.counts,
    }


def check_completeness(rna_id: str, report: dict, qc: dict) -> None:
    """Raise when one RNA breaks the QC rules of task.yaml (a different RhoFold output is not accepted silently)."""
    gaps = report["missing_backbone_positions"]
    if len(gaps) > int(qc["max_incomplete_backbone_per_rna"]):
        raise ValueError(f"{rna_id}: {len(gaps)} nucleotides lack backbone atoms (positions {gaps[:10]}), the limit is "
                         f"{qc['max_incomplete_backbone_per_rna']}")
    if qc["backbone_gap_only_at_5prime"] and gaps and gaps != [0]:
        raise ValueError(f"{rna_id}: backbone atoms are missing at positions {gaps[:10]}, only the 5' nucleotide "
                         "(position 0) may lack them")
    if qc["backbone_gap_only_at_5prime"] and gaps:
        lacking = set(report.get("first_nucleotide_missing_backbone") or ())
        if not lacking <= set(FIVE_PRIME_ABSENT):
            raise ValueError(f"{rna_id}: the 5' nucleotide lacks {sorted(lacking)}; only the phosphate group "
                             f"{list(FIVE_PRIME_ABSENT)} may be absent there")


def check_dataset_completeness(reports: Dict[str, dict], qc: dict) -> dict:
    """Data-set totals of the completeness counts against the limits of task.yaml."""
    totals = {key: int(sum(report[key] for report in reports.values())) for key in (
        "nucleotides", "real_atoms", "nucleotides_missing_backbone", "nucleotides_missing_base", "base_atoms_missing",
        "unexpected_atoms_removed", "hydrogens_skipped", "terminal_atoms")}
    if totals["nucleotides_missing_base"] > int(qc["max_incomplete_base_nucleotides"]):
        bad = sorted(name for name, report in reports.items() if report["nucleotides_missing_base"])
        raise ValueError(f"{totals['nucleotides_missing_base']} nucleotides lack base atoms (limit "
                         f"{qc['max_incomplete_base_nucleotides']}); RNAs {bad[:10]}")
    if totals["unexpected_atoms_removed"] > int(qc["max_unexpected_atoms"]):
        bad = sorted(name for name, report in reports.items() if report["unexpected_atoms_removed"])
        raise ValueError(f"{totals['unexpected_atoms_removed']} atoms with unexpected names were removed (limit "
                         f"{qc['max_unexpected_atoms']}); RNAs {bad[:10]}")
    return totals


def build_rna_sample(structure: Structure, rna_id: str):
    """Compact edge-free RNA graph of one structure (the training builder's own routine)."""
    node = rg.build_node_sample(structure.nucleotides, rna_id)
    return rg.compact_sample(node)
