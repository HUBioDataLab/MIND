"""Synthetic RNA-ligand release for the rnalig tests: a RhoFold-style PDB writer, a tiny release tree and its config.

The tree follows ``task.yaml: archive_layout`` (``<extracted>/Robin/{sequences.fasta, Robin_<csv>.csv,
3d/<id>/{relaxed_1000_model.pdb, log.txt}}``): 6 RNAs of 6 nucleotides, 12 ligands, every pair labelled, and the four
split CSVs built so that the RNA / ligand axes are disjoint where the split tag promises it.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from data_loading.atom_position_vocab import RNA_BACKBONE_ATOMS, RNA_BASE_ATOMS_BY_NUCLEOTIDE
from downstream.tasks.rnalig import common

RNA_SEQUENCES = {"RNA_A": "GGCAUC", "RNA_B": "CCGAUG", "RNA_C": "AUGCCA", "RNA_D": "UGGCAC", "RNA_E": "GCAUGU",
                 "RNA_F": "CAUGGC"}
SMILES = ["CCO", "CCN", "CCC", "CCCl", "CCBr", "c1ccccc1", "CC(=O)O", "CCS", "CCF", "CNC", "CC(=O)[O-].[Na+]", "CC(C)O"]
TRAIN_RNAS, VALID_RNAS, TEST_RNAS = (0, 1, 2, 3), (4,), (5,)
TRAIN_LIGANDS, VALID_LIGANDS, TEST_LIGANDS = tuple(range(8)), (8, 9), (10, 11)


def pdb_text(sequence: str, *, drop_5prime_phosphate: bool = True, hydrogens: bool = False, extra_lines=(),
             atom_mutator=None) -> str:
    """A RhoFold-style relaxed model: ATOM records of chain A, heavy atoms (hydrogens on request), 5' end without P/OP1/OP2."""
    lines, serial = [], 1
    for index, resname in enumerate(sequence, start=1):
        atoms = [(name, "OPNC"["OPNC".index(name[0])]) for name in RNA_BACKBONE_ATOMS]
        atoms += [(name, name[0]) for name in RNA_BASE_ATOMS_BY_NUCLEOTIDE[resname]]
        if hydrogens:
            atoms.append(("H5'", "H"))
        for k, (name, element) in enumerate(atoms):
            if index == 1 and drop_5prime_phosphate and name in ("P", "OP1", "OP2"):
                continue
            x, y, z = 6.0 * index + 0.5 * k, 0.3 * (k % 3) + 0.01 * serial, 0.2 * (k % 2)
            record = dict(serial=serial, name=name, altloc=" ", resname=resname, chain="A", resseq=index, element=element,
                          x=x, y=y, z=z)
            if atom_mutator is not None:
                record = atom_mutator(index, name, record)
                if record is None:
                    continue
            label = f" {record['name']:<3s}" if len(record["name"]) < 4 else record["name"]
            lines.append(f"ATOM  {record['serial']:5d} {label:<4s}{record['altloc']:1s}{record['resname']:>3s} "
                         f"{record['chain']:1s}{record['resseq']:4d}    {record['x']:8.3f}{record['y']:8.3f}"
                         f"{record['z']:8.3f}{1.0:6.2f}{0.0:6.2f}          {record['element']:>2s}")
            serial += 1
    return "\n".join([*lines, *extra_lines, "TER", "END"]) + "\n"


def pair_label(rna: int, ligand: int) -> int:
    return int((rna + ligand) % 3 == 0)


def _rows(tag: str):
    """``[(rna index, ligand index, split)]`` of one split tag; every cell of the grid holds both classes."""
    pairs = [(r, l) for r in range(len(RNA_SEQUENCES)) for l in range(len(SMILES))]
    rna_split = {**{r: "train" for r in TRAIN_RNAS}, **{r: "valid" for r in VALID_RNAS}, **{r: "test" for r in TEST_RNAS}}
    lig_split = {**{l: "train" for l in TRAIN_LIGANDS}, **{l: "valid" for l in VALID_LIGANDS}, **{l: "test" for l in TEST_LIGANDS}}
    if tag == "rna":
        return [(r, l, rna_split[r]) for r, l in pairs]
    if tag == "mol":
        return [(r, l, lig_split[l]) for r, l in pairs]
    if tag == "both":
        return [(r, l, rna_split[r]) for r, l in pairs if rna_split[r] == lig_split[l]]
    rng = np.random.default_rng(0)
    names = np.array(["train"] * 44 + ["valid"] * 14 + ["test"] * 14)
    return [(r, l, str(s)) for (r, l), s in zip(pairs, rng.permutation(names))]


def write_release(extracted: Path, *, dir_name: str = "Robin", mutate=None) -> dict:
    """Write the synthetic release below ``extracted/<dir_name>``; returns the observed totals."""
    base = extracted / dir_name
    ids = list(RNA_SEQUENCES)
    (base / "3d").mkdir(parents=True, exist_ok=True)
    (base / "sequences.fasta").write_text("".join(f">{name} synthetic\n{sequence}\n" for name, sequence in RNA_SEQUENCES.items()))
    for name, sequence in RNA_SEQUENCES.items():
        (base / "3d" / name).mkdir(exist_ok=True)
        (base / "3d" / name / "relaxed_1000_model.pdb").write_text(pdb_text(sequence))
        (base / "3d" / name / "log.txt").write_text("RhoFold+ single sequence only (synthetic)\n")
    for tag, csv_name in {"random": "random", "rna": "RNA", "mol": "mol", "both": "both"}.items():
        rows = _rows(tag)
        if mutate is not None:
            rows = mutate(tag, rows)
        with open(base / f"{dir_name}_{csv_name}.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["rna", "ligand", "label", "split"])
            for r, l, split in rows:
                writer.writerow([RNA_SEQUENCES[ids[r]], SMILES[l], float(pair_label(r, l)), split])
    return {"rnas": len(ids), "ligands": len(SMILES), "pairs": len(_rows("random")),
            "positives": sum(pair_label(r, l) for r, l, _ in _rows("random"))}


def synthetic_config(root: Path, *, pin: bool = True) -> dict:
    """The Robin config pointed at ``root`` with the synthetic release's totals and pins."""
    config = common.load_task_config(dataset="robin", data_root=root / "rnalig_robin")
    totals = {"rnas": len(RNA_SEQUENCES), "ligands": len(SMILES), "pairs": len(_rows("random")),
              "positives": sum(pair_label(r, l) for r, l, _ in _rows("random"))}
    counts, positives = {}, {}
    for tag in config["split_tags"]:
        counts[tag], positives[tag] = {}, {}
        for split in config["splits"]:
            members = [(r, l) for r, l, s in _rows(tag) if s == split]
            counts[tag][split] = len(members)
            positives[tag][split] = sum(pair_label(r, l) for r, l in members)
    config["source_file"] = {**config["source_file"], "sha256": "a" * 64}      # identity of the synthetic archive
    config.update(totals)
    config["structure"] = {**config["structure"], "min_nucleotides": 4}
    config["expected_counts"] = counts if pin else None
    config["expected_positives"] = positives if pin else None
    config["pinned"] = pin
    return config
