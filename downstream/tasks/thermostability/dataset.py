"""Thermostability task data: FLIP Human-cell rows, UniProt accessions, AFDB models -> graphs, processed splits.

The FLIP ``human_cell.csv`` rows carry a sequence and Tm but no identifier, so ``assign_accessions`` finds each row's
UniProt accession in the Meltome FASTA (header ``<accession>_<run name> MELTING_POINT=<Tm>``) by the pair
(sequence, Tm); a row with no match or with two different accessions raises. A protein that occurs in several rows
keeps one row per FLIP row, with the sample ids ``<accession>__1``, ``<accession>__2`` (a distinct accession keeps its
bare id), so the split sizes are FLIP's.

``build_processed`` turns the AFDB models into ``processed/<...>/<split>.pt`` (compact edge-free samples, labels as
a ``(n, 1)`` float32 column of degrees Celsius) with the EC/GO chain code path (``ec.dataset.process_entry``). A
protein is never dropped silently: a missing AFDB model (HTTP 404), a model whose sequence differs from the Meltome
sequence, and every processing failure get a status and a reason in ``qc_<split>.tsv`` / ``qc_<split>.json``, and a
split above ``qc.max_failed_chain_fraction`` is not written (exit code 1).
"""

from __future__ import annotations

import csv
import io
import json
import os
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

from data_loading.data_root import expand_data_root
from downstream.common.graph_builder import edge_free_schema
from downstream.common.missing_atoms import parse_policy
from downstream.tasks.ec import dataset as ec_dataset
from downstream.tasks.ec.dataset import QC_COLUMNS, ChainResult, process_entry
from downstream.tasks.thermostability.structures import model_name, read_manifest, verify_present

TASK_YAML = Path(__file__).with_name("task.yaml")
TASK = "thermostability"
KIND = "regression"
REQUIRED_KEYS = (
    "task", "modality", "processed_revision", "data_root", "kind", "source", "sources", "splits", "expected_row_counts",
    "expected_distinct_accessions", "tm_range_celsius", "metric", "structure", "missing_atoms", "max_residues",
    "length_policy", "min_residues", "qc", "graph", "embedding", "probe", "finetune", "standardize_targets",
)
LENGTH_POLICIES = ("skip", "crop_windows")
# the 20 amino acids and selenocysteine (U, 11 FLIP rows); a protein with U cannot match its processed sequence and is dropped, counted
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYU")
SPLIT_COLUMNS = ("id", "accession", "tm_celsius", "sequence")
FIELD_TOLERANCE = 1e-6  # |Tm(FLIP) - Tm(FASTA)|: both files print the same float with different rounding at most


def load_task_config(path: Path = TASK_YAML, *, data_root: Optional[Path] = None) -> dict:
    with open(path) as handle:
        config = expand_data_root(yaml.safe_load(handle))
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"{path}: missing required keys {missing}")
    if config["task"] != TASK or config["kind"] != KIND:
        raise ValueError(f"{path}: task/kind must be {TASK!r}/{KIND!r}, got {config['task']!r}/{config['kind']!r}")
    if config["length_policy"] not in LENGTH_POLICIES:
        raise ValueError(f"length_policy must be one of {LENGTH_POLICIES}")
    if config["source"] not in config["sources"]:
        raise ValueError(f"source {config['source']!r} is not configured under sources")
    if list(config["splits"]) != ["train", "valid", "test"]:
        raise ValueError(f"{path}: splits must be [train, valid, test], got {config['splits']}")
    if sorted(config["expected_row_counts"]) != sorted(config["splits"]):
        raise ValueError(f"{path}: expected_row_counts must name every split")
    if config["standardize_targets"] is not True:
        raise ValueError(f"{path}: standardize_targets must be true (Tm is fitted in standardized units)")
    parse_policy(config["missing_atoms"])  # an absent, unknown or malformed policy stops here
    if data_root is not None:
        config["data_root"] = str(data_root)
    return config


def task_paths(config: dict) -> Dict[str, Path]:
    root = Path(config["data_root"])
    return {
        "root": root, "raw": root / "raw", "flip": root / "raw" / "flip", "afdb": root / "raw" / "afdb",
        "splits": root / "splits", "processed": root / "processed", "provenance": root / "provenance.json",
    }


def processed_dir(config: dict) -> Path:
    policy = parse_policy(config["missing_atoms"])
    revision = str(config["processed_revision"])
    return task_paths(config)["processed"] / (
        f"{config['source']}_{policy.tag}_{config['length_policy']}{config['max_residues']}"
        + (f"_{revision}" if revision else "")
    )


def afdb_path(config: dict, accession: str) -> Path:
    return task_paths(config)["afdb"] / model_name(accession, config["sources"]["afdb"]["version"])


# ---------------------------------------------------------------------------
# FLIP rows and accessions
# ---------------------------------------------------------------------------

def read_flip_rows(archive: Path, member: str) -> List[dict]:
    """Rows of ``human_cell.csv`` as ``{row, sequence, tm, split}`` (``split``: train | valid | test)."""
    with zipfile.ZipFile(archive) as handle:
        text = handle.read(member).decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames != ["sequence", "target", "set", "validation"]:
        raise ValueError(f"{archive}:{member}: columns {reader.fieldnames}, expected sequence,target,set,validation")
    rows = []
    for number, record in enumerate(reader):
        if record["validation"] not in ("True", "False") or record["set"] not in ("train", "test"):
            raise ValueError(f"{member} row {number}: unexpected set/validation {record['set']!r}/{record['validation']!r}")
        if record["set"] == "test" and record["validation"] == "True":
            raise ValueError(f"{member} row {number}: a test row flagged for validation")
        split = "test" if record["set"] == "test" else ("valid" if record["validation"] == "True" else "train")
        sequence = record["sequence"].strip()
        if not sequence or set(sequence) - AMINO_ACIDS:
            raise ValueError(f"{member} row {number}: sequence is empty or has letters outside {sorted(AMINO_ACIDS)}")
        rows.append({"row": number, "sequence": sequence, "tm": float(record["target"]), "split": split})
    return rows


def read_meltome_fasta(archive: Path, member: str, run_name: str) -> Dict[str, List[Tuple[str, float]]]:
    """``sequence -> [(accession, Tm)]`` of the FASTA records of one run (cell line)."""
    suffix = f"_{run_name}"
    index: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    header, parts = None, []

    def flush():
        if header is None:
            return
        name, _, rest = header.partition(" ")
        if name.endswith(suffix):
            key, _, value = rest.partition("=")
            if key != "MELTING_POINT":
                raise ValueError(f"{member}: header {header!r} has no MELTING_POINT field")
            index["".join(parts)].append((name[: -len(suffix)], float(value)))

    with zipfile.ZipFile(archive) as handle, handle.open(member) as raw:
        for line in io.TextIOWrapper(raw, encoding="utf-8"):
            line = line.rstrip("\n")
            if line.startswith(">"):
                flush()
                header, parts = line[1:], []
            else:
                parts.append(line)
        flush()
    if not index:
        raise ValueError(f"{archive}:{member}: no record of run {run_name!r}")
    return dict(index)


def assign_accessions(rows: Sequence[dict], fasta: Mapping[str, Sequence[Tuple[str, float]]]) -> List[dict]:
    """Add ``accession`` to every row; no match, or two different accessions for one row, raises."""
    out = []
    for row in rows:
        hits = {acc for acc, tm in fasta.get(row["sequence"], ()) if abs(tm - row["tm"]) < FIELD_TOLERANCE}
        if len(hits) != 1:
            raise ValueError(f"FLIP row {row['row']} ({row['split']}): {len(hits)} Meltome accessions {sorted(hits)} for "
                             f"its sequence and Tm {row['tm']!r}; exactly one is required")
        out.append({**row, "accession": next(iter(hits))})
    return out


def sample_ids(rows: Sequence[dict]) -> List[str]:
    """Bare accession, or ``<accession>__<k>`` (k counts from 1 in row order) for an accession in several rows."""
    totals = Counter(row["accession"] for row in rows)
    seen: Counter = Counter()
    ids = []
    for row in rows:
        acc = row["accession"]
        seen[acc] += 1
        ids.append(acc if totals[acc] == 1 else f"{acc}__{seen[acc]}")
    if len(set(ids)) != len(ids):
        raise ValueError("sample ids are not unique")
    return ids


def check_rows(config: dict, rows: Sequence[dict]) -> dict:
    """Counts of the assigned rows against the pinned ones; an accession in two splits or a Tm out of range raises."""
    counts = {split: sum(r["split"] == split for r in rows) for split in config["splits"]}
    expected = {k: int(v) for k, v in config["expected_row_counts"].items()}
    if counts != expected:
        raise ValueError(f"FLIP row counts {counts} differ from expected_row_counts {expected}")
    distinct = len({r["accession"] for r in rows})
    if distinct != int(config["expected_distinct_accessions"]):
        raise ValueError(f"{distinct} distinct accessions, expected {config['expected_distinct_accessions']}")
    owner: Dict[str, str] = {}
    for row in rows:
        if owner.setdefault(row["accession"], row["split"]) != row["split"]:
            raise ValueError(f"accession {row['accession']} is in both {owner[row['accession']]} and {row['split']}")
    low, high = config["tm_range_celsius"]
    outside = [r["row"] for r in rows if not low <= r["tm"] <= high]
    if outside:
        raise ValueError(f"{len(outside)} Tm values outside {config['tm_range_celsius']}, first rows {outside[:5]}")
    return {"rows": counts, "distinct_accessions": distinct,
            "accessions_in_several_rows": sum(v > 1 for v in Counter(r["accession"] for r in rows).values())}


def write_split_tables(config: dict, rows: Sequence[dict]) -> Dict[str, int]:
    """``splits/<split>.tsv`` (id, accession, tm_celsius, sequence); an existing file with other content raises."""
    paths = task_paths(config)
    paths["splits"].mkdir(parents=True, exist_ok=True)
    ids = sample_ids(rows)
    counts = {}
    for split in config["splits"]:
        buffer = io.StringIO()
        writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
        writer.writerow(SPLIT_COLUMNS)
        members = [(sid, row) for sid, row in zip(ids, rows) if row["split"] == split]
        for sid, row in members:
            writer.writerow([sid, row["accession"], repr(row["tm"]), row["sequence"]])
        target = paths["splits"] / f"{split}.tsv"
        if target.exists() and target.read_text() != buffer.getvalue():
            raise FileExistsError(f"{target} exists with different content")
        target.write_text(buffer.getvalue())
        counts[split] = len(members)
    return counts


def read_split_table(path: Path) -> List[dict]:
    """Rows ``{id, accession, tm, sequence}`` of one split table; malformed rows and repeated ids raise."""
    with open(path, newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if tuple(header or ()) != SPLIT_COLUMNS:
            raise ValueError(f"{path}: columns {header}, expected {list(SPLIT_COLUMNS)}")
        rows = []
        for number, cells in enumerate(reader, start=2):
            if len(cells) != len(SPLIT_COLUMNS) or not all(cells):
                raise ValueError(f"{path}:{number}: expected {len(SPLIT_COLUMNS)} non-empty cells, got {cells[:2]}")
            rows.append({"id": cells[0], "accession": cells[1], "tm": float(cells[2]), "sequence": cells[3]})
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate sample ids")
    return rows


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def qc_columns() -> Tuple[str, ...]:
    return QC_COLUMNS + ("accession", "mean_plddt")


def build_processed(config: dict, *, splits: Sequence[str], workers: int) -> int:
    """Process the requested splits; return the exit code (0 ok, 1 QC failure)."""
    policy = parse_policy(config["missing_atoms"])
    paths = task_paths(config)
    out_dir = processed_dir(config)
    manifest = read_manifest(paths["afdb"])
    settings = {
        "missing_atoms": config["missing_atoms"], "mse_to_met": bool(config["structure"]["mse_to_met"]),
        "max_residues": int(config["max_residues"]), "length_policy": config["length_policy"],
        "min_residues": int(config["min_residues"]),
    }
    schema = edge_free_schema(int(config["graph"]["sequence_neighbors_k"]), {
        "builder": "downstream.tasks.thermostability.dataset", "source": config["source"], "policy": policy.tag,
    })
    tables = {s: read_split_table(paths["splits"] / f"{s}.tsv") for s in config["splits"]}
    counts = {s: len(t) for s, t in tables.items()}
    if counts != {k: int(v) for k, v in config["expected_row_counts"].items()}:
        raise ValueError(f"split tables {counts} differ from expected_row_counts {config['expected_row_counts']}")
    exit_code = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        if split not in tables:
            raise ValueError(f"unknown split {split!r}; choose from {sorted(tables)}")
        target = out_dir / f"{split}.pt"
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        rows = tables[split]
        verify_present(sorted({row["accession"] for row in rows}), paths["afdb"], int(config["sources"]["afdb"]["version"]))
        results: Dict[str, ChainResult] = {}
        by_file: Dict[str, List[Tuple[str, Optional[str]]]] = {}
        for row in rows:
            entry = manifest.get(row["accession"])
            if entry is None:
                raise ValueError(f"{row['accession']} was never fetched (no manifest line); run `download` first")
            if entry["status"] == "not_found":
                results[row["id"]] = ChainResult(row["id"], "failed", "structure_missing: AFDB has no model", {}, [], [], "")
            elif entry["status"] != "ok":
                raise ValueError(f"{row['accession']}: manifest status {entry['status']!r}; rerun `download`")
            elif entry["sequence"] != row["sequence"]:
                results[row["id"]] = ChainResult(
                    row["id"], "dropped",
                    f"sequence_mismatch: AFDB model has {len(entry['sequence'])} residues, Meltome sequence "
                    f"{len(row['sequence'])}", {}, [], [], "")
            else:
                by_file.setdefault(str(afdb_path(config, row["accession"])), []).append((row["id"], None))
        jobs = [(path, requests, settings) for path, requests in sorted(by_file.items())]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done, batch in enumerate(pool.map(process_entry, jobs, chunksize=8), start=1):
                for result in batch:
                    results[result.chain] = result
                if done % 1000 == 0:
                    print(f"[{split}] {done}/{len(jobs)} structure files", flush=True)
        ordered = []
        for row in rows:
            result = results[row["id"]]
            if result.status == "ok" and result.sequence != row["sequence"]:  # residues dropped by the missing-atom policy
                result = ChainResult(result.chain, "dropped", "sequence_mismatch: residues dropped from the model",
                                     result.report, [], [], "")
            ordered.append(result)
        status = Counter(r.status for r in ordered)
        bad = len(ordered) - status["ok"]
        fraction = bad / max(len(ordered), 1)
        kept = [r for r in ordered if r.status == "ok"]
        windows = Counter(int(r.report.get("windows", 1)) for r in kept)
        summary = {
            "split": split, "listed_chains": len(ordered), "kept_chains": len(kept), "status": dict(status),
            "failed_or_dropped_fraction": round(fraction, 6), "limit": config["qc"]["max_failed_chain_fraction"],
            "reasons": dict(Counter(r.reason.split(":")[0] for r in ordered if r.status != "ok")),
            "proteins_in_several_windows": int(sum(n for w, n in windows.items() if w > 1)),
            "max_windows": max(windows, default=0),
            "masked_residues": int(sum(r.report.get("masked_residues", 0) for r in ordered)),
            "residues_missing_backbone": int(sum(r.report.get("residues_missing_backbone", 0) for r in ordered)),
            "nonstandard_residues": int(sum(r.report.get("nonstandard_residues", 0) for r in ordered)),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        with open(out_dir / f"qc_{split}.tsv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=qc_columns(), delimiter="\t", extrasaction="ignore")
            writer.writeheader()
            for row, r in zip(rows, ordered):
                plddt = manifest[row["accession"]].get("mean_plddt", "")
                writer.writerow({"chain": r.chain, "split": split, "status": r.status, "reason": r.reason,
                                 "accession": row["accession"], "mean_plddt": plddt, **r.report})
        with open(out_dir / f"qc_{split}.json", "w") as handle:
            json.dump(summary, handle, indent=1)
        print(json.dumps(summary, indent=1), flush=True)
        if status["strict_violation"] or fraction > config["qc"]["max_failed_chain_fraction"] or not kept:
            print(f"[{split}] QC FAILED: {bad}/{len(ordered)} proteins not usable; {target} not written", flush=True)
            exit_code = 1
            continue
        tm = {row["id"]: row["tm"] for row in rows}
        kept_ids = [r.chain for r in kept]
        payload = {
            "schema": schema, "policy": policy.tag, "split": split, "target": "tm_celsius", "chains": kept_ids,
            "labels": torch.tensor([[tm[c]] for c in kept_ids], dtype=torch.float32),
            "sequences": [r.sequence for r in kept],
            "samples": [s for r in kept for s in r.samples],
            "sample_chain": torch.tensor([i for i, r in enumerate(kept) for _ in r.samples]),
            "sample_residues": torch.tensor([n for r in kept for n in r.window_residues]),
            "qc": summary,
        }
        partial = target.with_name(target.name + ".partial")
        torch.save(payload, partial)
        os.replace(partial, target)
        print(f"[{split}] wrote {target} ({len(kept)} of {len(ordered)} proteins)", flush=True)
    return exit_code


# ---------------------------------------------------------------------------
# Processed split access
# ---------------------------------------------------------------------------

class ProcessedSplit(ec_dataset.ProcessedSplit):
    """Chains, ``(n, 1)`` float32 Tm labels (degrees Celsius) and stored samples of one processed split."""

    def __init__(self, path: Path):
        super().__init__(path)
        labels = self.labels
        if labels.dtype != np.float32 or labels.shape != (len(self.chains), 1) or not np.isfinite(labels).all():
            raise ValueError(f"{self.path}: labels must be a finite float32 column (n, 1), got {labels.shape} {labels.dtype}")
        if self.payload.get("target") != "tm_celsius" or "qc" not in self.payload:
            raise ValueError(f"{self.path}: not a thermostability processed split (target/qc missing)")
        qc = self.payload["qc"]
        self.report = {"listed_chains": int(qc["listed_chains"]), "kept_chains": len(self.chains),
                       "dropped_chains": int(qc["listed_chains"]) - len(self.chains)}
