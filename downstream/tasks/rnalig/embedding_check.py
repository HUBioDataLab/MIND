"""Checks of the embed -> probe step of the pair tasks.

The probe reads embedding files by name, so the name alone must never decide what is trained or evaluated. Before a
head is fitted, every pair embedding file is tied to the processed split it was built from: task, checkpoint, split tag,
split, processed file hash and entity-file hashes in its sidecar, and pair ids, labels and both entity index arrays
identical (in order) to the processed split. The three splits of a tag must also share no pair and keep the entity
axes disjoint that the split tag promises (``disjoint_axes`` of task.yaml).
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from downstream.common.registry import sha256_file
from downstream.tasks.rnalig import common

SIDECAR_FIELDS = ("task", "split", "split_tag", "model_id", "processed", "processed_sha256", "entities_sha256")
ARRAY_FIELDS = ("chains", "labels", "pair_rna_index", "pair_ligand_index")


class EmbeddingCheckError(ValueError):
    """An embedding file does not belong to the run that wants to use it."""


def sidecar_problem(record: Mapping, *, task: str, tag: str, split: str, model_id: str, processed_file: Path) -> Optional[str]:
    """The mismatch between a pair embedding sidecar and ``processed_file`` of the requested result, or None when they agree.

    Cheap (one hash of the processed file); used by the runner's cache decision and by ``check_embedding_set``.
    """
    missing = [field for field in SIDECAR_FIELDS if field not in record]
    if missing:
        return f"sidecar lacks {missing} (an embedding written before pair provenance was recorded)"
    expected = {"task": task, "split": split, "split_tag": tag, "model_id": model_id}
    wrong = {key: (record[key], value) for key, value in expected.items() if record[key] != value}
    if wrong:
        return f"sidecar disagrees with the request on {wrong} (recorded, requested)"
    processed = Path(record["processed"])
    if processed.name != processed_file.name or processed.parent.name != processed_file.parent.name or (
            processed.parent.parent.name != processed_file.parent.parent.name):
        return f"built from {processed}, but the task reads {processed_file}"
    if not processed_file.is_file():
        return f"processed file {processed_file} is missing"
    if record["processed_sha256"] != sha256_file(processed_file):
        return f"processed file {processed_file} changed since the embedding was built (sha256 differs)"
    return None


def check_disjoint(config: dict, tag: str, rna: Mapping[str, np.ndarray], ligand: Mapping[str, np.ndarray]) -> None:
    """No pair shared by two splits and the entity axes of the split tag disjoint across the three splits."""
    splits = list(rna)
    pairs = {split: set(zip(rna[split].tolist(), ligand[split].tolist())) for split in splits}
    for first, second in combinations(splits, 2):
        shared = pairs[first] & pairs[second]
        if shared:
            raise EmbeddingCheckError(f"{tag}: {len(shared)} pairs occur in both {first} and {second} (first {sorted(shared)[0]})")
    axes = {"rna": rna, "ligand": ligand}
    for axis in config["disjoint_axes"][tag]:
        members = {split: set(axes[axis][split].tolist()) for split in splits}
        for first, second in combinations(splits, 2):
            shared = members[first] & members[second]
            if shared:
                raise EmbeddingCheckError(f"{tag}: {len(shared)} {axis} entities occur in both {first} and {second}, but this "
                                   f"split tag keeps the {axis} axis disjoint")


def check_embedding_set(config: dict, *, task: str, tag: str, model_id: str, paths: Mapping[str, Path],
                        records: Mapping[str, Mapping]) -> dict:
    """Validate the embedding files of one split tag (``paths`` / ``records``: npz path and sidecar of each split).

    Raises ``EmbeddingCheckError`` naming the file and the first disagreement; returns a small audit record (counts and hashes).
    """
    if sorted(paths) != sorted(config["splits"]) or sorted(records) != sorted(config["splits"]):
        raise EmbeddingCheckError(f"{task}/{tag}: need embeddings for exactly the splits {config['splits']}, got {sorted(paths)}")
    processed_dir = common.processed_dir(config, tag)
    shas = {records[split].get("sha256") for split in config["splits"]}
    random_init = {bool(records[split].get("random_init")) for split in config["splits"]}
    snapshots = {records[split].get("snapshot") for split in config["splits"]}
    if len(shas) != 1 or len(random_init) != 1 or len(snapshots) != 1 or None in shas:
        raise EmbeddingCheckError(f"{task}/{tag}: the splits were embedded by different checkpoints or initializations "
                           f"(sha256 {sorted(map(str, shas))}, random_init {sorted(random_init)}, snapshot "
                           f"{sorted(map(str, snapshots))})")
    rna_index, ligand_index, audit = {}, {}, {}
    for split in config["splits"]:
        path, record = Path(paths[split]), records[split]
        source = processed_dir / f"{split}.pt"
        problem = sidecar_problem(record, task=task, tag=tag, split=split, model_id=model_id, processed_file=source)
        if problem:
            raise EmbeddingCheckError(f"{path}: {problem}")
        pairs = common.ProcessedPairs(source)
        if record["entities_sha256"] != pairs.schema["entities_sha256"]:
            raise EmbeddingCheckError(f"{path}: built against entity files {record['entities_sha256']}, the processed split "
                               f"uses {pairs.schema['entities_sha256']}")
        expected = config["expected_counts"][tag][split]
        if len(pairs) != expected or int(pairs.labels.sum()) != config["expected_positives"][tag][split]:
            raise EmbeddingCheckError(f"{source}: {len(pairs)} pairs / {int(pairs.labels.sum())} positives, task.yaml pins "
                               f"{expected} / {config['expected_positives'][tag][split]}")
        with np.load(path) as data:
            absent = [name for name in ARRAY_FIELDS if name not in data]
            if absent or not any(key.startswith("emb_") for key in data):
                raise EmbeddingCheckError(f"{path}: lacks arrays {absent or ['emb_*']}")
            saved = {name: data[name] for name in ARRAY_FIELDS}
            rows = {key: data[key].shape[0] for key in data if key.startswith("emb_")}
        if any(count != len(pairs) for count in rows.values()):
            raise EmbeddingCheckError(f"{path}: embedding rows {rows} for {len(pairs)} pairs of the processed split")
        if saved["chains"].tolist() != pairs.ids:
            raise EmbeddingCheckError(f"{path}: pair ids differ from the processed split (order, truncation or another split)")
        if not np.array_equal(np.asarray(saved["labels"], dtype=np.float32).reshape(-1), pairs.labels.reshape(-1)):
            raise EmbeddingCheckError(f"{path}: labels differ from the processed split")
        for name, reference in (("pair_rna_index", pairs.rna_index), ("pair_ligand_index", pairs.ligand_index)):
            if not np.array_equal(saved[name], reference):
                raise EmbeddingCheckError(f"{path}: {name} differs from the processed split")
        rna_index[split], ligand_index[split] = pairs.rna_index, pairs.ligand_index
        audit[split] = {"pairs": len(pairs), "processed_sha256": record["processed_sha256"]}
    check_disjoint(config, tag, rna_index, ligand_index)
    return {"task": task, "split_tag": tag, "model_id": model_id, "checkpoint_sha256": shas.pop(), "splits": audit}
