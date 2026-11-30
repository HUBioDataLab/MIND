"""Checks of the embed -> probe step of the pair tasks.

The probe reads embedding files by name, so the name alone must never decide what is trained or evaluated. Before a
head is fitted, every pair embedding file is tied to the processed split it was built from: task, checkpoint, split tag,
split, processed file hash and entity-file hashes in its sidecar, and pair ids, labels and both entity index arrays
identical (in order) to the processed split. The three splits of a tag must also share no pair and keep the entity
axes disjoint that the split tag promises (``disjoint_axes`` of task.yaml).

The feature arrays are bound by a digest of the saved file recorded in the sidecar; the probe validates the exact bytes
it consumes (digest, shape, finite values) and the sidecar must name the requested snapshot, its card hash and the
requested initialization. The initialization mode is always given explicitly by the caller (``--random-init`` /
``ModelPlan.random_init``), never read from the model id: a random-init model id is the snapshot name followed by
``.random_init`` (and ``_s<seed>`` for a non-zero init seed), so a pretrained snapshot may itself end in ``.random_init``.
"""

from __future__ import annotations

import hashlib
import io
from itertools import combinations
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import torch

from downstream.common.registry import RANDOM_INIT_SUFFIX, sha256_file
from downstream.tasks.rnalig import common

SIDECAR_FIELDS = ("task", "split", "split_tag", "model_id", "processed", "processed_sha256", "entities_sha256",
                  "embedding_sha256", "poolings")
ARRAY_FIELDS = ("chains", "labels", "pair_rna_index", "pair_ligand_index")


class EmbeddingCheckError(ValueError):
    """An embedding file does not belong to the run that wants to use it."""


def sidecar_problem(record: Mapping, *, task: str, tag: str, split: str, model_id: str, processed_file: Path) -> Optional[str]:
    """The mismatch between a pair embedding sidecar and ``processed_file`` of the requested result, or None when they agree.

    Cheap (one hash of the processed file); used by the runner's cache decision and by ``check_embedding_set``.
    """
    missing = [field for field in SIDECAR_FIELDS if field not in record]
    if missing:
        return f"sidecar lacks {missing} (an embedding written before its provenance and feature digest were recorded)"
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


def random_init_suffix(init_seed: int) -> str:
    """Suffix that ``downstream.embed`` appends to the snapshot name of a random-init encoder."""
    return RANDOM_INIT_SUFFIX + (f"_s{init_seed}" if init_seed else "")


def model_identity(model_id: str, *, random_init: bool, init_seed: int = 0) -> str:
    """Snapshot name of an embedding model id under the explicit initialization mode.

    A pretrained model id is the snapshot name itself; a random-init model id must end in ``random_init_suffix(init_seed)``
    and the snapshot name is what precedes that suffix.
    """
    if not random_init:
        if init_seed:
            raise EmbeddingCheckError(f"model id {model_id!r}: an init seed ({init_seed}) needs the random-init mode")
        return model_id
    suffix = random_init_suffix(init_seed)
    if not model_id.endswith(suffix) or len(model_id) == len(suffix):
        raise EmbeddingCheckError(f"model id {model_id!r} is not a random-init id with init seed {init_seed} "
                                  f"(<snapshot>{suffix})")
    return model_id[: -len(suffix)]


def checkpoint_problem(record: Mapping, *, model_id: str, sha256: str, random_init: bool,
                       init_seed: int = 0) -> Optional[str]:
    """The mismatch between the checkpoint / initialization a sidecar records and the requested one, or None.

    ``sha256`` is the checkpoint hash of the requested snapshot card; ``random_init`` and ``init_seed`` are the requested
    initialization.
    """
    snapshot = model_identity(model_id, random_init=random_init, init_seed=init_seed)
    if bool(record.get("random_init")) != random_init:
        return (f"random_init is {record.get('random_init')!r} in the sidecar, the request asks for {random_init}"
                + ("" if random_init else " (a random-init control needs the explicit random-init mode)"))
    if record.get("snapshot") != snapshot:
        return f"embedded from snapshot {record.get('snapshot')!r}, requested {snapshot!r}"
    if record.get("sha256") != sha256:
        return f"embedded with checkpoint sha256 {record.get('sha256')}, the requested snapshot has {sha256}"
    if random_init:
        if not record.get("init_fingerprint") or int(record.get("init_seed") or 0) != init_seed:
            return f"random initialization seed {record.get('init_seed')!r} / fingerprint " \
                   f"{record.get('init_fingerprint')!r} do not match the requested init seed {init_seed}"
    elif record.get("init_fingerprint") or record.get("init_seed"):
        return "a pretrained-checkpoint sidecar records random-initialization fields"
    return None


def processed_entities_sha256(processed_file: Path) -> dict:
    """Entity-file hashes recorded in the schema of a processed split (one read of the file, no entity loading)."""
    payload = torch.load(Path(processed_file), map_location="cpu", weights_only=False)
    return dict(payload["schema"]["entities_sha256"])


def entity_problem(record: Mapping, *, entities_sha256: Mapping) -> Optional[str]:
    """The mismatch between the entity-file hashes of a sidecar and those of its processed split, or None."""
    if record.get("entities_sha256") != dict(entities_sha256):
        return f"built against entity files {record.get('entities_sha256')}, the processed split uses {dict(entities_sha256)}"
    return None


def file_problem(record: Mapping, path: Path) -> Optional[str]:
    """The mismatch between the digest in the sidecar and the bytes of the embedding file (one hash), or None."""
    path = Path(path)
    if not path.is_file():
        return f"embedding file {path} is missing"
    if record.get("embedding_sha256") != sha256_file(path):
        return f"embedding file {path} differs from the digest recorded when it was built"
    return None


def load_verified(path: Path, record: Mapping) -> Dict[str, np.ndarray]:
    """Arrays of an embedding file read once: bytes match the recorded digest, ``emb_*`` arrays are finite matrices."""
    path = Path(path)
    data = path.read_bytes()
    if record.get("embedding_sha256") != hashlib.sha256(data).hexdigest():
        raise EmbeddingCheckError(f"{path}: the file differs from the digest recorded when it was built "
                                  "(or no digest was recorded)")
    with np.load(io.BytesIO(data)) as handle:
        arrays = {name: handle[name] for name in handle}
    features = sorted(name for name in arrays if name.startswith("emb_"))
    if not features:
        raise EmbeddingCheckError(f"{path}: lacks arrays ['emb_*']")
    if features != sorted(f"emb_{mode}" for mode in record.get("poolings", ())):
        raise EmbeddingCheckError(f"{path}: feature arrays {features} differ from the poolings {record.get('poolings')} "
                                  "of the sidecar")
    for name in features:
        values = arrays[name]
        if values.ndim != 2 or values.shape[1] == 0 or not np.issubdtype(values.dtype, np.floating):
            raise EmbeddingCheckError(f"{path}: {name} must be a non-empty float matrix, got shape {values.shape} "
                                      f"dtype {values.dtype}")
        if not np.isfinite(values).all():
            raise EmbeddingCheckError(f"{path}: {name} holds non-finite values")
    return arrays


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


def check_embedding_set(config: dict, *, task: str, tag: str, model_id: str, sha256: str, random_init: bool,
                        paths: Mapping[str, Path], records: Mapping[str, Mapping], init_seed: int = 0,
                        arrays: Optional[Mapping[str, Mapping]] = None) -> dict:
    """Validate the embedding files of one split tag (``paths`` / ``records``: npz path and sidecar of each split).

    ``sha256`` is the checkpoint hash of the requested snapshot card, ``random_init`` / ``init_seed`` the requested
    initialization. ``arrays`` are the arrays the caller consumes (from ``load_verified``, verified against the same
    ``records``); when omitted they are read here.

    Raises ``EmbeddingCheckError`` naming the file and the first disagreement; returns a small audit record (counts and hashes).
    """
    if sorted(paths) != sorted(config["splits"]) or sorted(records) != sorted(config["splits"]):
        raise EmbeddingCheckError(f"{task}/{tag}: need embeddings for exactly the splits {config['splits']}, got {sorted(paths)}")
    processed_dir = common.processed_dir(config, tag)
    shas = {records[split].get("sha256") for split in config["splits"]}
    recorded_modes = {bool(records[split].get("random_init")) for split in config["splits"]}
    snapshots = {records[split].get("snapshot") for split in config["splits"]}
    if len(shas) != 1 or len(recorded_modes) != 1 or len(snapshots) != 1 or None in shas:
        raise EmbeddingCheckError(f"{task}/{tag}: the splits were embedded by different checkpoints or initializations "
                           f"(sha256 {sorted(map(str, shas))}, random_init {sorted(recorded_modes)}, snapshot "
                           f"{sorted(map(str, snapshots))})")
    rna_index, ligand_index, audit = {}, {}, {}
    for split in config["splits"]:
        path, record = Path(paths[split]), records[split]
        source = processed_dir / f"{split}.pt"
        problem = sidecar_problem(record, task=task, tag=tag, split=split, model_id=model_id, processed_file=source)
        problem = problem or checkpoint_problem(record, model_id=model_id, sha256=sha256, random_init=random_init,
                                                init_seed=init_seed)
        if problem:
            raise EmbeddingCheckError(f"{path}: {problem}")
        pairs = common.ProcessedPairs(source)
        problem = entity_problem(record, entities_sha256=pairs.schema["entities_sha256"])
        if problem:
            raise EmbeddingCheckError(f"{path}: {problem}")
        expected = config["expected_counts"][tag][split]
        if len(pairs) != expected or int(pairs.labels.sum()) != config["expected_positives"][tag][split]:
            raise EmbeddingCheckError(f"{source}: {len(pairs)} pairs / {int(pairs.labels.sum())} positives, task.yaml pins "
                               f"{expected} / {config['expected_positives'][tag][split]}")
        data = arrays[split] if arrays is not None else load_verified(path, record)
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
        audit[split] = {"pairs": len(pairs), "processed_file": source.name, "processed_sha256": record["processed_sha256"],
                        "embedding_sha256": record["embedding_sha256"]}
    check_disjoint(config, tag, rna_index, ligand_index)
    return {"task": task, "split_tag": tag, "model_id": model_id, "checkpoint_sha256": shas.pop(), "splits": audit}
