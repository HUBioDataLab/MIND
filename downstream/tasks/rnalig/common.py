"""RNA-ligand task family (``rnalig_*``): config, paths and the processed pair tables with their entity files.

Layout (``<source_root>/rnalig``; ``task.yaml`` documents the sources and decisions)::

    raw/data.tar.gz, raw/extracted/<Dir>/...        shared by both tasks (the allowlisted members of the archive)
    <task>/processed/entities/<revision>/{rna,ligand}.pt     one compact RNA graph per RNA, one conformer per SMILES
    <task>/processed/<tag>/<revision>/{train,valid,test}.pt   pair tables of one split tag (indices into the entities)
    <task>/provenance.json

A pair table stores only indices, labels and a schema that records the sha256 of the entity files it was built
against; ``ProcessedPairs`` refuses a table whose entity files differ. The RNA graph is the compact edge-free form of
``downstream.common.rna_graph``; the ligand graph is the UniMol-style graph of ``downstream.common.complex_graph``.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

from downstream.common import complex_graph as cg
from downstream.common import rna_graph as rg
from downstream.common.registry import sha256_file

TASK_YAML = Path(__file__).with_name("task.yaml")
KIND = "pair_classification"
PAIR_SCHEMA_FORMAT = "rnalig_pairs_v1"
RNA_FORMAT = "rnalig_rna_v1"
LIGAND_FORMAT = "rnalig_ligand_v1"
ENTITIES = "entities"
LIGAND_FLAGS = ("flat_conformer", "rare_element", "multi_fragment", "single_heavy_atom", "over_threshold_heavy_atoms")
CONFORMER_STATUS = ("etkdg", "etkdg_random_coords", "failed_2d_fallback")
MMFF_STATUS = ("converged", "not_converged", "no_parameters", "skipped_2d_fallback")
REQUIRED_KEYS = (
    "family", "modality", "processed_revision", "source_name", "source_root", "raw_subdir", "source_file",
    "archive_layout", "splits", "split_tags", "primary_split_tag", "csv_names", "csv_columns", "disjoint_axes",
    "structure", "qc", "conformer", "ligand", "pair_feature", "embedding", "probe", "finetune",
    "finetune_seconds_per_epoch", "metrics", "primary_metric", "datasets", "disk_estimate_gib",
)
DATASET_KEYS = ("task", "dir", "rnas", "ligands", "pairs", "positives", "expected_counts", "expected_positives")
SOURCE_KEYS = ("url", "name", "record", "bytes", "md5", "manifest_sha256")
LAYOUT_KEYS = ("prefix", "fasta", "csv", "structure_dir", "structure_file", "log_file")
PAIR_PAYLOAD_KEYS = ("schema", "kind", "task", "dataset", "split", "split_tag", "ids", "rna_index", "ligand_index",
                     "labels", "qc")


def _read_yaml(path: Path) -> dict:
    from data_loading.data_root import expand_data_root

    with open(path) as handle:
        return expand_data_root(yaml.safe_load(handle))


def _dataset_maps() -> Tuple[Dict[str, str], Dict[str, str]]:
    datasets = _read_yaml(TASK_YAML)["datasets"]
    return ({entry["task"]: key for key, entry in datasets.items()},
            {key: entry["task"] for key, entry in datasets.items()})


DATASET_OF_TASK, TASK_OF_DATASET = _dataset_maps()


def _check_pin_block(block, name: str, config_tags: Sequence[str], splits: Sequence[str], where: str) -> dict:
    if not isinstance(block, dict) or sorted(block) != sorted(config_tags):
        raise ValueError(f"{where}: {name} must have exactly the split tags {list(config_tags)}")
    out = {}
    for tag, per in block.items():
        if not isinstance(per, dict) or sorted(per) != sorted(splits):
            raise ValueError(f"{where}: {name}.{tag} must have exactly the splits {list(splits)}")
        out[tag] = {split: int(per[split]) for split in splits}
    return out


def load_task_config(path: Path = TASK_YAML, *, data_root: Optional[Path] = None, dataset: str) -> dict:
    """Task config flattened for ``dataset`` (a key of ``datasets``); every decision is validated."""
    config = _read_yaml(path)
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"{path}: missing required keys {missing}")
    if dataset not in config["datasets"]:
        raise ValueError(f"unknown RNA-ligand dataset {dataset!r}; choose from {sorted(config['datasets'])}")
    absent = [key for key in SOURCE_KEYS if not config["source_file"].get(key)]
    if absent:
        raise ValueError(f"{path}: source_file lacks {absent} (url, size, md5 and the manifest digest must be pinned)")
    absent = [key for key in LAYOUT_KEYS if not config["archive_layout"].get(key)]
    if absent:
        raise ValueError(f"{path}: archive_layout lacks {absent}")
    if list(config["splits"]) != ["train", "valid", "test"]:
        raise ValueError("splits must be [train, valid, test]")
    tags = list(config["split_tags"])
    if not tags or len(set(tags)) != len(tags) or ENTITIES in tags:
        raise ValueError(f"split_tags must be distinct and must not contain {ENTITIES!r}, got {tags}")
    if config["primary_split_tag"] not in tags:
        raise ValueError(f"primary_split_tag {config['primary_split_tag']!r} is not one of {tags}")
    for key in ("csv_names", "disjoint_axes"):
        if sorted(config[key]) != sorted(tags):
            raise ValueError(f"{key} must name exactly the split tags {tags}")
    if "random" not in tags:
        raise ValueError("split_tags must include 'random' (its CSV defines the ligand index)")
    if sorted(config["csv_columns"]) != ["label", "ligand", "rna", "split"]:
        raise ValueError("csv_columns must name exactly rna, ligand, label and split")
    for tag, axes in config["disjoint_axes"].items():
        if not set(axes) <= {"rna", "ligand"}:
            raise ValueError(f"disjoint_axes.{tag} must list rna and/or ligand, got {axes}")
    structure = config["structure"]
    if structure.get("hydrogens") != "drop":
        raise ValueError("structure.hydrogens: only 'drop' is implemented")
    if structure.get("missing_atoms") != {"backbone": "keep_quarantined", "incomplete_base": "adapter_padding",
                                          "unexpected_atoms": "remove_and_count"}:
        raise ValueError(f"structure.missing_atoms {structure.get('missing_atoms')}: only the pretraining adapter rules "
                         "are implemented (backbone keep_quarantined, incomplete_base adapter_padding, "
                         "unexpected_atoms remove_and_count)")
    if not set(structure.get("resnames") or []) or not set(structure["resnames"]) <= set(rg.KNOWN_NUCLEOTIDES):
        raise ValueError(f"structure.resnames must be a non-empty subset of {rg.KNOWN_NUCLEOTIDES}")
    if len(str(structure.get("chain") or "")) != 1 or int(structure.get("min_nucleotides", 0)) < 1:
        raise ValueError("structure.chain must be one character and structure.min_nucleotides positive")
    qc = config["qc"]
    if sorted(qc) != ["backbone_gap_only_at_5prime", "max_incomplete_backbone_per_rna", "max_incomplete_base_nucleotides",
                      "max_unexpected_atoms"] or not isinstance(qc["backbone_gap_only_at_5prime"], bool):
        raise ValueError(f"qc must hold exactly max_incomplete_backbone_per_rna, backbone_gap_only_at_5prime, "
                         f"max_incomplete_base_nucleotides and max_unexpected_atoms, got {qc}")
    if config["conformer"].get("policy") != "etkdg_mmff":
        raise ValueError("conformer.policy: only 'etkdg_mmff' is implemented")
    if int(config["conformer"].get("expected_per_molecule", 0)) != 1:
        raise ValueError("conformer.expected_per_molecule must be 1 (one generated conformer)")
    if config["ligand"].get("hydrogens") != "drop" or config["ligand"].get("fragments") != "keep_all":
        raise ValueError("ligand: only hydrogens 'drop' and fragments 'keep_all' are implemented")
    if list(config["pair_feature"]) != ["rna", "ligand", "rna*ligand"]:
        raise ValueError("pair_feature: only [rna, ligand, rna*ligand] is implemented")
    if list(config["metrics"]) != ["roc_auc", "prc_auc"] or config["primary_metric"] != "roc_auc":
        raise ValueError("metrics must be [roc_auc, prc_auc] with primary_metric roc_auc")
    entry = config["datasets"][dataset]
    absent = [key for key in DATASET_KEYS if key not in entry]
    if absent:
        raise ValueError(f"{path}: dataset {dataset} lacks {absent}")
    pinned = entry["expected_counts"] is not None
    if pinned != (entry["expected_positives"] is not None):
        raise ValueError(f"dataset {dataset}: expected_counts and expected_positives must both be set or both null")
    if pinned:
        counts = _check_pin_block(entry["expected_counts"], "expected_counts", tags, config["splits"], dataset)
        positives = _check_pin_block(entry["expected_positives"], "expected_positives", tags, config["splits"], dataset)
        for tag in ("random", "rna", "mol"):
            if tag in counts and entry["pairs"] is not None and sum(counts[tag].values()) != int(entry["pairs"]):
                raise ValueError(f"dataset {dataset}: expected_counts.{tag} sums to {sum(counts[tag].values())}, pairs "
                                 f"is {entry['pairs']}")
            if tag in positives and entry["positives"] is not None and (
                    sum(positives[tag].values()) != int(entry["positives"])):
                raise ValueError(f"dataset {dataset}: expected_positives.{tag} sums to {sum(positives[tag].values())}, "
                                 f"positives is {entry['positives']}")
        for tag in tags:
            for split in config["splits"]:
                if not 0 < positives[tag][split] < counts[tag][split]:
                    raise ValueError(f"dataset {dataset}: {tag}/{split} needs both classes (positives "
                                     f"{positives[tag][split]} of {counts[tag][split]})")
        entry = {**entry, "expected_counts": counts, "expected_positives": positives}
    costs = config["finetune_seconds_per_epoch"]
    if dataset not in costs:
        raise ValueError(f"{path}: finetune_seconds_per_epoch has no entry for {dataset}")
    config.update(entry)
    config["dataset"] = dataset
    config["pinned"] = pinned
    config["finetune_seconds_per_epoch"] = costs[dataset]
    del config["datasets"]
    config["source_root"] = str(config["source_root"])
    config["data_root"] = str(Path(config["source_root"]) / config["task"])
    if data_root is not None:
        config["data_root"] = str(data_root)
        config["source_root"] = str(Path(data_root).parent)
    config["processed_revision"] = str(config["processed_revision"])
    return config


def require_pins(config: dict) -> None:
    """``process`` needs the observed counts of the data set to be pinned (learn once with ``validate``, then pin)."""
    if not config["pinned"]:
        raise ValueError(f"{config['task']}: expected_counts / expected_positives are null in task.yaml; run `validate`, "
                         "check the printed numbers against the release and paste them into task.yaml before `process`")


def task_paths(config: dict) -> Dict[str, Path]:
    root, source = Path(config["data_root"]), Path(config["source_root"])
    raw = source / config["raw_subdir"]
    return {"source_root": source, "raw": raw, "extracted": raw / "extracted", "root": root,
            "processed": root / "processed", "provenance": root / "provenance.json",
            "source_provenance": source / "provenance.json"}


def processed_dir(config: dict, tag: str) -> Path:
    """``<data_root>/processed/<tag>/<revision>``: the pair tables of one split tag."""
    if tag not in config["split_tags"]:
        raise ValueError(f"unknown split tag {tag!r}; {config['task']} has the tags {config['split_tags']}")
    return task_paths(config)["processed"] / tag / str(config["processed_revision"])


def entities_dir(config: dict) -> Path:
    return task_paths(config)["processed"] / ENTITIES / str(config["processed_revision"])


# ---------------------------------------------------------------------------
# Entity files
# ---------------------------------------------------------------------------

class Entities:
    """The RNA graphs and ligand conformers a data set's pair tables index into (both files checked on load)."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.rna_path, self.ligand_path = self.directory / "rna.pt", self.directory / "ligand.pt"
        for path in (self.rna_path, self.ligand_path):
            if not path.is_file():
                raise FileNotFoundError(f"{path} not found; run `make ds-process TASK=<rnalig task>`")
        self.sha256 = {"rna": sha256_file(self.rna_path), "ligand": sha256_file(self.ligand_path)}
        rna = torch.load(self.rna_path, map_location="cpu", weights_only=False)
        ligand = torch.load(self.ligand_path, map_location="cpu", weights_only=False)
        self._check_rna(rna)
        self._check_ligand(ligand)
        self.rna_payload, self.ligand_payload = rna, ligand
        self.rna_ids: List[str] = list(rna["ids"])
        self.rna_schema = rna["schema"]
        self.smiles: List[str] = list(ligand["smiles"])
        self._offsets = ligand["atom_offsets"].numpy()
        self._elements = [ligand["element_table"][int(i)] for i in ligand["atom_element_index"].tolist()]
        self._positions = ligand["atom_positions"].numpy().astype(np.float32)

    def _check_rna(self, payload: dict) -> None:
        for key in ("format", "schema", "dataset", "revision", "ids", "sequences", "samples", "qc"):
            if key not in payload:
                raise ValueError(f"{self.rna_path}: lacks {key!r}")
        if payload["format"] != RNA_FORMAT:
            raise ValueError(f"{self.rna_path}: format {payload['format']!r}, expected {RNA_FORMAT!r}")
        if not (len(payload["ids"]) == len(payload["sequences"]) == len(payload["samples"]) > 0):
            raise ValueError(f"{self.rna_path}: ids, sequences and samples have different lengths")
        if len(set(payload["ids"])) != len(payload["ids"]):
            raise ValueError(f"{self.rna_path}: duplicated RNA ids")

    def _check_ligand(self, payload: dict) -> None:
        for key in ("format", "dataset", "revision", "smiles", "atom_offsets", "atom_element_index", "element_table",
                    "atom_positions", "flags", "conformer_status", "mmff_status", "qc"):
            if key not in payload:
                raise ValueError(f"{self.ligand_path}: lacks {key!r}")
        if payload["format"] != LIGAND_FORMAT:
            raise ValueError(f"{self.ligand_path}: format {payload['format']!r}, expected {LIGAND_FORMAT!r}")
        count = len(payload["smiles"])
        offsets = payload["atom_offsets"].numpy()
        atoms = int(payload["atom_positions"].shape[0])
        if count == 0 or offsets.shape != (count + 1,) or offsets[0] != 0 or offsets[-1] != atoms or (
                np.diff(offsets) < 1).any():
            raise ValueError(f"{self.ligand_path}: atom offsets {offsets.shape} are inconsistent with {count} ligands / "
                             f"{atoms} atoms (every ligand needs at least one heavy atom)")
        if payload["atom_element_index"].shape[0] != atoms or int(payload["atom_element_index"].max()) >= len(
                payload["element_table"]):
            raise ValueError(f"{self.ligand_path}: atom element index does not match the element table")
        if not bool(torch.isfinite(payload["atom_positions"]).all()):
            raise ValueError(f"{self.ligand_path}: atom positions are non-finite")
        if sorted(payload["flags"]) != sorted(LIGAND_FLAGS):
            raise ValueError(f"{self.ligand_path}: flags must be exactly {LIGAND_FLAGS}")
        if len(set(payload["smiles"])) != count:
            raise ValueError(f"{self.ligand_path}: duplicated SMILES")

    def ligand(self, index: int) -> cg.LigandAtoms:
        lo, hi = int(self._offsets[index]), int(self._offsets[index + 1])
        return cg.ligand_from_rows(self._elements[lo:hi], self._positions[lo:hi])

    def rna_runtime(self, index: int, model_config):
        return rg.runtime_sample(self.rna_payload["samples"][index], self.rna_schema, model_config)

    def ligand_runtime(self, index: int, model_config, *, seed: int):
        return cg.ligand_runtime_sample(self.ligand(index), f"L{index}", model_config, seed=seed)


class EntityView:
    """The distinct entities of one split as a sequence of graphs, in the interface ``downstream.embed`` reads."""

    def __init__(self, indices: np.ndarray, make):
        self.indices = np.asarray(indices, dtype=np.int64)
        self._make = make

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def iter_runtime(self, model_config, *, seed: int) -> Iterator:
        for position, entity in enumerate(self.indices):
            yield position, self._make(int(entity), model_config, seed)

    def chain_embeddings(self, sample_embeddings: np.ndarray) -> np.ndarray:
        if len(sample_embeddings) != len(self):
            raise ValueError(f"expected {len(self)} entity embeddings, got {len(sample_embeddings)}")
        return np.asarray(sample_embeddings, dtype=np.float32)


_ENTITY_CACHE: Dict[Tuple[str, str, str], Entities] = {}


def load_entities(directory: Path) -> Entities:
    """The entity files of ``directory``, cached by path and content hash (the hash is recomputed on every call)."""
    directory = Path(directory)
    key = (str(directory), sha256_file(directory / "rna.pt") if (directory / "rna.pt").is_file() else "",
           sha256_file(directory / "ligand.pt") if (directory / "ligand.pt").is_file() else "")
    if key not in _ENTITY_CACHE:
        _ENTITY_CACHE.clear()
        _ENTITY_CACHE[key] = Entities(directory)
    return _ENTITY_CACHE[key]


# ---------------------------------------------------------------------------
# Processed pair tables
# ---------------------------------------------------------------------------

def check_schema_matches_task_yaml(payload: dict, path: Path) -> None:
    """Refuse a pair table of another format, revision, data set or split tag than task.yaml and its location say."""
    schema = payload["schema"]
    values = _read_yaml(TASK_YAML)
    if payload["dataset"] not in values["datasets"]:
        raise ValueError(f"{path}: unknown RNA-ligand dataset {payload['dataset']!r}")
    entry = values["datasets"][payload["dataset"]]
    if schema.get("format") != PAIR_SCHEMA_FORMAT:
        raise ValueError(f"{path}: schema format {schema.get('format')!r}, expected {PAIR_SCHEMA_FORMAT!r}")
    if str(schema.get("revision")) != str(values["processed_revision"]):
        raise ValueError(f"{path}: processed with revision {schema.get('revision')!r} but task.yaml declares "
                         f"{values['processed_revision']!r}; reprocess with `make ds-process TASK={entry['task']}`")
    if payload["task"] != entry["task"] or payload["kind"] != KIND:
        raise ValueError(f"{path}: file holds task {payload['task']!r} kind {payload['kind']!r}, expected "
                         f"{entry['task']!r} / {KIND!r}")
    tag = payload["split_tag"]
    if tag not in values["split_tags"] or Path(path).parent.parent.name != tag or schema.get("split_tag") != tag:
        raise ValueError(f"{path}: file holds split tag {tag!r} (schema {schema.get('split_tag')!r}) but lies under "
                         f"{Path(path).parent.parent.name!r}; task.yaml split_tags are {values['split_tags']}")
    if not isinstance(schema.get("entities_sha256"), dict) or sorted(schema["entities_sha256"]) != ["ligand", "rna"]:
        raise ValueError(f"{path}: schema lacks the sha256 of the entity files")


class ProcessedPairs:
    """One processed split: pair ids, labels and indices into the RNA / ligand entity files of the data set.

    Interface-compatible with the other tasks' ``ProcessedSplit`` for ``embed`` and ``probe`` (``chains``, ``labels``,
    ``sample_chain``, ``__len__``); ``PAIR`` marks the two-graph input: ``rna_view`` / ``ligand_view`` list the distinct
    entities of the split and ``rna_position`` / ``ligand_position`` the row of each pair in them.
    """

    PAIR = True

    def __init__(self, path: Path):
        self.path = Path(path)
        payload = torch.load(self.path, map_location="cpu", weights_only=False)
        for key in PAIR_PAYLOAD_KEYS:
            if key not in payload:
                raise ValueError(f"{self.path}: processed split lacks {key!r}")
        check_schema_matches_task_yaml(payload, self.path)
        self.schema = payload["schema"]
        revision = self.path.parent.name
        self.entities = load_entities(self.path.parent.parent.parent / ENTITIES / revision)
        if self.entities.sha256 != self.schema["entities_sha256"]:
            raise ValueError(f"{self.path}: built against entity files {self.schema['entities_sha256']} but "
                             f"{self.entities.directory} holds {self.entities.sha256}; reprocess")
        count = len(payload["ids"])
        rna, ligand = payload["rna_index"].numpy().astype(np.int64), payload["ligand_index"].numpy().astype(np.int64)
        labels = payload["labels"].numpy().astype(np.float32)
        if rna.shape != (count,) or ligand.shape != (count,) or labels.shape != (count,) or count == 0:
            raise ValueError(f"{self.path}: indices {rna.shape}/{ligand.shape} and labels {labels.shape} do not match "
                             f"{count} pairs")
        if rna.min() < 0 or rna.max() >= len(self.entities.rna_ids):
            raise ValueError(f"{self.path}: RNA index outside 0..{len(self.entities.rna_ids) - 1}")
        if ligand.min() < 0 or ligand.max() >= len(self.entities.smiles):
            raise ValueError(f"{self.path}: ligand index outside 0..{len(self.entities.smiles) - 1}")
        if not np.isin(labels, (0.0, 1.0)).all():
            raise ValueError(f"{self.path}: labels must be 0 or 1")
        if len(set(zip(rna.tolist(), ligand.tolist()))) != count:
            raise ValueError(f"{self.path}: a pair occurs twice")
        if payload["split"] != self.path.stem:
            raise ValueError(f"{self.path}: the file holds split {payload['split']!r}, its name says {self.path.stem!r}")
        derived = [f"{self.entities.rna_ids[r]}|{l}" for r, l in zip(rna.tolist(), ligand.tolist())]
        if list(payload["ids"]) != derived:
            bad = next(i for i, (a, b) in enumerate(zip(payload["ids"], derived)) if a != b)
            raise ValueError(f"{self.path}: pair id {payload['ids'][bad]!r} at row {bad} is not the one its entity indices "
                             f"give ({derived[bad]!r})")
        self.payload = payload
        self.kind, self.task, self.dataset = payload["kind"], payload["task"], payload["dataset"]
        self.split, self.split_tag = payload["split"], payload["split_tag"]
        self.ids: List[str] = list(payload["ids"])
        self.chains = self.ids
        self.rna_index, self.ligand_index = rna, ligand
        self.labels = labels.reshape(-1, 1)
        self.sample_chain = torch.arange(count)
        self.report = payload["qc"]
        rna_unique, self.rna_position = np.unique(rna, return_inverse=True)
        ligand_unique, self.ligand_position = np.unique(ligand, return_inverse=True)
        entities = self.entities
        self.rna_view = EntityView(rna_unique, lambda entity, config, seed: entities.rna_runtime(entity, config))
        self.ligand_view = EntityView(
            ligand_unique, lambda entity, config, seed: entities.ligand_runtime(entity, config, seed=seed))

    def __len__(self) -> int:
        return len(self.ids)

    def pair_embeddings(self, rna: np.ndarray, ligand: np.ndarray) -> np.ndarray:
        """``[r, l, r*l]`` of every pair from the pooled vectors of the split's distinct RNAs and ligands."""
        return pair_features(rna[self.rna_position], ligand[self.ligand_position])


def pair_features(rna: np.ndarray, ligand: np.ndarray) -> np.ndarray:
    """Concatenation of the pooled RNA vector, the pooled ligand vector and their elementwise product."""
    if rna.ndim != 2 or rna.shape != ligand.shape:
        raise ValueError(f"RNA {rna.shape} and ligand {ligand.shape} vectors must be 2-D arrays of one shape")
    return np.concatenate([rna, ligand, rna * ligand], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Registry surface
# ---------------------------------------------------------------------------

def task_module(name: str) -> types.ModuleType:
    """A module-like object with the surface ``downstream.tasks.load_task`` and the CLIs expect, for one ``rnalig_*`` task."""
    if name not in DATASET_OF_TASK:
        raise ValueError(f"unknown RNA-ligand task {name!r}; choose from {sorted(DATASET_OF_TASK)}")
    dataset = DATASET_OF_TASK[name]
    module = types.ModuleType(f"downstream.tasks.rnalig.{name}")
    module.DATASET = dataset
    module.TASK_YAML = TASK_YAML
    module.KIND = KIND
    module.PAIR = True
    module.SPLIT_TAGGED = True
    module.load_task_config = lambda path=TASK_YAML, *, data_root=None: load_task_config(
        path, data_root=data_root, dataset=dataset)
    module.processed_dir = processed_dir
    module.ProcessedSplit = ProcessedPairs
    return module
