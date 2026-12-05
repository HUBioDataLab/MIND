"""Verify that the training data a config selects is complete and matches an expected inventory.

The config is resolved the way training resolves it (chunk-directory prefix -> sibling
``<prefix>_chunk_*`` directories, filtered by ``chunk_range``, per domain and split). Counts come
from the chunk metadata sidecars; payloads are not loaded unless asked for. Every problem is one
``FINDING`` line and the exit status is non-zero when there is any.

    python -m data_loading.verify_data --config-yaml-path core/<config>.yaml --expected expected.yaml
    python -m data_loading.verify_data --config-yaml-path core/<config>.yaml --write-expected new.yaml

Checks per domain and split: the prefix resolves; no unfinished (``.partial``) or missing chunk
directory; metadata is self-consistent (sample counts, atom and edge totals, metadata ``split``);
the layout and schema are uniform; graph ids are unique and disjoint across train/val/test; a
builder record (manifest or plan file) closes its books, and the counts it reports equal the counts
recomputed from the chunk metadata. With ``--expected`` all counts, sizes and digests are compared
with the recorded inventory. ``--check-payload`` maps every chunk file and compares its graph count
with the metadata; ``--hash`` adds a SHA-256 of every chunk file.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Iterable, Optional

import yaml

from data_loading.chunk_names import is_staging_chunk_dir
from data_loading.data_root import data_root

FORMAT_VERSION = 1
SPLIT_NAMES = ("train", "val", "test")
NO_SPLIT = "all"
MAX_CHUNK_FINDINGS = 20
MANIFEST_BUILDERS = {
    "data_loading.build_coconut": "data_loading.build_coconut",
    "data_loading.build_unimol": "data_loading.build_unimol",
}
SPLIT_FIELDS = (
    "prefix", "chunk_range", "chunks_on_disk", "chunks", "graphs", "atoms", "edges", "pt_bytes",
    "failed_graphs", "max_graph_atoms", "graphs_above_limit", "layout", "dataset_type",
    "ids", "build_record", "metadata_sha256", "chunk_details",
)
OPTIONAL_SPLIT_FIELDS = ("payload_sha256",)
BUILD_FIELDS = ("record", "builder", "status", "parameters_sha256", "plan_sha256", "input_digests",
                "reported", "recomputed")
TOP_FIELDS = ("format_version", "data_config_sha256", "domains", "builds")
CHUNK_FIELDS = ("graphs", "atoms", "edges", "pt_bytes", "metadata_sha256")
SIZE_FIELDS = ("pt_bytes",)


@dataclass(frozen=True)
class Finding:
    code: str
    scope: str
    message: str

    def line(self) -> str:
        return f"FINDING [{self.code}] {self.scope}: {self.message}"


class Findings(list):
    """Findings in print order; ``hidden`` counts differences summarized by a "more" line."""

    hidden = 0

    def add(self, code: str, scope: str, message: str) -> None:
        self.append(Finding(code, scope, message))

    def total(self) -> int:
        return len(self) + self.hidden


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------

def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 23), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalized_json(value, root: str) -> str:
    text = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    return text.replace(root, "${MIND_DATA_ROOT}") if root else text


def config_digests(config_dict: dict) -> tuple[str, str]:
    """(whole-config digest, digest of the data selection); the data root is normalized away."""
    root = str(data_root())
    datasets = (config_dict.get("multi_domain") or {}).get("datasets") or {}
    enabled = {name: value for name, value in datasets.items() if (value or {}).get("enabled", False)}
    return (
        _sha256_bytes(_normalized_json(config_dict, root).encode()),
        _sha256_bytes(_normalized_json(enabled, root).encode()),
    )


def git_state() -> tuple[str, bool]:
    """(commit, dirty); ``unknown`` outside a git checkout."""
    repo = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False
    return commit, dirty


# ---------------------------------------------------------------------------
# Per-chunk summary (runs in worker processes)
# ---------------------------------------------------------------------------

def _layout_of(metadata: dict, schema_name: str) -> tuple[str, Optional[dict]]:
    schema = metadata.get(schema_name)
    if schema is not None:
        return f"{schema.get('layout')}_v{schema.get('version')}/{schema.get('domain')}", schema
    for key, value in metadata.items():
        if key.endswith("_build") and isinstance(value, dict) and value.get("layout"):
            return str(value["layout"]), None
    return "stored_edge", None


def _payload_graphs(pt_path: Path) -> int:
    import torch

    from data_loading.pt_schema import split_chunk_payload

    payload = torch.load(pt_path, weights_only=False, mmap=True)
    _, slices, _ = split_chunk_payload(payload, origin=str(pt_path))
    key = "z" if "z" in slices else next(iter(slices))
    return int(len(slices[key]) - 1)


def summarize_chunk(pt_file: str, *, hash_payload: bool, check_payload: bool,
                    oversize_limit: Optional[int]) -> dict:
    """Read one chunk's metadata sidecar; return its counts, digest, ids and local problems."""
    from data_loading.pt_schema import PT_SCHEMA_NAME, validate_edge_free_schema

    pt = Path(pt_file)
    name = pt.parent.parent.name
    out: dict = {"name": name, "pt": pt.name, "problems": [], "ids": [], "failure_ids": []}
    problems = out["problems"]
    try:
        out["pt_bytes"] = pt.stat().st_size
    except OSError as exc:
        problems.append(("chunk_unreadable", f"{pt}: {exc}"))
        return out
    sidecar = pt.parent / f"{pt.stem}_metadata.json"
    try:
        metadata = json.loads(sidecar.read_text())
    except (OSError, ValueError) as exc:
        problems.append(("metadata_unreadable", f"{sidecar.name}: {exc}"))
        return out
    required = ("chunk_file", "num_samples", "dataset_type", "total_atoms", "total_edges", "samples")
    missing = [key for key in required if key not in metadata]
    if missing:
        problems.append(("metadata_incomplete", f"{sidecar.name} lacks {missing}"))
        return out

    samples = metadata["samples"]
    atoms = sum(int(sample["num_atoms"]) for sample in samples)
    edges = sum(int(sample["num_edges"]) for sample in samples)
    if metadata["chunk_file"] != pt.name:
        problems.append(("metadata_mismatch", f"{name}: metadata names {metadata['chunk_file']!r}, file is {pt.name!r}"))
    if int(metadata["num_samples"]) != len(samples):
        problems.append(("metadata_mismatch", f"{name}: num_samples {metadata['num_samples']} != {len(samples)} sample rows"))
    if [int(sample["idx"]) for sample in samples] != list(range(len(samples))):
        problems.append(("metadata_mismatch", f"{name}: sample indices are not 0..{len(samples) - 1}"))
    if int(metadata["total_atoms"]) != atoms:
        problems.append(("metadata_mismatch", f"{name}: total_atoms {metadata['total_atoms']} != sum {atoms}"))
    if int(metadata["total_edges"]) != edges:
        problems.append(("metadata_mismatch", f"{name}: total_edges {metadata['total_edges']} != sum {edges}"))
    if "pt_bytes" in metadata and int(metadata["pt_bytes"]) != out["pt_bytes"]:
        problems.append(("size_mismatch", f"{name}: file has {out['pt_bytes']} bytes, metadata recorded {metadata['pt_bytes']}"))

    layout, schema = _layout_of(metadata, PT_SCHEMA_NAME)
    if schema is not None:
        try:
            validate_edge_free_schema(schema, origin=f"{name} metadata")
        except ValueError as exc:
            problems.append(("schema_invalid", str(exc)))
    failures = metadata.get("failures") or []
    planned = metadata.get("planned_ids", metadata.get("planned_records"))
    if planned is not None and int(planned) != len(samples) + len(failures):
        problems.append((
            "metadata_mismatch",
            f"{name}: built {len(samples)} + failed {len(failures)} != planned {planned}",
        ))

    digest = hashlib.sha256()
    digest.update(json.dumps(
        [metadata["chunk_file"], len(samples), metadata["dataset_type"], atoms, edges, layout],
        separators=(",", ":")).encode())
    ids = []
    for sample in samples:
        mol_id = sample.get("mol_id")
        if mol_id is not None:
            ids.append(str(mol_id))
        digest.update(f"\n{mol_id}\t{sample['num_atoms']}\t{sample['num_edges']}".encode())
    out.update(
        graphs=len(samples), atoms=atoms, edges=edges, metadata_sha256=digest.hexdigest(),
        layout=layout, dataset_type=str(metadata["dataset_type"]), declared_split=metadata.get("split"),
        failed=len(failures), planned=None if planned is None else int(planned),
        ids=ids if len(ids) == len(samples) else [],
        has_ids=len(ids) == len(samples) and bool(samples),
        failure_ids=[str(entry.get("id")) for entry in failures],
        split_group=((schema or {}).get("source") or {}).get("split_group"),
        above_limit=(None if oversize_limit is None
                     else sum(1 for sample in samples if int(sample["num_atoms"]) > oversize_limit)),
    )
    if check_payload:
        try:
            graphs = _payload_graphs(pt)
            if graphs != len(samples):
                problems.append(("payload_mismatch", f"{name}: file holds {graphs} graphs, metadata {len(samples)}"))
        except Exception as exc:  # any unreadable payload is a finding, not a crash
            problems.append(("payload_unreadable", f"{name}: {type(exc).__name__}: {exc}"))
    if hash_payload:
        out["payload_sha256"] = _sha256_file(pt)
    return out


# ---------------------------------------------------------------------------
# Resolution of the config's data inventory
# ---------------------------------------------------------------------------

@dataclass
class Target:
    domain: str
    split: str
    chunk_dir: str
    chunk_range: object
    max_graph_atoms: Optional[int]
    selected: list  # chunk directories the loader would read; None when resolution failed
    all_dirs: list  # every finished sibling directory of the prefix

    @property
    def prefix(self) -> str:
        return Path(self.chunk_dir).name

    @property
    def scope(self) -> str:
        return f"{self.domain}/{self.split}"


def _chunk_number(path: Path) -> Optional[int]:
    match = re.search(r"_chunk_(\d+)$", path.name)
    return int(match.group(1)) if match else None


def _siblings(chunk_dir: str) -> tuple[list, list]:
    base = Path(chunk_dir)
    found = sorted(base.parent.glob(f"{base.name}_chunk_*")) if base.parent.is_dir() else []
    return ([p for p in found if not is_staging_chunk_dir(p)],
            [p for p in found if is_staging_chunk_dir(p)])


def resolve_targets(config_dict: dict, findings: Findings) -> list[Target]:
    """Resolve every enabled domain and split to chunk directories with the training discovery code."""
    from core.train_pretrain import _discover_chunk_files

    multi_domain = config_dict.get("multi_domain") or {}
    if not multi_domain.get("enabled", False):
        raise ValueError("verify-data needs a multi_domain config (multi_domain.enabled: true)")
    targets: list[Target] = []
    unfinished: dict[str, list] = {}
    for domain, domain_config in multi_domain["datasets"].items():
        if not domain_config.get("enabled", False):
            continue
        limit = domain_config.get("max_graph_atoms")
        splits = domain_config.get("splits")
        if splits is not None:
            if domain_config.get("chunk_dir") or domain_config.get("chunk_range") is not None:
                findings.add("config_invalid", domain, "use either 'splits' or 'chunk_dir'/'chunk_range', not both")
                continue
            unknown = sorted(set(splits) - set(SPLIT_NAMES))
            if unknown or "train" not in splits:
                findings.add("config_invalid", domain, f"'splits' needs a train entry and only {SPLIT_NAMES}, got {sorted(splits)}")
                continue
            entries = [(split, splits[split]) for split in SPLIT_NAMES if splits.get(split) is not None]
        else:
            entries = [(NO_SPLIT, domain_config)]
        for split, entry in entries:
            chunk_dir = entry.get("chunk_dir") or ""
            target = Target(domain, split, chunk_dir, entry.get("chunk_range"),
                            None if limit is None else int(limit), None, [])
            targets.append(target)
            if not chunk_dir:
                findings.add("unresolved_prefix", target.scope, "chunk_dir is empty")
                continue
            captured = io.StringIO()
            try:
                with contextlib.redirect_stdout(captured):
                    pt_files = _discover_chunk_files(target.scope, chunk_dir, entry.get("chunk_range"))
            except (ValueError, FileNotFoundError, OSError) as exc:
                findings.add("incomplete_build", target.scope, f"{type(exc).__name__}: {exc}")
                continue
            if not pt_files:
                note = " ".join(captured.getvalue().split())
                findings.add("unresolved_prefix", target.scope, f"no chunk resolves for {chunk_dir!r}"
                             + (f" ({note})" if note else ""))
                continue
            target.selected = [Path(pt).parent.parent for pt in pt_files]
            finished, partial_dirs = _siblings(chunk_dir)
            target.all_dirs = finished or list(target.selected)
            unfinished[chunk_dir] = partial_dirs
    for chunk_dir, partial_dirs in unfinished.items():
        for path in partial_dirs:
            findings.add("incomplete_build", Path(chunk_dir).name, f"unfinished chunk directory {path.name}")
    for target in targets:
        numbers = sorted(n for n in map(_chunk_number, target.all_dirs) if n is not None)
        if numbers and numbers != list(range(len(numbers))) and len(numbers) == len(target.all_dirs):
            gaps = sorted(set(range(numbers[-1] + 1)) - set(numbers))
            findings.add("chunk_gap", target.scope,
                         f"{target.prefix}: chunk numbers are not contiguous from 0 (missing {gaps[:10]})")
    _check_range_overlap(targets, findings)
    return targets


def _check_range_overlap(targets: list, findings: Findings) -> None:
    owner: dict[tuple[str, str], str] = {}
    for target in targets:
        for chunk in target.selected or []:
            key = (target.domain, str(chunk))
            if key in owner and owner[key] != target.split:
                findings.add("split_overlap", target.domain,
                             f"{chunk.name} is read by both {owner[key]} and {target.split}")
            owner.setdefault(key, target.split)


# ---------------------------------------------------------------------------
# Builder records (manifest or plan file)
# ---------------------------------------------------------------------------

def build_base(target: Target) -> tuple[Path, str]:
    """(parent, destination prefix name) of the build behind a split prefix."""
    name = target.prefix
    if target.split != NO_SPLIT and name.endswith(f"_{target.split}"):
        name = name[: -len(target.split) - 1]
    return Path(target.chunk_dir).parent, name


def _digest_leaves(value, path: str = "") -> list:
    leaves = []
    if isinstance(value, dict):
        for key, item in sorted(value.items()):
            leaves += _digest_leaves(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            leaves += _digest_leaves(item, f"{path}[{index}]")
    elif value is not None and any(tag in path.rsplit(".", 1)[-1] for tag in ("sha256", "digest")):
        leaves.append([path, str(value)])
    return leaves


def _load_plan(plan_path: Path) -> dict:
    import csv

    planned: dict[tuple[str, int], list] = {}
    with open(plan_path, newline="") as handle:
        for row in csv.DictReader(handle):
            planned.setdefault((row["split"], int(row["chunk"])), []).append(row["id"])
    return planned


def check_builder_record(group: list, summaries: dict, findings: Findings) -> Optional[dict]:
    """Close the books of one build (all splits sharing a destination prefix); return its inventory."""
    parent, base = build_base(group[0])
    dest = parent / base
    manifest_path = Path(f"{dest}_build_manifest.json")
    plan_path = Path(f"{dest}_plan.csv")
    splits = {t.split: t for t in group}
    recomputed = {}
    for split, target in splits.items():
        rows = [summaries[str(d)] for d in target.all_dirs if str(d) in summaries]
        recomputed[split] = {
            "chunks": len(rows), "built": sum(r.get("graphs", 0) for r in rows),
            "failed": sum(r.get("failed", 0) for r in rows),
        }
        recomputed[split]["planned"] = recomputed[split]["built"] + recomputed[split]["failed"]
    if manifest_path.exists():
        return _check_manifest(dest, manifest_path, recomputed, findings)
    if plan_path.exists():
        return _check_plan(base, plan_path, splits, summaries, recomputed, findings)
    return None


def _check_manifest(dest: Path, manifest_path: Path, recomputed: dict, findings: Findings) -> dict:
    scope = dest.name
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as exc:
        findings.add("incomplete_build", scope, f"{manifest_path.name} is unreadable: {exc}")
        return {"record": "manifest", "builder": None, "status": "unreadable"}
    status = manifest.get("status")
    if status != "complete":
        findings.add("incomplete_build", scope, f"{manifest_path.name} has status {status!r}, not 'complete'")
    builder = manifest.get("builder")
    verifier = MANIFEST_BUILDERS.get(builder)
    if verifier is None:
        findings.add("incomplete_build", scope, f"manifest names an unknown builder {builder!r}")
    else:
        import importlib

        module = importlib.import_module(verifier)
        try:
            module.verify_build(dest)
        except Exception as exc:  # the builder's own completeness check raises on any gap
            lines = str(exc).splitlines()
            findings.add("incomplete_build", scope, f"builder completeness check failed: {lines[0]}"
                         + (f" (+{len(lines) - 1} more lines)" if len(lines) > 1 else ""))
    build = manifest.get("build") or {}
    reported_splits = build.get("per_split") or {}
    reported = {}
    for split, counts in recomputed.items():
        entry = reported_splits.get(split)
        if entry is None:
            findings.add("incomplete_build", scope, f"manifest has no counts for split {split}")
            continue
        reported[split] = {
            "chunks": int(entry["chunks_built"]), "built": int(entry["built"]),
            "failed": int(entry["failed"]), "planned": int(entry["planned_records"]),
        }
        for key in ("chunks", "built", "failed", "planned"):
            if reported[split][key] != counts[key]:
                findings.add("count_disagreement", f"{scope}/{split}",
                             f"manifest reports {key}={reported[split][key]}, chunk metadata gives {counts[key]}")
    reported["totals"] = {
        key: build.get(key) for key in ("raw_records", "rejected", "failed", "built", "kept_records", "chunks_built")
        if build.get(key) is not None
    }
    if set(recomputed) == set(SPLIT_NAMES):
        for manifest_key, key in (("built", "built"), ("failed", "failed")):
            total = sum(recomputed[s][key] for s in SPLIT_NAMES)
            if reported["totals"].get(manifest_key) not in (None, total):
                findings.add("count_disagreement", scope,
                             f"manifest total {manifest_key}={reported['totals'][manifest_key]}, chunk metadata gives {total}")
    return {
        "record": "manifest", "builder": builder, "status": status,
        "parameters_sha256": _sha256_bytes(json.dumps(manifest.get("parameters"), sort_keys=True).encode()),
        "plan_sha256": manifest.get("plan_sha256"),
        "input_digests": _digest_leaves(manifest.get("inputs")),
        "reported": reported, "recomputed": recomputed,
    }


def _check_plan(base: str, plan_path: Path, splits: dict, summaries: dict, recomputed: dict,
                findings: Findings) -> dict:
    scope = base
    try:
        planned = _load_plan(plan_path)
    except (OSError, KeyError, ValueError) as exc:
        findings.add("incomplete_build", scope, f"{plan_path.name} is unreadable: {exc}")
        return {"record": "plan", "status": "unreadable"}
    reported = {}
    for split, target in splits.items():
        keys = sorted(key for key in planned if key[0] == split)
        reported[split] = {"chunks": len(keys), "planned": sum(len(planned[key]) for key in keys)}
        by_number = {_chunk_number(d): summaries.get(str(d)) for d in target.all_dirs}
        for number in sorted({key[1] for key in keys} | {n for n in by_number if n is not None}):
            summary = by_number.get(number)
            members = planned.get((split, number))
            chunk_scope = f"{scope}/{split}/chunk_{number:03d}"
            if members is None:
                findings.add("incomplete_build", chunk_scope, "chunk exists but is not in the plan")
            elif summary is None:
                findings.add("incomplete_build", chunk_scope, f"planned chunk ({len(members)} ids) is missing")
            elif "graphs" in summary:
                got = set(summary["ids"]) | set(summary["failure_ids"])
                if got != set(members) or len(summary["ids"]) + len(summary["failure_ids"]) != len(members):
                    findings.add("count_disagreement", chunk_scope,
                                 f"plan lists {len(members)} ids, built {summary['graphs']} + failed {summary['failed']}")
        for key in ("chunks", "planned"):
            if reported[split][key] != recomputed[split][key]:
                findings.add("count_disagreement", f"{scope}/{split}",
                             f"plan gives {key}={reported[split][key]}, chunk metadata gives {recomputed[split][key]}")
    return {
        "record": "plan", "builder": None, "status": "complete",
        "plan_sha256": _sha256_file(plan_path), "reported": reported, "recomputed": recomputed,
    }


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------

def collect(config_dict: dict, *, workers: int = 4, hash_payload: bool = False,
            check_payload: bool = False, findings: Optional[Findings] = None) -> dict:
    """Resolve the config and read the metadata of every chunk it needs; return the actual inventory."""
    findings = Findings() if findings is None else findings
    targets = resolve_targets(config_dict, findings)
    limits: dict[str, Optional[int]] = {}
    for target in targets:
        for chunk in (*target.all_dirs, *(target.selected or [])):
            limits.setdefault(str(chunk), target.max_graph_atoms)
    summaries = _summarize_all(limits, workers, hash_payload, check_payload, findings)

    domains: dict = {}
    for target in targets:
        domains.setdefault(target.domain, {})[target.split] = (
            None if target.selected is None else _split_inventory(target, summaries, findings)
        )
    _check_ids(targets, summaries, findings)

    groups: dict[tuple, list] = {}
    for target in targets:
        if target.selected is not None:
            groups.setdefault(build_base(target), []).append(target)
    builds = {}
    for (parent, base), group in groups.items():
        record = check_builder_record(group, summaries, findings)
        for target in group:
            domains[target.domain][target.split]["build_record"] = "none" if record is None else record["record"]
        if record is not None:
            builds[base] = record
    for domain_splits in domains.values():
        for split in list(domain_splits):
            if domain_splits[split] is None:
                del domain_splits[split]
    return {
        "format_version": FORMAT_VERSION,
        "data_config_sha256": config_digests(config_dict)[1],
        "domains": domains, "builds": builds,
    }


def _summarize_all(limits: dict, workers: int, hash_payload: bool,
                   check_payload: bool, findings: Findings) -> dict:
    paths = []
    for chunk in sorted(limits):
        pts = [p for p in (Path(chunk) / "processed").glob("*.pt")
               if "pre_filter" not in p.name and "pre_transform" not in p.name]
        if not pts:
            findings.add("incomplete_build", Path(chunk).name, "no processed data file")
            continue
        paths.append((chunk, str(pts[0])))
    summaries: dict = {}
    if not paths:
        return summaries
    worker = [partial(summarize_chunk, hash_payload=hash_payload, check_payload=check_payload,
                      oversize_limit=limits.get(chunk)) for chunk, _ in paths]
    if workers > 1 and len(paths) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fn, pt) for fn, (_, pt) in zip(worker, paths)]
            results = [future.result() for future in futures]
    else:
        results = [fn(pt) for fn, (_, pt) in zip(worker, paths)]
    for (chunk, _), result in zip(paths, results):
        summaries[chunk] = result
        for code, message in result["problems"]:
            findings.add(code, result["name"], message)
    return summaries


def _split_inventory(target: Target, summaries: dict, findings: Findings) -> dict:
    rows = [summaries[str(d)] for d in target.selected if str(d) in summaries]
    good = [r for r in rows if "graphs" in r]
    layouts = sorted({r["layout"] for r in good})
    types = sorted({r["dataset_type"] for r in good})
    if len(layouts) > 1:
        findings.add("schema_mismatch", target.scope, f"mixed chunk layouts {layouts}")
    if len(types) > 1:
        findings.add("schema_mismatch", target.scope, f"mixed dataset types {types}")
    if target.split != NO_SPLIT:
        for row in good:
            if row["declared_split"] is not None and row["declared_split"] != target.split:
                findings.add("split_overlap", target.scope,
                             f"{row['name']} declares split {row['declared_split']!r}, config assigns {target.split!r}")
    if len(rows) != len(target.selected):
        findings.add("incomplete_build", target.scope,
                     f"{len(target.selected) - len(rows)} selected chunk(s) have no readable data file")
    chunk_details = {}
    for row in good:
        chunk_details[row["name"]] = {key: row[key] for key in CHUNK_FIELDS}
        if "payload_sha256" in row:
            chunk_details[row["name"]]["payload_sha256"] = row["payload_sha256"]
    entry = {
        "prefix": target.prefix, "chunk_range": target.chunk_range,
        "chunks_on_disk": len(target.all_dirs), "chunks": len(good),
        "graphs": sum(r["graphs"] for r in good), "atoms": sum(r["atoms"] for r in good),
        "edges": sum(r["edges"] for r in good), "pt_bytes": sum(r["pt_bytes"] for r in good),
        "failed_graphs": sum(r["failed"] for r in good),
        "max_graph_atoms": target.max_graph_atoms,
        "graphs_above_limit": None if target.max_graph_atoms is None else sum(r["above_limit"] for r in good),
        "layout": layouts[0] if len(layouts) == 1 else layouts,
        "dataset_type": types[0] if len(types) == 1 else types,
        "ids": "unique" if good and all(r["has_ids"] for r in good) else "unavailable",
        "build_record": "none",
        "metadata_sha256": _sha256_bytes("\n".join(f"{r['name']} {r['metadata_sha256']}" for r in good).encode()),
        "chunk_details": chunk_details,
    }
    if good and all("payload_sha256" in r for r in good):
        entry["payload_sha256"] = _sha256_bytes("\n".join(f"{r['name']} {r['payload_sha256']}" for r in good).encode())
    return entry


def _check_ids(targets: list, summaries: dict, findings: Findings) -> None:
    """Graph ids are unique inside a split and disjoint across splits of one domain."""
    by_domain: dict[str, list] = {}
    for target in targets:
        if target.selected is not None and target.split != NO_SPLIT:
            by_domain.setdefault(target.domain, []).append(target)
    for domain, group in by_domain.items():
        seen: dict[str, set] = {}
        groups_seen: dict[str, set] = {}
        for target in group:
            ids = seen.setdefault(target.split, set())
            keys = groups_seen.setdefault(target.split, set())
            for chunk in target.selected:
                row = summaries.get(str(chunk))
                if not row or "graphs" not in row or not row["has_ids"]:
                    continue
                before = len(ids)
                ids.update(row["ids"])
                if len(ids) - before != len(row["ids"]):
                    findings.add("duplicate_ids", target.scope,
                                 f"{row['name']}: {len(row['ids']) - (len(ids) - before)} graph id(s) already seen in this split")
                if row.get("split_group") == "pdb-entry":
                    keys.update(i.rsplit("_", 1)[0] for i in row["ids"])
        names = sorted(seen)
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                small, large = sorted((seen[first], seen[second]), key=len)
                shared = [x for x in small if x in large]
                if shared:
                    findings.add("split_overlap", domain,
                                 f"{len(shared)} graph id(s) in both {first} and {second} (first: {shared[0]})")
                shared_groups = groups_seen[first] & groups_seen[second]
                if shared_groups:
                    findings.add("split_overlap", domain,
                                 f"{len(shared_groups)} split group(s) in both {first} and {second} "
                                 f"(first: {sorted(shared_groups)[0]})")


# ---------------------------------------------------------------------------
# Expected spec
# ---------------------------------------------------------------------------

def load_expected(path: Path) -> dict:
    try:
        expected = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot read expected spec {path}: {exc}") from exc
    if not isinstance(expected, dict):
        raise ValueError(f"{path}: expected spec must be a mapping")
    if expected.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: format_version {expected.get('format_version')!r} is not {FORMAT_VERSION}")
    unknown = sorted(set(expected) - set(TOP_FIELDS))
    if unknown:
        raise ValueError(f"{path}: unknown top-level keys {unknown}")
    for key in ("data_config_sha256", "domains"):
        if key not in expected:
            raise ValueError(f"{path}: missing {key}")
    for domain, splits in expected["domains"].items():
        for split, entry in (splits or {}).items():
            bad = sorted(set(entry) - set(SPLIT_FIELDS) - set(OPTIONAL_SPLIT_FIELDS))
            missing = sorted(set(SPLIT_FIELDS) - set(entry))
            if bad or missing:
                raise ValueError(f"{path}: {domain}/{split} has unknown keys {bad} / missing keys {missing}")
    for base, entry in (expected.get("builds") or {}).items():
        bad = sorted(set(entry) - set(BUILD_FIELDS))
        if bad:
            raise ValueError(f"{path}: build {base} has unknown keys {bad}")
    return expected


def _diff(scope: str, field: str, want, got, findings: Findings, code: str = "mismatch") -> None:
    if want != got:
        findings.add(code, scope, f"{field}: expected {want!r}, found {got!r}")


def compare(actual: dict, expected: dict, findings: Findings, *, ignore_sizes: bool = False,
            hashed: bool = False) -> None:
    _diff("config", "data_config_sha256", expected["data_config_sha256"], actual["data_config_sha256"],
          findings, "config_mismatch")
    for domain in sorted(set(expected["domains"]) | set(actual["domains"])):
        want_splits, got_splits = expected["domains"].get(domain), actual["domains"].get(domain)
        if want_splits is None:
            findings.add("config_mismatch", domain, "domain is selected by the config but not in the expected spec")
            continue
        if got_splits is None:
            findings.add("config_mismatch", domain, "domain is in the expected spec but not selected (or unresolved) here")
            continue
        for split in sorted(set(want_splits) | set(got_splits)):
            scope = f"{domain}/{split}"
            if split not in got_splits:
                findings.add("config_mismatch", scope, "split is in the expected spec but not resolved here")
            elif split not in want_splits:
                findings.add("config_mismatch", scope, "split is resolved here but not in the expected spec")
            else:
                _compare_split(scope, want_splits[split], got_splits[split], findings, ignore_sizes, hashed)
    for base in sorted(set(expected.get("builds") or {}) | set(actual["builds"])):
        want, got = (expected.get("builds") or {}).get(base), actual["builds"].get(base)
        if want is None or got is None:
            findings.add("mismatch", base, "builder record is " + ("missing here" if got is None else "not in the expected spec"))
            continue
        for field in BUILD_FIELDS:
            if field in want or field in got:
                _diff(base, field, want.get(field), got.get(field), findings)


def _compare_split(scope, want, got, findings, ignore_sizes, hashed) -> None:
    for field in SPLIT_FIELDS:
        if field == "chunk_details" or (ignore_sizes and field in SIZE_FIELDS):
            continue
        _diff(scope, field, want[field], got[field], findings)
    if "payload_sha256" in want and hashed:
        _diff(scope, "payload_sha256", want["payload_sha256"], got.get("payload_sha256"), findings)
    elif hashed:
        findings.add("mismatch", scope, "payload hashes were computed but the expected spec records none")
    want_chunks, got_chunks = want["chunk_details"], got["chunk_details"]
    problems = []
    for name in sorted(set(want_chunks) | set(got_chunks)):
        if name not in got_chunks:
            problems.append(("chunk_missing", name, "chunk is in the expected spec but not read here"))
        elif name not in want_chunks:
            problems.append(("chunk_unexpected", name, "chunk is read here but not in the expected spec"))
        else:
            for field in (*CHUNK_FIELDS, *(("payload_sha256",) if hashed and "payload_sha256" in want_chunks[name] else ())):
                if ignore_sizes and field in SIZE_FIELDS:
                    continue
                if want_chunks[name].get(field) != got_chunks[name].get(field):
                    problems.append(("chunk_mismatch", name,
                                     f"{field}: expected {want_chunks[name].get(field)!r}, found {got_chunks[name].get(field)!r}"))
    for code, name, message in problems[:MAX_CHUNK_FINDINGS]:
        findings.add(code, f"{scope}/{name}", message)
    if len(problems) > MAX_CHUNK_FINDINGS:
        unlisted = len(problems) - MAX_CHUNK_FINDINGS
        findings.add("chunk_mismatch", scope, f"{unlisted} more chunk-level differences not listed")
        findings.hidden += unlisted - 1


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _write_new(path: Path, text: str, forbidden: Iterable[Path]) -> None:
    path = Path(path).resolve()
    roots = [Path(p).resolve() for p in forbidden] + [data_root().resolve()]
    for root in roots:
        if path == root or root in path.parents:
            raise ValueError(f"refusing to write {path} inside the data directory {root}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x") as handle:
            handle.write(text)
    except FileExistsError:
        raise ValueError(f"refusing to overwrite {path}; give a new path") from None


def totals(actual: dict) -> dict:
    splits = [entry for domain in actual["domains"].values() for entry in domain.values()]
    return {
        "domains": len(actual["domains"]), "splits": len(splits),
        "chunks": sum(e["chunks"] for e in splits), "graphs": sum(e["graphs"] for e in splits),
        "atoms": sum(e["atoms"] for e in splits), "pt_bytes": sum(e["pt_bytes"] for e in splits),
    }


def inventory_lines(actual: dict) -> list[str]:
    lines = []
    for domain, splits in actual["domains"].items():
        for split, e in splits.items():
            lines.append(
                f"INVENTORY: {domain}/{split} chunks={e['chunks']}/{e['chunks_on_disk']} graphs={e['graphs']} "
                f"atoms={e['atoms']} edges={e['edges']} pt_bytes={e['pt_bytes']} failed={e['failed_graphs']} "
                f"above_limit={e['graphs_above_limit']} layout={e['layout']} ids={e['ids']} record={e['build_record']}"
            )
    return lines


def summary_line(*, mode: str, config: str, seed, epochs: tuple, config_sha: str, commit: str, dirty: bool,
                 expected: Optional[str], payload: str, total: dict, findings: int) -> str:
    return (
        f"VERIFY_SUMMARY: mode={mode} config={config} seed={seed} epochs={epochs[0]}..{epochs[1]} "
        f"config_sha256={config_sha[:16]} commit={commit[:12]}{'+dirty' if dirty else ''} "
        f"expected={expected or '-'} chunks={total['chunks']} graphs={total['graphs']} payload={payload} "
        f"findings={findings} status={'OK' if findings == 0 else 'FAIL'}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config-yaml-path", required=True)
    parser.add_argument("--expected", type=Path, help="expected inventory to check against")
    parser.add_argument("--write-expected", type=Path, help="record this machine's inventory to a new YAML")
    parser.add_argument("--report", type=Path, help="write the result as JSON to a new path")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None,
                        help="checked epoch range is [0, EPOCHS); default max_epochs of the config")
    parser.add_argument("--workers", type=int, default=4, help="processes reading chunk metadata")
    parser.add_argument("--hash", action="store_true", help="SHA-256 of every chunk file (reads all payload bytes)")
    parser.add_argument("--check-payload", action="store_true",
                        help="map every chunk file and compare its graph count with the metadata")
    parser.add_argument("--ignore-sizes", action="store_true", help="do not compare byte sizes with the expected spec")
    return parser


def run(args: argparse.Namespace) -> int:
    from core.pretraining_config import check_yaml_keys, load_config_yaml

    if bool(args.expected) == bool(args.write_expected):
        raise ValueError("give exactly one of --expected and --write-expected")
    config_dict = load_config_yaml(args.config_yaml_path)
    check_yaml_keys(config_dict, args.config_yaml_path)
    if args.seed is not None:
        config_dict["seed"] = args.seed
    expected = load_expected(args.expected) if args.expected else None
    for output in (args.write_expected, args.report):
        if output is not None and Path(output).exists():
            raise ValueError(f"refusing to overwrite {output}; give a new path")

    findings = Findings()
    actual = collect(config_dict, workers=args.workers, hash_payload=args.hash,
                     check_payload=args.check_payload, findings=findings)
    if expected is not None:
        compare(actual, expected, findings, ignore_sizes=args.ignore_sizes, hashed=args.hash)

    config_sha, _ = config_digests(config_dict)
    commit, dirty = git_state()
    total = totals(actual)
    epochs = (0, args.epochs if args.epochs is not None else int(config_dict.get("max_epochs", 0)))
    payload = "hashed" if args.hash else ("counted" if args.check_payload else "unchecked")
    mode = "check" if expected is not None else "write-expected"
    for line in inventory_lines(actual):
        print(line)
    for finding in findings:
        print(finding.line())
    summary = summary_line(
        mode=mode, config=Path(args.config_yaml_path).name, seed=config_dict.get("seed"), epochs=epochs,
        config_sha=config_sha, commit=commit, dirty=dirty,
        expected=args.expected.name if args.expected else None,
        payload=payload, total=total, findings=findings.total(),
    )
    print(summary)

    data_parents = [Path(split_config["chunk_dir"]).parent
                    for domain in (config_dict["multi_domain"]["datasets"]).values()
                    for split_config in ((domain.get("splits") or {}).values() or [domain])
                    if split_config and split_config.get("chunk_dir")]
    if args.report is not None:
        report = {
            "summary": summary, "status": "OK" if not findings else "FAIL", "mode": mode,
            "config": str(args.config_yaml_path), "config_sha256": config_sha,
            "data_config_sha256": actual["data_config_sha256"], "seed": config_dict.get("seed"),
            "epoch_range": list(epochs), "commit": commit, "dirty": dirty,
            "expected": None if args.expected is None else str(args.expected),
            "expected_sha256": None if args.expected is None else _sha256_file(args.expected),
            "payload_check": payload, "totals": total,
            "findings": [finding.__dict__ for finding in findings], "inventory": actual,
        }
        _write_new(args.report, json.dumps(report, indent=1, sort_keys=True) + "\n", data_parents)
    if args.write_expected is not None:
        if findings:
            print(f"not writing {args.write_expected}: the inventory has findings", file=sys.stderr)
        else:
            _write_new(args.write_expected, yaml.safe_dump(actual, sort_keys=False, width=200), data_parents)
    if findings:
        print(f"FAIL: {findings.total()} finding(s)", file=sys.stderr)
        return 1
    return 0


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
