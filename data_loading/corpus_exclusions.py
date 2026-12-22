"""Corpus exclusion manifest: graph ids that must never reach train, val or test.

The manifest is applied at load time (``LazyUniversalDataset``); no chunk file is rewritten.

File format (JSON, schema ``mind_corpus_exclusions_v1``)::

    {
      "schema": "mind_corpus_exclusions_v1",
      "domains": {
        "protein": {"mol_ids": ["<id>", ...]},
        "rna":     {"mol_ids": ["<id>", ...]},
        "coconut": {"mol_ids": ["<id>", ...]},
        "unimol":  {"mol_ids": ["unimol_<record>", ...]}
      },
      "counts":  {...},
      "sources": {...}
    }

Domain keys are the chunk-metadata ``dataset_type`` names the multi-domain loader uses
(config key ``pdb`` is ``protein``, ``metabolite`` is ``coconut``). A ``mol_id`` is the exact
string stored in the chunk metadata ``samples[].mol_id``. ``counts`` is informational and not
validated. ``sources.chunk_metadata[<domain>]`` records the identity of the chunk metadata the ids were
verified against (number of metadata files and a SHA-256 over their names and bytes); the loader
recomputes it for every domain it loads and refuses a manifest whose recorded identity differs from the
data it opens (``verify_manifest_identity``). A UniMol manifest also records the build manifest and plan
hashes (``sources.unimol.build``), which are checked the same way.

UniMol ids can only be matched in chunks whose metadata stores one ``mol_id`` per graph (the
chunks of ``data_loading.build_unimol``). Chunks built without per-graph ids cannot be matched:
applying a manifest that names ``unimol`` to them is refused by the dataset, never ignored. A
manifest without a ``unimol`` section does not touch UniMol chunks of either kind.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

from data_loading.chunk_names import is_staging_chunk_dir

CORPUS_EXCLUSION_SCHEMA = "mind_corpus_exclusions_v1"
# Metadata dataset types whose chunk metadata stores one ``mol_id`` per graph.
EXCLUSION_DOMAINS = ("protein", "rna", "coconut", "unimol")


def validate_excluded_ids(domain: str, ids: Iterable, origin: str) -> frozenset:
    """Check one domain's id collection and return it as a frozenset of non-empty strings."""
    if not isinstance(domain, str) or domain not in EXCLUSION_DOMAINS:
        raise ValueError(
            f"{origin}: unknown exclusion domain {domain!r}; expected one of {list(EXCLUSION_DOMAINS)}"
        )
    if isinstance(ids, (str, bytes)) or not isinstance(ids, Iterable):
        raise TypeError(f"{origin}: domain {domain!r} ids must be a list of strings, got {type(ids).__name__}")
    items = list(ids)
    if not items:
        raise ValueError(f"{origin}: domain {domain!r} lists no ids; drop the domain instead of listing an empty set")
    for item in items:
        if not isinstance(item, str) or not item:
            raise ValueError(f"{origin}: domain {domain!r} ids must be non-empty strings, got {item!r}")
    unique = frozenset(items)
    if len(unique) != len(items):
        seen, duplicated = set(), set()
        for item in items:
            (duplicated if item in seen else seen).add(item)
        raise ValueError(
            f"{origin}: domain {domain!r} lists {len(items) - len(unique)} duplicate id(s), "
            f"first: {sorted(duplicated)[:5]}"
        )
    return unique


@dataclass(frozen=True)
class CorpusExclusions:
    """A validated manifest: its path, the sha256 of its bytes and the ids per domain."""

    path: str
    sha256: str
    mol_ids: Dict[str, frozenset]
    sources: Any = field(default=None, compare=False)
    # filled by ``verify_manifest_identity``: domain -> the identity that was recomputed from the opened data
    verified_identity: Dict[str, dict] = field(default_factory=dict, compare=False)

    def requested_counts(self) -> Dict[str, int]:
        return {domain: len(ids) for domain, ids in sorted(self.mol_ids.items())}


def load_corpus_exclusions(path) -> CorpusExclusions:
    """Read and validate a ``mind_corpus_exclusions_v1`` manifest; every problem raises."""
    manifest_path = Path(path).expanduser()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"corpus exclusion manifest does not exist or is not a file: {manifest_path}")
    raw = manifest_path.read_bytes()
    origin = f"corpus exclusion manifest {manifest_path}"
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"{origin}: not valid UTF-8 JSON: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"{origin}: top level must be a JSON object")
    schema = manifest.get("schema")
    if schema != CORPUS_EXCLUSION_SCHEMA:
        raise ValueError(f"{origin}: schema must be {CORPUS_EXCLUSION_SCHEMA!r}, got {schema!r}")
    domains = manifest.get("domains")
    if not isinstance(domains, dict) or not domains:
        raise ValueError(f"{origin}: 'domains' must be a non-empty object")
    mol_ids = {}
    for domain, entry in domains.items():
        if not isinstance(entry, dict) or "mol_ids" not in entry:
            raise ValueError(f"{origin}: domain {domain!r} must be an object with a 'mol_ids' list")
        mol_ids[domain] = validate_excluded_ids(domain, entry["mol_ids"], origin)
    return CorpusExclusions(
        path=str(manifest_path.resolve()),
        sha256=hashlib.sha256(raw).hexdigest(),
        mol_ids=mol_ids,
        sources=manifest.get("sources"),
    )


def corpus_exclusions_from_config_value(value: Optional[str]) -> Optional[CorpusExclusions]:
    """``multi_domain.corpus_exclusions`` (null or a manifest path) -> manifest or ``None``."""
    if value is None:
        return None
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"multi_domain.corpus_exclusions must be null or a manifest path, got {value!r}")
    return load_corpus_exclusions(value)


# --------------------------------------------------------------------------- audited manifest pin

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
REFERENCE_TABLE_OF_DOMAIN = {"coconut": "coconut_downstream_molecules", "unimol": "unimol_downstream_molecules"}


def check_recorded_reference_scope(manifest: CorpusExclusions, expected_tasks) -> None:
    """Refuse a manifest whose recorded downstream reference scope is not the current task registry's.

    ``sources.downstream_reference_scope[<table>]`` maps each covered task to its validation and test row counts
    (written by ``data_loading.build_corpus_exclusion_manifest``). For every molecule domain the manifest lists
    (COCONUT, UniMol) the recorded scope must exist and name exactly the tasks of ``expected_tasks`` (the active
    downstream tasks with a molecule side) with at least one validation and one test row each. A manifest made before
    the scope was recorded, or for another set of tasks, is refused. This compares the recorded claim with the
    registry; it does not recompute the reference rows.
    """
    sources = manifest.sources if isinstance(manifest.sources, dict) else {}
    recorded = sources.get("downstream_reference_scope")
    origin = f"corpus exclusion manifest {manifest.path}"
    if not isinstance(recorded, dict) or not recorded:
        raise ValueError(
            f"{origin} records no sources.downstream_reference_scope, so it cannot be tied to the current downstream "
            f"tasks (it was made before the scope was recorded); regenerate it with "
            f"data_loading.build_corpus_exclusion_manifest")
    expected = set(expected_tasks)
    for domain in sorted(set(manifest.mol_ids) & set(REFERENCE_TABLE_OF_DOMAIN)):
        table = REFERENCE_TABLE_OF_DOMAIN[domain]
        scope = recorded.get(table)
        if not isinstance(scope, dict) or not scope:
            raise ValueError(f"{origin} lists domain {domain!r} but records no downstream reference scope "
                             f"for it (sources.downstream_reference_scope.{table})")
        if set(scope) != expected:
            raise ValueError(
                f"{origin}: the recorded scope {table} differs from the active downstream tasks with molecules; "
                f"missing {sorted(expected - set(scope))[:8]}, unknown {sorted(set(scope) - expected)[:8]}")
        for task, per_split in sorted(scope.items()):
            if not isinstance(per_split, dict) or not all(
                    isinstance(per_split.get(split), int) and per_split[split] > 0 for split in ("val", "test")):
                raise ValueError(f"{origin}: the recorded scope {table} has no validation and test rows for {task!r}")


def require_audited_manifest(path, expected_sha256: str, expected_tasks=None) -> CorpusExclusions:
    """Load the manifest of a clean control run and require the pinned content and a current reference scope.

    ``expected_sha256`` is the SHA-256 of the one manifest that was audited against the current downstream reference
    table; it is supplied by the caller (command line or ``make`` variable), never stored in code. Any other manifest,
    including one made for the same build from an older reference table, is refused. ``expected_tasks`` defaults to
    the active downstream tasks with a molecule side of the manifest generator.
    """
    if not isinstance(expected_sha256, str) or not _SHA256_HEX.fullmatch(expected_sha256.strip().lower()):
        raise ValueError(f"the pinned manifest digest must be 64 hexadecimal characters, got {expected_sha256!r}")
    manifest = load_corpus_exclusions(path)
    pinned = expected_sha256.strip().lower()
    if manifest.sha256 != pinned:
        raise ValueError(
            f"corpus exclusion manifest {manifest.path} has SHA-256 {manifest.sha256}, but this run pins {pinned}; "
            f"use the audited manifest or pin the digest of the manifest that was audited")
    if expected_tasks is None:
        from data_loading.build_corpus_exclusion_manifest import expected_reference_tasks
        expected_tasks = expected_reference_tasks()
    check_recorded_reference_scope(manifest, expected_tasks)
    return manifest


def enforce_manifest_pin(manifest_path: Optional[str], expected_sha256: Optional[str]) -> None:
    """Run preparation of a clean control: a no-op without a pin, otherwise the pinned and scope-checked load.

    A pin needs a manifest to apply to; ``manifest_path`` is the ``--corpus-exclusions`` value or the
    ``multi_domain.corpus_exclusions`` of the config.
    """
    if expected_sha256 is None:
        return
    if manifest_path is None:
        raise ValueError("--corpus-exclusions-sha256 needs a corpus exclusion manifest (--corpus-exclusions or "
                         "multi_domain.corpus_exclusions); a pin cannot apply to a run without one")
    require_audited_manifest(manifest_path, expected_sha256)


# --------------------------------------------------------------------------- build identity

IDENTITY_SPLITS = ("train", "val", "test")
_CHUNK_DIR_NAME = re.compile(r"_chunk_(\d+)$")


def metadata_digest_line(chunk_dir_name: str, file_name: str, raw: bytes) -> bytes:
    """One line of the chunk-metadata digest; the manifest generator and the loader share this format."""
    return f"{chunk_dir_name}/{file_name} {hashlib.sha256(raw).hexdigest()} {len(raw)}\n".encode()


def chunk_metadata_identity(split_chunk_dirs: Mapping[str, str]) -> dict:
    """Identity of the chunk metadata of one domain: ``{"metadata_files": n, "metadata_digest_sha256": hex}``.

    ``split_chunk_dirs`` maps each of train, val and test to the configured ``chunk_dir`` of that split; its
    finished chunk directories are ``<chunk_dir>_chunk_*``. The digest covers, split by split and chunk
    directory by chunk directory in name order, the directory name, the metadata file name, the SHA-256 and
    the size of the single ``processed/*_metadata.json``. It does not depend on the absolute location.
    """
    if sorted(split_chunk_dirs) != sorted(IDENTITY_SPLITS):
        raise ValueError(f"chunk metadata identity needs the splits {list(IDENTITY_SPLITS)}, got {sorted(split_chunk_dirs)}")
    digest = hashlib.sha256()
    files = 0
    for split in IDENTITY_SPLITS:
        base = Path(split_chunk_dirs[split])
        found = [path for path in sorted(base.parent.glob(f"{base.name}_chunk_*")) if not is_staging_chunk_dir(path)]
        for path in found:
            if not path.is_dir() or _CHUNK_DIR_NAME.search(path.name) is None:
                raise ValueError(f"unexpected entry among the chunks of {base}: {path}")
        if not found:
            raise ValueError(f"no chunk directories found for {base}_chunk_*")
        for chunk_dir in found:
            metadata_files = sorted((chunk_dir / "processed").glob("*_metadata.json"))
            if len(metadata_files) != 1:
                raise ValueError(
                    f"{chunk_dir}: expected exactly one processed/*_metadata.json, found {len(metadata_files)}"
                )
            digest.update(metadata_digest_line(chunk_dir.name, metadata_files[0].name, metadata_files[0].read_bytes()))
            files += 1
    return {"metadata_files": files, "metadata_digest_sha256": digest.hexdigest()}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_manifest_identity(
    manifest: CorpusExclusions,
    split_chunk_dirs_by_domain: Mapping[str, Optional[Mapping[str, str]]],
    unimol_build_prefix: Optional[str] = None,
) -> Dict[str, dict]:
    """Refuse a manifest that was produced for a different build than the one being opened.

    For every domain of ``split_chunk_dirs_by_domain`` that the manifest lists, the recorded chunk-metadata
    identity must equal the identity recomputed from the opened chunk directories. A manifest that records no
    identity for such a domain, or a domain whose configured layout has no train/val/test chunk directories
    (value ``None``), is refused too: nothing is skipped silently. For ``unimol`` the recorded build manifest
    and plan hashes are compared with ``<unimol_build_prefix>_build_manifest.json`` as well.
    Returns ``domain -> verified identity``.
    """
    sources = manifest.sources if isinstance(manifest.sources, dict) else {}
    recorded_all = sources.get("chunk_metadata") if isinstance(sources.get("chunk_metadata"), dict) else {}
    verified: Dict[str, dict] = {}
    for domain in sorted(manifest.mol_ids):
        if domain not in split_chunk_dirs_by_domain:
            continue
        origin = f"corpus exclusion manifest {manifest.path}, domain {domain!r}"
        dirs = split_chunk_dirs_by_domain[domain]
        if dirs is None:
            raise ValueError(
                f"{origin}: the data selection of this domain has no train/val/test chunk directories, so the build "
                f"identity recorded in the manifest cannot be compared with the data that would be opened"
            )
        recorded = recorded_all.get(domain)
        if not isinstance(recorded, dict) or not {"metadata_files", "metadata_digest_sha256"} <= set(recorded):
            raise ValueError(
                f"{origin}: the manifest records no chunk-metadata identity (sources.chunk_metadata.{domain}); "
                f"regenerate it with data_loading.build_corpus_exclusion_manifest"
            )
        actual = chunk_metadata_identity(dirs)
        if (recorded["metadata_files"], recorded["metadata_digest_sha256"]) != (
                actual["metadata_files"], actual["metadata_digest_sha256"]):
            raise ValueError(
                f"{origin} was produced for a different build than the one being opened. Recorded identity: "
                f"{recorded['metadata_files']} metadata files, digest {recorded['metadata_digest_sha256']} "
                f"(prefix {recorded.get('prefix')}). Opened data: {actual['metadata_files']} metadata files, digest "
                f"{actual['metadata_digest_sha256']} (chunk directories {dict(dirs)}). Regenerate the manifest for "
                f"this build or open the build it was made for"
            )
        verified[domain] = {**actual, "chunk_dirs": dict(dirs)}
        if domain == "unimol":
            verified[domain]["build"] = _verify_unimol_build(sources, unimol_build_prefix, origin)
    manifest.verified_identity.update(verified)
    return verified


def _verify_unimol_build(sources: dict, prefix: Optional[str], origin: str) -> dict:
    unimol = sources.get("unimol") if isinstance(sources.get("unimol"), dict) else {}
    recorded = unimol.get("build") if isinstance(unimol.get("build"), dict) else {}
    recorded_manifest = recorded.get("build_manifest") if isinstance(recorded.get("build_manifest"), dict) else {}
    if not recorded_manifest.get("sha256") or not recorded.get("plan_sha256"):
        raise ValueError(
            f"{origin}: the manifest records no UniMol build manifest or plan hash (sources.unimol.build); "
            f"regenerate it with data_loading.build_corpus_exclusion_manifest"
        )
    if not prefix:
        raise ValueError(f"{origin}: the UniMol build prefix of the opened data is unknown")
    path = Path(f"{prefix}_build_manifest.json")
    if not path.is_file():
        raise ValueError(f"{origin}: the build manifest of the opened data is missing: {path}")
    actual_sha = _sha256_file(path)
    try:
        actual_plan = json.loads(path.read_text()).get("plan_sha256")
    except ValueError as error:
        raise ValueError(f"{origin}: {path} is not valid JSON: {error}") from error
    if actual_sha != recorded_manifest["sha256"] or actual_plan != recorded["plan_sha256"]:
        raise ValueError(
            f"{origin} was produced for a different UniMol build than the one being opened. Recorded: build manifest "
            f"sha256 {recorded_manifest['sha256']}, plan sha256 {recorded['plan_sha256']}. Opened ({path}): build "
            f"manifest sha256 {actual_sha}, plan sha256 {actual_plan}"
        )
    return {"build_manifest": str(path), "build_manifest_sha256": actual_sha, "plan_sha256": actual_plan}
