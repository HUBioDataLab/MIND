"""Corpus exclusion manifest: graph ids that must never reach train, val or test.

The manifest is applied at load time (``LazyUniversalDataset``); no chunk file is rewritten.

File format (JSON, schema ``mind_corpus_exclusions_v1``)::

    {
      "schema": "mind_corpus_exclusions_v1",
      "domains": {
        "protein": {"mol_ids": ["<id>", ...]},
        "rna":     {"mol_ids": ["<id>", ...]},
        "coconut": {"mol_ids": ["<id>", ...]}
      },
      "counts":  {...},
      "sources": {...}
    }

Domain keys are the chunk-metadata ``dataset_type`` names the multi-domain loader uses
(config key ``pdb`` is ``protein``, ``metabolite`` is ``coconut``). A ``mol_id`` is the exact
string stored in the chunk metadata ``samples[].mol_id``. ``counts`` and ``sources`` are
informational and not validated. UniMol chunk metadata carries no per-graph id, so a manifest
that names ``unimol`` is refused.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

CORPUS_EXCLUSION_SCHEMA = "mind_corpus_exclusions_v1"
# Metadata dataset types whose chunk metadata stores one ``mol_id`` per graph.
EXCLUSION_DOMAINS = ("protein", "rna", "coconut")
# Known domains whose chunk metadata has no per-graph id (nothing to match against).
DOMAINS_WITHOUT_CHUNK_IDS = ("unimol",)


def validate_excluded_ids(domain: str, ids: Iterable, origin: str) -> frozenset:
    """Check one domain's id collection and return it as a frozenset of non-empty strings."""
    if not isinstance(domain, str) or domain not in EXCLUSION_DOMAINS:
        if domain in DOMAINS_WITHOUT_CHUNK_IDS:
            raise ValueError(
                f"{origin}: domain {domain!r} has no per-graph ids in its chunk metadata, so its "
                "graphs cannot be excluded by id; remove it from the exclusions"
            )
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
    )


def corpus_exclusions_from_config_value(value: Optional[str]) -> Optional[CorpusExclusions]:
    """``multi_domain.corpus_exclusions`` (null or a manifest path) -> manifest or ``None``."""
    if value is None:
        return None
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"multi_domain.corpus_exclusions must be null or a manifest path, got {value!r}")
    return load_corpus_exclusions(value)
