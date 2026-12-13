"""Resumable, rate-limited download of AlphaFold DB models with a per-file provenance manifest.

``fetch_models`` writes ``<dir>/AF-<ACCESSION>-F1-model_v<version>.pdb`` and appends one JSON line per accession to
``fetch_manifest.jsonl`` (url, status, bytes, sha256, HTTP ``Last-Modified`` / ``ETag``, UTC time, the one-letter
sequence of the model and its mean pLDDT). A file that exists and is listed in the manifest with the same size and
sha256 is not fetched again (resume); a file that exists without a matching ``ok`` manifest line is an error (never
silently trusted); a ``.partial`` file left by an interrupted run is deleted and refetched. HTTP 404 is recorded as
``not_found`` (no AFDB model of that accession) and counted by the caller; other failures are retried with backoff
and then recorded as ``error``. Requests are limited to ``rate`` per second over all workers.

The proteome archive of AlphaFold DB (one tar per species, every model of the proteome) is the bulk route: the server
throttles single-file requests, so ``download_ranged`` fetches the archive in fixed-size parts (resumable per part, several
connections) and ``extract_models`` copies the wanted models out of it with the same manifest lines (``source`` names the
archive); the accessions that are not in it are fetched one by one with ``fetch_models``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import requests

from downstream.common.structure_io import THREE_TO_ONE
from downstream.tasks.ss.structures import RateLimiter

MANIFEST = "fetch_manifest.jsonl"
RATE_LIMIT_PAUSE = 30.0  # seconds all workers pause after an HTTP 429, doubled for every further retry of that file
# the AFDB file server refuses the default python-requests / curl agents with HTTP 403
USER_AGENT = "mind-downstream-structure-fetch/1.0"
LETTERS = {**THREE_TO_ONE, "SEC": "U"}  # selenocysteine, kept so that its protein is recorded as a sequence mismatch
_ACCESSION = re.compile(r"^[A-Z0-9]{6,10}$")


def model_name(accession: str, version: int) -> str:
    return f"AF-{accession}-F1-model_v{int(version)}.pdb"


def parse_model(text: str) -> Tuple[str, float]:
    """``(one-letter sequence of the SEQRES records, mean pLDDT of the CA atoms)`` of an AFDB PDB file.

    A file without SEQRES or CA records, or with a residue name outside the 20 standard amino acids, raises: the
    sequence is compared with the Meltome sequence, so an unreadable letter must not turn into a quiet mismatch
    (selenocysteine is read as U).
    """
    residues, plddt = [], []
    for line in text.splitlines():
        if line.startswith("SEQRES"):
            residues.extend(line[19:].split())
        elif line.startswith("ATOM") and line[12:16] == " CA ":
            plddt.append(float(line[60:66]))
    if not residues or not plddt:
        raise ValueError("no SEQRES or CA records")
    unknown = sorted({name for name in residues if name not in LETTERS})
    if unknown:
        raise ValueError(f"residue names {unknown} outside the 20 standard amino acids and SEC")
    if len(residues) != len(plddt):
        raise ValueError(f"{len(residues)} SEQRES residues but {len(plddt)} CA atoms")
    return "".join(LETTERS[name] for name in residues), sum(plddt) / len(plddt)


def read_manifest(directory: Path) -> Dict[str, dict]:
    path = Path(directory) / MANIFEST
    entries: Dict[str, dict] = {}
    if path.exists():
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if line.strip():
                try:
                    record = json.loads(line)
                    entries[record["accession"]] = record  # a later line (retry) replaces an earlier one
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"{path}:{number}: unreadable manifest line: {exc}") from exc
    return entries


def _pause_all(limiter: RateLimiter, seconds: float) -> None:
    """Hold back every worker for ``seconds`` (the server asked us to slow down)."""
    with limiter.lock:
        limiter.next_time = max(limiter.next_time, limiter.clock() + seconds)


class RateLimited(RuntimeError):
    """HTTP 429 from the file server."""


def _fetch_one(accession: str, directory: Path, url_template: str, version: int, limiter: RateLimiter, session,
               retries: int, backoff: float, sleep) -> dict:
    url = url_template.format(accession=accession, version=int(version))
    target = directory / model_name(accession, version)
    partial = target.with_name(target.name + ".partial")
    record = {"accession": accession, "url": url}
    error = "no attempt"
    for attempt in range(retries + 1):
        limiter.acquire()
        try:
            response = session.get(url, stream=True, timeout=60, headers={"User-Agent": USER_AGENT})
            if response.status_code == 404:
                return {**record, "status": "not_found", "http_status": 404,
                        "fetched_utc": datetime.now(timezone.utc).isoformat()}
            if response.status_code == 429:
                raise RateLimited("HTTP 429")
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}")
            digest = hashlib.sha256()
            with open(partial, "wb") as handle:
                for block in response.iter_content(1 << 16):
                    handle.write(block)
                    digest.update(block)
            sequence, plddt = parse_model(partial.read_text())
            os.replace(partial, target)
            return {**record, "status": "ok", "bytes": target.stat().st_size, "sha256": digest.hexdigest(),
                    "sequence": sequence, "mean_plddt": round(plddt, 3),
                    "last_modified": response.headers.get("Last-Modified"), "etag": response.headers.get("ETag"),
                    "fetched_utc": datetime.now(timezone.utc).isoformat()}
        except Exception as exc:  # retried, then recorded: the caller counts every error
            error = f"{type(exc).__name__}: {exc}"
            if partial.exists():
                partial.unlink()
            if isinstance(exc, RateLimited):
                _pause_all(limiter, RATE_LIMIT_PAUSE * 2 ** attempt)
            elif attempt < retries:
                sleep(backoff * 2 ** attempt)
    return {**record, "status": "error", "error": error, "fetched_utc": datetime.now(timezone.utc).isoformat()}


def fetch_models(accessions: Sequence[str], directory: Path, *, url_template: str, version: int, rate: float = 4.0,
                 workers: int = 4, retries: int = 3, backoff: float = 2.0, session=None,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> Dict[str, int]:
    """Fetch what is missing; returns counts ``{ok, not_found, error, already_present}`` over ``accessions``.

    An accession recorded as ``not_found`` is not asked again (delete its manifest line to retry); one recorded as
    ``error`` is retried on every run.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    bad = sorted({a for a in accessions if not _ACCESSION.match(a)})
    if bad:
        raise ValueError(f"malformed UniProt accessions {bad[:5]} ({len(bad)} in total)")
    ids = sorted(set(accessions))
    manifest = read_manifest(directory)
    for stale in directory.glob("*.partial"):
        stale.unlink()
    todo, counts = [], {"ok": 0, "not_found": 0, "error": 0, "already_present": 0}
    for accession in ids:
        target = directory / model_name(accession, version)
        entry = manifest.get(accession)
        if target.exists():
            if entry is None or entry.get("status") != "ok" or entry.get("bytes") != target.stat().st_size:
                raise RuntimeError(f"{target} exists but the manifest has no matching ok line; move it aside and rerun")
            digest = _sha256_file(target)
            if digest != entry.get("sha256"):
                raise RuntimeError(f"{target}: sha256 {digest} differs from the manifest {entry.get('sha256')}; "
                                   "move it aside and rerun")
            counts["already_present"] += 1
        elif entry is not None and entry["status"] == "not_found":
            counts["not_found"] += 1
        else:
            todo.append(accession)
    session = session or requests.Session()
    limiter = RateLimiter(rate, clock=clock, sleep=sleep)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool, open(directory / MANIFEST, "a") as manifest_handle:
        futures = [pool.submit(_fetch_one, a, directory, url_template, version, limiter, session, retries, backoff, sleep)
                   for a in todo]
        for future in futures:
            record = future.result()
            manifest_handle.write(json.dumps(record) + "\n")
            manifest_handle.flush()
            counts[record["status"]] += 1
            done += 1
            if done % 500 == 0:
                print(f"fetched {done}/{len(todo)} AFDB models", flush=True)
    return counts


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch_part(url: str, target: Path, start: int, end: int, session) -> None:
    """Bytes ``start..end`` (inclusive) of ``url`` into ``target``; a wrong status or length raises."""
    partial = target.with_name(target.name + ".partial")
    response = session.get(url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"}, stream=True,
                           timeout=120)
    if response.status_code != 206:
        raise RuntimeError(f"{url}: HTTP {response.status_code} for bytes {start}-{end} (206 expected)")
    with open(partial, "wb") as handle:
        for block in response.iter_content(1 << 20):
            handle.write(block)
    received = partial.stat().st_size
    if received != end - start + 1:
        partial.unlink()
        raise RuntimeError(f"{url}: bytes {start}-{end} came back with {received} bytes")
    os.replace(partial, target)


def download_ranged(url: str, dest: Path, *, size: int, sha256: str, part_bytes: int = 128 << 20, workers: int = 6,
                    session=None) -> dict:
    """Download ``url`` to ``dest`` in ``part_bytes`` parts over ``workers`` connections and verify size and sha256.

    A finished part (exact length, in ``<dest>.parts``) is kept on a rerun, an unfinished one is fetched again; the parts
    are joined into ``<dest>.partial`` and renamed to ``dest`` only when size and sha256 equal the pins. A file whose digest
    differs is kept under ``dest`` for inspection and raises. An existing ``dest`` is verified, not fetched.
    """
    dest = Path(dest)
    if not dest.exists():
        session = session or requests.Session()
        parts_dir = dest.with_name(dest.name + ".parts")
        parts_dir.mkdir(parents=True, exist_ok=True)
        bounds = [(start, min(start + part_bytes, size) - 1) for start in range(0, size, part_bytes)]
        targets = [parts_dir / f"{number:05d}" for number in range(len(bounds))]
        for stale in parts_dir.glob("*.partial"):
            stale.unlink()
        todo = [(t, a, b) for t, (a, b) in zip(targets, bounds) if not (t.exists() and t.stat().st_size == b - a + 1)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for future in [pool.submit(_fetch_part, url, t, a, b, session) for t, a, b in todo]:
                future.result()
        joined = dest.with_name(dest.name + ".partial")
        with open(joined, "wb") as out:
            for target in targets:
                out.write(target.read_bytes())
        os.replace(joined, dest)
        for target in targets:
            target.unlink()
        parts_dir.rmdir()
        downloaded = True
    else:
        downloaded = False
    found_size, digest = dest.stat().st_size, _sha256_file(dest)
    if found_size != size or digest != sha256:
        raise RuntimeError(f"{dest}: {found_size} bytes sha256 {digest} differ from the pins {size} bytes sha256 "
                           f"{sha256}; the file is kept for inspection")
    return {"url": url, "path": str(dest), "bytes": found_size, "sha256": digest, "downloaded": downloaded}


def extract_models(archive: Path, accessions: Sequence[str], directory: Path, *, version: int, archive_url: str,
                   archive_sha256: str) -> Dict[str, int]:
    """Copy the models of ``accessions`` out of an AFDB proteome tar (one pass); returns ``{ok, already_present, absent}``.

    A member is ``AF-<accession>-F1-model_v<version>.pdb.gz``; it is decompressed, parsed like a downloaded model and written
    through ``.partial``, and gets a manifest line with ``source`` = the archive and its sha256. An accession already in the
    manifest is left alone; one that is not in the archive is counted as ``absent`` (the caller fetches it one by one).
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    bad = sorted({a for a in accessions if not _ACCESSION.match(a)})
    if bad:
        raise ValueError(f"malformed UniProt accessions {bad[:5]} ({len(bad)} in total)")
    manifest = read_manifest(directory)
    wanted = {a for a in accessions if a not in manifest or manifest[a]["status"] != "ok"}
    counts = {"ok": 0, "already_present": len(set(accessions)) - len(wanted), "absent": 0}
    names = {model_name(a, version) + ".gz": a for a in wanted}
    seen = set()
    with tarfile.open(archive, "r|") as tar, open(directory / MANIFEST, "a") as manifest_handle:
        for member in tar:
            accession = names.get(member.name)
            if accession is None:
                continue
            raw = gzip.decompress(tar.extractfile(member).read())
            sequence, plddt = parse_model(raw.decode())
            target = directory / model_name(accession, version)
            partial = target.with_name(target.name + ".partial")
            partial.write_bytes(raw)
            os.replace(partial, target)
            manifest_handle.write(json.dumps({
                "accession": accession, "url": f"{archive_url}#{member.name}", "status": "ok", "source": "proteome_archive",
                "archive_sha256": archive_sha256, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                "sequence": sequence, "mean_plddt": round(plddt, 3),
                "fetched_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
            manifest_handle.flush()
            seen.add(accession)
            counts["ok"] += 1
    counts["absent"] = len(wanted) - len(seen)
    return counts


def verify_present(accessions: Sequence[str], directory: Path, version: int) -> Dict[str, Optional[dict]]:
    """Manifest record of every accession (``None`` = never asked); a present file is re-hashed against its record."""
    directory = Path(directory)
    manifest = read_manifest(directory)
    out: Dict[str, Optional[dict]] = {}
    for accession in accessions:
        entry = manifest.get(accession)
        out[accession] = entry
        if entry is not None and entry["status"] == "ok":
            path = directory / model_name(accession, version)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != entry["sha256"]:
                raise RuntimeError(f"{path}: sha256 {digest} differs from the manifest {entry['sha256']}")
    return out
