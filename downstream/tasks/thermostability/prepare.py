"""Download, validate and process the thermostability task (data-processing CLI; run only on explicit request).

    python -m downstream.tasks.thermostability.prepare download [--data-root DIR]
    python -m downstream.tasks.thermostability.prepare validate [--data-root DIR]
    python -m downstream.tasks.thermostability.prepare process  [--data-root DIR] [--splits train valid test] [--workers N]

``download`` fetches the two pinned FLIP files (size and sha256 checked; a new download goes to ``*.partial`` and is
renamed only when the pins hold), assigns every ``human_cell.csv`` row its UniProt accession through the Meltome FASTA,
writes ``splits/<split>.tsv``, downloads the pinned AFDB human proteome archive (parts over several connections, resumable
per part), takes the models of the accessions out of it and fetches the rest one by one (rate-limited), one manifest line per
accession. HTTP 404 (no AFDB model) is a counted drop; any other failure above
``qc.max_download_failure_fraction`` makes the run exit 1. ``validate`` is read-only (pins, FLIP rows and counts, split
tables, AFDB manifest and file hashes). ``process`` builds the processed splits and appends a record to
``provenance.json``. Every run appends its record (command, URLs, hashes, counts, git state) to ``provenance.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import requests

from downstream.common.prepare_spec import Archive, DownloadSpec, disk_estimate
from downstream.common.provenance import append_run, record_process_run
from downstream.common.registry import git_commit, sha256_file
from downstream.tasks.thermostability import structures
from downstream.tasks.thermostability.dataset import (
    TASK_YAML, assign_accessions, build_processed, check_rows, load_task_config, processed_dir,
    read_flip_rows, read_meltome_fasta, read_split_table, task_paths, write_split_tables,
)

TIMEOUT = 300
USER_AGENT = structures.USER_AGENT


def _fetch_pinned(url: str, dest: Path, entry: dict) -> dict:
    """Fetch ``url`` to ``dest`` unless present; the final file must have the pinned size and sha256."""
    downloaded = not dest.exists()
    if downloaded:
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_name(dest.name + ".partial")
        with requests.get(url, stream=True, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT}) as response:
            if response.status_code != 200:
                raise RuntimeError(f"{url}: HTTP {response.status_code}")
            with open(partial, "wb") as handle:
                for block in response.iter_content(1 << 20):
                    handle.write(block)
        os.replace(partial, dest)
    size, digest = dest.stat().st_size, sha256_file(dest)
    if size != int(entry["bytes"]) or digest != entry["sha256"]:
        raise RuntimeError(f"{dest}: {size} bytes sha256 {digest} differ from the pins "
                           f"{entry['bytes']} bytes sha256 {entry['sha256']}; the file is kept for inspection")
    return {"url": url, "path": str(dest), "bytes": size, "sha256": digest, "downloaded": downloaded}


def flip_paths(config: dict) -> dict:
    source = config["sources"][config["source"]]
    directory = task_paths(config)["flip"]
    return {key: directory / source["files"][key]["name"] for key in ("splits", "sequences")}


def assigned_rows(config: dict) -> list:
    """FLIP rows with accessions, checked against the pinned counts (reads the two archives)."""
    source = config["sources"][config["source"]]
    files = flip_paths(config)
    rows = read_flip_rows(files["splits"], source["human_cell_member"])
    fasta = read_meltome_fasta(files["sequences"], source["fasta_member"], source["run_name"])
    rows = assign_accessions(rows, fasta)
    check_rows(config, rows)
    return rows


def archive_path(config: dict) -> Path:
    return task_paths(config)["afdb"].with_name("afdb_archive") / Path(config["sources"]["afdb"]["proteome_archive"]["url"]).name


def fetch_archive(config: dict) -> dict:
    entry = config["sources"]["afdb"]["proteome_archive"]
    return structures.download_ranged(entry["url"], archive_path(config), size=int(entry["bytes"]), sha256=entry["sha256"],
                                      part_bytes=int(entry["part_mib"]) << 20, workers=int(entry["connections"]))


def download(config: dict) -> dict:
    source = config["sources"][config["source"]]
    afdb = config["sources"]["afdb"]
    paths = task_paths(config)
    base = source["base_url"].format(commit=source["commit"])
    files = {key: _fetch_pinned(f"{base}/{entry['name']}", flip_paths(config)[key], entry)
             for key, entry in source["files"].items()}
    rows = assigned_rows(config)
    summary = check_rows(config, rows)
    split_rows = write_split_tables(config, rows)
    accessions = sorted({r["accession"] for r in rows})
    archive = fetch_archive(config)
    extracted = structures.extract_models(
        archive_path(config), accessions, paths["afdb"], version=int(afdb["version"]),
        archive_url=afdb["proteome_archive"]["url"], archive_sha256=archive["sha256"])
    counts = structures.fetch_models(
        accessions, paths["afdb"], url_template=afdb["url"], version=int(afdb["version"]),
        rate=float(afdb["rate_per_second"]), workers=int(afdb["workers"]))
    manifest = structures.read_manifest(paths["afdb"])
    errors = [manifest[a] for a in accessions if manifest[a]["status"] == "error"]
    return {
        "flip_files": files, "flip_commit": source["commit"], "flip_rows": summary, "split_tables": split_rows,
        "afdb_version": int(afdb["version"]), "afdb_requested": len(accessions), "afdb_archive": archive,
        "afdb_extracted_from_archive": extracted, "afdb_counts": counts,
        "afdb_manifest": str(paths["afdb"] / structures.MANIFEST),
        "afdb_manifest_sha256": sha256_file(paths["afdb"] / structures.MANIFEST),
        "structure_failures": [{"accession": e["accession"], "error": e["error"]} for e in errors],
    }


def validate(config: dict) -> dict:
    """Read-only checks of the pinned files, the split tables and the AFDB manifest (raises on any difference)."""
    source = config["sources"][config["source"]]
    afdb = config["sources"]["afdb"]
    paths = task_paths(config)
    for key, entry in source["files"].items():
        path = flip_paths(config)[key]
        size, digest = path.stat().st_size, sha256_file(path)
        if size != int(entry["bytes"]) or digest != entry["sha256"]:
            raise RuntimeError(f"{path}: {size} bytes sha256 {digest} differ from the pins")
    pins = afdb["proteome_archive"]
    if archive_path(config).exists():
        observed = archive_path(config).stat().st_size, sha256_file(archive_path(config))
        if observed != (int(pins["bytes"]), pins["sha256"]):
            raise RuntimeError(f"{archive_path(config)}: {observed} differ from the pins")
    rows = assigned_rows(config)
    summary = check_rows(config, rows)
    tables = {s: read_split_table(paths["splits"] / f"{s}.tsv") for s in config["splits"]}
    expected = Counter((r["split"], r["accession"], repr(r["tm"]), r["sequence"]) for r in rows)
    found = Counter((s, t["accession"], repr(t["tm"]), t["sequence"]) for s, table in tables.items() for t in table)
    if expected != found:
        raise RuntimeError("the split tables differ from the FLIP rows; remove them and rerun download")
    accessions = sorted({r["accession"] for r in rows})
    records = structures.verify_present(accessions, paths["afdb"], int(afdb["version"]))
    never = [a for a, r in records.items() if r is None]
    if never:
        raise RuntimeError(f"{len(never)} accessions were never fetched, first {never[:5]}; run download")
    status = Counter(r["status"] for r in records.values())
    mismatch = {s: sum(1 for t in table if records[t["accession"]]["status"] == "ok"
                       and records[t["accession"]]["sequence"] != t["sequence"]) for s, table in tables.items()}
    return {"flip_rows": summary, "afdb_status": dict(status), "afdb_sequence_mismatch_rows": mismatch}


def download_spec(config: dict) -> DownloadSpec:
    """The two pinned FLIP files and the outputs of ``download`` (``ds-prepare``); the AFDB models are not archives."""
    source = config["sources"][config["source"]]
    paths = task_paths(config)
    base = source["base_url"].format(commit=source["commit"])
    proteome = config["sources"]["afdb"]["proteome_archive"]
    archives = tuple(Archive(flip_paths(config)[key], f"{base}/{entry['name']}", int(entry["bytes"]),
                             sha256=entry["sha256"]) for key, entry in source["files"].items()) + (
        Archive(archive_path(config), proteome["url"], int(proteome["bytes"]), sha256=proteome["sha256"]),)
    outputs = (paths["afdb"] / structures.MANIFEST, *(paths["splits"] / f"{s}.tsv" for s in config["splits"]))
    return DownloadSpec(archives, outputs, extracted_gib=disk_estimate(config, "extracted"))


def cli_args(step: str, *, task: str, workers: int, threads: int) -> list:
    return ["--workers", str(workers)] if step == "process" else []


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("download", "validate", "process"))
    parser.add_argument("--config", type=Path, default=TASK_YAML)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    config = load_task_config(args.config, data_root=args.data_root)
    paths = task_paths(config)
    started = datetime.now(timezone.utc).isoformat()

    if args.command == "validate":
        print(json.dumps(validate(config), indent=1))
        return 0

    if args.command == "process":
        splits = args.splits or config["splits"]
        exit_code = build_processed(config, splits=splits, workers=args.workers)
        record_process_run(
            paths["provenance"], started_utc=started, config_path=args.config, processed_dir=processed_dir(config),
            splits=splits, exit_code=exit_code,
            inputs=[paths["afdb"] / structures.MANIFEST, *(paths["splits"] / f"{s}.tsv" for s in splits)])
        return exit_code

    result = download(config)
    failures = result["structure_failures"]
    fraction = len(failures) / max(result["afdb_requested"], 1)
    record = {
        "kind": "download", "command": " ".join(sys.argv), "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(), "source": config["source"],
        "config": str(args.config), "config_sha256": sha256_file(args.config), "git": git_commit(),
        "structure_failure_fraction": fraction, **result,
    }
    append_run(paths["provenance"], record)
    print(json.dumps({k: v for k, v in record.items() if k != "structure_failures"}, indent=1))
    print(f"{len(failures)} AFDB fetch errors ({fraction:.2%}); first: {failures[:5]}")
    if fraction > config["qc"]["max_download_failure_fraction"]:
        print("FAILED: AFDB error fraction above qc.max_download_failure_fraction")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
