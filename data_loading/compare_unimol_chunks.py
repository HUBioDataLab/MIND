#!/usr/bin/env python3
"""Compare molecules rebuilt from the raw Uni-Mol LMDB shards with the molecules stored in UniMol chunks.

For the first ``--num-molecules`` samples of each ``--chunk-dir`` the row is read from the shards
(``unimol_<row>`` names the row, numbered through ``--input`` in key order), converted with the
conversion of ``data_loading.build_unimol`` and compared field by field with the stored sample:
field names, dtypes, shapes and values, exactly. Differences are reported per molecule and per field
(count, first differing index, largest absolute difference). The exit status is 0 only when every
compared molecule is identical.

A field that only the rebuilt sample carries is a difference, except an empty ``bond_edge_index``:
the converter always writes that field (empty without bond information), chunks written without it omit
the field, and both mean "no explicit bonds" to the loader. It is listed under ``notes``.

Example:
    python -m data_loading.compare_unimol_chunks --input <train.lmdb> \\
        --chunk-dir <chunk dir> [<chunk dir> ...] --num-molecules 100 --report compare.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

# CPU-only tool: hide GPUs.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from torch_geometric.data import Data
from torch_geometric.data.separate import separate

from data_loading import build_unimol as unimol
from data_loading.build_coconut import _chunk_files
from data_loading.pt_schema import split_chunk_payload
from data_loading.unimol_lmdb import keys_at_rows, open_shard

OPTIONAL_EMPTY_FIELDS = ("bond_edge_index",)


def stored_samples(chunk_dir: Path, count: int) -> list[Data]:
    """The first ``count`` samples of a chunk (any chunk with a metadata sidecar)."""
    pt_path, _ = _chunk_files(chunk_dir)
    payload = torch.load(pt_path, weights_only=False, mmap=True)
    data, slices, _ = split_chunk_payload(payload, origin=str(pt_path))
    total = len(slices["pos"]) - 1
    if total < 1:
        raise ValueError(f"{pt_path}: chunk holds no samples")
    return [
        separate(cls=data.__class__, batch=data, idx=index, slice_dict=slices, decrement=False)
        for index in range(min(count, total))
    ]


def locate_rows(shards: Sequence[Path], rows: Sequence[int]) -> dict[int, tuple[int, bytes]]:
    """Map global rows to ``(shard, key)``."""
    entries = []
    for path in shards:
        env = open_shard(path)
        try:
            entries.append(int(env.stat()["entries"]))
        finally:
            env.close()
    located: dict[int, tuple[int, bytes]] = {}
    offset = 0
    for shard, (path, count) in enumerate(zip(shards, entries)):
        local = [row - offset for row in rows if offset <= row < offset + count]
        for row, key in keys_at_rows(path, local).items():
            located[row + offset] = (shard, key)
        offset += count
    missing = sorted(set(rows) - set(located))
    if missing:
        raise IndexError(f"rows {missing[:5]} are beyond the {offset} rows of the shards")
    return located


def read_raw(shards: Sequence[Path], shard: int, key: bytes) -> bytes:
    env = open_shard(shards[shard])
    try:
        with env.begin() as txn:
            raw = txn.get(key)
            if raw is None:
                raise KeyError(f"{shards[shard]}: key {key!r} not found")
            return bytes(raw)
    finally:
        env.close()


def _first_difference(left: torch.Tensor, right: torch.Tensor) -> tuple[int, float]:
    different = (left != right).reshape(-1)
    if left.is_floating_point():
        nan_both = torch.isnan(left).reshape(-1) & torch.isnan(right).reshape(-1)
        different &= ~nan_both
        spread = (left.double() - right.double()).abs().reshape(-1)
        spread = torch.where(torch.isnan(spread), torch.zeros_like(spread), spread)
        largest = float(spread.max()) if spread.numel() else 0.0
    else:
        largest = float((left.double() - right.double()).abs().max()) if left.numel() else 0.0
    return int(different.nonzero()[0]) if bool(different.any()) else -1, largest


def _scalar(value, other):
    """A one-element tensor and a plain number holding the same value are the same stored value."""
    if (isinstance(value, torch.Tensor) and value.numel() == 1 and not isinstance(other, torch.Tensor)
            and isinstance(other, (int, float))):
        return value.item()
    return value


def compare_samples(stored: Data, rebuilt: Data) -> tuple[list[dict], list[str]]:
    """Return ``(differences, notes)`` for one molecule."""
    differences: list[dict] = []
    notes: list[str] = []
    stored_keys, rebuilt_keys = set(stored.keys()), set(rebuilt.keys())
    for name in sorted(stored_keys - rebuilt_keys):
        differences.append({"field": name, "kind": "only_in_chunk"})
    for name in sorted(rebuilt_keys - stored_keys):
        value = rebuilt[name]
        if name in OPTIONAL_EMPTY_FIELDS and isinstance(value, torch.Tensor) and value.numel() == 0:
            notes.append(f"{name}: empty in the rebuild, absent in the chunk")
        else:
            differences.append({"field": name, "kind": "only_in_rebuild"})
    for name in sorted(stored_keys & rebuilt_keys):
        left, right = _scalar(stored[name], rebuilt[name]), _scalar(rebuilt[name], stored[name])
        if isinstance(left, torch.Tensor) != isinstance(right, torch.Tensor):
            differences.append({"field": name, "kind": "type", "chunk": type(left).__name__,
                                "rebuild": type(right).__name__})
        elif isinstance(left, torch.Tensor):
            if left.dtype != right.dtype:
                differences.append({"field": name, "kind": "dtype", "chunk": str(left.dtype),
                                    "rebuild": str(right.dtype)})
            elif left.shape != right.shape:
                differences.append({"field": name, "kind": "shape", "chunk": list(left.shape),
                                    "rebuild": list(right.shape)})
            elif not torch.equal(left, right):
                first, largest = _first_difference(left, right)
                differences.append({
                    "field": name, "kind": "values", "differing": int((left != right).sum()),
                    "first_flat_index": first, "max_abs_diff": largest,
                })
        elif left != right:
            differences.append({"field": name, "kind": "values", "chunk": repr(left)[:120],
                                "rebuild": repr(right)[:120]})
    return differences, notes


def compare_chunks(shards: Sequence[Path], chunk_dirs: Sequence[Path], num_molecules: int) -> dict:
    converter = unimol.RowConverter()
    molecules: list[dict] = []
    for chunk_dir in chunk_dirs:
        samples = stored_samples(Path(chunk_dir), num_molecules)
        rows = [unimol.row_of_id(str(sample.mol_id)) for sample in samples]
        located = locate_rows(shards, rows)
        for sample, row in zip(samples, rows):
            shard, key = located[row]
            entry = {"chunk": Path(chunk_dir).name, "mol_id": str(sample.mol_id), "row": row}
            rebuilt, reason = converter.convert(row, read_raw(shards, shard, key))
            if rebuilt is None:
                entry.update(status="rebuild_failed", reason=reason, differences=[], notes=[])
            else:
                differences, notes = compare_samples(sample, rebuilt)
                entry.update(status="different" if differences else "identical",
                             differences=differences, notes=notes)
            molecules.append(entry)
    by_field: dict[str, dict] = {}
    for entry in molecules:
        for difference in entry["differences"]:
            slot = by_field.setdefault(difference["field"], {"molecules": 0, "kinds": set(), "max_abs_diff": 0.0})
            slot["molecules"] += 1
            slot["kinds"].add(difference["kind"])
            slot["max_abs_diff"] = max(slot["max_abs_diff"], difference.get("max_abs_diff", 0.0))
    statuses = [entry["status"] for entry in molecules]
    return {
        "compared": len(molecules),
        "identical": statuses.count("identical"),
        "different": statuses.count("different"),
        "rebuild_failed": statuses.count("rebuild_failed"),
        "notes": sorted({note for entry in molecules for note in entry["notes"]}),
        "by_field": {name: dict(slot, kinds=sorted(slot["kinds"])) for name, slot in sorted(by_field.items())},
        "molecules": molecules,
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, nargs="+", required=True,
                        help="the LMDB shards the chunks were built from, in the order of the build")
    parser.add_argument("--chunk-dir", type=Path, nargs="+", required=True,
                        help="chunk directories (each holds processed/<name>.pt and its metadata sidecar)")
    parser.add_argument("--num-molecules", type=int, default=100, help="first N samples of every chunk")
    parser.add_argument("--report", type=Path, default=None, help="write the full report as JSON (must not exist)")
    args = parser.parse_args(argv)
    if args.num_molecules < 1:
        parser.error("--num-molecules must be positive")
    if args.report is not None and args.report.exists():
        parser.error(f"{args.report} exists; refusing to overwrite")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = compare_chunks(args.input, args.chunk_dir, args.num_molecules)
    print(f"compared {report['compared']}: identical {report['identical']}, different {report['different']}, "
          f"rebuild failed {report['rebuild_failed']}")
    for note in report["notes"]:
        print(f"  note: {note}")
    for name, slot in report["by_field"].items():
        print(f"  field {name}: {slot['molecules']} molecules, kinds {slot['kinds']}, "
              f"max abs diff {slot['max_abs_diff']:.3g}")
    for entry in report["molecules"]:
        if entry["status"] == "rebuild_failed":
            print(f"  {entry['mol_id']}: rebuild failed: {entry['reason']}")
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=1))
    return 0 if report["identical"] == report["compared"] else 1


if __name__ == "__main__":
    sys.exit(main())
