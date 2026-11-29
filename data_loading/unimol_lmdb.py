"""Reader for the Uni-Mol ligand LMDB shards (``train.lmdb``, ``valid.lmdb``).

A shard is an LMDB file whose values are pickled dicts with the keys ``atoms`` (element
symbols, hydrogens included), ``coordinates`` (a list of conformers, each an array of shape
``(num_atoms, 3)``) and ``smi``. Rows are numbered by their position in key order of the LMDB
cursor (byte-wise, so ``b"10"`` precedes ``b"2"``); that numbering is the identity of a row.

The values come from a third-party archive and are unpickled with a restricted unpickler that
accepts numpy array reconstruction only. A record that cannot be decoded raises ``ValueError``
naming the reason; the callers add the shard and row.
"""

from __future__ import annotations

import io
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

HYDROGEN = "H"


class NumpyOnlyUnpickler(pickle.Unpickler):
    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"), ("numpy", "ndarray"),
        ("numpy", "dtype"), ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
        ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
    }

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name} in an LMDB value (numpy arrays only)")


def load_record(raw: bytes) -> object:
    return NumpyOnlyUnpickler(io.BytesIO(raw)).load()


@dataclass(frozen=True)
class LigandRecord:
    """One decoded row: ``coordinates`` is the first conformer, None when the row has no conformer."""

    atoms: tuple[str, ...]
    coordinates: Optional[np.ndarray]
    smiles: str
    num_conformers: int

    @property
    def heavy_indices(self) -> list[int]:
        return [index for index, symbol in enumerate(self.atoms) if symbol != HYDROGEN]


def decode_record(raw: bytes) -> LigandRecord:
    """Decode and validate one LMDB value; raises ``ValueError`` with the reason."""
    try:
        item = load_record(raw)
    except Exception as exc:
        raise ValueError(f"value is not a restricted pickle: {type(exc).__name__}: {exc}") from None
    if not isinstance(item, dict):
        raise ValueError(f"value is a {type(item).__name__}, expected a dict")
    missing = [name for name in ("atoms", "coordinates", "smi") if name not in item]
    if missing:
        raise ValueError(f"record lacks {missing}")
    atoms = item["atoms"]
    if not isinstance(atoms, (list, tuple, np.ndarray)) or not all(isinstance(a, str) for a in atoms):
        raise ValueError("atoms must be a sequence of element symbols (str)")
    atoms = tuple(symbol.strip() for symbol in atoms)
    if "" in atoms:
        raise ValueError("atoms contains an empty element symbol")
    smiles = item["smi"]
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("smi must be a non-empty str")
    conformers = item["coordinates"]
    if isinstance(conformers, np.ndarray) and conformers.ndim == 3:
        conformers = list(conformers)
    if not isinstance(conformers, (list, tuple)):
        raise ValueError("coordinates must be a list of conformers")
    if not conformers:
        return LigandRecord(atoms, None, smiles.strip(), 0)
    try:
        first = np.asarray(conformers[0], dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("first conformer is not numeric") from None
    if first.shape != (len(atoms), 3):
        raise ValueError(f"first conformer has shape {first.shape}, expected {(len(atoms), 3)}")
    if not np.isfinite(first).all():
        raise ValueError("first conformer has non-finite coordinates")
    return LigandRecord(atoms, first, smiles.strip(), len(conformers))


# ---------------------------------------------------------------------------
# LMDB access
# ---------------------------------------------------------------------------

def open_shard(path: Path):
    import lmdb

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found (expected the Uni-Mol LMDB file, e.g. train.lmdb)")
    return lmdb.open(str(path), subdir=False, readonly=True, lock=False, readahead=False, meminit=False,
                     max_readers=1)


def shard_range_starts(path: Path, range_rows: int, limit: Optional[int] = None) -> tuple[list[bytes], int]:
    """Keys at rows ``0, range_rows, 2 * range_rows, ...`` and the number of rows seen.

    Reads keys only. With ``limit`` the walk stops once that many rows are covered, and the returned
    count is then at most ``limit``.
    """
    if range_rows < 1:
        raise ValueError("range_rows must be positive")
    env = open_shard(path)
    starts: list[bytes] = []
    count = 0
    try:
        with env.begin() as txn:
            entries = int(txn.stat()["entries"])
            for key in txn.cursor().iternext(keys=True, values=False):
                if limit is not None and count >= limit:
                    break
                if key.endswith(b"\x00"):
                    raise ValueError(f"{path}: key {key!r} ends in a NUL byte and cannot be stored in a numpy array")
                if count % range_rows == 0:
                    starts.append(bytes(key))
                count += 1
            if limit is None and count != entries:
                raise ValueError(f"{path}: cursor yielded {count} keys but the LMDB reports {entries} entries")
    finally:
        env.close()
    return starts, count


def iter_rows(path: Path, start_key: bytes, rows: int) -> Iterator[tuple[bytes, bytes]]:
    """Yield ``(key, value)`` for ``rows`` consecutive rows starting at ``start_key``."""
    env = open_shard(path)
    try:
        with env.begin() as txn:
            cursor = txn.cursor()
            if not cursor.set_key(start_key):
                raise KeyError(f"{path}: start key {start_key!r} not found")
            produced = 0
            for key, value in cursor.iternext(keys=True, values=True):
                if produced >= rows:
                    return
                yield bytes(key), bytes(value)
                produced += 1
            if produced != rows:
                raise ValueError(f"{path}: expected {rows} rows from {start_key!r}, found {produced}")
    finally:
        env.close()


def keys_at_rows(path: Path, rows: list[int]) -> dict[int, bytes]:
    """Keys of the given shard-local rows (one key-only pass up to the largest row)."""
    wanted = sorted(set(rows))
    found: dict[int, bytes] = {}
    if not wanted:
        return found
    env = open_shard(path)
    try:
        with env.begin() as txn:
            pointer = 0
            for row, key in enumerate(txn.cursor().iternext(keys=True, values=False)):
                if row == wanted[pointer]:
                    found[row] = bytes(key)
                    pointer += 1
                    if pointer == len(wanted):
                        break
    finally:
        env.close()
    if len(found) != len(wanted):
        raise IndexError(f"{path}: rows {sorted(set(wanted) - set(found))[:5]} are beyond the end of the shard")
    return found
