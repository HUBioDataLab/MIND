"""Sequence screening of downstream RNA sequences against the RNA pretraining chains (data audit, run on request).

``downstream.common.leakage`` compares identities (PDB entries); RNA-ligand tasks identify an RNA by a name and a
sequence, so overlap is measured on sequences: for every query sequence, the pretraining chains that contain it, equal
it, or align locally with high identity and coverage.

    python -m downstream.common.sequence_leakage --task rnalig_robin --query-fasta <sequences.fasta> \\
        --plan <..._plan.csv> --output-dir DIR [--kmer 6] [--provenance <task>/provenance.json]

Method. Reference sequences are the ``block_symbols`` of the chains of the pretraining plan (``id,split,chunk,position``;
the chunk directories sit next to the plan as ``<plan prefix>_<split>_chunk_<NNN>``), non-ACGU symbols counted and
written as N. Every plan row must be one chunk entry: each ``(split, chunk, position)`` occurs once, the positions of a
chunk are exactly ``0..n-1``, and the plan id equals the chain's ``mol_id`` in the chunk. Queries may be written with T for U.

Two modes, always stated in the report. ``exhaustive`` (default) aligns the query against EVERY reference chain. The
guarantee: for every (query, chain) the score-optimal local alignment under the scoring below is computed (Biopython
``PairwiseAligner``, match +1, mismatch -1, gap open -2, extend -1; the first optimal alignment is taken) and the chain is a
hit at level L when that alignment has identity >= L and coverage >= ``min_coverage``. An alignment that meets the
thresholds but does not maximise the score is not searched, so a hit that needs a lower-scoring alignment can still be
missed. ``heuristic`` (``--mode heuristic``) first keeps only chains that share ``min_shared`` k-mers with the query
(queries with fewer than ``full_scan_below`` k-mers are scanned against every chain); a related chain that shares fewer exact
k-mers is never aligned, so its result is ``no_hit_detected`` with the parameters printed, not "unseen". No score threshold
removes candidates in either mode. Exact equality and containment are tested against every chain in both modes and are
treated globally as identity = coverage = 1 without running the aligner. The alignment reported for any other chain is the
first score-optimal traceback only (it is read without enumerating the optimal alignments, whose number can be astronomical).
Report keys of the levels are unambiguous decimal strings; levels that coincide as keys are refused.

Identity = identical aligned positions / the longer aligned span; coverage = aligned query span / query length. Levels default
to 1.00, 0.90, 0.80, 0.70 with ``min_coverage`` 0.9. A query counts as ``seen_train`` when any train chain hits, else
``seen_val``, else ``seen_test``, else ``no_hit_detected`` (the order of ``downstream.common.leakage``).

What it does not show: similarity below the lowest level, structural similarity, and anything about the pretraining data
that is not an RNA chain in the plan. The report always states the number of queries and reference chains, the mode and the
parameters; a result without them is never written. Empty or invalid sequences, duplicated query ids, an empty reference and
an inconsistent plan raise.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ALPHABET = frozenset("ACGU")
SPLITS = ("train", "val", "test")
DEFAULT_LEVELS = (1.0, 0.9, 0.8, 0.7)
DEFAULT_KMER = 6
DEFAULT_MIN_COVERAGE = 0.9
DEFAULT_MIN_SHARED = 2
DEFAULT_FULL_SCAN_BELOW = 20
MODES = ("exhaustive", "heuristic")
ALIGNMENT = "local alignment, match 1, mismatch -1, gap open -2, extend -1; first score-optimal alignment per (query, chain)"
UNSEEN = "no_hit_detected"
CAVEAT = ("Sequence screen only: a hit needs identity >= the level over >= min_coverage of the query in the score-optimal "
          "local alignment with an RNA chain of the pretraining plan; weaker homology, structural similarity and hits that "
          "need a lower-scoring alignment are not detected. no_hit_detected is not proof of absence, and in heuristic mode it "
          "also depends on the k-mer prefilter.")


class SequenceLeakageError(ValueError):
    """Invalid input of the sequence screen (never a silent 'nothing found')."""


def normalize_sequence(raw: str, *, where: str) -> str:
    """Upper-case A/C/G/U sequence (T read as U, as some releases write RNA in the DNA alphabet); empty text, other letters
    and a sequence that mixes T and U raise."""
    text = (raw or "").strip().upper()
    if "T" in text and "U" in text:
        raise SequenceLeakageError(f"{where}: mixes T and U")
    text = text.replace("T", "U")
    if not text:
        raise SequenceLeakageError(f"{where}: empty sequence")
    bad = sorted(set(text) - ALPHABET)
    if bad:
        raise SequenceLeakageError(f"{where}: letters {bad} outside A, C, G, U")
    return text


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------

class Reference:
    """Reference chains: ids, sequences (A/C/G/U/N) and pretraining splits, with a k-mer index."""

    def __init__(self, ids: Sequence[str], sequences: Sequence[str], splits: Sequence[str], *, kmer: int,
                 source: str = ""):
        if not ids or not (len(ids) == len(sequences) == len(splits)):
            raise SequenceLeakageError(f"reference {source!r}: {len(ids)} ids, {len(sequences)} sequences, "
                                       f"{len(splits)} splits (need the same positive number)")
        if len(set(ids)) != len(ids):
            raise SequenceLeakageError(f"reference {source!r}: duplicated chain ids")
        unknown = sorted(set(splits) - set(SPLITS))
        if unknown:
            raise SequenceLeakageError(f"reference {source!r}: unknown pretraining splits {unknown}")
        if kmer < 2:
            raise SequenceLeakageError("kmer must be at least 2")
        empty = [i for i, s in zip(ids, sequences) if not s]
        if empty:
            raise SequenceLeakageError(f"reference {source!r}: empty sequence for chains {empty[:5]}")
        self.ids, self.sequences, self.splits = list(ids), list(sequences), list(splits)
        self.kmer, self.source = int(kmer), source
        index: Dict[str, List[int]] = defaultdict(list)
        for position, sequence in enumerate(self.sequences):
            for word in {sequence[i:i + kmer] for i in range(len(sequence) - kmer + 1)}:
                index[word].append(position)
        self.index = {word: np.asarray(rows, dtype=np.int64) for word, rows in index.items()}

    def __len__(self) -> int:
        return len(self.ids)

    def counts_by_split(self) -> Dict[str, int]:
        return dict(Counter(self.splits))

    def candidates(self, query: str, min_shared: int, full_scan_below: int) -> Tuple[np.ndarray, str]:
        """``(chain positions, route)``: k-mer prefilter, or every chain for a query with few k-mers."""
        words = {query[i:i + self.kmer] for i in range(len(query) - self.kmer + 1)}
        if len(words) < full_scan_below:
            return np.arange(len(self)), "full_scan"
        shared = np.zeros(len(self), dtype=np.int32)
        for word in words:
            rows = self.index.get(word)
            if rows is not None:
                shared[rows] += 1
        return np.flatnonzero(shared >= min_shared), "kmer"


def reference_from_records(records: Sequence[Tuple[str, str, str]], *, kmer: int = DEFAULT_KMER, source: str = "") -> Reference:
    """``(id, sequence, split)`` records; sequences are used as given (A/C/G/U/N)."""
    ids, sequences, splits = zip(*records) if records else ((), (), ())
    return Reference(ids, sequences, splits, kmer=kmer, source=source)


def chain_sequence(symbols: Sequence[str]) -> Tuple[str, int]:
    """Sequence of one chain from its per-block symbols and the number of blocks written as N (not A/C/G/U)."""
    letters = [str(symbol).strip().upper() for symbol in symbols]
    if not letters:
        raise SequenceLeakageError("a chain without blocks")
    other = sum(letter not in ALPHABET for letter in letters)
    return "".join(letter if letter in ALPHABET else "N" for letter in letters), other


def read_plan(path: Path) -> List[dict]:
    """Rows of a chunk-build plan ``id,split,chunk,position``; missing columns, unknown splits and duplicates raise."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist")
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in ("id", "split", "chunk", "position") if c not in (reader.fieldnames or [])]
        if missing:
            raise SequenceLeakageError(f"{path}: missing columns {missing}; header {reader.fieldnames}")
        rows = [{"id": r["id"], "split": r["split"].strip(), "chunk": int(r["chunk"]), "position": int(r["position"])}
                for r in reader]
    if not rows:
        raise SequenceLeakageError(f"{path}: empty plan")
    unknown = sorted({r["split"] for r in rows} - set(SPLITS))
    if unknown:
        raise SequenceLeakageError(f"{path}: unknown splits {unknown}")
    if len({r["id"] for r in rows}) != len(rows):
        raise SequenceLeakageError(f"{path}: duplicated ids")
    return rows


def chunk_file(plan: Path, split: str, chunk: int) -> Path:
    """``<plan dir>/<prefix>_<split>_chunk_<NNN>/processed/<name>_edgefree_v1.pt`` of a plan ``<prefix>_plan.csv``."""
    prefix = Path(plan).name[:-len("_plan.csv")] if Path(plan).name.endswith("_plan.csv") else Path(plan).stem
    name = f"{prefix}_{split}_chunk_{chunk:03d}"
    return Path(plan).parent / name / "processed" / f"{name}_edgefree_v1.pt"


def reference_from_chunks(plan: Path, *, kmer: int = DEFAULT_KMER) -> Tuple[Reference, dict]:
    """Chain sequences of every plan row, read from the edge-free chunks (``block_symbols`` of each chain).

    Returns the reference and an audit record (chunks read, chains, blocks written as N). A chunk whose chain count differs
    from the plan's, or a plan position outside the chunk, raises.
    """
    import torch

    from data_loading.pt_schema import split_chunk_payload

    rows = read_plan(plan)
    by_chunk: Dict[Tuple[str, int], List[dict]] = defaultdict(list)
    for row in rows:
        by_chunk[row["split"], row["chunk"]].append(row)
    records, other_blocks = {}, 0
    for (split, chunk), members in sorted(by_chunk.items()):
        path = chunk_file(plan, split, chunk)
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist (plan row {members[0]['id']})")
        data, slices, _ = split_chunk_payload(torch.load(path, map_location="cpu", weights_only=False), origin=str(path))
        count = len(data.block_symbols)
        if count != len(slices["block_symbols"]) - 1 or count != len(members):
            raise SequenceLeakageError(f"{path}: {count} chains, the plan lists {len(members)} for this chunk")
        positions = sorted(row["position"] for row in members)
        if positions != list(range(count)):
            raise SequenceLeakageError(f"{path}: the plan rows of this chunk must be exactly the positions 0..{count - 1} "
                                       f"once each (a position repeated or missing); got {positions[:10]}...")
        mol_ids = getattr(data, "mol_id", None)
        if not isinstance(mol_ids, (list, tuple)) or len(mol_ids) != count:
            raise SequenceLeakageError(f"{path}: the chunk has no per-chain mol_id list of {count} entries to check the "
                                       "plan against")
        for row in members:
            if str(mol_ids[row["position"]]) != row["id"]:
                raise SequenceLeakageError(f"{path}: plan id {row['id']!r} at position {row['position']} is "
                                           f"{str(mol_ids[row['position']])!r} in the chunk")
            symbols = data.block_symbols[row["position"]]
            if not isinstance(symbols, (list, tuple)) or not all(isinstance(item, str) for item in symbols):
                raise SequenceLeakageError(f"{path}: block_symbols of chain {row['id']} is not a list of strings "
                                           f"(got {type(symbols).__name__}); the chunk layout is not the expected one")
            sequence, other = chain_sequence(symbols)
            other_blocks += other
            records[row["id"]] = (sequence, split)
    ordered = [(row["id"], *records[row["id"]]) for row in rows]
    reference = reference_from_records(ordered, kmer=kmer, source=str(plan))
    return reference, {"plan": str(plan), "chunks_read": len(by_chunk), "chains": len(rows),
                       "blocks_not_acgu_written_as_n": other_blocks, "chains_by_split": reference.counts_by_split()}


# ---------------------------------------------------------------------------
# Screening
# ---------------------------------------------------------------------------

def _aligner():
    from Bio import Align

    aligner = Align.PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score, aligner.mismatch_score = 1.0, -1.0
    aligner.open_gap_score, aligner.extend_gap_score = -2.0, -1.0
    return aligner


def best_local_alignment(aligner, query: str, reference: str) -> Optional[dict]:
    """Identity and query coverage of the best local alignment (None when nothing aligns)."""
    alignments = aligner.align(query, reference)
    first = next(iter(alignments), None)
    if first is None:
        return None
    blocks = np.asarray(first.aligned)
    if blocks.size == 0:
        return None
    identical = sum(int(query[qs + i] == reference[rs + i]) for (qs, qe), (rs, re) in zip(blocks[0], blocks[1])
                    for i in range(qe - qs))
    query_span = int(blocks[0][-1][1] - blocks[0][0][0])
    reference_span = int(blocks[1][-1][1] - blocks[1][0][0])
    return {"identity": identical / max(query_span, reference_span), "coverage": query_span / len(query),
            "score": float(alignments.score)}


def level_key(level: float) -> str:
    """Report key of an identity level: the shortest decimal text (at least two places) that parses back to the level.

    Levels whose shortest text is in exponent form (``1e-05``, ``1.5e-05``) keep that form.
    """
    text = repr(float(level))
    if "e" in text or "E" in text:
        return text
    return text if len(text.split(".")[1]) >= 2 else f"{level:.2f}"


def screen_query(query: str, reference: Reference, aligner, *, levels: Sequence[float], min_coverage: float,
                 min_shared: int, full_scan_below: int, mode: str = "exhaustive") -> dict:
    """Hits of one query: exact / substring flags, the best alignment and, per level, the pretraining splits that hit.

    Exact equality and containment are tested against every chain whatever the mode. Alignment runs against every chain
    (``exhaustive``) or against the k-mer candidates (``heuristic``); no score threshold removes a candidate.
    """
    if mode not in MODES:
        raise SequenceLeakageError(f"mode must be one of {MODES}, got {mode!r}")
    exact = [p for p, chain in enumerate(reference.sequences) if chain == query]
    contained = [p for p, chain in enumerate(reference.sequences) if chain != query and query in chain]
    hits: List[Tuple[float, float, int]] = [(1.0, 1.0, p) for p in (*exact, *contained)]
    solved = set(exact) | set(contained)
    if mode == "exhaustive":
        positions, route = np.arange(len(reference)), "exhaustive"
    else:
        positions, route = reference.candidates(query, min_shared, full_scan_below)
    aligned = 0
    for position in positions:
        if int(position) in solved:
            continue
        found = best_local_alignment(aligner, query, reference.sequences[int(position)])
        aligned += 1
        if found is not None:
            hits.append((found["identity"], found["coverage"], int(position)))
    good = [h for h in hits if h[1] >= min_coverage]
    best = max(good, key=lambda h: (h[0], h[1]), default=None)
    by_level = {}
    for level in levels:
        splits = sorted({reference.splits[p] for identity, coverage, p in good if identity >= level - 1e-12},
                        key=SPLITS.index)
        by_level[level_key(level)] = splits
    return {"prefilter": route, "candidates": int(len(positions)), "aligned": aligned, "exact_matches": len(exact),
            "contained_in": len(contained), "best_identity": None if best is None else round(best[0], 4),
            "best_coverage": None if best is None else round(best[1], 4),
            "best_chain": None if best is None else reference.ids[best[2]],
            "best_chain_split": None if best is None else reference.splits[best[2]],
            "splits_by_level": by_level}


def category(splits: Sequence[str]) -> str:
    """``seen_train`` > ``seen_val`` > ``seen_test`` > ``no_hit_detected`` for the pretraining splits of a query's hits."""
    for split in SPLITS:
        if split in splits:
            return f"seen_{split}"
    return UNSEEN


def screen(queries: Mapping[str, str], reference: Reference, *, levels: Sequence[float] = DEFAULT_LEVELS,
           min_coverage: float = DEFAULT_MIN_COVERAGE, min_shared: int = DEFAULT_MIN_SHARED,
           full_scan_below: int = DEFAULT_FULL_SCAN_BELOW, mode: str = "exhaustive") -> Tuple[dict, List[dict]]:
    """``(summary, per-query rows)`` of the screen. Queries are validated first; an empty query set raises."""
    if not queries:
        raise SequenceLeakageError("no query sequence")
    if mode not in MODES:
        raise SequenceLeakageError(f"mode must be one of {MODES}, got {mode!r}")
    if not 0 < min_coverage <= 1 or not levels or any(not 0 < level <= 1 for level in levels):
        raise SequenceLeakageError("levels and min_coverage must lie in (0, 1]")
    keys = [level_key(level) for level in levels]
    if len(set(keys)) != len(keys):
        raise SequenceLeakageError(f"levels {list(levels)} repeat or collide as report keys {keys}")
    clean = {name: normalize_sequence(sequence, where=f"query {name!r}") for name, sequence in queries.items()}
    aligner = _aligner()
    rows = []
    for name, sequence in clean.items():
        result = screen_query(sequence, reference, aligner, levels=levels, min_coverage=min_coverage,
                              min_shared=min_shared, full_scan_below=full_scan_below, mode=mode)
        rows.append({"query": name, "length": len(sequence), **result})
    counts = {}
    for level in levels:
        key = level_key(level)
        counts[key] = dict(Counter(category(row["splits_by_level"][key]) for row in rows))
        for label in ("seen_train", "seen_val", "seen_test", UNSEEN):
            counts[key].setdefault(label, 0)
    summary = {"queries": len(rows), "reference_chains": len(reference), "reference_by_split": reference.counts_by_split(),
               "mode": mode, "alignment": ALIGNMENT, "levels": [level_key(level) for level in levels],
               "min_coverage": min_coverage,
               "screening_parameters": ({"kmer": reference.kmer, "min_shared": min_shared,
                                         "full_scan_below": full_scan_below} if mode == "heuristic"
                                        else "none (every chain is aligned)"),
               "guarantee": ("every chain was aligned; a hit is reported when the score-optimal local alignment meets "
                             "identity and coverage" if mode == "exhaustive" else
                             "only chains sharing min_shared k-mers with the query (or all chains for queries with fewer "
                             "than full_scan_below k-mers) were aligned; a chain below the prefilter is not examined"),
               "prefilter_routes": dict(Counter(row["prefilter"] for row in rows)),
               "exact_matches": int(sum(row["exact_matches"] > 0 for row in rows)),
               "contained_in_a_chain": int(sum(row["contained_in"] > 0 for row in rows)),
               "counts_by_level": counts, "caveat": CAVEAT, "created_utc": datetime.now(timezone.utc).isoformat()}
    return summary, rows


def write_report(output_dir: Path, summary: dict, rows: Sequence[dict], *, task: str, command: str,
                 reference_audit: Optional[dict] = None, provenance: Optional[Path] = None) -> Path:
    """``sequence_leakage_<task>.json/.tsv`` in ``output_dir`` (never overwritten) and a record in ``provenance``."""
    from downstream.common.provenance import append_run

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"sequence_leakage_{task}"
    if stem.with_suffix(".json").exists() or stem.with_suffix(".tsv").exists():
        raise FileExistsError(f"refusing to overwrite {stem}.json / .tsv")
    record = {"kind": "sequence_leakage", "task": task, "command": command, "summary": summary,
              "reference": reference_audit or {}}
    stem.with_suffix(".json").write_text(json.dumps({**record, "rows": list(rows)}, indent=1))
    columns = ("query", "length", "prefilter", "candidates", "aligned", "exact_matches", "contained_in", "best_identity",
               "best_coverage", "best_chain", "best_chain_split", "splits_by_level")
    with open(stem.with_suffix(".tsv"), "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([json.dumps(row[c]) if c == "splits_by_level" else row[c] for c in columns])
    if provenance is not None:
        append_run(Path(provenance), {**record, "report": str(stem.with_suffix(".json"))})
    return stem.with_suffix(".json")


def read_query_fasta(path: Path) -> Dict[str, str]:
    """``{id: sequence}`` of a fasta (id = first header word); duplicated ids and empty records raise."""
    queries: Dict[str, List[str]] = {}
    current = None
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                words = line[1:].split()
                if not words:
                    raise SequenceLeakageError(f"{path} line {number}: empty header")
                current = words[0]
                if current in queries:
                    raise SequenceLeakageError(f"{path} line {number}: duplicated query id {current!r}")
                queries[current] = []
            elif current is None:
                raise SequenceLeakageError(f"{path} line {number}: sequence before the first header")
            else:
                queries[current].append(line)
    return {name: "".join(parts) for name, parts in queries.items()}


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True, help="label of the report files")
    parser.add_argument("--query-fasta", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True, help="pretraining plan CSV (id,split,chunk,position)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, default=None, help="provenance.json that receives a record")
    parser.add_argument("--mode", choices=MODES, default="exhaustive",
                        help="exhaustive: align against every chain (default); heuristic: k-mer prefilter (faster, may miss)")
    parser.add_argument("--kmer", type=int, default=DEFAULT_KMER)
    parser.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE)
    parser.add_argument("--min-shared", type=int, default=DEFAULT_MIN_SHARED)
    parser.add_argument("--full-scan-below", type=int, default=DEFAULT_FULL_SCAN_BELOW)
    args = parser.parse_args(argv)
    queries = read_query_fasta(args.query_fasta)
    reference, audit = reference_from_chunks(args.plan, kmer=args.kmer)
    summary, rows = screen(queries, reference, min_coverage=args.min_coverage, min_shared=args.min_shared,
                           full_scan_below=args.full_scan_below, mode=args.mode)
    path = write_report(args.output_dir, summary, rows, task=args.task, command=" ".join(["python", "-m",
                        "downstream.common.sequence_leakage", *(argv if argv is not None else [])]),
                        reference_audit=audit, provenance=args.provenance)
    print(json.dumps(summary, indent=1))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
