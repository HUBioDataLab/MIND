"""Count how often training sees each dataset and each example, from the sampler's plan.

The batch sampler builds a deterministic plan per epoch from the seed, the epoch and the
chunk metadata (no GPU, no sample loading). This tool drives the real sampler for a range of
epochs, counts the planned visits per example, and writes per-epoch totals, one visit-count
array per domain and a summary (whole run and every N epochs):

    python -m core.seen_counts --config-yaml-path core/pretraining_config_scale_30m.yaml \
        --seed 42 --max-epochs 100 --every 10 --out-dir <new directory>

Scope: it records the PLANNED visits of the train split. It does not read trainer progress, so a
trainer that consumes fewer batches than planned (see the epoch-length note in
Docs/data/DATA_PIPELINE.md) sees less than reported here. Epochs are 0-based sampler epochs, the
value the trainer passes to ``set_epoch`` (the n-th training epoch is sampler epoch n-1).
"""

import argparse
import contextlib
import csv
import io
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from core.pretraining_config import check_yaml_keys, create_pretraining_config, load_config_yaml
from data_loading.improved_dynamic_sampler import ImprovedDynamicBatchSampler

EPOCH_COLUMNS = (
    "epoch", "domain", "samples", "unique", "repeated", "atoms", "available",
    "planned_batches",
)


def _check_supported_config(config) -> None:
    """Refuse configs whose train sampler this tool does not replay."""
    if getattr(config, "max_samples", None) is not None:
        raise ValueError("max_samples is set; seen counts cover full train splits only")
    if not getattr(config, "use_dynamic_batching", False) or not getattr(config, "max_atoms_per_batch", None):
        raise ValueError("config does not use dynamic atom batching; no sampler plan to replay")
    if not getattr(config, "use_improved_sampler", True):
        raise ValueError("use_improved_sampler is false; only ImprovedDynamicBatchSampler is supported")


def build_train_sampler(config):
    """The trainer's own train dataset split and batch sampler for this config (CPU, metadata only)."""
    from core.train_pretrain import _build_train_batch_sampler, load_universal_dataset, split_dataset

    _check_supported_config(config)
    multi_domain = getattr(config, "multi_domain", None) or {}
    is_multi_domain = bool(multi_domain.get("enabled", False))
    dataset = load_universal_dataset(config, config.dataset, config.dataset_download_dir)
    train_dataset, _, _ = split_dataset(dataset, config.seed)
    sampler = _build_train_batch_sampler(
        train_dataset, config, config.max_atoms_per_batch, is_multi_domain, True,
    )
    if not isinstance(sampler, ImprovedDynamicBatchSampler):
        raise ValueError(f"unsupported train sampler {type(sampler).__name__}")
    return sampler


class SeenCounter:
    """Accumulates planned visits per train example for every domain, epoch by epoch."""

    def __init__(self, sampler: ImprovedDynamicBatchSampler):
        if not isinstance(sampler, ImprovedDynamicBatchSampler):
            raise ValueError(f"unsupported sampler {type(sampler).__name__}")
        self.sampler = sampler
        dataset = sampler.dataset
        if sampler.subset_indices is not None:
            self.train_global = np.asarray(sampler.subset_indices, dtype=np.int64)
        else:
            self.train_global = np.arange(len(dataset), dtype=np.int64)
        starts = np.array([r[0] for r in dataset.file_ranges], dtype=np.int64)
        ends = np.array([r[1] for r in dataset.file_ranges], dtype=np.int64)
        if np.any(starts[1:] != ends[:-1]) or (len(starts) and starts[0] != 0):
            raise ValueError("dataset file_ranges are not contiguous from 0")
        self.chunk_starts = starts
        self.chunk_domain = [str(m["dataset_type"]) for m in dataset.chunk_metadata]
        self.domains = sorted(set(self.chunk_domain))
        domain_ids = {d: i for i, d in enumerate(self.domains)}
        self.chunk_domain_id = np.array([domain_ids[d] for d in self.chunk_domain], dtype=np.int64)

        # Per domain: sorted global indices of the train examples (the aligned axis of the counts).
        train_domain = self.chunk_domain_id[self._chunk_of(self.train_global)]
        self.domain_index = {}
        for d in self.domains:
            members = np.sort(self.train_global[train_domain == domain_ids[d]])
            if len(members) != len(np.unique(members)):
                raise ValueError(f"{d}: train split lists an example twice")
            if len(members):
                self.domain_index[d] = members
        self.visits = {d: np.zeros(len(idx), dtype=np.uint32) for d, idx in self.domain_index.items()}
        self.epoch_rows = []
        self.epochs_done = []

    def _chunk_of(self, global_idx: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.chunk_starts, global_idx, side="right") - 1

    def _atoms(self, global_idx: np.ndarray) -> np.ndarray:
        dataset = self.sampler.dataset
        return np.array([dataset.get_sample_metadata(int(i))["num_atoms"] for i in global_idx], dtype=np.int64)

    def plan_epoch(self, epoch: int) -> tuple[np.ndarray, dict]:
        """The real sampler's plan for one epoch: global example indices (with repeats) and its stats."""
        self.sampler.set_epoch(epoch)
        with contextlib.redirect_stdout(io.StringIO()):
            plan = self.sampler._get_batch_plan()
        positions = np.fromiter(itertools.chain.from_iterable(plan), dtype=np.int64)
        stats = self.sampler.plan_stats
        if stats is None or stats.get("epoch") != epoch:
            raise ValueError(f"sampler plan stats do not belong to epoch {epoch}")
        if len(positions) and (positions.min() < 0 or positions.max() >= len(self.train_global)):
            raise ValueError(f"epoch {epoch}: plan holds a position outside the train split")
        stats = dict(stats, num_plan_batches=len(plan))
        return self.train_global[positions], stats

    def add_epoch(self, epoch: int) -> list[dict]:
        """Replay one epoch, add its visits, return its per-domain rows (checked against the sampler)."""
        selected, stats = self.plan_epoch(epoch)
        chunk_domain = self.chunk_domain_id[self._chunk_of(selected)]
        rows = []
        for domain_id, domain in enumerate(self.domains):
            members = selected[chunk_domain == domain_id]
            if not len(members):
                continue
            if domain not in self.domain_index:
                raise ValueError(f"epoch {epoch}: plan selects {domain} examples outside the train split")
            unique, counts = np.unique(members, return_counts=True)
            slot = np.searchsorted(self.domain_index[domain], unique)
            if np.any(self.domain_index[domain][slot] != unique):
                raise ValueError(f"epoch {epoch}: {domain} plan holds an example outside the train split")
            self.visits[domain][slot] += counts.astype(np.uint32)
            row = {
                "epoch": epoch,
                "domain": domain,
                "samples": int(len(members)),
                "unique": int(len(unique)),
                "repeated": int(len(members) - len(unique)),
                "atoms": int((self._atoms(unique) * counts).sum()),
                "available": int(len(self.domain_index[domain])),
                "planned_batches": int(stats["num_plan_batches"]),
            }
            self._check_against_plan_stats(row, stats)
            rows.append(row)
        extra = set(stats["domains"]) - {row["domain"] for row in rows}
        if extra:
            raise ValueError(f"epoch {epoch}: sampler stats list domains with no planned samples: {sorted(extra)}")
        self.epoch_rows.extend(rows)
        self.epochs_done.append(epoch)
        return rows

    @staticmethod
    def _check_against_plan_stats(row: dict, stats: dict) -> None:
        """The recount from the plan must equal the sampler's own plan summary (the line the trainer logs)."""
        planned = stats["domains"].get(row["domain"])
        if planned is None:
            raise ValueError(f"epoch {row['epoch']}: sampler stats have no entry for {row['domain']}")
        expected = {
            "samples": planned["selected_samples"],
            "unique": planned["unique_samples"],
            "repeated": planned["repeated_samples"],
            "atoms": planned["actual_atoms"],
            "available": planned["available_samples"],
        }
        mismatch = {k: (row[k], v) for k, v in expected.items() if row[k] != v}
        if mismatch:
            raise ValueError(
                f"epoch {row['epoch']} {row['domain']}: recount differs from sampler plan stats "
                f"(recount, sampler): {mismatch}"
            )

    def run(self, epochs, every: int | None = None) -> list[dict]:
        """Replay ``epochs``; return summary snapshots after every ``every`` epochs and at the end."""
        epochs = list(epochs)
        snapshots = []
        for position, epoch in enumerate(epochs, start=1):
            self.add_epoch(epoch)
            if (every and position % every == 0) or position == len(epochs):
                snapshots.append(self.snapshot())
        return snapshots

    def snapshot(self) -> dict:
        return {
            "epochs_done": len(self.epochs_done),
            "first_epoch": self.epochs_done[0],
            "last_epoch": self.epochs_done[-1],
            "domains": {d: visit_statistics(v) for d, v in self.visits.items()},
        }

    def epoch_totals(self) -> list[dict]:
        return list(self.epoch_rows)

    def write(self, out_dir: Path, meta: dict, snapshots: list[dict], with_mol_ids: bool = False) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dataset = self.sampler.dataset
        with open(out_dir / "epoch_totals.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=EPOCH_COLUMNS)
            writer.writeheader()
            writer.writerows(self.epoch_rows)
        chunks = [
            {"chunk_index": i, "path": str(path), "domain": self.chunk_domain[i],
             "global_start": int(dataset.file_ranges[i][0]), "global_end": int(dataset.file_ranges[i][1]),
             "split_tag": (getattr(dataset, "chunk_split_tags", None) or [None] * len(dataset.file_ranges))[i]}
            for i, path in enumerate(dataset.chunk_pt_files)
        ]
        with open(out_dir / "chunks.json", "w") as handle:
            json.dump(chunks, handle, indent=1)
        for domain, visits in self.visits.items():
            members = self.domain_index[domain]
            chunk_index = self._chunk_of(members)
            arrays = {
                "global_index": members.astype(np.uint32),
                "chunk_index": chunk_index.astype(np.uint32),
                "local_index": (members - self.chunk_starts[chunk_index]).astype(np.uint32),
                "visits": visits.astype(_smallest_uint(int(visits.max()) if len(visits) else 0)),
            }
            if with_mol_ids:
                arrays["mol_id"] = self._mol_ids(chunk_index, arrays["local_index"])
            np.savez_compressed(out_dir / f"visits_{domain}.npz", **arrays)
        summary = {
            "meta": meta,
            "whole_run": snapshots[-1] if snapshots else None,
            "snapshots": snapshots,
        }
        with open(out_dir / "summary.json", "w") as handle:
            json.dump(summary, handle, indent=1)

    def _mol_ids(self, chunk_index: np.ndarray, local_index: np.ndarray) -> np.ndarray:
        by_chunk = {}
        ids = []
        for chunk, local in zip(chunk_index.tolist(), local_index.tolist()):
            if chunk not in by_chunk:
                samples = self.sampler.dataset.chunk_metadata[chunk].get("samples")
                if samples is None or any("mol_id" not in s for s in samples):
                    raise ValueError(f"chunk {chunk} metadata has no mol_id for every sample")
                by_chunk[chunk] = {int(s["idx"]): s["mol_id"] for s in samples}
            ids.append(by_chunk[chunk][local])
        return np.array(ids)


def _smallest_uint(maximum: int):
    for dtype in (np.uint8, np.uint16, np.uint32):
        if maximum <= np.iinfo(dtype).max:
            return dtype
    raise ValueError(f"visit count {maximum} does not fit uint32")


def visit_statistics(visits: np.ndarray) -> dict:
    """Histogram and totals of per-example visit counts for one domain."""
    n = int(len(visits))
    histogram = np.bincount(visits.astype(np.int64)) if n else np.zeros(1, dtype=np.int64)
    never = int(histogram[0])
    total = int(visits.sum(dtype=np.int64))
    return {
        "n_examples": n,
        "total_visits": total,
        "mean_passes": total / n if n else 0.0,
        "coverage_fraction": (n - never) / n if n else 0.0,
        "never_seen": never,
        "max_visits": int(len(histogram) - 1),
        "histogram": {str(k): int(c) for k, c in enumerate(histogram) if c},
    }


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def summary_lines(snapshots: list[dict]) -> list[str]:
    lines = []
    for snap in snapshots:
        for domain, s in snap["domains"].items():
            lines.append(
                f"SEEN_SUMMARY: epochs={snap['epochs_done']} domain={domain} "
                f"examples={s['n_examples']} total_visits={s['total_visits']} "
                f"mean_passes={s['mean_passes']:.4f} coverage={s['coverage_fraction']:.4f} "
                f"never_seen={s['never_seen']} max_visits={s['max_visits']}"
            )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config-yaml-path", required=True)
    parser.add_argument("--seed", type=int, default=None, help="run seed (default: the config seed)")
    parser.add_argument("--max-epochs", type=int, default=None, help="epochs to replay (default: config max_epochs)")
    parser.add_argument("--first-epoch", type=int, default=0, help="first 0-based sampler epoch")
    parser.add_argument("--max-atoms-per-batch", type=int, default=None)
    parser.add_argument("--every", type=int, default=10, help="summary snapshot every N epochs")
    parser.add_argument("--out-dir", required=True, help="new or empty output directory")
    parser.add_argument("--mol-ids", action="store_true", help="also store each example's mol_id")
    args = parser.parse_args()
    if args.first_epoch < 0 or args.every < 1:
        parser.error("--first-epoch must be >= 0 and --every >= 1")
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        parser.error(f"--out-dir {out_dir} is not empty; refusing to overwrite")

    config_dict = load_config_yaml(args.config_yaml_path)
    check_yaml_keys(config_dict, args.config_yaml_path)
    if args.seed is not None:
        config_dict["seed"] = args.seed
    if args.max_epochs is not None:
        config_dict["max_epochs"] = args.max_epochs
    if args.max_atoms_per_batch is not None:
        config_dict["max_atoms_per_batch"] = args.max_atoms_per_batch
    config = create_pretraining_config(**config_dict)
    epochs = range(args.first_epoch, args.first_epoch + int(config.max_epochs))

    counter = SeenCounter(build_train_sampler(config))
    snapshots = counter.run(epochs, every=args.every)
    meta = {
        "config": args.config_yaml_path,
        "seed": config.seed,
        "first_epoch": epochs.start,
        "epochs": len(epochs),
        "max_atoms_per_batch": config.max_atoms_per_batch,
        "git_commit": _git_commit(),
        "scope": "planned visits of the train split; trainer consumption not verified",
    }
    counter.write(out_dir, meta, snapshots, with_mol_ids=args.mol_ids)
    for line in summary_lines(snapshots[-1:]):
        print(line)
    print(f"SEEN_OUT: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
