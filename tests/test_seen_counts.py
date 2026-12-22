"""Seen-count tool: visit counts must equal a brute-force walk of the real sampler plan."""

import csv
import json
import random
import sys
from collections import Counter
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from torch.utils.data import Subset

from core import seen_counts
from core.seen_counts import SeenCounter, visit_statistics
from data_loading.improved_dynamic_sampler import ImprovedDynamicBatchSampler
from tests.test_dynamic_sampler_epoch_plan import _metadata_dataset, _sampler

CHUNKS = [
    ("protein", [100, 120, 90, 110, 100, 130, 95, 105]),
    ("protein", [100, 80, 120, 100]),
    ("rna", [50, 60, 55]),
    ("unimol", [10, 12, 8, 9, 11, 10] * 10),
    ("unimol", [10] * 30),
]
OPTIONS = dict(
    max_atoms_per_batch=400,
    epoch_atom_budget=2000,
    epoch_num_batches=12,
    domain_atom_weights={"protein": 50, "rna": 20, "unimol": 30},
    seed=7,
)


def _train_subset(dataset):
    """A shuffled train subset that leaves some examples out, like a real split."""
    indices = [i for i in range(len(dataset)) if i % 7 != 3]
    random.Random(1).shuffle(indices)
    return Subset(dataset, indices)


def _fresh_sampler(dataset, subset, **overrides):
    return _sampler(ImprovedDynamicBatchSampler, subset, **{**OPTIONS, **overrides})


def _brute_force(dataset, subset, epochs, **overrides):
    """Visits per global example from list(sampler), one new sampler per epoch."""
    visits = Counter()
    per_epoch = []
    for epoch in epochs:
        sampler = _fresh_sampler(dataset, subset, **overrides)
        sampler.set_epoch(epoch)
        flat = [subset.indices[pos] for batch in sampler for pos in batch]
        visits.update(flat)
        per_epoch.append(Counter(flat))
    return visits, per_epoch


def _counter(dataset, subset, **overrides):
    return SeenCounter(_fresh_sampler(dataset, subset, **overrides))


def _visits_by_global(counter):
    return {
        int(g): int(v)
        for domain, members in counter.domain_index.items()
        for g, v in zip(members, counter.visits[domain])
    }


def test_counts_equal_brute_force_enumeration_of_the_plan():
    dataset = _metadata_dataset(CHUNKS)
    subset = _train_subset(dataset)
    counter = _counter(dataset, subset)
    counter.run(range(6))
    expected, per_epoch = _brute_force(dataset, subset, range(6))

    got = _visits_by_global(counter)
    assert {g: v for g, v in got.items() if v} == dict(expected)
    assert set(got) == set(subset.indices)  # zeros are kept: never-seen examples stay on the axis

    for row in counter.epoch_totals():
        flat = per_epoch[row["epoch"]]
        members = [g for g in flat if _domain_of(dataset, g) == row["domain"]]
        assert row["samples"] == sum(flat[g] for g in members)
        assert row["unique"] == len(members)
        assert row["repeated"] == row["samples"] - row["unique"]
        assert row["atoms"] == sum(
            flat[g] * dataset.sample_metadata_index[g]["num_atoms"] for g in members
        )
        assert row["planned_batches"] == OPTIONS["epoch_num_batches"]


def _domain_of(dataset, global_idx):
    return dataset.sample_metadata_index[global_idx]["dataset_type"]


def test_cycled_short_domain_counts_repeats():
    dataset = _metadata_dataset(CHUNKS)
    subset = _train_subset(dataset)
    counter = _counter(dataset, subset)
    counter.run(range(3))
    rna_rows = [r for r in counter.epoch_totals() if r["domain"] == "rna"]
    assert any(r["repeated"] > 0 for r in rna_rows)  # RNA quota exceeds its pool
    assert counter.visits["rna"].max() > 1


def test_replay_is_deterministic_and_seed_dependent():
    dataset = _metadata_dataset(CHUNKS)
    subset = _train_subset(dataset)
    first = _counter(dataset, subset)
    first.run(range(5))
    second = _counter(dataset, subset)
    second.run(range(5))
    assert first.epoch_totals() == second.epoch_totals()
    for domain in first.visits:
        assert np.array_equal(first.visits[domain], second.visits[domain])

    other = _counter(dataset, subset, seed=8)
    other.run(range(5))
    assert any(
        not np.array_equal(first.visits[d], other.visits[d]) for d in first.visits
    )


def test_epoch_offsets_add_up():
    dataset = _metadata_dataset(CHUNKS)
    subset = _train_subset(dataset)
    whole = _counter(dataset, subset)
    whole.run(range(6))
    head, tail = _counter(dataset, subset), _counter(dataset, subset)
    head.run(range(0, 3))
    tail.run(range(3, 6))
    assert tail.epochs_done == [3, 4, 5]
    for domain in whole.visits:
        assert np.array_equal(whole.visits[domain], head.visits[domain] + tail.visits[domain])
    # a later epoch is a different plan, not a copy of epoch 0
    epoch0, epoch3 = _counter(dataset, subset), _counter(dataset, subset)
    epoch0.run([0])
    epoch3.run([3])
    assert any(not np.array_equal(epoch0.visits[d], epoch3.visits[d]) for d in epoch0.visits)


def test_snapshots_every_n_epochs_and_histogram():
    dataset = _metadata_dataset(CHUNKS)
    subset = _train_subset(dataset)
    counter = _counter(dataset, subset)
    snapshots = counter.run(range(5), every=2)
    assert [s["epochs_done"] for s in snapshots] == [2, 4, 5]
    final = snapshots[-1]["domains"]["rna"]
    visits = counter.visits["rna"]
    assert final["n_examples"] == len(visits)
    assert final["total_visits"] == int(visits.sum())
    assert final["mean_passes"] == pytest.approx(visits.sum() / len(visits))
    assert sum(final["histogram"].values()) == len(visits)
    assert final["coverage_fraction"] == pytest.approx((visits > 0).mean())
    stats = visit_statistics(np.array([0, 0, 1, 3, 3, 3], dtype=np.uint32))
    assert stats["histogram"] == {"0": 2, "1": 1, "3": 3}
    assert stats["never_seen"] == 2 and stats["max_visits"] == 3
    assert stats["coverage_fraction"] == pytest.approx(4 / 6)


def test_written_files_align_with_the_dataset_index(tmp_path):
    dataset = _metadata_dataset(CHUNKS)
    subset = _train_subset(dataset)
    counter = _counter(dataset, subset)
    snapshots = counter.run(range(3), every=3)
    counter.write(tmp_path, {"seed": 7}, snapshots)

    with open(tmp_path / "epoch_totals.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(counter.epoch_totals())
    chunks = json.loads((tmp_path / "chunks.json").read_text())
    assert [c["domain"] for c in chunks] == [d for d, _ in CHUNKS]
    assert json.loads((tmp_path / "summary.json").read_text())["whole_run"]["epochs_done"] == 3
    for domain in counter.visits:
        data = np.load(tmp_path / f"visits_{domain}.npz")
        assert np.array_equal(data["visits"], counter.visits[domain])
        assert data["visits"].dtype == np.uint8
        for g, c, local in zip(data["global_index"], data["chunk_index"], data["local_index"]):
            start, end = dataset.file_ranges[c][:2]
            assert start + local == g and start <= g < end
            assert chunks[c]["domain"] == domain


def test_outside_train_split_and_stats_mismatch_fail_loud():
    dataset = _metadata_dataset(CHUNKS)
    subset = _train_subset(dataset)
    counter = _counter(dataset, subset)
    real_plan = counter.plan_epoch

    def bad_stats(epoch):
        selected, stats = real_plan(epoch)
        domains = {d: dict(s) for d, s in stats["domains"].items()}
        domains["rna"]["selected_samples"] += 1
        return selected, dict(stats, domains=domains)

    with mock.patch.object(counter, "plan_epoch", side_effect=bad_stats):
        with pytest.raises(ValueError, match="recount differs from sampler plan stats"):
            counter.add_epoch(0)

    counter = _counter(dataset, subset)
    held_out = next(i for i in range(len(dataset)) if i not in set(subset.indices))
    with mock.patch.object(
        counter, "plan_epoch",
        return_value=(np.array([held_out]), {"domains": {}, "num_plan_batches": 1}),
    ):
        with pytest.raises(ValueError, match="outside the train split"):
            counter.add_epoch(0)


def test_unsupported_samplers_and_configs_are_refused():
    with pytest.raises(ValueError, match="unsupported sampler"):
        SeenCounter(object())
    good = dict(max_samples=None, use_dynamic_batching=True, max_atoms_per_batch=100, use_improved_sampler=True)
    seen_counts._check_supported_config(SimpleNamespace(**good))
    for override, message in (
        ({"max_samples": 10}, "max_samples"),
        ({"use_dynamic_batching": False}, "dynamic atom batching"),
        ({"max_atoms_per_batch": None}, "dynamic atom batching"),
        ({"use_improved_sampler": False}, "use_improved_sampler"),
    ):
        with pytest.raises(ValueError, match=message):
            seen_counts._check_supported_config(SimpleNamespace(**{**good, **override}))


def test_main_refuses_a_non_empty_output_directory(tmp_path):
    (tmp_path / "old.txt").write_text("x")
    argv = ["seen_counts", "--config-yaml-path", "unused.yaml", "--out-dir", str(tmp_path)]
    with mock.patch.object(sys, "argv", argv), pytest.raises(SystemExit):
        seen_counts.main()
