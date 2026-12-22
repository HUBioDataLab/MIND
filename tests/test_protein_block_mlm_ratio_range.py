"""Training-only per-graph protein block-mask ratio range (``protein_block_mlm_ratio_range``).

CPU tests on production-shaped graphs (``z``, ``block_idx``, ``dataset_type``, 14 slots per residue). They check that
the key off changes nothing, that training draws a ratio per graph inside the range, that validation keeps the fixed
ratio, that masks stay complete residues, that the other domains are untouched, and that invalid values are refused.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Batch, Data

from core.pretraining_config import (
    check_yaml_keys,
    create_pretraining_config,
    load_config_yaml,
    normalize_protein_block_mlm_ratio_range,
)
from core.pretraining_model import PretrainingESAModel

CORE = Path(__file__).resolve().parents[1] / "core"
SLOTS = 14
FIXED_RATIO = 0.15


class _Harness:
    _ensure_mlm_attributes = PretrainingESAModel._ensure_mlm_attributes
    _graph_dtype_list = staticmethod(PretrainingESAModel._graph_dtype_list)

    def __init__(self, **overrides):
        values = dict(
            pretraining_tasks=["mlm"],
            protein_block_mlm=True,
            protein_block_mlm_ratio=FIXED_RATIO,
            rna_block_mlm=True,
            rna_block_mlm_ratio=0.25,
            mlm_mask_ratio=0.15,
            seed=7,
        )
        values.update(overrides)
        self.config = SimpleNamespace(**values)


def _protein(num_residues: int, seed: int = 0) -> Data:
    generator = torch.Generator().manual_seed(seed)
    return Data(
        pos=torch.zeros((num_residues * SLOTS, 3)),
        z=torch.randint(1, 9, (num_residues * SLOTS,), generator=generator),
        block_idx=torch.arange(num_residues).repeat_interleave(SLOTS),
        dataset_type="pdb",
    )


def _rna(num_nucleotides: int) -> Data:
    return Data(
        pos=torch.zeros((num_nucleotides * 23, 3)),
        z=torch.full((num_nucleotides * 23,), 7, dtype=torch.long),
        block_idx=torch.arange(num_nucleotides).repeat_interleave(23),
        dataset_type="rna",
    )


def _unimol(num_atoms: int) -> Data:
    return Data(
        pos=torch.zeros((num_atoms, 3)),
        z=torch.full((num_atoms,), 6, dtype=torch.long),
        block_idx=torch.arange(num_atoms),
        dataset_type="unimol",
    )


def _protein_batch(sizes) -> Batch:
    return Batch.from_data_list([_protein(size, seed=i) for i, size in enumerate(sizes)])


def _masked_residue_fractions(batch: Batch, protein_graphs=None):
    """Per graph: (masked residues, residues), checking every residue is fully masked or fully visible."""
    fractions = []
    graph_ids = range(batch.num_graphs) if protein_graphs is None else protein_graphs
    for graph in graph_ids:
        nodes = (batch.batch == graph).nonzero().flatten()
        blocks = batch.block_idx[nodes]
        masked = batch.mlm_mask[nodes]
        masked_blocks = torch.unique(blocks[masked])
        visible_blocks = torch.unique(blocks[~masked])
        assert not set(masked_blocks.tolist()) & set(visible_blocks.tolist()), "a residue is only partly masked"
        fractions.append((masked_blocks.numel(), torch.unique(blocks).numel()))
    return fractions


def _train_masks(harness, batch, seed=123):
    torch.manual_seed(seed)
    harness._ensure_mlm_attributes(batch, batch_idx=0, is_validation=False)
    return batch.mlm_mask.clone()


# Masks of the code before the key existed (commit 079bcce) for _default_off_batch() and torch.manual_seed(123).
GOLDEN_MASKED_NODE_INDEX_SUM = 271440
GOLDEN_MASKED_NODE_COUNT = 311


def _default_off_batch() -> Batch:
    return Batch.from_data_list([_protein(40, 1), _rna(12), _unimol(30), _protein(55, 2), _protein(23, 3)])


@pytest.mark.parametrize("override", [{}, {"protein_block_mlm_ratio_range": None}])
def test_default_off_masks_equal_the_code_before_the_key_existed(override):
    harness = _Harness(**override)
    mask = _train_masks(harness, _default_off_batch())
    indices = mask.nonzero().flatten()
    assert int(indices.numel()) == GOLDEN_MASKED_NODE_COUNT
    assert int(indices.sum()) == GOLDEN_MASKED_NODE_INDEX_SUM


def test_default_off_training_masks_match_with_and_without_the_attribute():
    absent = _train_masks(_Harness(), _default_off_batch(), seed=5)
    none = _train_masks(_Harness(protein_block_mlm_ratio_range=None), _default_off_batch(), seed=5)
    assert torch.equal(absent, none)


def test_default_off_consumes_no_extra_random_numbers():
    harness = _Harness(protein_block_mlm_ratio_range=None)
    torch.manual_seed(11)
    harness._ensure_mlm_attributes(_protein_batch([30, 30]), batch_idx=0, is_validation=False)
    after_off = torch.rand(1).item()
    reference = _Harness()
    torch.manual_seed(11)
    reference._ensure_mlm_attributes(_protein_batch([30, 30]), batch_idx=0, is_validation=False)
    assert torch.rand(1).item() == after_off


def test_training_ratio_is_drawn_per_graph_inside_the_range_and_varies():
    low, high = 0.15, 0.50
    sizes = [200] * 300
    harness = _Harness(protein_block_mlm_ratio_range=(low, high))
    batch = _protein_batch(sizes)
    _train_masks(harness, batch)
    fractions = _masked_residue_fractions(batch)
    ratios = [masked / total for masked, total in fractions]
    assert all(low - 1.0 / 200 <= ratio <= high for ratio in ratios)
    assert all(masked == max(1, int(total * (masked / total) + 1e-9)) for masked, total in fractions)
    assert len({masked for masked, _ in fractions}) > 50, "ratios do not vary across graphs"
    assert abs(sum(ratios) / len(ratios) - (low + high) / 2) < 0.03
    assert min(ratios) < low + 0.05 and max(ratios) > high - 0.05


def test_training_without_the_range_keeps_the_fixed_ratio_for_every_graph():
    batch = _protein_batch([200] * 5)
    _train_masks(_Harness(), batch)
    assert {masked for masked, _ in _masked_residue_fractions(batch)} == {int(200 * FIXED_RATIO)}


def test_validation_keeps_the_fixed_ratio_and_the_same_masks_with_the_range_set():
    sizes = [200, 90, 41]
    with_range = _Harness(protein_block_mlm_ratio_range=(0.15, 0.50))
    without = _Harness()
    batch_a, batch_b = _protein_batch(sizes), _protein_batch(sizes)
    torch.manual_seed(1)
    with_range._ensure_mlm_attributes(batch_a, batch_idx=4, is_validation=True)
    torch.manual_seed(999)
    without._ensure_mlm_attributes(batch_b, batch_idx=4, is_validation=True)
    assert torch.equal(batch_a.mlm_mask, batch_b.mlm_mask)
    for (masked, total), size in zip(_masked_residue_fractions(batch_a), sizes):
        assert masked == max(1, int(size * FIXED_RATIO))


def test_validation_masks_do_not_depend_on_prior_training_draws():
    harness = _Harness(protein_block_mlm_ratio_range=(0.15, 0.50))
    first = _protein_batch([60, 80])
    harness._ensure_mlm_attributes(first, batch_idx=2, is_validation=True)
    _train_masks(harness, _protein_batch([60, 80]), seed=77)
    second = _protein_batch([60, 80])
    harness._ensure_mlm_attributes(second, batch_idx=2, is_validation=True)
    assert torch.equal(first.mlm_mask, second.mlm_mask)


def test_per_graph_evaluation_seeds_keep_the_fixed_ratio_with_the_range_set():
    harness = _Harness(protein_block_mlm_ratio_range=(0.15, 0.50))
    batch = _protein_batch([120, 120])
    batch.eval_mask_seed = torch.tensor([5, 6])
    harness._ensure_mlm_attributes(batch, batch_idx=0, is_validation=True)
    assert {masked for masked, _ in _masked_residue_fractions(batch)} == {int(120 * FIXED_RATIO)}


def test_masked_types_and_original_types_follow_complete_residue_blocks():
    harness = _Harness(protein_block_mlm_ratio_range=(0.40, 0.50))
    batch = _protein_batch([50, 70])
    reference = batch.z.clone()
    _train_masks(harness, batch)
    fractions = _masked_residue_fractions(batch)
    assert all(masked >= int(total * 0.40) for masked, total in fractions), "the range was not applied"
    assert torch.equal(batch.original_types, reference)
    assert bool((batch.masked_types[batch.mlm_mask] == 0).all())
    assert torch.equal(batch.masked_types[~batch.mlm_mask], reference[~batch.mlm_mask])


def test_exact_block_eligibility_is_still_honoured_with_the_range_set():
    harness = _Harness(
        protein_block_mlm_ratio_range=(0.40, 0.50),
        geometry_neutral_virtual_slots={"enabled": True, "protein": True, "rna": False},
    )
    batch = _protein_batch([100, 100])
    reason = torch.zeros(batch.z.numel(), dtype=torch.long)
    ineligible_blocks = torch.arange(0, 100, 2)  # every second residue of both graphs carries a reason bit
    for graph in range(2):
        nodes = (batch.batch == graph).nonzero().flatten()
        hit = torch.isin(batch.block_idx[nodes], ineligible_blocks)
        reason[nodes[hit]] = 1
    batch.template_reason_bits = reason
    _train_masks(harness, batch)
    assert not bool(batch.mlm_mask[reason != 0].any())
    fractions = _masked_residue_fractions(batch)
    # 50 eligible residues per graph: the ratio is applied to the eligible blocks only
    assert all(int(50 * 0.40) <= masked <= int(50 * 0.50) for masked, _ in fractions)


def test_rna_and_unimol_masks_keep_their_counts_with_the_range_set():
    def counts(harness):
        batch = Batch.from_data_list([_protein(60, 1), _rna(40), _unimol(200), _rna(33)])
        _train_masks(harness, batch)
        return [int(batch.mlm_mask[batch.batch == graph].sum()) for graph in (1, 2, 3)]

    assert counts(_Harness(protein_block_mlm_ratio_range=(0.15, 0.50))) == counts(_Harness())


def test_a_non_protein_graph_never_receives_a_protein_ratio():
    harness = _Harness(protein_block_mlm_ratio_range=(0.5, 0.5))
    batch = Batch.from_data_list([_rna(40)])
    _train_masks(harness, batch)
    assert int(batch.mlm_mask.sum()) == int(40 * 0.25) * 23


# ---- config contract ------------------------------------------------------------------------------------------


def test_normalize_accepts_off_and_valid_pairs():
    assert normalize_protein_block_mlm_ratio_range(None) is None
    assert normalize_protein_block_mlm_ratio_range([0.15, 0.5]) == (0.15, 0.5)
    assert normalize_protein_block_mlm_ratio_range((0.3, 0.3)) == (0.3, 0.3)


@pytest.mark.parametrize("value, error", [
    ([0.5, 0.15], ValueError),
    ([0.0, 0.5], ValueError),
    ([-0.1, 0.5], ValueError),
    ([0.15, 1.0], ValueError),
    ([0.15, 1.5], ValueError),
    ([0.15], TypeError),
    ([0.1, 0.2, 0.3], TypeError),
    (0.3, TypeError),
    ("0.15,0.5", TypeError),
    ({"low": 0.1, "high": 0.2}, TypeError),
    ([True, 0.5], TypeError),
    (["0.15", 0.5], TypeError),
    ([float("nan"), 0.5], TypeError),
    ([0.15, float("inf")], TypeError),
])
def test_normalize_refuses_invalid_values(value, error):
    with pytest.raises(error, match="protein_block_mlm_ratio_range"):
        normalize_protein_block_mlm_ratio_range(value)


def test_create_config_normalises_and_refuses_invalid_combinations():
    config = create_pretraining_config(
        protein_block_mlm=True, pretraining_tasks=["mlm"], protein_block_mlm_ratio_range=[0.15, 0.5]
    )
    assert config.protein_block_mlm_ratio_range == (0.15, 0.5)
    assert create_pretraining_config().protein_block_mlm_ratio_range is None
    with pytest.raises(ValueError, match="requires protein_block_mlm=true"):
        create_pretraining_config(
            protein_block_mlm=False, pretraining_tasks=["mlm"], protein_block_mlm_ratio_range=[0.15, 0.5]
        )
    with pytest.raises(ValueError, match="requires the mlm task"):
        create_pretraining_config(
            protein_block_mlm=True, pretraining_tasks=["long_range_distance"],
            protein_block_mlm_ratio_range=[0.15, 0.5],
        )
    with pytest.raises(ValueError, match="0 < low <= high < 1"):
        create_pretraining_config(
            protein_block_mlm=True, pretraining_tasks=["mlm"], protein_block_mlm_ratio_range=[0.6, 0.2]
        )


def test_maskrange_overlay_changes_exactly_one_functional_key_of_the_30m_base(monkeypatch):
    monkeypatch.setenv("MIND_DATA_ROOT", "/data/x")
    base = load_config_yaml(CORE / "pretraining_config_scale_30m.yaml")
    overlay = load_config_yaml(CORE / "pretraining_config_scale_30m_maskrange.yaml")
    check_yaml_keys(overlay, "overlay")
    differing = {key for key in set(base) | set(overlay) if base.get(key) != overlay.get(key)}
    assert differing == {"wandb_run_name", "protein_block_mlm_ratio_range"}
    assert base["protein_block_mlm_ratio_range"] is None
    assert overlay["protein_block_mlm_ratio_range"] == [0.15, 0.50]
    assert overlay["protein_block_mlm_ratio"] == 0.15
    assert create_pretraining_config(**overlay).protein_block_mlm_ratio_range == (0.15, 0.5)
    assert create_pretraining_config(**base).protein_block_mlm_ratio_range is None
