"""Contract tests of the COCONUT counterfactual evaluation modes.

COCONUT masks an atom by token 0 only; its position, radius edges, distances and explicit bonds stay
visible, so the masked element could be read from bond lengths or valence instead of the molecule.
The ``coconut_*`` modes (core/coconut_counterfactual.py) remove one channel at a time at evaluation
time. Unit tests use tiny synthetic molecules with explicit bonds whose geometry depends on the
element; the model-level tests reuse the tiny four-domain CPU split of ``test_evaluate_pretrain``
and assert on the tensors the encoder actually receives.
"""

import copy
import json

import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.data.batch import Batch

import test_evaluate_pretrain as tev
from core import evaluate_pretrain as ev
from core.pretraining_model import PretrainingESAModel

MODES = ("coconut_geometry_hidden", "coconut_topology_hidden", "coconut_context_shuffle")
HIDE_MODES = MODES[:2]
RADIUS = 2.7


def cc():
    import core.coconut_counterfactual as module
    return module


def cfe():
    import core.counterfactual_eval as module
    return module


# ---------------------------------------------------------------------------
# Synthetic molecules (unit level)
# ---------------------------------------------------------------------------

ELEMENTS = {"C": 6, "N": 7, "O": 8, "S": 16}
TEMPLATE = torch.tensor([[1.3 * i, 0.4 * (-1) ** i, 0.1 * i] for i in range(7)])


def _radius_edges(pos, cutoff=RADIUS):
    n = pos.size(0)
    src, dst = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    keep = (src != dst) & ((pos[src] - pos[dst]).norm(dim=-1) < cutoff)
    return torch.stack((src[keep], dst[keep]))


def _bonds(pairs):
    forward = torch.tensor(pairs, dtype=torch.long).t()
    return torch.cat((forward, forward.flip(0)), dim=1)


CHAIN = [(i, i + 1) for i in range(6)]


def _graph(symbols=("C", "N", "O", "S", "C", "N", "O"), shift=None, pairs=CHAIN):
    """One molecule: chain bonds, radius edges from the (optionally shifted) positions."""
    pos = TEMPLATE.clone()
    if shift is not None:
        pos[shift[0]] += torch.tensor(shift[1])
    return {"z": torch.tensor([ELEMENTS[s] for s in symbols]), "pos": pos,
            "edge_index": _radius_edges(pos), "bonds": _bonds(pairs)}


def _pack(graphs, domains, masked, seeds=None, bond_flags=None):
    """Concatenate graphs into the keyword arguments of apply_coconut_counterfactual (masked z is 0)."""
    sizes = [g["z"].numel() for g in graphs]
    offsets = torch.cumsum(torch.tensor([0, *sizes]), 0)
    batch_mapping = torch.cat([torch.full((n,), i) for i, n in enumerate(sizes)])
    edges = torch.cat([g["edge_index"] + offsets[i] for i, g in enumerate(graphs)], dim=1)
    bonds = torch.cat([g["bonds"] + offsets[i] for i, g in enumerate(graphs)], dim=1)
    z = torch.cat([g["z"] for g in graphs])
    mlm_mask = torch.zeros(z.numel(), dtype=torch.bool)
    for i, local in enumerate(masked):
        for j in local:
            mlm_mask[offsets[i] + j] = True
    z = z.masked_fill(mlm_mask, 0)
    flags = torch.tensor(bond_flags if bond_flags is not None else [g["bonds"].numel() > 0 for g in graphs])
    return {
        "z": z, "pos": torch.cat([g["pos"] for g in graphs]), "edge_index": edges,
        "attention_edge_index": edges.clone(), "bond_edge_index": bonds, "has_explicit_bonds": flags,
        "batch_mapping": batch_mapping, "mlm_mask": mlm_mask, "graph_domains": list(domains),
        "eval_mask_seeds": seeds or [101 + i for i in range(len(graphs))],
        "mol_ids": [f"m{i}" for i in range(len(graphs))],
    }


def _apply(mode, inputs):
    settings = cfe().build_counterfactual_settings(mode, None)
    return settings, cc().apply_coconut_counterfactual(settings, **_arguments(inputs))


def _pairs(edge_index):
    return {(int(a), int(b)) for a, b in edge_index.t().tolist()}


def _touching(edge_index, nodes):
    return nodes[edge_index[0]] | nodes[edge_index[1]]


def _mixed_inputs():
    graphs = [_graph(), _graph(("O", "N", "C", "S", "S", "C", "N")), _graph(), _graph()]
    inputs = _pack(graphs, ("coconut", "coconut", "unimol", "protein"), masked=[(2,), (1, 4), (3,), (0,)])
    inputs["coconut_masked"] = inputs["mlm_mask"] & (inputs["batch_mapping"] < 2)  # test helper, not an argument
    return inputs


def _arguments(inputs):
    return {k: v for k, v in inputs.items() if k != "coconut_masked"}


# ---------------------------------------------------------------------------
# Modes and settings
# ---------------------------------------------------------------------------


def test_modes_are_registered_for_coconut_only():
    for mode in MODES:
        assert mode in cfe().COUNTERFACTUAL_MODES
        assert cfe().build_counterfactual_settings(mode, None).domains == ("coconut",)
        for domains in (("unimol",), ("protein",), ("rna",), ("coconut", "unimol"), ()):
            with pytest.raises(ValueError, match="domain"):
                cfe().build_counterfactual_settings(mode, None, domains=domains)
        with pytest.raises(ValueError, match="sigma"):
            cfe().build_counterfactual_settings(mode, 1.0)


def test_the_unimol_entry_point_refuses_a_coconut_mode_and_the_other_way_round():
    settings = cfe().build_counterfactual_settings("coconut_geometry_hidden", None)
    inputs = _mixed_inputs()
    unimol_args = {k: inputs[k] for k in ("pos", "edge_index", "attention_edge_index", "batch_mapping", "mlm_mask",
                                          "graph_domains", "eval_mask_seeds")}
    with pytest.raises(ValueError, match="apply_coconut_counterfactual"):
        cfe().apply_counterfactual(settings, **unimol_args)
    unimol_settings = cfe().build_counterfactual_settings("esa_edges_remove", None)
    with pytest.raises(TypeError, match="coconut"):
        cc().apply_coconut_counterfactual(unimol_settings, **_arguments(inputs))
    with pytest.raises(TypeError):
        cc().apply_coconut_counterfactual(None, **inputs)


# ---------------------------------------------------------------------------
# (b) coconut_geometry_hidden: what the encoder and ESA receive
# ---------------------------------------------------------------------------


def test_geometry_hidden_removes_position_and_distance_channels_and_keeps_binary_bonds():
    inputs = _mixed_inputs()
    masked = inputs["coconut_masked"]
    settings, out = _apply("coconut_geometry_hidden", inputs)
    target = torch.isin(inputs["batch_mapping"], torch.tensor([0, 1]))
    # position channel: the constant 0, visible atoms centred on their own centroid
    assert torch.equal(out.pos[masked], torch.zeros(int(masked.sum()), 3))
    for graph in (0, 1):
        visible = (inputs["batch_mapping"] == graph) & ~masked
        assert torch.allclose(out.pos[visible].mean(0), torch.zeros(3), atol=1e-6)
    # radius edges: none with a masked endpoint, all others unchanged (order kept)
    assert not bool(_touching(out.edge_index, masked).any())
    keep = ~_touching(inputs["edge_index"], masked)
    assert torch.equal(out.edge_index, inputs["edge_index"][:, keep])
    # ESA edges at masked atoms are exactly the explicit bonds of those atoms, in both directions
    at_masked = out.attention_edge_index[:, _touching(out.attention_edge_index, masked)]
    bonds_at_masked = inputs["bond_edge_index"][:, _touching(inputs["bond_edge_index"], masked)]
    assert _pairs(at_masked) == _pairs(bonds_at_masked)
    assert at_masked.size(1) == len(_pairs(at_masked))  # no duplicate column
    # the encoder keeps the full explicit bond list (bond degree of the masked atoms stays visible)
    assert torch.equal(out.bond_edge_index, inputs["bond_edge_index"])
    # element token: unchanged (the mask token stays 0)
    assert torch.equal(out.z, inputs["z"])
    # a radius-only neighbour of a masked atom (second neighbour on the chain) is gone from ESA
    assert (1, 3) not in _pairs(at_masked) and (1, 3) in _pairs(inputs["edge_index"])
    # graphs of other domains are untouched, including their raw positions
    other = ~target
    assert torch.equal(out.pos[other], inputs["pos"][other])
    assert settings.stats["masked_atoms"] == int(masked.sum())
    assert settings.stats["atoms_hidden"] == settings.stats["masked_atoms"]
    assert settings.stats["graphs"] == 2


def test_geometry_hidden_output_does_not_depend_on_the_masked_atoms_position_or_element():
    """The masked atom is an 'O' in one molecule and shifted ('S'-like bond lengths) in the other."""
    a = _graph(("C", "C", "O", "C", "C", "C", "C"))
    b = _graph(("C", "C", "S", "C", "C", "C", "C"), shift=(2, (0.45, 0.2, -0.1)))
    assert _pairs(a["edge_index"]) != _pairs(b["edge_index"]), "precondition: the radius graphs at the masked atom differ"
    inputs_a, inputs_b = _pack([a], ["coconut"], [(2,)]), _pack([b], ["coconut"], [(2,)])
    assert torch.equal(inputs_a["z"], inputs_b["z"])  # the token is 0 in both: the element is only in the geometry
    assert not torch.equal(inputs_a["pos"], inputs_b["pos"])
    for mode in HIDE_MODES:
        _, out_a = _apply(mode, inputs_a)
        _, out_b = _apply(mode, inputs_b)
        for name in ("z", "pos", "edge_index", "bond_edge_index"):
            assert torch.equal(getattr(out_a, name), getattr(out_b, name)), (mode, name)
        assert _pairs(out_a.attention_edge_index) == _pairs(out_b.attention_edge_index), mode
    # control: without the mode the encoder inputs do carry the difference
    assert not torch.equal(inputs_a["pos"], inputs_b["pos"])
    assert _pairs(inputs_a["edge_index"]) != _pairs(inputs_b["edge_index"])


# ---------------------------------------------------------------------------
# (b2) coconut_topology_hidden
# ---------------------------------------------------------------------------


def test_topology_hidden_also_drops_the_explicit_bonds_of_masked_atoms():
    inputs = _mixed_inputs()
    masked = inputs["coconut_masked"]
    settings, out = _apply("coconut_topology_hidden", inputs)
    assert not bool(_touching(out.edge_index, masked).any())
    assert not bool(_touching(out.attention_edge_index, masked).any())  # nothing replaces the radius edges
    assert not bool(_touching(out.bond_edge_index, masked).any())
    keep = ~_touching(inputs["bond_edge_index"], masked)
    assert torch.equal(out.bond_edge_index, inputs["bond_edge_index"][:, keep])
    assert torch.equal(out.pos[masked], torch.zeros(int(masked.sum()), 3))
    assert settings.stats["bond_edges_removed"] == int((~keep).sum()) > 0
    # the other domains keep all their bonds and edges
    other = ~torch.isin(inputs["batch_mapping"], torch.tensor([0, 1]))
    other_bonds = other[inputs["bond_edge_index"][0]]
    assert torch.equal(out.bond_edge_index[:, other[out.bond_edge_index[0]]],
                       inputs["bond_edge_index"][:, other_bonds])


def test_topology_hidden_output_does_not_depend_on_the_bonds_or_position_of_the_masked_atom():
    a = _graph()  # masked atom 2 is bonded to 1 and 3
    b = _graph(shift=(2, (0.45, 0.2, -0.1)), pairs=[(0, 1), (1, 2), (3, 4), (4, 5), (5, 6)])  # no bond 2-3
    inputs_a, inputs_b = _pack([a], ["coconut"], [(2,)]), _pack([b], ["coconut"], [(2,)])
    _, out_a = _apply("coconut_topology_hidden", inputs_a)
    _, out_b = _apply("coconut_topology_hidden", inputs_b)
    for name in ("z", "pos", "edge_index", "bond_edge_index"):
        assert torch.equal(getattr(out_a, name), getattr(out_b, name)), name
    assert _pairs(out_a.attention_edge_index) == _pairs(out_b.attention_edge_index)
    # (b) keeps the valence difference: its bond list tells the two molecules apart
    _, geometry_a = _apply("coconut_geometry_hidden", inputs_a)
    _, geometry_b = _apply("coconut_geometry_hidden", inputs_b)
    assert _pairs(geometry_a.bond_edge_index) != _pairs(geometry_b.bond_edge_index)


# ---------------------------------------------------------------------------
# (c) coconut_context_shuffle
# ---------------------------------------------------------------------------


def test_context_shuffle_permutes_only_visible_elements_and_keeps_geometry_and_bonds():
    inputs = _mixed_inputs()
    masked = inputs["coconut_masked"]
    settings, out = _apply("coconut_context_shuffle", inputs)
    for name in ("pos", "edge_index", "bond_edge_index"):
        assert torch.equal(getattr(out, name), inputs[name]), name
    assert torch.equal(out.attention_edge_index, inputs["attention_edge_index"])
    assert torch.equal(out.z[masked], inputs["z"][masked])  # a masked token stays 0
    for graph in (0, 1):
        members = (inputs["batch_mapping"] == graph) & ~masked
        assert sorted(out.z[members].tolist()) == sorted(inputs["z"][members].tolist())
    changed = out.z != inputs["z"]
    assert bool(changed.any()) and settings.stats["atoms_context_changed"] == int(changed.sum())
    # other domains are untouched
    other = ~torch.isin(inputs["batch_mapping"], torch.tensor([0, 1]))
    assert torch.equal(out.z[other], inputs["z"][other])


def test_context_shuffle_is_seeded_per_graph_and_independent_of_the_batch():
    graph = _graph(("C", "N", "O", "S", "C", "N", "O"))
    alone = _pack([graph], ["coconut"], [(0,)], seeds=[77])
    together = _pack([_graph(), graph, _graph()], ["coconut"] * 3, [(2,), (0,), (3,)], seeds=[5, 77, 9])
    _, out_alone = _apply("coconut_context_shuffle", alone)
    _, out_together = _apply("coconut_context_shuffle", together)
    members = together["batch_mapping"] == 1
    assert torch.equal(out_together.z[members], out_alone.z)
    _, again = _apply("coconut_context_shuffle", alone)
    assert torch.equal(again.z, out_alone.z)
    other_seed = dict(alone, eval_mask_seeds=[78])
    assert not torch.equal(_apply("coconut_context_shuffle", other_seed)[1].z, out_alone.z)
    with pytest.raises(ValueError, match="eval_mask_seeds"):
        _apply("coconut_context_shuffle", dict(alone, eval_mask_seeds=[]))


def test_context_shuffle_counts_graphs_it_cannot_shuffle():
    single = _graph(("C", "C"), pairs=[(0, 1)])
    single["pos"], single["edge_index"] = TEMPLATE[:2].clone(), _radius_edges(TEMPLATE[:2])
    settings, out = _apply("coconut_context_shuffle", _pack([single], ["coconut"], [(0,)]))
    assert settings.stats["graphs_without_shuffle"] == 1 and torch.equal(out.z[1:], torch.tensor([6]))


# ---------------------------------------------------------------------------
# Fail loud, pass-through, statistics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", HIDE_MODES)
def test_a_multi_atom_graph_without_explicit_bonds_is_refused(mode):
    graph = _graph()
    inputs = _pack([graph], ["coconut"], [(2,)], bond_flags=[False])
    inputs["bond_edge_index"] = torch.empty((2, 0), dtype=torch.long)
    with pytest.raises(ValueError, match="explicit bond list") as info:
        _apply(mode, inputs)
    assert "m0" in str(info.value)  # the mol_id is named


@pytest.mark.parametrize("mode", HIDE_MODES)
def test_a_single_atom_graph_has_nothing_to_hide_and_is_counted(mode):
    single = {"z": torch.tensor([6]), "pos": torch.zeros(1, 3), "edge_index": torch.empty((2, 0), dtype=torch.long),
              "bonds": torch.empty((2, 0), dtype=torch.long)}
    inputs = _pack([single], ["coconut"], [(0,)], bond_flags=[False])
    settings, out = _apply(mode, inputs)
    assert settings.stats["single_atom_graphs"] == 1 and settings.stats["masked_atoms"] == 1
    assert torch.equal(out.pos, torch.zeros(1, 3))


def test_a_graph_without_masked_atoms_needs_no_bond_list():
    inputs = _pack([_graph(), _graph()], ["coconut", "unimol"], [(2,), ()], bond_flags=[True, False])
    inputs["bond_edge_index"] = inputs["bond_edge_index"][:, inputs["batch_mapping"][inputs["bond_edge_index"][0]] == 0]
    for mode in MODES:
        settings, _ = _apply(mode, dict(inputs))
        assert settings.stats["masked_atoms"] == 1


@pytest.mark.parametrize("mode", MODES)
def test_no_masked_coconut_atom_returns_the_inputs_unchanged(mode):
    inputs = _pack([_graph(), _graph()], ["unimol", "protein"], [(2,), (1,)])
    settings, out = _apply(mode, inputs)
    for name, key in (("z", "z"), ("pos", "pos"), ("edge_index", "edge_index"),
                      ("attention_edge_index", "attention_edge_index"), ("bond_edge_index", "bond_edge_index")):
        assert torch.equal(getattr(out, name), inputs[key]), name
    assert settings.stats["batches_seen"] == 1 and settings.stats["batches"] == 0


@pytest.mark.parametrize("mode", MODES)
def test_malformed_inputs_fail_loudly(mode):
    good = _mixed_inputs()

    def call(**changes):
        _apply(mode, dict(good, **changes))

    call()  # the control passes
    with pytest.raises(ValueError, match="z must"):
        call(z=good["z"].float())
    with pytest.raises(ValueError, match="z must"):
        call(z=good["z"][:-1])
    with pytest.raises(ValueError, match="has_explicit_bonds"):
        call(has_explicit_bonds=good["has_explicit_bonds"].long())
    with pytest.raises(ValueError, match="has_explicit_bonds"):
        call(has_explicit_bonds=good["has_explicit_bonds"][:-1])
    with pytest.raises(ValueError, match="mol_ids"):
        call(mol_ids=["a"])
    with pytest.raises(ValueError, match="cross-graph"):
        call(bond_edge_index=torch.tensor([[0], [good["z"].numel() - 1]]))
    with pytest.raises(ValueError, match="mlm_mask"):
        call(mlm_mask=good["mlm_mask"].long())
    with pytest.raises(ValueError, match="graph_domains"):
        call(graph_domains=["coconut"])


def test_inputs_are_never_modified_in_place():
    inputs = _mixed_inputs()
    before = {k: v.clone() for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    for mode in MODES:
        _apply(mode, inputs)
    for name, value in before.items():
        assert torch.equal(inputs[name], value), name


def test_statistics_accumulate_over_batches():
    settings = cfe().build_counterfactual_settings("coconut_geometry_hidden", None)
    inputs = _mixed_inputs()
    cc().apply_coconut_counterfactual(settings, **_arguments(inputs))
    cc().apply_coconut_counterfactual(settings, **_arguments(inputs))
    assert settings.stats["batches"] == 2 and settings.stats["batches_seen"] == 2
    assert settings.stats["masked_atoms"] == 6  # three masked COCONUT atoms per batch


# ---------------------------------------------------------------------------
# Model level: the tensors the encoder actually receives
# ---------------------------------------------------------------------------


def _coconut_data(symbols, mol_id, pos, pairs=CHAIN):
    n = len(symbols)
    data = tev._graph(["sm"] * n, [ELEMENTS[s] for s in symbols], pos.clone(), [0] * n, ["mol"], "coconut", mol_id,
                      bonds=_bonds(pairs))
    data.has_explicit_bonds = torch.tensor([True])  # set per sample by LazyUniversalDataset
    return data


SYMBOLS = (("C", "C", "O", "C", "C", "C", "C"), ("C", "N", "C", "C", "S", "C", "C", "C"),
           ("C", "C", "C", "O", "C", "C", "C", "C", "N"))


def _spread_positions(n, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, generator=gen) * 2.2


def _graphs():
    return [_coconut_data(s, f"c{i}", _spread_positions(len(s), 30 + i), [(j, j + 1) for j in range(len(s) - 1)])
            for i, s in enumerate(SYMBOLS)]


@pytest.fixture
def model_setup(tmp_path, monkeypatch, cpu_flash):
    return tev._make_setup(tmp_path, monkeypatch)


def _model(setup, hiding=None):
    checkpoint = torch.load(setup["a"], map_location="cpu", weights_only=False)
    config = dict(checkpoint["hyper_parameters"]["config"])
    if hiding is not None:
        config["unimol_masked_geometry_hiding"] = {"enabled": True, "bond_threshold_angstrom": hiding}
    model = PretrainingESAModel(config=config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    model.config.seed = 7
    return model


def _masked_batch(model, graphs, seeds=(11, 12, 13)):
    batch = Batch.from_data_list(graphs)
    batch.eval_mask_seed = torch.tensor(seeds[:len(graphs)], dtype=torch.long)
    model._ensure_mlm_attributes(batch, batch_idx=0, is_validation=True)
    return batch


def _logits(model, batch):
    batch = copy.copy(batch)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(model.config.use_bfloat16)):
        _, nodes = model.forward(batch)
        return model.pretraining_tasks.mlm_head(nodes), batch


def _spy_encoder(model, monkeypatch):
    seen = {}
    original = model.encoder.forward

    def spy(x, pos, batch_obj):
        seen.update(x=x.clone(), pos=pos.clone(), edge_index=batch_obj.edge_index.clone(),
                    bonds=batch_obj.bond_edge_index.clone(), explicit=batch_obj.has_explicit_bonds.clone(),
                    batch=batch_obj.batch.clone(), distances=getattr(batch_obj, "counterfactual_edge_distances", None))
        return original(x, pos, batch_obj)

    monkeypatch.setattr(model.encoder, "forward", spy)
    return seen


def _settings(mode):
    return cfe().build_counterfactual_settings(mode, None)


def test_the_old_failure_is_gone_and_the_unimol_path_still_refuses_explicit_bonds(model_setup):
    model = _model(model_setup)
    batch = _masked_batch(model, _graphs())
    assert bool(batch.has_explicit_bonds.all())
    # the check that stopped every COCONUT counterfactual: a UniMol mode forced onto COCONUT graphs
    model.counterfactual_eval = cfe().CounterfactualSettings(mode="esa_edges_remove", domains=("coconut",))
    with pytest.raises(ValueError, match="explicit bonds"):
        _logits(model, batch)
    for mode in MODES:
        model.counterfactual_eval = _settings(mode)
        logits, _ = _logits(model, batch)
        assert torch.isfinite(logits).all()
        assert model.counterfactual_eval.stats["masked_atoms"] == int(batch.mlm_mask.sum())


@pytest.mark.parametrize("mode", MODES)
def test_forward_changes_masked_logits_but_not_targets_mask_or_loss_frame(model_setup, mode):
    model = _model(model_setup)
    batch = _masked_batch(model, _graphs())
    clean, clean_batch = _logits(model, batch)
    model.counterfactual_eval = _settings(mode)
    corrupted, cf_batch = _logits(model, batch)
    assert corrupted.shape == clean.shape and not torch.equal(corrupted, clean)
    assert torch.equal(cf_batch.pos, clean_batch.pos)  # the distance-loss frame keeps the clean positions
    assert torch.equal(cf_batch.z, batch.z) and torch.equal(cf_batch.original_types, batch.original_types)
    assert torch.equal(cf_batch.mlm_mask, batch.mlm_mask)
    again, _ = _logits(model, batch)
    assert torch.equal(corrupted, again)


def test_encoder_inputs_of_hidden_modes_carry_no_masked_geometry(model_setup, monkeypatch):
    model = _model(model_setup)
    batch = _masked_batch(model, _graphs())
    masked = batch.mlm_mask
    assert int(masked.sum()) > 0
    seen = _spy_encoder(model, monkeypatch)
    _logits(model, batch)
    assert bool(_touching(seen["edge_index"], masked).any())  # control: normally the radius edges reach masked atoms
    clean_bonds = _pairs(seen["bonds"])
    for mode in HIDE_MODES:
        model.counterfactual_eval = _settings(mode)
        _logits(model, batch)
        assert torch.equal(seen["x"][masked], torch.zeros_like(seen["x"][masked]))
        assert torch.equal(seen["pos"][masked], torch.zeros_like(seen["pos"][masked]))
        assert not bool(_touching(seen["edge_index"], masked).any())
        assert bool(seen["explicit"].all())  # stays an explicit-bond graph, never the distance proxy
        assert seen["distances"] is None
        if mode == "coconut_geometry_hidden":
            assert _pairs(seen["bonds"]) == clean_bonds
        else:
            assert not bool(_touching(seen["bonds"], masked).any())
            assert _pairs(seen["bonds"]) == {p for p in clean_bonds if not (masked[p[0]] or masked[p[1]])}


def test_context_shuffle_feeds_the_permuted_tokens_to_the_encoder(model_setup, monkeypatch):
    model = _model(model_setup)
    batch = _masked_batch(model, _graphs())
    masked = batch.mlm_mask
    seen = _spy_encoder(model, monkeypatch)
    model.counterfactual_eval = _settings("coconut_context_shuffle")
    _, used = _logits(model, batch)
    assert torch.equal(seen["x"][masked], torch.zeros_like(seen["x"][masked]))
    assert not torch.equal(seen["x"], batch.z)
    for graph in range(3):
        members = (batch.batch == graph) & ~masked
        assert sorted(seen["x"][members].tolist()) == sorted(batch.z[members].tolist())
    assert torch.equal(seen["pos"], used.pos)  # geometry stays clean (the model's centred frame)
    assert _pairs(seen["bonds"]) == _pairs(batch.bond_edge_index)
    assert torch.equal(batch.z, copy.copy(batch).z)  # the shared batch tokens are never written


def _displace_masked(batch, delta):
    """Same molecules, but the masked atoms sit elsewhere and the radius graph follows (what a different element changes)."""
    moved = batch.clone()
    pos = batch.pos.clone()
    pos[batch.mlm_mask] += delta
    n = pos.size(0)
    src, dst = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    keep = (src != dst) & (batch.batch[src] == batch.batch[dst]) & ((pos[src] - pos[dst]).norm(dim=-1) < 5.0)
    moved.pos = pos
    moved.edge_index = torch.stack((src[keep], dst[keep]))
    moved.edge_attr = (pos[moved.edge_index[0]] - pos[moved.edge_index[1]]).norm(dim=1, keepdim=True)
    return moved


def test_hidden_modes_make_the_logits_independent_of_the_masked_atoms_geometry(model_setup):
    model = _model(model_setup)
    batch = _masked_batch(model, _graphs())
    delta = 1.5 * torch.randn(int(batch.mlm_mask.sum()), 3, generator=torch.Generator().manual_seed(3))
    moved = _displace_masked(batch, delta)
    assert not torch.equal(moved.edge_index, batch.edge_index), "precondition: the radius graph must change"
    assert torch.equal(moved.mlm_mask, batch.mlm_mask) and torch.equal(moved.bond_edge_index, batch.bond_edge_index)
    # the probe detects the channel when nothing is hidden ...
    clean, _ = _logits(model, batch)
    shifted, _ = _logits(model, moved)
    assert not torch.allclose(clean, shifted, atol=1e-4)
    # ... and sees nothing of it in either hidden mode
    for mode in HIDE_MODES:
        model.counterfactual_eval = _settings(mode)
        a, _ = _logits(model, batch)
        b, _ = _logits(model, moved)
        torch.testing.assert_close(a, b, rtol=0, atol=1e-5)


def test_topology_hidden_logits_do_not_depend_on_the_masked_atoms_bonds_but_geometry_hidden_ones_do(model_setup):
    model = _model(model_setup)
    batch = _masked_batch(model, _graphs())
    masked = batch.mlm_mask
    bonds = batch.bond_edge_index
    rewired = batch.clone()
    # drop every bond between a masked atom and a visible atom; the (visible-visible) rest is kept
    rewired.bond_edge_index = bonds[:, ~(masked[bonds[0]] != masked[bonds[1]])]
    assert rewired.bond_edge_index.size(1) < bonds.size(1)
    model.counterfactual_eval = _settings("coconut_topology_hidden")
    a, _ = _logits(model, batch)
    b, _ = _logits(model, rewired)
    # the neighbours' own bond degrees lose the same bonds in both, so only the masked atoms' bonds could differ
    torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
    model.counterfactual_eval = _settings("coconut_geometry_hidden")
    a, _ = _logits(model, batch)
    b, _ = _logits(model, rewired)
    assert not torch.allclose(a, b, atol=1e-4)  # valence is a kept channel in (b)


def test_the_stored_edge_attr_does_not_reach_the_encoder(model_setup):
    model = _model(model_setup)
    batch = _masked_batch(model, _graphs())
    other = batch.clone()
    other.edge_attr = torch.rand_like(batch.edge_attr) * 9
    for mode in (None, *MODES):
        model.counterfactual_eval = None if mode is None else _settings(mode)
        a, _ = _logits(model, batch)
        b, _ = _logits(model, other)
        assert torch.equal(a, b), mode


def test_unimol_hiding_in_the_model_does_not_change_the_coconut_modes(model_setup):
    plain, hidden = _model(model_setup), _model(model_setup, hiding=2.1)
    batch = _masked_batch(plain, _graphs())
    for mode in MODES:
        plain.counterfactual_eval, hidden.counterfactual_eval = _settings(mode), _settings(mode)
        a, _ = _logits(plain, batch)
        b, _ = _logits(hidden, batch)
        assert torch.equal(a, b), mode


def test_a_mixed_batch_changes_only_the_coconut_graphs(model_setup):
    model = _model(model_setup)
    unimol = tev._small("unimol", 6, "u0", 5)
    unimol.bond_edge_index = torch.empty((2, 0), dtype=torch.long)
    unimol.has_explicit_bonds = torch.tensor([False])
    graphs = [_graphs()[0], unimol, _graphs()[1]]
    batch = _masked_batch(model, graphs)
    clean, _ = _logits(model, batch)
    unimol_nodes = batch.batch == 1
    for mode in MODES:
        model.counterfactual_eval = _settings(mode)
        corrupted, _ = _logits(model, batch)
        assert corrupted.shape == clean.shape and torch.isfinite(corrupted).all()
        assert torch.equal(corrupted[unimol_nodes], clean[unimol_nodes]), mode  # the UniMol graph is untouched
        assert not torch.equal(corrupted[~unimol_nodes], clean[~unimol_nodes]), mode
        assert model.counterfactual_eval.stats["graphs"] == 2


def test_the_model_refuses_the_modes_in_training_mode_and_without_seeds(model_setup):
    model = _model(model_setup)
    batch = _masked_batch(model, _graphs())
    model.counterfactual_eval = _settings("coconut_geometry_hidden")
    model.train()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(model.config.use_bfloat16)):
        with pytest.raises(RuntimeError, match="training"):
            model.forward(copy.copy(batch))
    model.eval()
    del batch.eval_mask_seed
    with pytest.raises(ValueError, match="eval_mask_seed"):
        model.forward(copy.copy(batch))


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------


def _common(setup):
    return ["--ckpt", str(setup["a"]), "--split", "val", "--seed", "5", "--device", "cpu"]


@pytest.mark.parametrize("mode", MODES)
def test_evaluator_records_the_coconut_block_and_leaves_other_domains_untouched(model_setup, mode):
    setup, tmp = model_setup, model_setup["tmp"]
    clean = ev.evaluate(ev.parse_args(_common(setup) + ["--output-dir", str(tmp / "clean")]))
    corrupted = ev.evaluate(ev.parse_args(_common(setup) + ["--output-dir", str(tmp / mode), "--counterfactual", mode]))
    for domain in ("protein", "rna", "unimol"):
        assert corrupted["domain_mlm"][domain] == clean["domain_mlm"][domain], domain
        assert (corrupted["losses"]["per_domain_batch_means"][domain]
                == clean["losses"]["per_domain_batch_means"][domain]), domain
    assert corrupted["mask_digest"] == clean["mask_digest"]
    assert corrupted["domain_mlm"]["coconut"] != clean["domain_mlm"]["coconut"]
    block = corrupted["counterfactual"]
    assert block["mode"] == mode and block["domains"] == ["coconut"] and block["sigma"] is None
    assert "COCONUT" in block["note"]
    summary = corrupted["domain_mlm"]["coconut"]["summary"]
    assert block["applied"]["masked_atoms"] == summary["n_masked"] > 0
    assert block["applied"]["batches"] == corrupted["plan"]["coconut"]["evaluated_batches"]
    assert block["coconut"]["top1_acc_real"] == summary["top1_acc_real"]
    assert block["coconut"]["ce_real"] == summary["ce_real"]
    support = block["coconut"]["element_support"]
    assert sum(support.values()) == block["coconut"]["n_masked"]
    assert block["coconut"]["majority_baseline_top1"] == max(support.values()) / sum(support.values())
    assert "unimol" in block  # the unimol block is reported too and a COCONUT mode leaves it unchanged
    assert block["unimol"]["top1_acc_real"] == clean["counterfactual"]["unimol"]["top1_acc_real"]
    saved = json.loads((tmp / mode / "metrics.json").read_text())
    assert saved["provenance"]["counterfactual"]["mode"] == mode
    assert saved["provenance"]["arguments"]["counterfactual"] == mode


def test_none_reports_the_coconut_baseline_for_the_unchanged_input(model_setup):
    setup = model_setup
    metrics = ev.evaluate(ev.parse_args(_common(setup) + ["--output-dir", str(setup["tmp"] / "none"),
                                                          "--domains", "coconut"]))
    block = metrics["counterfactual"]
    assert block["mode"] == "none" and block["applied"] == {} and "unimol" not in block
    assert block["coconut"]["majority_baseline_top1"] is not None
    assert block["coconut"]["top1_acc_real"] == metrics["domain_mlm"]["coconut"]["summary"]["top1_acc_real"]


def test_evaluator_refuses_a_coconut_mode_without_coconut_and_a_unimol_mode_with_it(model_setup):
    setup = model_setup
    bad = ev.parse_args(_common(setup) + ["--output-dir", str(setup["tmp"] / "bad"), "--domains", "protein,rna",
                                          "--counterfactual", "coconut_topology_hidden"])
    with pytest.raises(ValueError, match="coconut"):
        ev.evaluate(bad)
    with pytest.raises(ValueError, match="unimol"):
        ev.evaluate(ev.parse_args(_common(setup) + ["--output-dir", str(setup["tmp"] / "bad2"), "--domains",
                                                    "coconut", "--counterfactual", "esa_edges_remove"]))


def test_plan_validates_the_command_without_running_or_writing(model_setup, capsys):
    setup = model_setup
    out = setup["tmp"] / "planned"
    argv = _common(setup) + ["--output-dir", str(out), "--domains", "coconut",
                             "--counterfactual", "coconut_geometry_hidden", "--plan"]
    ev.main(argv)
    text = capsys.readouterr().out
    assert "PLAN coconut:" in text and "PLAN batches=" in text and "no forward pass" in text
    assert not out.exists()
    # a plan that the real run would refuse fails too
    with pytest.raises(ValueError, match="coconut"):
        ev.main(_common(setup) + ["--output-dir", str(out), "--domains", "protein",
                                  "--counterfactual", "coconut_geometry_hidden", "--plan"])
    out.mkdir()
    with pytest.raises(FileExistsError):
        ev.main(argv)
    with pytest.raises(FileNotFoundError):
        ev.main(["--ckpt", str(setup["tmp"] / "missing.ckpt"), "--split", "val", "--seed", "5",
                 "--output-dir", str(setup["tmp"] / "other"), "--plan"])


def _plan_args(setup, ckpt, out_name):
    return ev.parse_args(["--ckpt", str(ckpt), "--split", "val", "--seed", "5", "--device", "cpu",
                          "--output-dir", str(setup["tmp"] / out_name), "--domains", "coconut", "--plan"])


def _damaged(setup, name, damage):
    checkpoint = torch.load(setup["a"], map_location="cpu", weights_only=False)
    damage(checkpoint)
    path = setup["tmp"] / "ckpts" / name
    torch.save(checkpoint, path)
    return path


def _weight_key(checkpoint):
    return next(key for key, value in checkpoint["state_dict"].items() if value.dim() == 2)


def test_plan_accepts_a_checkpoint_whose_weights_match_the_model(model_setup, capsys):
    ev.plan_evaluation(_plan_args(model_setup, model_setup["a"], "planned_ok"))
    assert "PLAN weights:" in capsys.readouterr().out
    assert not (model_setup["tmp"] / "planned_ok").exists()


def test_plan_applies_the_corpus_exclusion_override_like_the_real_run(model_setup, tmp_path):
    missing = tmp_path / "missing_manifest.json"
    args = ev.parse_args(["--ckpt", str(model_setup["a"]), "--split", "val", "--seed", "5", "--device", "cpu",
                          "--output-dir", str(model_setup["tmp"] / "planned_excl"), "--domains", "coconut",
                          "--corpus-exclusions", str(missing), "--plan"])
    with pytest.raises(FileNotFoundError, match="corpus exclusion manifest"):
        ev.plan_evaluation(args)
    assert not (model_setup["tmp"] / "planned_excl").exists()
    eval_dict = {"multi_domain": {"enabled": True, "corpus_exclusions": None}}
    ev.apply_corpus_exclusions_override(args, eval_dict)
    assert eval_dict["multi_domain"]["corpus_exclusions"] == str(missing)
    with pytest.raises(ValueError, match="multi_domain section"):
        ev.apply_corpus_exclusions_override(args, {})


def test_plan_refuses_a_checkpoint_without_a_state_dict(model_setup):
    path = _damaged(model_setup, "no_state.ckpt", lambda c: c.pop("state_dict"))
    with pytest.raises(ValueError, match="no 'state_dict'"):
        ev.plan_evaluation(_plan_args(model_setup, path, "planned_a"))
    path = _damaged(model_setup, "list_state.ckpt", lambda c: c.__setitem__("state_dict", []))
    with pytest.raises(ValueError, match="must be a mapping"):
        ev.plan_evaluation(_plan_args(model_setup, path, "planned_b"))
    assert not (model_setup["tmp"] / "planned_a").exists() and not (model_setup["tmp"] / "planned_b").exists()


def test_plan_refuses_a_missing_renamed_or_wrongly_shaped_weight(model_setup):
    def drop(checkpoint):
        del checkpoint["state_dict"][_weight_key(checkpoint)]

    def rename(checkpoint):
        key = _weight_key(checkpoint)
        checkpoint["state_dict"]["renamed." + key] = checkpoint["state_dict"].pop(key)

    def reshape(checkpoint):
        key = _weight_key(checkpoint)
        checkpoint["state_dict"][key] = torch.zeros(checkpoint["state_dict"][key].shape[0] + 1, 3)

    def not_a_tensor(checkpoint):
        checkpoint["state_dict"][_weight_key(checkpoint)] = [1.0]

    # the layout normalisation of the real evaluation (on_load_checkpoint) already refuses some key sets itself
    for name, damage, pattern in (("drop", drop, "does not match the model architecture.*missing key"),
                                  ("rename", rename, "does not match the model architecture.*unexpected key"),
                                  ("reshape", reshape, "shape differs"),
                                  ("scalar", not_a_tensor, "not tensors")):
        path = _damaged(model_setup, f"{name}.ckpt", damage)
        with pytest.raises((ValueError, RuntimeError), match=pattern):
            ev.plan_evaluation(_plan_args(model_setup, path, f"planned_{name}"))
        assert not (model_setup["tmp"] / f"planned_{name}").exists()
    # the real evaluation stops on the same checkpoints
    path = _damaged(model_setup, "drop_real.ckpt", drop)
    real = ev.parse_args(["--ckpt", str(path), "--split", "val", "--seed", "5", "--device", "cpu",
                          "--output-dir", str(model_setup["tmp"] / "real_out"), "--domains", "coconut"])
    with pytest.raises(RuntimeError):
        ev.evaluate(real)


def test_cli_accepts_the_coconut_modes(capsys):
    base = ["--ckpt", "x.ckpt", "--split", "val", "--seed", "0", "--output-dir", "/nonexistent/out"]
    for mode in MODES:
        assert ev.parse_args(base + ["--counterfactual", mode]).counterfactual == mode
    with pytest.raises(SystemExit):
        ev.parse_args(base + ["--counterfactual", "coconut_geometry_hidden", "--counterfactual-sigma", "1.0"])
    assert "sigma" in capsys.readouterr().err
