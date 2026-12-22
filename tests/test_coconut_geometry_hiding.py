"""Contract tests of the COCONUT masked-atom geometry hiding (``coconut_masked_geometry_hiding``).

COCONUT masks an atom by token 0 only; its position, radius edges, distances and explicit bonds stay
visible, so the masked element can be read from bond lengths or valence. The feature hides, in the
encoder/ESA view, the position and every distance of a masked COCONUT atom and keeps its explicit bonds
(level 1); level 2 additionally drops those bonds at random in training. One function
(``core/coconut_geometry_hiding.py``) builds the view for training and for the evaluation counterfactual
``coconut_geometry_hidden``.

Unit tests use tiny synthetic molecules with the production field names; the model-level tests reuse the
tiny four-domain CPU split of ``test_evaluate_pretrain`` and assert on the tensors the encoder receives.
Helpers of ``test_coconut_counterfactual`` build the synthetic molecules.
"""

import copy
import os

import pytest
import torch
from torch_geometric.data.batch import Batch

import test_coconut_counterfactual as tcc
import test_evaluate_pretrain as tev
from core import evaluate_pretrain as ev
from core.pretraining_config import (
    create_pretraining_config,
    normalize_coconut_masked_geometry_hiding_config as normalize,
)
from core.pretraining_model import PretrainingESAModel


def hiding():
    import core.coconut_geometry_hiding as module
    return module


OFF = {"enabled": False, "bond_drop_max": 0.0}
LEVEL1 = {"enabled": True, "bond_drop_max": 0.0}
LEVEL2 = {"enabled": True, "bond_drop_max": 0.5}

# ---------------------------------------------------------------------------
# Config contract (fail loud)
# ---------------------------------------------------------------------------


def test_default_is_disabled_and_level_one_has_no_drop():
    for value in (None, {}, {"enabled": False}):
        assert normalize(value) == OFF
    assert normalize({"enabled": True}) == LEVEL1
    assert normalize({"enabled": True, "bond_drop_max": 0}) == LEVEL1
    assert normalize({"enabled": True, "bond_drop_max": 0.5}) == LEVEL2
    assert normalize({"enabled": True, "bond_drop_max": 0.999})["bond_drop_max"] == 0.999


@pytest.mark.parametrize("bad, error", [
    ([], TypeError),
    ("on", TypeError),
    ({"enabled": 1}, TypeError),
    ({"enabled": "true"}, TypeError),
    ({"enabled": None}, TypeError),
    ({"enabled": True, "bond_drop_max": -0.1}, ValueError),
    ({"enabled": True, "bond_drop_max": 1.0}, ValueError),
    ({"enabled": True, "bond_drop_max": 2}, ValueError),
    ({"enabled": True, "bond_drop_max": float("nan")}, ValueError),
    ({"enabled": True, "bond_drop_max": float("inf")}, ValueError),
    ({"enabled": True, "bond_drop_max": True}, TypeError),
    ({"enabled": True, "bond_drop_max": "0.5"}, TypeError),
    ({"enabled": True, "bond_drop_max": None}, TypeError),
    ({"enabled": False, "bond_drop_max": 0.3}, ValueError),  # a drop without the feature is a typo
    ({"enabled": True, "bond_threshold_angstrom": 2.1}, ValueError),  # unknown key (that one belongs to UniMol)
    ({"enable": True}, ValueError),
])
def test_malformed_config_fails_loudly(bad, error):
    with pytest.raises(error):
        normalize(bad)


def _values():
    return tev.load_config_yaml(os.path.join(tev.REPO, "core", "pretraining_config_multidomain_1m_coconut.yaml"))


def test_create_config_normalizes_and_rejects_incompatible_settings():
    values = _values()
    for good in (LEVEL1, LEVEL2):
        config = create_pretraining_config(**{**values, "coconut_masked_geometry_hiding": good})
        assert config.coconut_masked_geometry_hiding == good
    assert create_pretraining_config(**values).coconut_masked_geometry_hiding == OFF
    without_key = {k: v for k, v in values.items() if k != "coconut_masked_geometry_hiding"}
    assert create_pretraining_config(**without_key).coconut_masked_geometry_hiding == OFF
    for key, value, text in (
        ("apply_attention_on", "edge", "node attention"),
        ("use_3d_coordinates", False, "use_3d_coordinates"),
        ("use_distance_bias", True, "distance"),
        ("use_equivariant_features", True, "equivariant"),
        ("pretraining_tasks", [t for t in values["pretraining_tasks"] if t != "mlm"], "mlm"),
        ("pretraining_tasks", [*values["pretraining_tasks"], "coordinate_denoising"], "coordinate_denoising"),
    ):
        with pytest.raises(ValueError, match=text):
            create_pretraining_config(**{**values, "coconut_masked_geometry_hiding": LEVEL1, key: value})


def test_enabled_hiding_requires_the_coconut_domain():
    values = _values()
    without = copy.deepcopy(values)
    without["multi_domain"]["datasets"]["metabolite"]["enabled"] = False
    with pytest.raises(ValueError, match="COCONUT"):
        create_pretraining_config(**{**without, "coconut_masked_geometry_hiding": LEVEL1})
    assert create_pretraining_config(**without).coconut_masked_geometry_hiding == OFF  # off needs no domain
    no_multi = {k: v for k, v in values.items() if k != "multi_domain"}
    with pytest.raises(ValueError, match="COCONUT"):
        create_pretraining_config(**{**no_multi, "coconut_masked_geometry_hiding": LEVEL1})


def test_the_shared_prerequisites_name_the_feature_that_asked():
    values = _values()
    no_mlm = [t for t in values["pretraining_tasks"] if t != "mlm"]
    with pytest.raises(ValueError, match="unimol_masked_geometry_hiding hides masked atoms and requires the mlm task"):
        create_pretraining_config(**{**values, "pretraining_tasks": no_mlm,
                                     "unimol_masked_geometry_hiding": {"enabled": True, "bond_threshold_angstrom": 2.1}})
    with pytest.raises(ValueError, match="coconut_masked_geometry_hiding hides masked atoms and requires the mlm task"):
        create_pretraining_config(**{**values, "pretraining_tasks": no_mlm, "coconut_masked_geometry_hiding": LEVEL1})


# ---------------------------------------------------------------------------
# View level
# ---------------------------------------------------------------------------


def _hide(inputs, **extra):
    """Call the shared function with the arguments of a ``_pack`` dict (no eval seeds, no z)."""
    arguments = {k: v for k, v in tcc._arguments(inputs).items() if k not in ("z", "eval_mask_seeds")}
    return hiding().hide_masked_coconut_geometry(**arguments, **extra)


def _coconut_only():
    """Two COCONUT graphs, three masked atoms (one is a chain end, one is inside)."""
    graphs = [tcc._graph(), tcc._graph(("O", "N", "C", "S", "S", "C", "N"))]
    return tcc._pack(graphs, ("coconut", "coconut"), masked=[(2,), (0, 4)])


def _pairs_at(edge_index, nodes):
    return {(int(a), int(b)) for a, b in edge_index.t().tolist() if nodes[a] or nodes[b]}


def test_view_has_no_radius_edge_at_a_masked_atom_in_either_edge_list_and_keeps_the_rest():
    inputs = _coconut_only()
    masked = inputs["mlm_mask"]
    assert bool(tcc._touching(inputs["edge_index"], masked).any()), "precondition: radius edges reach masked atoms"
    view = _hide(inputs)
    assert not bool(tcc._touching(view.edge_index, masked).any())
    visible_before = {p for p in tcc._pairs(inputs["edge_index"]) if not (masked[p[0]] or masked[p[1]])}
    assert tcc._pairs(view.edge_index) == visible_before  # visible-visible edges unchanged
    assert torch.equal(view.edge_index, inputs["edge_index"][:, ~tcc._touching(inputs["edge_index"], masked)])
    attention_visible = {p for p in tcc._pairs(view.attention_edge_index) if not (masked[p[0]] or masked[p[1]])}
    assert attention_visible == visible_before


def test_masked_positions_are_zero_and_visible_atoms_are_centred_on_their_own_centroid():
    inputs = _coconut_only()
    inputs["pos"] = inputs["pos"] + torch.tensor([5.0, -3.0, 2.0])  # an off-centre frame
    masked, mapping = inputs["mlm_mask"], inputs["batch_mapping"]
    view = _hide(inputs)
    assert torch.equal(view.pos[masked], torch.zeros(int(masked.sum()), 3))
    for graph in range(2):
        visible = (mapping == graph) & ~masked
        centre = view.pos[visible].mean(dim=0)
        torch.testing.assert_close(centre, torch.zeros(3), rtol=0, atol=1e-5)
        shifted = inputs["pos"][visible] - inputs["pos"][visible].mean(dim=0)
        torch.testing.assert_close(view.pos[visible], shifted, rtol=0, atol=1e-5)  # a pure translation


def test_attention_edges_at_a_masked_atom_equal_its_explicit_bonds_and_the_bond_list_is_unchanged():
    inputs = _coconut_only()
    masked = inputs["mlm_mask"]
    view = _hide(inputs)
    bonds_at_masked = _pairs_at(inputs["bond_edge_index"], masked)
    assert bonds_at_masked and all((b, a) in bonds_at_masked for a, b in bonds_at_masked)
    assert _pairs_at(view.attention_edge_index, masked) == bonds_at_masked  # both directions, nothing else
    assert view.attention_edge_index.size(1) == len(set(map(tuple, view.attention_edge_index.t().tolist())))
    assert torch.equal(view.bond_edge_index, inputs["bond_edge_index"])  # level 1: same tensor content, same order


def test_output_is_independent_of_the_masked_atoms_position_and_element():
    base = _coconut_only()
    masked = base["mlm_mask"]
    moved = dict(base)
    pos = base["pos"].clone()
    pos[masked] += torch.tensor([0.7, -1.1, 0.4])
    moved["pos"] = pos
    # the radius graph follows the move (what a different element would change); bonds and mask stay
    mapping = base["batch_mapping"]
    n = pos.size(0)
    src, dst = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    keep = (src != dst) & (mapping[src] == mapping[dst]) & ((pos[src] - pos[dst]).norm(dim=-1) < tcc.RADIUS)
    moved["edge_index"] = torch.stack((src[keep], dst[keep]))
    moved["attention_edge_index"] = moved["edge_index"].clone()
    assert not torch.equal(moved["edge_index"], base["edge_index"]), "precondition: the radius graph must change"
    a, b = _hide(base), _hide(moved)
    for name in ("pos", "edge_index", "attention_edge_index", "bond_edge_index"):
        torch.testing.assert_close(getattr(a, name), getattr(b, name), rtol=0, atol=0)
    # the element is not an input: the function has no argument for it
    import inspect
    assert not {"z", "x", "atomic_numbers"} & set(inspect.signature(hiding().hide_masked_coconut_geometry).parameters)


def test_inputs_are_never_modified_in_place():
    inputs = _coconut_only()
    before = {k: v.clone() for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    _hide(inputs)
    _hide(inputs, bond_drop_max=0.5, generator=torch.Generator().manual_seed(1))
    for name, value in before.items():
        assert torch.equal(inputs[name], value), name


def test_a_call_without_a_masked_coconut_atom_returns_the_inputs_unchanged():
    inputs = tcc._pack([tcc._graph(), tcc._graph()], ["unimol", "protein"], [(2,), (1,)])
    view = _hide(inputs)
    for name in ("pos", "edge_index", "attention_edge_index", "bond_edge_index"):
        assert torch.equal(getattr(view, name), inputs[name])
    assert view.stats["masked_atoms"] == 0 and not bool(view.hidden_nodes.any())


def test_applying_the_view_twice_changes_nothing_further():
    inputs = _coconut_only()
    once = _hide(inputs)
    again = _hide({**inputs, "pos": once.pos, "edge_index": once.edge_index,
                   "attention_edge_index": once.attention_edge_index, "bond_edge_index": once.bond_edge_index})
    torch.testing.assert_close(again.pos, once.pos, rtol=0, atol=1e-6)  # the centroid is already ~0
    for name in ("edge_index", "attention_edge_index", "bond_edge_index"):
        assert torch.equal(getattr(again, name), getattr(once, name)), name


def test_a_coconut_graph_is_hidden_the_same_way_whatever_its_neighbours_in_the_batch():
    alone = tcc._pack([tcc._graph(("O", "N", "C", "S", "S", "C", "N"))], ["coconut"], [(1, 4)])
    mixed = tcc._pack([tcc._graph(), tcc._graph(("O", "N", "C", "S", "S", "C", "N")), tcc._graph()],
                      ["unimol", "coconut", "protein"], [(2,), (1, 4), (3,)], bond_flags=[False, True, False])
    mixed["bond_edge_index"] = mixed["bond_edge_index"][:, mixed["batch_mapping"][mixed["bond_edge_index"][0]] == 1]
    a, b = _hide(alone), _hide(mixed)
    nodes = mixed["batch_mapping"] == 1
    offset = int(torch.where(nodes)[0][0])
    torch.testing.assert_close(a.pos, b.pos[nodes], rtol=0, atol=1e-6)
    for name in ("edge_index", "bond_edge_index"):
        graph_edges = getattr(b, name)[:, nodes[getattr(b, name)[0]]] - offset
        assert tcc._pairs(getattr(a, name)) == tcc._pairs(graph_edges), name
    attention = b.attention_edge_index[:, nodes[b.attention_edge_index[0]]] - offset
    assert tcc._pairs(a.attention_edge_index) == tcc._pairs(attention)
    # the other graphs are untouched
    for graph in (0, 2):
        other = mixed["batch_mapping"] == graph
        assert torch.equal(b.pos[other], mixed["pos"][other])
        assert torch.equal(b.edge_index[:, other[b.edge_index[0]]], mixed["edge_index"][:, other[mixed["edge_index"][0]]])


def test_the_view_does_not_depend_on_the_atom_order_of_a_graph():
    """Permuting the atoms of a COCONUT graph permutes the hidden view; nothing reads the node index."""
    graph = tcc._graph(("O", "N", "C", "S", "S", "C", "N"))
    inputs = tcc._pack([graph], ["coconut"], [(1, 4)])
    gen = torch.Generator().manual_seed(9)
    perm = torch.randperm(7, generator=gen)  # new atom i is old atom perm[i]
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(7)
    permuted = dict(inputs)
    permuted["pos"] = inputs["pos"][perm]
    permuted["mlm_mask"] = inputs["mlm_mask"][perm]
    for name in ("edge_index", "attention_edge_index", "bond_edge_index"):
        permuted[name] = inverse[inputs[name]]
    a, b = _hide(inputs), _hide(permuted)
    torch.testing.assert_close(b.pos, a.pos[perm], rtol=0, atol=1e-6)
    for name in ("edge_index", "attention_edge_index", "bond_edge_index"):
        assert tcc._pairs(getattr(b, name)) == tcc._pairs(inverse[getattr(a, name)]), name


# ---- one function for training and evaluation ----------------------------------------------------------------


def _legacy_geometry_hidden(inputs):
    """The ``coconut_geometry_hidden`` view exactly as core/coconut_counterfactual.py built it before it was shared."""
    pos, edge_index = inputs["pos"], inputs["edge_index"]
    attention, bonds = inputs["attention_edge_index"], inputs["bond_edge_index"]
    mapping = inputs["batch_mapping"]
    target_graph = torch.tensor([d == "coconut" for d in inputs["graph_domains"]])
    target_node = target_graph[mapping]
    masked = inputs["mlm_mask"] & target_node
    if not masked.any():  # apply_coconut_counterfactual returned before building any view
        return pos, edge_index, attention, bonds
    num_graphs = int(mapping.max()) + 1
    visible = target_node & ~masked
    count = torch.zeros(num_graphs, dtype=pos.dtype).index_add_(
        0, mapping[visible], torch.ones(int(visible.sum()), dtype=pos.dtype))
    total = torch.zeros(num_graphs, 3, dtype=pos.dtype).index_add_(0, mapping[visible], pos[visible])
    centre = total / count.clamp(min=1).unsqueeze(1)
    new_pos = pos.clone()
    new_pos[target_node] = pos[target_node] - centre[mapping[target_node]]
    new_pos[masked] = 0.0

    def incident(edges):
        return masked[edges[0]] | masked[edges[1]]

    at_masked = incident(bonds)
    edges = bonds[:, at_masked]
    lo, hi = torch.minimum(edges[0], edges[1]), torch.maximum(edges[0], edges[1])
    keys = torch.unique((lo * pos.size(0) + hi)[lo != hi])
    lo, hi = keys // pos.size(0), keys % pos.size(0)
    added = torch.stack((torch.cat((lo, hi)), torch.cat((hi, lo))))
    new_attention = torch.cat((attention[:, ~incident(attention)], added), dim=1)
    return new_pos, edge_index[:, ~incident(edge_index)], new_attention, bonds


def _random_mixed_inputs(seed):
    gen = torch.Generator().manual_seed(seed)
    count = 3 + int(torch.randint(0, 5, (1,), generator=gen))
    names = ("coconut", "coconut", "unimol", "protein", "rna")
    domains = [names[int(torch.randint(0, len(names), (1,), generator=gen))] for _ in range(count)]
    domains[0] = "coconut"
    graphs, masked, flags = [], [], []
    for domain in domains:
        n = 1 + int(torch.randint(0, 9, (1,), generator=gen))
        pos = torch.randn(n, 3, generator=gen) * 2.0
        edges = tcc._radius_edges(pos, 3.0)
        if domain == "coconut" and n > 1:
            pairs = [(i, int(torch.randint(0, i, (1,), generator=gen))) for i in range(1, n)]
            if n > 3:
                pairs.append((0, n - 1))  # a ring closure
            bonds = tcc._bonds(pairs)
        else:
            bonds = torch.empty((2, 0), dtype=torch.long)
        graphs.append({"z": torch.randint(1, 20, (n,), generator=gen), "pos": pos, "edge_index": edges, "bonds": bonds})
        flags.append(domain == "coconut" and n > 1)
        masked.append(tuple(i for i in range(n) if float(torch.rand(1, generator=gen)) < 0.35))
    return tcc._pack(graphs, domains, masked, bond_flags=flags)


@pytest.mark.parametrize("seed", range(12))
def test_training_and_evaluation_use_one_function_tensor_by_tensor(seed):
    inputs = _random_mixed_inputs(seed)
    arguments = tcc._arguments(inputs)
    settings = tcc.cfe().build_counterfactual_settings("coconut_geometry_hidden", None)
    counterfactual = tcc.cc().apply_coconut_counterfactual(settings, **arguments)
    view = _hide(inputs)
    legacy = _legacy_geometry_hidden(inputs)
    for name, expected in zip(("pos", "edge_index", "attention_edge_index", "bond_edge_index"), legacy):
        assert torch.equal(getattr(view, name), expected), f"training view differs from the legacy view in {name}"
        assert torch.equal(getattr(counterfactual, name), expected), f"counterfactual differs from legacy in {name}"
    assert torch.equal(counterfactual.z, arguments["z"])  # the element tokens are never touched by this mode
    assert int(inputs["mlm_mask"].sum()) == 0 or settings.stats["batches"] == 1 or not bool(view.hidden_nodes.any())


def test_the_counterfactual_statistics_come_from_the_shared_view():
    inputs = _mixed_inputs_for_stats()
    settings = tcc.cfe().build_counterfactual_settings("coconut_geometry_hidden", None)
    tcc.cc().apply_coconut_counterfactual(settings, **tcc._arguments(inputs))
    view = _hide(inputs)
    for name in ("atoms_hidden", "encoder_edges_removed", "attention_edges_removed", "attention_bond_edges_added"):
        assert settings.stats[name] == view.stats[name] > 0, name
    assert settings.stats["masked_atoms"] == view.stats["masked_atoms"] == 3


def _mixed_inputs_for_stats():
    inputs = tcc._mixed_inputs()
    inputs.pop("coconut_masked")
    return inputs


# ---------------------------------------------------------------------------
# Fail loud
# ---------------------------------------------------------------------------


def test_a_multi_atom_graph_without_explicit_bonds_is_refused_and_names_the_molecule():
    inputs = tcc._pack([tcc._graph()], ["coconut"], [(2,)], bond_flags=[False])
    inputs["bond_edge_index"] = torch.empty((2, 0), dtype=torch.long)
    with pytest.raises(ValueError, match="explicit bond list") as info:
        _hide(inputs)
    assert "mol_id=m0" in str(info.value) and "coconut_masked_geometry_hiding" in str(info.value)


def test_a_single_atom_graph_has_nothing_to_hide_and_is_counted_not_refused():
    single = {"z": torch.tensor([6]), "pos": torch.ones(1, 3), "edge_index": torch.empty((2, 0), dtype=torch.long),
              "bonds": torch.empty((2, 0), dtype=torch.long)}
    inputs = tcc._pack([single], ["coconut"], [(0,)], bond_flags=[False])
    view = _hide(inputs)
    assert view.stats["single_atom_graphs"] == 1 and view.stats["masked_atoms"] == 1
    assert torch.equal(view.pos, torch.zeros(1, 3))


def test_malformed_tensors_fail_loudly():
    good = _coconut_only()
    n = good["pos"].size(0)

    def call(**changes):
        return _hide(dict(good, **changes))

    call()  # the control passes
    with pytest.raises(ValueError, match="pos"):
        call(pos=good["pos"][:, :2])
    with pytest.raises(ValueError, match="pos"):
        call(pos=good["pos"].long())
    with pytest.raises(ValueError, match="batch_mapping"):
        call(batch_mapping=good["batch_mapping"].int())
    with pytest.raises(ValueError, match="batch_mapping"):
        call(batch_mapping=good["batch_mapping"].flip(0))
    with pytest.raises(ValueError, match="mlm_mask"):
        call(mlm_mask=good["mlm_mask"].long())
    with pytest.raises(ValueError, match="mlm_mask"):
        call(mlm_mask=good["mlm_mask"][:-1])
    with pytest.raises(ValueError, match="has_explicit_bonds"):
        call(has_explicit_bonds=good["has_explicit_bonds"].long())
    with pytest.raises(ValueError, match="has_explicit_bonds"):
        call(has_explicit_bonds=good["has_explicit_bonds"][:-1])
    with pytest.raises(ValueError, match="has_explicit_bonds is false"):
        call(has_explicit_bonds=torch.zeros(2, dtype=torch.bool))
    with pytest.raises(ValueError, match="graph_domains"):
        call(graph_domains=["coconut"])
    with pytest.raises(ValueError, match="unknown dataset_type"):
        call(graph_domains=["coconut", "mystery"])
    with pytest.raises(ValueError, match="mol_ids"):
        call(mol_ids=["only one"])
    with pytest.raises(ValueError, match="cross-graph"):
        call(bond_edge_index=torch.tensor([[0], [n - 1]]))
    with pytest.raises(ValueError, match="cross-graph"):
        call(edge_index=torch.tensor([[0], [n - 1]]))
    with pytest.raises(ValueError, match="cross-graph"):
        call(attention_edge_index=torch.tensor([[0], [n - 1]]))
    with pytest.raises(ValueError, match="out of range"):
        call(edge_index=torch.tensor([[0], [n]]))
    with pytest.raises(TypeError):
        call(edge_index=good["edge_index"].float())
    with pytest.raises(ValueError, match="shape"):
        call(bond_edge_index=good["bond_edge_index"].t())


@pytest.mark.parametrize("bad", [-0.1, 1.0, float("nan"), True, "0.5"])
def test_an_invalid_bond_drop_max_is_refused_by_the_function(bad):
    with pytest.raises((TypeError, ValueError)):
        _hide(_coconut_only(), bond_drop_max=bad, generator=torch.Generator().manual_seed(0))


def test_a_bond_drop_without_a_generator_is_refused():
    with pytest.raises(ValueError, match="torch.Generator"):
        _hide(_coconut_only(), bond_drop_max=0.5)
    with pytest.raises(ValueError, match="torch.Generator"):
        _hide(_coconut_only(), bond_drop_max=0.5, generator=0)


# ---------------------------------------------------------------------------
# Level 2: random bond drop (training)
# ---------------------------------------------------------------------------


def _reference_drops(inputs, bond_drop_max, seed):
    """The documented draw order: p per COCONUT graph, then one uniform per undirected bond pair at a masked atom."""
    gen = torch.Generator().manual_seed(seed)
    domains, mapping, masked = inputs["graph_domains"], inputs["batch_mapping"], inputs["mlm_mask"]
    coconut = [g for g, d in enumerate(domains) if d == "coconut"]
    p = torch.zeros(len(domains))
    p[coconut] = bond_drop_max * torch.rand(len(coconut), generator=gen)
    bonds = inputs["bond_edge_index"]
    n = inputs["pos"].size(0)
    at_masked = masked[bonds[0]] | masked[bonds[1]]
    lo = torch.minimum(bonds[0], bonds[1])[at_masked]
    hi = torch.maximum(bonds[0], bonds[1])[at_masked]
    keys = torch.unique((lo * n + hi)[lo != hi])
    draws = torch.rand(keys.numel(), generator=gen)
    dropped = keys[draws < p[mapping[keys // n]]]
    return p, keys, dropped


def _bond_pair_keys(edge_index, n):
    lo, hi = torch.minimum(edge_index[0], edge_index[1]), torch.maximum(edge_index[0], edge_index[1])
    return lo * n + hi


def _ring_graph(n, seed):
    """One molecule with ``n`` atoms in a ring (n bonds), all atoms masked, radius edges everywhere."""
    gen = torch.Generator().manual_seed(seed)
    pos = torch.randn(n, 3, generator=gen) * 3.0
    pairs = [(i, (i + 1) % n) for i in range(n)]
    return {"z": torch.full((n,), 6), "pos": pos, "edge_index": tcc._radius_edges(pos, 4.0), "bonds": tcc._bonds(pairs)}


def test_level_two_drops_follow_the_documented_draws_and_stay_symmetric_and_consistent():
    inputs = _coconut_only()
    n = inputs["pos"].size(0)
    found_a_drop = False
    for seed in range(30):
        view = _hide(inputs, bond_drop_max=0.9, generator=torch.Generator().manual_seed(seed))
        _, keys, dropped = _reference_drops(inputs, 0.9, seed)
        gone = torch.isin(_bond_pair_keys(inputs["bond_edge_index"], n), dropped)
        assert torch.equal(view.bond_edge_index, inputs["bond_edge_index"][:, ~gone])  # order kept, only drops removed
        assert view.stats["bond_pairs_dropped"] == dropped.numel() and view.stats["bond_pairs_at_masked"] == keys.numel()
        found_a_drop |= dropped.numel() > 0
        masked = inputs["mlm_mask"]
        kept_pairs = {tuple(p) for p in view.bond_edge_index.t().tolist()}
        assert all((b, a) in kept_pairs for a, b in kept_pairs)  # no half bond: symmetric in the bond list
        dropped_pairs = {(int(k) // n, int(k) % n) for k in dropped} | {(int(k) % n, int(k) // n) for k in dropped}
        assert not (dropped_pairs & kept_pairs)  # both directions left the bond list ...
        attention = {tuple(p) for p in view.attention_edge_index.t().tolist()}
        assert not (dropped_pairs & attention)  # ... and neither direction is an ESA edge
        # the ESA edges at a masked atom are exactly the surviving bonds
        assert {p for p in attention if masked[p[0]] or masked[p[1]]} == _pairs_at(view.bond_edge_index, masked)
        # bonds between two visible atoms are never touched; degrees follow the remaining bonds
        visible_bonds = {p for p in tcc._pairs(inputs["bond_edge_index"]) if not (masked[p[0]] or masked[p[1]])}
        assert visible_bonds <= kept_pairs
        degree_before = torch.bincount(inputs["bond_edge_index"][0], minlength=n)
        degree_after = torch.bincount(view.bond_edge_index[0], minlength=n)
        lost = torch.zeros(n, dtype=torch.long)
        for k in dropped:
            lost[int(k) // n] += 1
            lost[int(k) % n] += 1
        assert torch.equal(degree_before - degree_after, lost)
    assert found_a_drop, "the synthetic molecules must lose a bond for this test to mean anything"


def test_each_graph_draws_its_own_drop_probability():
    graphs = [_ring_graph(400, 1), _ring_graph(400, 2)]
    inputs = tcc._pack(graphs, ["coconut", "coconut"], [tuple(range(400)), tuple(range(400))])
    n = inputs["pos"].size(0)
    for seed in range(200):  # a seed whose two graphs draw clearly different probabilities
        p, _, _ = _reference_drops(inputs, 0.9, seed)
        if abs(float(p[0] - p[1])) > 0.4:
            break
    else:
        pytest.fail("no seed with different drop probabilities found")
    view = _hide(inputs, bond_drop_max=0.9, generator=torch.Generator().manual_seed(seed))
    kept = view.bond_edge_index.size(1) // 2
    per_graph = [int((inputs["batch_mapping"][view.bond_edge_index[0]] == g).sum()) // 2 for g in range(2)]
    fractions = [1 - count / 400 for count in per_graph]
    for graph in range(2):
        assert abs(fractions[graph] - float(p[graph])) < 0.1, (graph, fractions, p)
    assert abs(fractions[0] - fractions[1]) > 0.25
    assert kept == sum(per_graph) and n == 800


def test_level_two_is_deterministic_given_the_generator_state_and_varies_with_it():
    inputs = _coconut_only()

    def run(seed, bond_drop_max=0.9):
        return _hide(inputs, bond_drop_max=bond_drop_max, generator=torch.Generator().manual_seed(seed))

    first, again = run(4), run(4)
    for name in ("pos", "edge_index", "attention_edge_index", "bond_edge_index"):
        assert torch.equal(getattr(first, name), getattr(again, name)), name
    assert any(not torch.equal(run(seed).bond_edge_index, first.bond_edge_index) for seed in range(5, 40))
    generator = torch.Generator().manual_seed(4)
    before = generator.get_state()
    _hide(inputs, bond_drop_max=0.9, generator=generator)
    assert not torch.equal(generator.get_state(), before)  # the draws really come from the supplied generator


def test_bond_drop_max_zero_is_level_one_and_consumes_nothing():
    inputs = _random_mixed_inputs(5)
    level1 = _hide(inputs)
    generator = torch.Generator().manual_seed(11)
    before = generator.get_state()
    zero = _hide(inputs, bond_drop_max=0.0, generator=generator)
    for name in ("pos", "edge_index", "attention_edge_index", "bond_edge_index"):
        assert torch.equal(getattr(zero, name), getattr(level1, name)), name
    assert torch.equal(generator.get_state(), before)
    assert zero.stats == level1.stats and zero.stats["bond_pairs_dropped"] == 0


def test_level_two_changes_only_the_bonds_of_masked_atoms_of_coconut_graphs():
    inputs = _random_mixed_inputs(3)
    level1 = _hide(inputs)
    level2 = _hide(inputs, bond_drop_max=0.95, generator=torch.Generator().manual_seed(2))
    assert torch.equal(level2.pos, level1.pos) and torch.equal(level2.edge_index, level1.edge_index)
    domains = [d for d in inputs["graph_domains"]]
    mapping = inputs["batch_mapping"]
    for graph, domain in enumerate(domains):
        if domain != "coconut":
            nodes = mapping == graph
            assert torch.equal(level2.pos[nodes], inputs["pos"][nodes])
    assert level2.bond_edge_index.size(1) <= level1.bond_edge_index.size(1)


