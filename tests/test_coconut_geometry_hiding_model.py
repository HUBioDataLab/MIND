"""Model-level tests of the COCONUT masked-geometry hiding (tiny four-domain CPU model, production forward).

Companion of ``test_coconut_geometry_hiding``: the view function is tested there, here the model wiring
(order of the views, shared batch never modified, level-2 draws, domain isolation, training path).
"""

import copy
import os

import pytest
import torch
from torch_geometric.data.batch import Batch

import test_coconut_counterfactual as tcc
import test_evaluate_pretrain as tev
from core import evaluate_pretrain as ev
from core.pretraining_config import create_pretraining_config
from core.pretraining_model import PretrainingESAModel

OFF = {"enabled": False, "bond_drop_max": 0.0}
LEVEL1 = {"enabled": True, "bond_drop_max": 0.0}
LEVEL2 = {"enabled": True, "bond_drop_max": 0.5}


def _values():
    return tev.load_config_yaml(os.path.join(tev.REPO, "core", "pretraining_config_multidomain_1m_coconut.yaml"))


# ---------------------------------------------------------------------------
# Model level (tiny four-domain CPU model, production forward)
# ---------------------------------------------------------------------------


@pytest.fixture
def model_setup(tmp_path, monkeypatch, cpu_flash):
    return tev._make_setup(tmp_path, monkeypatch)


def _model(setup, coconut=None, unimol=None, training=False):
    checkpoint = torch.load(setup["a"], map_location="cpu", weights_only=False)
    config = dict(checkpoint["hyper_parameters"]["config"])
    if coconut is not None:
        config["coconut_masked_geometry_hiding"] = dict(coconut)
    if unimol is not None:
        config["unimol_masked_geometry_hiding"] = {"enabled": True, "bond_threshold_angstrom": unimol}
    model = PretrainingESAModel(config=config)
    model.load_state_dict(checkpoint["state_dict"])
    model.train(training)
    model.config.seed = 7
    return model


def _four_domain_graphs(model):
    """protein, COCONUT, RNA, UniMol and a second COCONUT sample, read through the production dataset."""
    domains = ["protein", "rna", "unimol", "coconut"]
    dataset, indices, _ = ev.load_split_dataset(model.config, "val", domains)
    entries = ev.sample_entries(dataset, indices, domains)

    def item(domain, rank=0):
        return dataset[entries[domain][rank][0]]

    return [item("protein"), item("coconut", 0), item("rna"), item("unimol"), item("coconut", 1)]


def _batch(model, graphs, seeds=(11, 12, 13, 14, 15)):
    batch = Batch.from_data_list(graphs)
    batch.eval_mask_seed = torch.tensor(seeds[:len(graphs)], dtype=torch.long)
    was_training = model.training
    model.eval()  # the validation masks are seeded per graph, whatever mode the forward runs in
    model._ensure_mlm_attributes(batch, batch_idx=0, is_validation=True)
    model.train(was_training)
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


def test_flag_off_matches_a_model_without_the_key(model_setup):
    graphs = tcc._graphs()
    off = _model(model_setup, coconut=OFF)
    plain = _model(model_setup)
    plain.config.coconut_masked_geometry_hiding = None  # an old checkpoint / config without the key
    batch = tcc._masked_batch(off, graphs)
    a, _ = _logits(off, batch)
    b, _ = _logits(plain, batch)
    assert torch.equal(a, b)
    four = _batch(off, _four_domain_graphs(off))
    assert torch.equal(_logits(off, four)[0], _logits(plain, four)[0])


def test_flag_off_does_not_touch_the_global_random_state_in_training(model_setup):
    model = _model(model_setup, coconut=OFF, training=True)
    batch = tcc._masked_batch(model, tcc._graphs())
    torch.manual_seed(3)
    state = torch.get_rng_state()
    assert model._coconut_hiding_generator() == (0.0, None)
    assert torch.equal(torch.get_rng_state(), state)


def test_encoder_input_of_a_masked_coconut_atom_has_no_clean_geometry(model_setup, monkeypatch):
    model = _model(model_setup, coconut=LEVEL1)
    batch = tcc._masked_batch(model, tcc._graphs())
    seen = _spy_encoder(model, monkeypatch)
    _logits(model, batch)
    masked = batch.mlm_mask
    assert int(masked.sum()) > 0
    assert torch.equal(seen["x"][masked], torch.zeros_like(seen["x"][masked]))
    assert torch.equal(seen["pos"][masked], torch.zeros_like(seen["pos"][masked]))
    assert not bool(tcc._touching(seen["edge_index"], masked).any())
    assert bool(seen["explicit"].all()) and seen["distances"] is None
    assert tcc._pairs(seen["bonds"]) == tcc._pairs(batch.bond_edge_index)  # level 1: the bond list is the clean one
    assert any(masked[a] for a, _ in tcc._pairs(seen["bonds"])), "masked atoms must have bonds for this test to mean anything"

    # control: without the feature the encoder does see edges (and so distances) at masked atoms
    plain = _model(model_setup)
    seen_plain = _spy_encoder(plain, monkeypatch)
    _logits(plain, batch)
    assert bool(tcc._touching(seen_plain["edge_index"], masked).any())
    assert not torch.equal(seen_plain["pos"][masked], torch.zeros_like(seen_plain["pos"][masked]))


def test_the_shared_batch_is_never_modified_and_the_loss_frame_stays_clean(model_setup):
    hidden, plain = _model(model_setup, coconut=LEVEL1), _model(model_setup)
    batch = tcc._masked_batch(hidden, tcc._graphs())
    snapshot = {k: v.clone() for k, v in batch.to_dict().items() if isinstance(v, torch.Tensor)}
    on, on_batch = _logits(hidden, batch)
    off, off_batch = _logits(plain, batch)
    assert not torch.equal(on, off) and torch.isfinite(on).all()
    for name, value in snapshot.items():
        assert torch.equal(batch[name], value), name  # the caller's batch is untouched
    assert torch.equal(on_batch.pos, off_batch.pos)  # the distance-loss frame keeps the clean positions
    assert torch.equal(on_batch.z, batch.z) and torch.equal(on_batch.original_types, batch.original_types)
    assert torch.equal(on_batch.mlm_mask, batch.mlm_mask)
    assert torch.equal(on_batch.edge_index, batch.edge_index) and torch.equal(on_batch.bond_edge_index, batch.bond_edge_index)
    stats = on_batch.coconut_geometry_hiding_stats
    assert stats["masked_atoms"] == int(batch.mlm_mask.sum()) and stats["attention_bond_edges_added"] > 0
    assert not hasattr(off_batch, "coconut_geometry_hiding_stats")


def test_moving_a_masked_atom_changes_nothing_with_hiding_and_something_without(model_setup):
    hidden, plain = _model(model_setup, coconut=LEVEL1), _model(model_setup)
    batch = tcc._masked_batch(hidden, tcc._graphs())
    delta = 1.5 * torch.randn(int(batch.mlm_mask.sum()), 3, generator=torch.Generator().manual_seed(3))
    moved = tcc._displace_masked(batch, delta)
    assert not torch.equal(moved.edge_index, batch.edge_index), "precondition: the radius graph must change"
    a, _ = _logits(hidden, batch)
    b, _ = _logits(hidden, moved)
    torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
    leaky, _ = _logits(plain, batch)
    leaky_moved, _ = _logits(plain, moved)
    assert not torch.allclose(leaky, leaky_moved, atol=1e-4)  # the same probe detects the leak when the feature is off


def test_hiding_with_the_explicit_bonds_kept_is_not_the_same_as_dropping_them(model_setup):
    """Valence stays a visible channel at level 1: rewiring the bonds of masked atoms changes the logits."""
    model = _model(model_setup, coconut=LEVEL1)
    batch = tcc._masked_batch(model, tcc._graphs())
    masked, bonds = batch.mlm_mask, batch.bond_edge_index
    rewired = batch.clone()
    rewired.bond_edge_index = bonds[:, ~(masked[bonds[0]] != masked[bonds[1]])]
    a, _ = _logits(model, batch)
    b, _ = _logits(model, rewired)
    assert not torch.allclose(a, b, atol=1e-4)


def test_a_coconut_graph_alone_and_in_a_four_domain_batch_gets_the_same_logits(model_setup):
    model = _model(model_setup, coconut=LEVEL1, unimol=2.1)
    graphs = _four_domain_graphs(model)
    mixed = _batch(model, graphs)
    alone = _batch(model, [graphs[1]], seeds=(12,))
    mixed_logits, _ = _logits(model, mixed)
    alone_logits, _ = _logits(model, alone)
    first = mixed.batch == 1
    assert torch.equal(mixed.mlm_mask[first], alone.mlm_mask)
    assert torch.allclose(mixed_logits[first].float(), alone_logits.float(), atol=5e-2)


def test_domain_isolation_in_a_four_domain_batch(model_setup, monkeypatch):
    off, hidden = _model(model_setup), _model(model_setup, coconut=LEVEL1)
    batch = _batch(off, _four_domain_graphs(off))
    domains = [d for d in batch.dataset_type]
    assert domains == ["protein", "coconut", "rna", "unimol", "coconut"]
    plain_logits, _ = _logits(off, batch)
    hidden_logits, _ = _logits(hidden, batch)
    coconut_nodes = (batch.batch == 1) | (batch.batch == 4)
    # protein, RNA and UniMol graphs are untouched by the COCONUT feature; the COCONUT graphs change
    assert torch.equal(hidden_logits[~coconut_nodes], plain_logits[~coconut_nodes])
    assert not torch.equal(hidden_logits[coconut_nodes], plain_logits[coconut_nodes])
    assert hidden_logits.shape == plain_logits.shape and torch.isfinite(hidden_logits).all()


def _node_domain(batch):
    return torch.tensor([d for d in batch.batch.tolist()])


def test_unimol_hiding_and_coconut_hiding_each_hide_only_their_own_graphs(model_setup, monkeypatch):
    base = _model(model_setup)
    batch = _batch(base, _four_domain_graphs(base))
    masked = batch.mlm_mask
    names = batch.dataset_type
    seen = {}
    for label, coconut, unimol in (("none", None, None), ("unimol", None, 2.1), ("coconut", LEVEL1, None),
                                   ("both", LEVEL1, 2.1)):
        model = _model(model_setup, coconut=coconut, unimol=unimol)
        seen[label] = _spy_encoder(model, monkeypatch)
        _logits(model, batch)
        # (spy dictionaries are overwritten per model; copy what is needed now)
        seen[label] = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in seen[label].items()}

    def view(label):
        item = seen[label]
        # the encoder graph is compact (protein/RNA slots are removed); locate nodes by the graph ids it keeps
        nodes = {}
        for graph, name in enumerate(names):
            nodes[name, graph] = item["batch"] == graph
        return item, nodes

    for label, hides_coconut, hides_unimol in (("none", False, False), ("unimol", False, True),
                                               ("coconut", True, False), ("both", True, True)):
        item, nodes = view(label)
        compact_masked = item["x"] == 0
        for (name, graph), selector in nodes.items():
            touched = tcc._touching(item["edge_index"], selector & compact_masked)
            zero_pos = bool((item["pos"][selector & compact_masked] == 0).all()) if bool((selector & compact_masked).any()) else None
            should_hide = (name == "coconut" and hides_coconut) or (name == "unimol" and hides_unimol)
            if name in ("coconut", "unimol"):
                assert (not bool(touched.any())) == should_hide, (label, name, graph)
                if bool((selector & compact_masked).any()):
                    assert zero_pos == should_hide, (label, name, graph)
    # protein/RNA visible geometry is identical in every configuration
    base_item = seen["none"]
    for label in ("unimol", "coconut", "both"):
        other = seen[label]
        for graph, name in enumerate(names):
            if name in ("protein", "rna"):
                selector = base_item["batch"] == graph
                assert torch.equal(base_item["pos"][selector], other["pos"][selector]), (label, name)


def test_the_encoder_sees_the_same_bonds_in_every_configuration_at_level_one(model_setup, monkeypatch):
    base = _model(model_setup)
    batch = _batch(base, _four_domain_graphs(base))
    model = _model(model_setup, coconut=LEVEL1, unimol=2.1)
    seen = _spy_encoder(model, monkeypatch)
    _logits(model, batch)
    coconut = (seen["batch"] == 1) | (seen["batch"] == 4)
    coconut_bonds = seen["bonds"][:, coconut[seen["bonds"][0]]]
    clean = batch.bond_edge_index
    full_coconut = (batch.batch == 1) | (batch.batch == 4)
    clean = clean[:, full_coconut[clean[0]]]
    assert coconut_bonds.size(1) == clean.size(1)  # same number of bonds (indices are compact in the encoder graph)
    # protein, COCONUT, RNA, UniMol (its proxy bond list), COCONUT
    assert seen["explicit"].tolist() == [False, True, False, True, True]


def test_the_evaluation_counterfactual_on_a_hidden_model_changes_nothing_further(model_setup, monkeypatch):
    graphs = tcc._graphs()
    hidden = _model(model_setup, coconut=LEVEL1)
    batch = tcc._masked_batch(hidden, graphs)
    base_seen = _spy_encoder(hidden, monkeypatch)
    base, _ = _logits(hidden, batch)
    base_seen = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in base_seen.items()}
    hidden.counterfactual_eval = tcc._settings("coconut_geometry_hidden")
    seen = _spy_encoder(hidden, monkeypatch)
    again, _ = _logits(hidden, batch)
    torch.testing.assert_close(again, base, rtol=0, atol=1e-5)
    torch.testing.assert_close(seen["pos"], base_seen["pos"], rtol=0, atol=1e-5)
    for name in ("x", "edge_index", "bonds", "batch"):
        assert torch.equal(seen[name], base_seen[name]), name
    # and it equals the counterfactual on a model that has no hiding of its own
    plain = _model(model_setup)
    plain.counterfactual_eval = tcc._settings("coconut_geometry_hidden")
    only, _ = _logits(plain, batch)
    torch.testing.assert_close(only, base, rtol=0, atol=1e-5)
    # the other coconut modes still work on top of the hidden model
    for mode in ("coconut_topology_hidden", "coconut_context_shuffle"):
        hidden.counterfactual_eval = tcc._settings(mode)
        logits, _ = _logits(hidden, batch)
        assert torch.isfinite(logits).all()


def test_the_model_refuses_a_training_batch_without_a_mask_and_hides_nothing_in_evaluation(model_setup):
    model = _model(model_setup, coconut=LEVEL1, training=True)
    # the geometry-neutral protein/RNA view has its own mlm_mask requirement; switch it off to reach ours
    model.config.geometry_neutral_virtual_slots = {"enabled": False, "protein": False, "rna": False}
    batch = Batch.from_data_list([tcc._graphs()[0]])
    with pytest.raises(ValueError, match="coconut_masked_geometry_hiding needs batch.mlm_mask"):
        model.forward(copy.copy(batch))
    model.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(model.config.use_bfloat16)):
        _, nodes = model.forward(copy.copy(batch))  # no mask in evaluation / embedding: nothing is hidden, nothing fails
    assert torch.isfinite(nodes).all()


def test_the_model_names_the_molecule_of_a_multi_atom_graph_without_bonds(model_setup):
    model = _model(model_setup, coconut=LEVEL1)
    batch = tcc._masked_batch(model, tcc._graphs())
    batch.bond_edge_index = torch.empty((2, 0), dtype=torch.long)
    batch.has_explicit_bonds = torch.zeros(3, dtype=torch.bool)
    with pytest.raises(ValueError, match="explicit bond list") as info:
        _logits(model, batch)
    assert "mol_id=c0" in str(info.value)


def test_a_permuted_coconut_graph_gets_the_permuted_logits(model_setup):
    model = _model(model_setup, coconut=LEVEL1)
    batch = tcc._masked_batch(model, tcc._graphs()[:1])
    n = batch.z.numel()
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(4))
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(n)
    permuted = copy.copy(batch)
    for name in ("z", "pos", "original_types", "mlm_mask", "block_idx", "entity_idx"):
        setattr(permuted, name, getattr(batch, name)[perm])
    permuted.edge_index = inverse[batch.edge_index]
    permuted.bond_edge_index = inverse[batch.bond_edge_index]
    a, _ = _logits(model, batch)
    b, _ = _logits(model, permuted)
    assert torch.allclose(b.float(), a[perm].float(), atol=5e-2), float((b - a[perm]).abs().max())


# ---- level 2 in the model ------------------------------------------------------------------------------------


def test_level_two_drops_in_training_only_and_evaluation_is_level_one(model_setup, monkeypatch):
    level1, level2 = _model(model_setup, coconut=LEVEL1), _model(model_setup, coconut=LEVEL2)
    batch = tcc._masked_batch(level1, tcc._graphs())
    # evaluation: the level-2 model sees exactly the level-1 view and consumes no random numbers
    torch.manual_seed(5)
    state = torch.get_rng_state()
    eval_two, _ = _logits(level2, batch)
    assert torch.equal(torch.get_rng_state(), state)
    eval_one, _ = _logits(level1, batch)
    assert torch.equal(eval_two, eval_one)

    level2.train()
    seen = _spy_encoder(level2, monkeypatch)
    clean = tcc._pairs(batch.bond_edge_index)

    def bonds_for(seed):
        torch.manual_seed(seed)
        _logits(level2, batch)
        return tcc._pairs(seen["bonds"])

    runs = [bonds_for(seed) for seed in range(12)]
    assert runs[3] == bonds_for(3)  # determined by the (global, seeded) generator
    assert all(run <= clean for run in runs) and any(run != clean for run in runs)
    assert all(all((b, a) in run for a, b in run) for run in runs)  # symmetric
    assert level2.config.coconut_masked_geometry_hiding["bond_drop_max"] == 0.5


def test_the_level_two_generator_comes_from_the_seeded_global_rng(model_setup):
    model = _model(model_setup, coconut=LEVEL2, training=True)
    torch.manual_seed(21)
    a = model._coconut_hiding_generator()
    torch.manual_seed(21)
    b = model._coconut_hiding_generator()
    assert a[0] == b[0] == 0.5 and torch.equal(a[1].get_state(), b[1].get_state())
    torch.manual_seed(22)
    assert not torch.equal(model._coconut_hiding_generator()[1].get_state(), a[1].get_state())
    model.eval()
    assert model._coconut_hiding_generator() == (0.0, None)


def test_a_training_forward_with_both_levels_is_finite_and_has_gradients(model_setup):
    for setting in (LEVEL1, LEVEL2):
        model = _model(model_setup, coconut=setting, unimol=2.1, training=True)
        batch = _batch(model, _four_domain_graphs(model))
        torch.manual_seed(0)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(model.config.use_bfloat16)):
            _, nodes = model.forward(batch)
            loss = model.pretraining_tasks.mlm_head(nodes).float().logsumexp(dim=-1).mean()
        loss.backward()
        assert torch.isfinite(loss)
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                   for p in model.encoder.parameters())


# ---------------------------------------------------------------------------
# Startup line, resume, evaluation override, ledger
# ---------------------------------------------------------------------------


class _StopAfterBanner(Exception):
    pass


def _startup_output(monkeypatch, capsys, coconut):
    from core import train_pretrain

    def stop(*args, **kwargs):
        raise _StopAfterBanner

    monkeypatch.setattr(train_pretrain, "load_universal_dataset", stop)
    values = _values()
    values["coconut_masked_geometry_hiding"] = coconut
    config = create_pretraining_config(**values)
    with pytest.raises(_StopAfterBanner):
        train_pretrain.train_universal_pretraining(config, "d", "/nonexistent", "/nonexistent", "p", "r")
    return [line for line in capsys.readouterr().out.splitlines() if "COCONUT masked-geometry hiding" in line]


def test_startup_logs_the_level_or_the_disabled_state(monkeypatch, capsys):
    assert _startup_output(monkeypatch, capsys, OFF) == ["COCONUT masked-geometry hiding: DISABLED"]
    assert _startup_output(monkeypatch, capsys, LEVEL1) == [
        "COCONUT masked-geometry hiding: ENABLED (level 1, geometry hidden, bonds kept; bond_drop_max=0.0)"]
    assert _startup_output(monkeypatch, capsys, LEVEL2) == [
        "COCONUT masked-geometry hiding: ENABLED (level 2, random bond drop in training only; bond_drop_max=0.5)"]


def test_the_hiding_checkpoint_loads_into_a_model_without_the_key_and_back(model_setup):
    """No parameter is added: the state dict of a hiding model is the state dict of the plain one."""
    plain, hidden = _model(model_setup), _model(model_setup, coconut=LEVEL2)
    assert list(plain.state_dict()) == list(hidden.state_dict())
    hidden.load_state_dict(plain.state_dict())
    plain.load_state_dict(hidden.state_dict())
    assert hidden.hparams["config"]["coconut_masked_geometry_hiding"] == LEVEL2 or hidden.config.coconut_masked_geometry_hiding == LEVEL2


# ---------------------------------------------------------------------------
# The production training path (tiny model, CPU): masking, hiding, losses, validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("setting", [LEVEL1, LEVEL2], ids=["level1", "level2"])
def test_a_tiny_training_run_applies_the_hiding_in_training_and_validation(tmp_path, monkeypatch, setting):
    from conftest import sdpa_varlen
    import esa.mha_flash_varlen as flash_module
    import test_resume_determinism as trd
    from core import pretraining_model, train_pretrain

    monkeypatch.setenv("MIND_INDEX_MAP_CACHE_DIR", str(tmp_path / "index_maps"))
    monkeypatch.setattr(flash_module, "flash_attn_varlen_func", sdpa_varlen)
    monkeypatch.setattr(pretraining_model.bnb.optim, "AdamW8bit", torch.optim.AdamW)  # the 8-bit optimizer needs CUDA
    data = tmp_path / "data"
    data.mkdir()
    tev._write_split(data, "val", 0)
    tev._write_split(data, "test", 100)
    values = trd.tiny_values(data, epochs=1)
    values["coconut_masked_geometry_hiding"] = dict(setting)
    calls = []
    real = pretraining_model.hide_masked_coconut_geometry

    def recording(**kwargs):
        view = real(**kwargs)
        calls.append({"bond_drop_max": kwargs["bond_drop_max"], "generator": kwargs["generator"] is not None,
                      "training": torch.is_grad_enabled(), "stats": dict(view.stats)})
        return view

    monkeypatch.setattr(pretraining_model, "hide_masked_coconut_geometry", recording)
    threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        _, trainer = train_pretrain.train_universal_pretraining(
            create_pretraining_config(**values), "PDB", "", str(tmp_path / "out"), "p", "r")
    finally:
        torch.set_num_threads(threads)
    assert trainer.global_step == trd.BATCHES
    metrics = trainer.callback_metrics
    assert torch.isfinite(metrics["train_total_loss_epoch"]) and torch.isfinite(metrics["train_mlm_loss_epoch"])
    training = [c for c in calls if c["training"]]
    evaluation = [c for c in calls if not c["training"]]
    assert len(training) >= trd.BATCHES and evaluation  # every training step and the validation runs hid COCONUT atoms
    assert sum(c["stats"]["masked_atoms"] for c in calls) > 0
    # evaluation never drops: no generator, bond_drop_max 0; training draws only at level 2
    assert all(c["bond_drop_max"] == 0.0 and not c["generator"] for c in evaluation)
    assert all(c["bond_drop_max"] == setting["bond_drop_max"] and c["generator"] == (setting["bond_drop_max"] > 0)
               for c in training)
    assert sum(c["stats"]["bond_pairs_dropped"] for c in evaluation) == 0
    if setting["bond_drop_max"] > 0:
        assert sum(c["stats"]["bond_pairs_dropped"] for c in training) > 0
