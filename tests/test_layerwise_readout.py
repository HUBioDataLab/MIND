"""Layer-wise read-out hooks (downstream.common.encoder.BlockStateCapture / embed_batch_depths).

CPU tests on a tiny production-shaped model through the ``cpu_flash`` stand-in (tests/conftest.py): the hooks are off by
default and leave the standard embedding untouched, depth L equals the existing embedding, the depths have the right
shape and order, and every hook is removed after use. Both ESA layouts (padded [B, N, D] and packed [T, D]) are covered.
"""

import os

import pytest
import pytorch_lightning as pl
import torch

from core.pretraining_config import create_pretraining_config, load_config_yaml
from core.pretraining_model import PretrainingESAModel
from downstream.common import encoder as enc
from downstream.common import graph_builder as gb
from downstream.common.missing_atoms import apply_policy, parse_policy
from downstream.common.structure_io import read_chains
from downstream_helpers import chain_of, pdb_text

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASK = parse_policy({"policy": "drop_residue_missing_backbone", "incomplete_sidechain": "mask"})
CHAINS = {"c1": (["ALA"] * 16, {}), "c2": (["GLY", "TRP", "SER", "LYS"] * 3, {}), "m": (["ALA", "LYS", "TRP", "SER"] * 4, {1: ("NZ",)})}


def _model(packed: bool, tmp_path, seed: int = 0):
    values = load_config_yaml(os.path.join(REPO, "core", "pretraining_config_multidomain_1m.yaml"))
    layers = len(values["layer_types"])
    values.update(hidden_dims=[32] * layers, num_heads=[4] * layers, graph_dim=32, mlp_hidden_size=64,
                  gaussian_kernels=16, esa_packed_rows=packed)
    torch.manual_seed(seed)
    model = PretrainingESAModel(create_pretraining_config(**values))
    path = tmp_path / f"tiny_{packed}.ckpt"
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams),
                "pytorch-lightning_version": pl.__version__, "epoch": 0, "global_step": 0}, path)
    return enc.load_mind_encoder(str(path), "cpu")


def _samples(tmp_path, config):
    out = []
    for name, (resnames, drops) in CHAINS.items():
        path = tmp_path / f"{name}.pdb"
        path.write_text(pdb_text({"A": chain_of(resnames, drops=drops)}))
        result = apply_policy(read_chains(path, mse_to_met=True)["A"], MASK)
        node = gb.build_node_sample(result.residues, result.masked, name, sequence_index=result.sequence_index)
        out.append(gb.runtime_sample(gb.compact_sample(node), gb.edge_free_schema(3, {}), config, seed=0))
    return out


def _hook_count(model):
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks) for m in model.modules())


@pytest.mark.parametrize("packed", [False, True])
def test_hooks_off_leave_the_standard_embedding_byte_identical(cpu_flash, tmp_path, packed):
    model = _model(packed, tmp_path)
    before = enc.embed_batch(model, _samples(tmp_path, model.config), "cpu")
    assert _hook_count(model) == 0
    enc.embed_batch_depths(model, _samples(tmp_path, model.config), "cpu")  # the diagnostic path ran in between
    after = enc.embed_batch(model, _samples(tmp_path, model.config), "cpu")
    assert _hook_count(model) == 0
    for mode in enc.POOLINGS:
        assert torch.equal(before[mode], after[mode]), mode


@pytest.mark.parametrize("packed", [False, True])
def test_depth_shapes_order_and_last_depth_equals_the_standard_embedding(cpu_flash, tmp_path, packed):
    model = _model(packed, tmp_path)
    blocks = len(model.esa_backbone.encoder)
    assert blocks == 6
    names = enc.layer_pooling_names(model)
    assert names == ["mean_atoms"] + [f"mean_atoms_d{k}" for k in range(blocks + 1)]
    out = enc.embed_batch_depths(model, _samples(tmp_path, model.config), "cpu")
    assert sorted(out) == sorted(names)
    standard = enc.embed_batch(model, _samples(tmp_path, model.config), "cpu", ["mean_atoms"])["mean_atoms"]
    assert torch.equal(out["mean_atoms"], standard)
    assert torch.equal(out[enc.depth_pooling_name(blocks)], standard)  # depth 6 == the existing embedding, bit for bit
    for depth in range(blocks + 1):
        value = out[enc.depth_pooling_name(depth)]
        assert value.shape == (len(CHAINS), 32) and value.dtype == torch.float32 and torch.isfinite(value).all()
    for depth in range(blocks):  # every block changes the state
        assert not torch.allclose(out[enc.depth_pooling_name(depth)], out[enc.depth_pooling_name(depth + 1)])


@pytest.mark.parametrize("packed", [False, True])
def test_depth_definition_against_hand_computed_block_states(cpu_flash, tmp_path, packed):
    model = _model(packed, tmp_path)
    esa = model.esa_backbone
    recorded = {}
    handles = [esa.register_forward_pre_hook(lambda m, a, k: recorded.__setitem__("x", (a[0] if a else k["X"]).detach().clone()),
                                              with_kwargs=True)]
    handles += [block.register_forward_hook(lambda m, a, o, i=i: recorded.__setitem__(i, o[0].detach().clone()))
                for i, block in enumerate(esa.encoder)]
    batch = enc.collate(_samples(tmp_path, model.config))
    with torch.no_grad():
        enc.encode(model, batch)
    for handle in handles:
        handle.remove()
    batch = enc.collate(_samples(tmp_path, model.config))
    with torch.no_grad():
        _, states, pool_mask = enc.encode_depths(model, batch)
    active = torch.where(batch.active_node_mask)[0]
    if recorded["x"].dim() == 3:  # padded: take the rows of the real nodes in graph order
        mapping = batch.batch[active]
        counts = torch.bincount(mapping)
        rows = torch.cat([torch.arange(int(c)) for c in counts])
        take = lambda t: t[mapping, rows]  # noqa: E731
    else:
        take = lambda t: t  # noqa: E731
    assert torch.equal(states[0][active], take(recorded["x"]).float())
    for k in range(len(esa.encoder)):
        expected = take(recorded[k] + recorded["x"]).float()
        assert torch.equal(states[k + 1][active], expected), k
    inactive = torch.ones(batch.z.numel(), dtype=torch.bool)
    inactive[active] = False
    assert not states[0][inactive].any()  # rows that were never ESA nodes stay zero (and are never pooled)
    assert not (pool_mask & inactive).any()


def test_hooks_are_removed_after_use_and_after_an_exception(cpu_flash, tmp_path):
    model = _model(True, tmp_path)
    with enc.BlockStateCapture(model):
        assert _hook_count(model) == 1 + len(model.esa_backbone.encoder)
    assert _hook_count(model) == 0
    with pytest.raises(RuntimeError, match="sentinel"):
        with enc.BlockStateCapture(model):
            raise RuntimeError("sentinel")
    assert _hook_count(model) == 0
    capture = enc.BlockStateCapture(model)
    with pytest.raises(RuntimeError, match="captured 0 block outputs"):
        with capture:
            capture.node_states()  # no forward ran inside the context
    assert _hook_count(model) == 0


def test_capture_refuses_models_it_cannot_describe(cpu_flash, tmp_path):
    model = _model(True, tmp_path)
    model.esa_backbone.out_proj = torch.nn.Linear(32, 32)
    with pytest.raises(ValueError, match="out_proj"):
        enc.BlockStateCapture(model)
    with pytest.raises(ValueError, match="esa_backbone.encoder"):
        enc.BlockStateCapture(torch.nn.Linear(2, 2))


def test_a_hook_that_no_longer_matches_the_read_out_fails_loudly(cpu_flash, tmp_path, monkeypatch):
    model = _model(True, tmp_path)
    original = enc.BlockStateCapture.node_states

    def corrupted(self):
        states = original(self)
        states[-1] = states[-1] + 1.0
        return states
    monkeypatch.setattr(enc.BlockStateCapture, "node_states", corrupted)
    with pytest.raises(ValueError, match="do not reproduce the model read-out"):
        enc.embed_batch_depths(model, _samples(tmp_path, model.config), "cpu")
    assert _hook_count(model) == 0


def test_embed_split_mind_with_layer_depths_matches_the_standard_split_embedding(cpu_flash, tmp_path):
    import numpy as np
    from downstream.embed import embed_split_mind
    from downstream.tasks.ec import dataset
    from test_downstream_ec_dataset import _write_task
    from test_downstream_encoder import _tiny_checkpoint

    config = _write_task(tmp_path / "data")
    assert dataset.build_processed(config, splits=["valid"], workers=1) == 0
    split = dataset.ProcessedSplit(dataset.processed_dir(config) / "valid.pt")
    model = _tiny_checkpoint(tmp_path / "tiny.ckpt").eval()
    standard = embed_split_mind(model, split, "cpu", seed=0, poolings=["mean_atoms"], max_atoms=100)
    names = enc.layer_pooling_names(model)
    layered = embed_split_mind(model, split, "cpu", seed=0, poolings=names, max_atoms=100, layer_depths=True)
    assert sorted(layered) == sorted(names)
    np.testing.assert_array_equal(layered["mean_atoms"], standard["mean_atoms"])
    np.testing.assert_array_equal(layered["mean_atoms_d6"], standard["mean_atoms"])
    assert layered["mean_atoms_d0"].shape == standard["mean_atoms"].shape
    assert not np.array_equal(layered["mean_atoms_d0"], layered["mean_atoms_d6"])
    with pytest.raises(ValueError, match="expected"):
        embed_split_mind(model, split, "cpu", seed=0, poolings=["mean_atoms", "ca"], max_atoms=100, layer_depths=True)


def test_embed_main_writes_depth_arrays_and_default_flags_leave_the_record_unchanged(cpu_flash, tmp_path, monkeypatch):
    """``downstream.embed.main`` end to end on CPU: the CUDA gate, the kernel device and the checkpoint load are replaced."""
    import json

    import numpy as np
    from downstream import embed
    from downstream.common import registry
    from downstream.tasks.ec import dataset
    from test_downstream_ec_dataset import _write_task
    from test_downstream_encoder import _tiny_checkpoint

    config = _write_task(tmp_path / "data")
    assert dataset.build_processed(config, splits=["valid"], workers=1) == 0
    monkeypatch.setattr(dataset, "load_task_config", lambda *a, **k: config)
    _tiny_checkpoint(tmp_path / "tiny.ckpt")
    outputs = tmp_path / "outputs"
    registry.snapshot_model(tmp_path / "tiny.ckpt", "tiny", root=outputs)
    monkeypatch.setattr(embed, "enable_deterministic_algorithms", lambda: None)
    real_load = enc.load_mind_encoder  # embed.mind_encoder is this same module: keep the originals before patching
    monkeypatch.setattr(embed.mind_encoder, "load_mind_encoder", lambda path, device, **k: real_load(path, "cpu", **k))
    real_depths = enc.embed_batch_depths
    monkeypatch.setattr(embed.mind_encoder, "embed_batch_depths", lambda model, samples, device: real_depths(model, samples, "cpu"))
    real_batch = enc.embed_batch
    monkeypatch.setattr(embed.mind_encoder, "embed_batch", lambda model, samples, device, modes: real_batch(model, samples, "cpu", modes))

    common = ["--task", "ec", "--model", "tiny", "--device", "cuda:0", "--outputs-root", str(outputs),
              "--splits", "valid"]
    assert embed.main(common + ["--layer-depths"]) == 0
    arrays = np.load(registry.embeddings_path("ec", "tiny", "valid", root=outputs))
    names = [f"emb_mean_atoms_d{k}" for k in range(7)] + ["emb_mean_atoms"]
    assert sorted(k for k in arrays if k.startswith("emb_")) == sorted(names)
    np.testing.assert_array_equal(arrays["emb_mean_atoms_d6"], arrays["emb_mean_atoms"])
    record = json.loads(registry.embeddings_path("ec", "tiny", "valid", root=outputs).with_suffix(".json").read_text())
    assert record["layer_depths"] is True and record["esa_blocks"] == 6 and "depth 0" in record["layer_depth_definition"]

    # without the flag: the usual three poolings, no depth arrays, no layer-depth fields in the record
    plain_root = tmp_path / "plain"
    registry.snapshot_model(tmp_path / "tiny.ckpt", "tiny", root=plain_root)
    assert embed.main(["--task", "ec", "--model", "tiny", "--device", "cuda:0", "--outputs-root", str(plain_root),
                       "--splits", "valid"]) == 0
    plain = np.load(registry.embeddings_path("ec", "tiny", "valid", root=plain_root))
    assert sorted(k for k in plain if k.startswith("emb_")) == ["emb_ca", "emb_mean_atoms", "emb_mean_residues"]
    np.testing.assert_array_equal(plain["emb_mean_atoms"], arrays["emb_mean_atoms"])
    plain_record = json.loads(registry.embeddings_path("ec", "tiny", "valid", root=plain_root).with_suffix(".json").read_text())
    assert "layer_depths" not in plain_record and "layer_depth_definition" not in plain_record
    with pytest.raises(SystemExit):  # an unsupported task refuses the flag
        embed.main(["--task", "lba", "--model", "tiny", "--layer-depths", "--device", "cuda:0", "--outputs-root", str(plain_root)])
