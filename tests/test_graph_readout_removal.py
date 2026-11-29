"""Contract for building the ESA model without the terminal 'P' graph readout.

No pretraining loss reads the PMA graph embedding, so a model without the 'P' layer
produces the same node states, losses and gradients as one with it, given the same
shared weights, the same random state at the step and the zero-dropout production
config (the PMA consumes random numbers when its dropout is active, which would shift
the edge sampling of the distance losses). Checkpoints written with the readout (and
with heads of disabled tasks) must load into models that do not build them, and a
config with 'P' must keep the parameter layout and seeded initial weights it always had.
The CUDA flash kernel is replaced by the per-sequence SDPA stand-in (``cpu_flash``).
"""

from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytorch_lightning as pl
import torch
from pytorch_lightning.trainer.states import TrainerFn
from torch_geometric.data import Batch

from core.pretraining_config import create_pretraining_config, load_config_yaml
from core.pretraining_model import (
    PretrainingESAModel,
    _drop_optimizer_entries,
    _drop_unbuilt_module_keys,
)
from core.pretraining_tasks import PretrainingTasks
from downstream.common.encoder import init_fingerprint
from data_loading.build_edge_free_chunks import write_edge_free_chunk
from data_loading.lazy_universal_dataset import LazyUniversalDataset
from data_loading.pt_schema import edge_free_runtime_contract_from_config
from esa.masked_layers import ESA

from test_coconut_batch_contract import _sample, _write_legacy

REPO_ROOT = Path(__file__).resolve().parents[1]
FOUR_DOMAIN_CONFIG = REPO_ROOT / "core" / "pretraining_config_multidomain_1m_coconut.yaml"
READOUT_PREFIX = "esa_backbone.decoder"
COORDINATE_HEAD_PREFIX = "pretraining_tasks.coordinate_denoising_head."


def _with_terminal_p(values):
    return {
        **values,
        "layer_types": list(values["layer_types"]) + ["P"],
        "hidden_dims": list(values["hidden_dims"]) + [values["hidden_dims"][-1]],
        "num_heads": list(values["num_heads"]) + [values["num_heads"][-1]],
    }


def _build(values, seed=0):
    torch.manual_seed(seed)
    return PretrainingESAModel(create_pretraining_config(**values))


def _coordinate_head_tensors(model, seed=1):
    """Coordinate-denoising head tensors, which a checkpoint may carry although the task is disabled."""
    torch.manual_seed(seed)
    head = model.pretraining_tasks._create_coordinate_denoising_head()
    return OrderedDict(
        (f"pretraining_tasks.coordinate_denoising_head.{name}", tensor)
        for name, tensor in head.state_dict().items()
    )


def _four_domain_batch(tmp_path, monkeypatch, config):
    monkeypatch.setenv("MIND_INDEX_MAP_CACHE_DIR", str(tmp_path / "index_maps"))
    specs = [
        ("protein", dict(blocks=6)),
        ("rna", dict(blocks=3)),
        ("unimol", dict(size=12)),
        ("coconut", dict(size=9, bonds=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]))),
    ]
    paths = []
    for domain, kwargs in specs:
        sample = _sample(domain, **kwargs)
        if domain in {"protein", "rna"}:
            chunk = tmp_path / f"{domain}_edgefree_chunk_0"
            write_edge_free_chunk(
                [sample], chunk, domain=domain, source={"test": "graph_readout_removal"},
                sequence_neighbors_k=3 if domain == "protein" else None,
            )
            paths.append(next((chunk / "processed").glob("*.pt")))
        else:
            paths.append(_write_legacy(tmp_path, sample))
    dataset = LazyUniversalDataset(
        [str(path) for path in paths], verbose=False, load_metadata=True,
        edge_free_runtime=edge_free_runtime_contract_from_config(config),
    )
    samples = [dataset[i] for i in range(len(specs))]
    assert sorted(sample.dataset_type for sample in samples) == ["coconut", "protein", "rna", "unimol"]
    return samples


def _training_step(model, samples, seed):
    """Run the production ``training_step`` and record everything it logs."""
    logged = {}

    def record(name, value, *args, **kwargs):
        assert name not in logged, f"{name} logged twice"
        logged[name] = value.detach().clone() if isinstance(value, torch.Tensor) else torch.tensor(value)

    captured = {}
    compute = model._compute_pretraining_losses

    def capture(batch, graph_embeddings, node_embeddings, *args, **kwargs):
        captured["graph"], captured["nodes"] = graph_embeddings, node_embeddings.detach().clone()
        return compute(batch, graph_embeddings, node_embeddings, *args, **kwargs)

    model.log = record
    model._compute_pretraining_losses = capture
    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    batch = Batch.from_data_list([sample.clone() for sample in samples])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        total_loss = model.training_step(batch, batch_idx=0)
    total_loss.backward()
    grads = {name: p.grad for name, p in model.named_parameters()}
    return total_loss.detach(), logged, captured, grads


def test_production_model_without_graph_readout_trains_bit_identically(cpu_flash, tmp_path, monkeypatch):
    values = load_config_yaml(FOUR_DOMAIN_CONFIG)
    assert "P" not in values["layer_types"]
    with_p = _build(_with_terminal_p(values))
    without_p = _build(values, seed=123)

    # A checkpoint with the graph readout and the head of a disabled task.
    state_dict = with_p.state_dict()
    state_dict.update(_coordinate_head_tensors(with_p))
    checkpoint = {"state_dict": state_dict}
    without_p.on_load_checkpoint(checkpoint)
    without_p.load_state_dict(checkpoint["state_dict"], strict=True)

    samples = _four_domain_batch(tmp_path, monkeypatch, without_p.config)
    loss_p, logged_p, captured_p, grads_p = _training_step(with_p, samples, seed=7)
    loss_n, logged_n, captured_n, grads_n = _training_step(without_p, samples, seed=7)

    assert captured_p["graph"] is not None and captured_n["graph"] is None
    assert torch.equal(captured_p["nodes"], captured_n["nodes"])
    assert torch.equal(loss_p, loss_n)
    tasks = without_p.config.pretraining_tasks
    for task in tasks:
        assert f"train_{task}_loss" in logged_n
    per_type = [name for name in logged_n if name.startswith(("train_protein_", "train_rna_", "train_coconut_"))]
    assert per_type, "per-type losses were not computed"
    assert logged_p.keys() == logged_n.keys()
    for name in logged_n:
        assert torch.equal(logged_p[name], logged_n[name]), name

    readout = {name for name in grads_p if name.startswith(READOUT_PREFIX)}
    assert readout and all(grads_p[name] is None for name in readout)
    # A config with 'P' also builds the coordinate-denoising head of the disabled task.
    coordinate_head = {name for name in grads_p if name.startswith(COORDINATE_HEAD_PREFIX)}
    assert coordinate_head and all(grads_p[name] is None for name in coordinate_head)
    assert set(grads_p) - readout - coordinate_head == set(grads_n)
    for name, grad in grads_n.items():
        assert grad is not None, f"{name} received no gradient"
        assert torch.equal(grads_p[name], grad), name


def test_checkpoint_key_and_optimizer_migration_is_explicit():
    model_keys = ["encoder.w", "esa_backbone.encoder.0.w", "pretraining_tasks.bin_boundaries",
                  "pretraining_tasks.mlm_head.0.weight"]
    checkpoint = OrderedDict((key, torch.zeros(2)) for key in [
        "encoder.w", "esa_backbone.encoder.0.w", "esa_backbone.decoder.0.pma.S",
        "esa_backbone.decoder_linear.weight", "pretraining_tasks.bin_boundaries",
        "pretraining_tasks.mlm_head.0.weight", "pretraining_tasks.coordinate_denoising_head.0.weight",
    ])
    filtered, dropped = _drop_unbuilt_module_keys(checkpoint, model_keys)
    assert list(filtered) == model_keys
    assert dropped == ["esa_backbone.decoder.0.pma.S", "esa_backbone.decoder_linear.weight",
                       "pretraining_tasks.coordinate_denoising_head.0.weight"]

    with pytest.raises(RuntimeError, match="unexpected key"):
        _drop_unbuilt_module_keys(OrderedDict(checkpoint, extra=torch.zeros(1)), model_keys)
    with pytest.raises(RuntimeError, match="missing key"):
        _drop_unbuilt_module_keys(OrderedDict(list(checkpoint.items())[1:]), model_keys)
    # A model that builds the readout must find it in the checkpoint.
    with pytest.raises(RuntimeError, match="missing key"):
        _drop_unbuilt_module_keys(filtered, model_keys + ["esa_backbone.decoder.0.pma.S"])

    params = [key for key in checkpoint if key != "pretraining_tasks.bin_boundaries"]
    optimizer = {"param_groups": [{"lr": 1.0, "params": list(range(6))}],
                 "state": {0: "a", 1: "b", 4: "c"}}
    (remapped,) = _drop_optimizer_entries([optimizer], params, dropped)
    assert remapped["param_groups"] == [{"lr": 1.0, "params": [0, 1, 2]}]
    assert remapped["state"] == {0: "a", 1: "b", 2: "c"}
    with pytest.raises(RuntimeError, match="refusing to drop trained state"):
        _drop_optimizer_entries([{**optimizer, "state": {2: "x"}}], params, dropped)
    with pytest.raises(RuntimeError, match="unsupported optimizer layout"):
        _drop_optimizer_entries([optimizer], params[:-1], dropped)


def test_optimizer_migration_accepts_only_the_layout_configure_optimizers_writes():
    names = ["w.a", "esa_backbone.decoder_linear.weight", "w.b"]
    dropped = ["esa_backbone.decoder_linear.weight"]
    moments = {0: {"step": 1}, 2: {"step": 2}}
    # Same-size group in another order: unnamed ids could pair moments with the wrong parameter.
    for groups in ([{"params": [2, 1, 0]}], [{"params": [0]}, {"params": [1, 2]}], [{"params": [0, 1]}]):
        with pytest.raises(RuntimeError, match="unsupported optimizer layout"):
            _drop_optimizer_entries([{"param_groups": groups, "state": moments}], names, dropped)
    with pytest.raises(RuntimeError, match="param_names disagree"):
        _drop_optimizer_entries([{"param_groups": [{"params": [0, 1, 2], "param_names": names[::-1]}],
                                  "state": moments}], names, dropped)
    with pytest.raises(RuntimeError, match="outside the parameter ids"):
        _drop_optimizer_entries([{"param_groups": [{"params": [0, 1, 2]}], "state": {**moments, 7: {}}}],
                                names, dropped)

    # State entries that are not parameter ids are kept; saved param_names follow the renumbering.
    saved = {"param_groups": [{"lr": 0.1, "params": [0, 1, 2], "param_names": names}],
             "state": {**moments, "metadata": {"custom": True}}}
    (remapped,) = _drop_optimizer_entries([saved], names, dropped)
    assert remapped["param_groups"] == [{"lr": 0.1, "params": [0, 1], "param_names": ["w.a", "w.b"]}]
    assert remapped["state"] == {0: {"step": 1}, 1: {"step": 2}, "metadata": {"custom": True}}


def _tiny_values(**overrides):
    values = load_config_yaml(FOUR_DOMAIN_CONFIG)
    layers = len(values["layer_types"])
    values.update(hidden_dims=[32] * layers, num_heads=[4] * layers, graph_dim=32,
                  mlp_hidden_size=64, gaussian_kernels=16)
    values.update(overrides)
    return values


def test_config_with_terminal_p_still_builds_loads_and_returns_a_graph_embedding(
    cpu_flash, tmp_path, monkeypatch
):
    old_model = _build(_with_terminal_p(_tiny_values()))
    assert hasattr(old_model.esa_backbone, "decoder")
    assert old_model.parameter_counts()["graph_readout"] > 0
    assert hasattr(old_model.pretraining_tasks, "coordinate_denoising_head")
    state_dict = old_model.state_dict()
    path = tmp_path / "with_readout.ckpt"
    torch.save({"state_dict": state_dict, "hyper_parameters": dict(old_model.hparams),
                "pytorch-lightning_version": pl.__version__, "epoch": 0, "global_step": 0}, path)

    loaded = PretrainingESAModel.load_from_checkpoint(str(path), map_location="cpu", strict=True)
    assert loaded.config.layer_types[-1] == "P"
    for name, tensor in old_model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor), name

    samples = _four_domain_batch(tmp_path, monkeypatch, loaded.config)
    batch = Batch.from_data_list([sample.clone() for sample in samples])
    loaded.eval()
    loaded._ensure_mlm_attributes(batch, batch_idx=0, is_validation=True)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        graph, nodes = loaded(batch)
    assert graph.shape == (len(samples), loaded.config.graph_dim)
    assert nodes.shape == (batch.num_nodes, loaded.config.graph_dim)
    assert torch.isfinite(graph.float()).all() and torch.isfinite(nodes.float()).all()


def test_head_of_the_disabled_coordinate_denoising_task_is_not_built():
    model = _build(_tiny_values())
    assert "coordinate_denoising" not in model.config.pretraining_tasks
    assert not hasattr(model.pretraining_tasks, "coordinate_denoising_head")
    assert not any("coordinate_denoising" in name for name, _ in model.named_parameters())

    enabled = PretrainingTasks(create_pretraining_config(
        graph_dim=16, pretraining_tasks=["mlm", "coordinate_denoising"]
    ))
    assert isinstance(enabled.coordinate_denoising_head, torch.nn.Module)
    # A config with 'P' builds it as it always did (initial-weight identity, see below).
    assert hasattr(_build(_with_terminal_p(_tiny_values())).pretraining_tasks, "coordinate_denoising_head")


def test_parameter_counts_of_the_production_architecture():
    values = load_config_yaml(FOUR_DOMAIN_CONFIG)
    without_p = _build(values).parameter_counts()
    with_p = _build(_with_terminal_p(values)).parameter_counts()
    assert without_p == {"downstream_encoder": 5_056_730, "pretraining_heads": 317_843,
                         "graph_readout": 0, "total": 5_374_573}
    assert with_p["graph_readout"] == 863_744
    assert with_p["downstream_encoder"] == without_p["downstream_encoder"]
    coordinate_head = 256 * 128 + 128 + 128 * 3 + 3
    assert with_p["pretraining_heads"] == without_p["pretraining_heads"] + coordinate_head
    assert with_p["total"] == without_p["total"] + with_p["graph_readout"] + coordinate_head


# sha256 (downstream.common.encoder.init_fingerprint) of the whole initial state dict of the
# production four-domain config with a terminal 'P', as stored in the saved configs of earlier
# snapshots. Computed with the code before the readout became optional (which built the
# coordinate-denoising head unconditionally), torch 2.7.1 on CPU, and matched exactly by this
# code. A random-init downstream control built from such a saved config must keep these
# weights, since its cached embedding splits are keyed by snapshot and seed only. Another torch
# release may draw different initial values; recompute then from the earlier revision.
LEGACY_P_INIT_FINGERPRINTS = {
    0: "42e12ef941f1e273719adc8081465fad9a7471afa3b5c424e69a83fcbf62fe66",
    1: "e2c0703fa4b0334cc69eaef44fea968bbb22da61f09d41f387558c76f046ead3",
}


@pytest.mark.parametrize("seed", sorted(LEGACY_P_INIT_FINGERPRINTS))
def test_config_with_terminal_p_keeps_its_seeded_initial_weights(seed):
    config = dict(vars(create_pretraining_config(**_with_terminal_p(load_config_yaml(FOUR_DOMAIN_CONFIG)))))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = PretrainingESAModel(config=config)
    assert init_fingerprint(model) == LEGACY_P_INIT_FINGERPRINTS[seed], (
        f"torch {torch.__version__}: seeded initial weights of a config with 'P' changed")


def _legacy_batchnorm_checkpoint():
    """A config with 'P' and BatchNorm (the readout decoder has buffers) plus trained AdamW state."""
    source = _build(_with_terminal_p(_tiny_values(norm_type="BN")))
    decoder_buffers = [name for name, _ in source.named_buffers() if name.startswith(READOUT_PREFIX)]
    assert decoder_buffers, "the legacy decoder must carry buffers for this regression"
    optimizer = torch.optim.AdamW(source.parameters(), lr=1e-3)
    for name, parameter in source.named_parameters():
        if not name.startswith((READOUT_PREFIX, COORDINATE_HEAD_PREFIX)):
            parameter.grad = torch.full_like(parameter, 0.5)
    optimizer.step()
    checkpoint = {"state_dict": source.state_dict(), "hyper_parameters": dict(source.hparams),
                  "optimizer_states": [optimizer.state_dict()]}
    return source, optimizer, checkpoint


def test_full_resume_renumbers_optimizer_state_of_a_batchnorm_readout_checkpoint():
    source, source_optimizer, checkpoint = _legacy_batchnorm_checkpoint()
    target = _build(_tiny_values(norm_type="BN"), seed=5)
    target._trainer = SimpleNamespace(state=SimpleNamespace(fn=TrainerFn.FITTING))
    try:
        rng = torch.get_rng_state()
        target.on_load_checkpoint(checkpoint)
        assert torch.equal(torch.get_rng_state(), rng), "rebuilding the source model moved the RNG"
    finally:
        target._trainer = None
    target.load_state_dict(checkpoint["state_dict"], strict=True)
    optimizer = torch.optim.AdamW(target.parameters(), lr=1e-3)
    optimizer.load_state_dict(checkpoint["optimizer_states"][0])
    source_params = dict(source.named_parameters())
    restored = 0
    for name, parameter in target.named_parameters():
        expected = source_optimizer.state[source_params[name]]
        actual = optimizer.state[parameter]
        assert expected.keys() == actual.keys(), name
        for key in expected:
            assert torch.equal(torch.as_tensor(actual[key]), torch.as_tensor(expected[key])), (name, key)
        restored += 1
    assert restored == len(source_optimizer.state)


def test_weight_only_load_leaves_the_optimizer_state_alone():
    _, _, checkpoint = _legacy_batchnorm_checkpoint()
    saved_optimizer = checkpoint["optimizer_states"]
    target = _build(_tiny_values(norm_type="BN"), seed=5)
    target.on_load_checkpoint(checkpoint)
    target.load_state_dict(checkpoint["state_dict"], strict=True)
    assert checkpoint["optimizer_states"] is saved_optimizer


def test_full_resume_refuses_a_checkpoint_its_saved_config_does_not_rebuild():
    _, _, checkpoint = _legacy_batchnorm_checkpoint()
    checkpoint["hyper_parameters"] = {"config": {**checkpoint["hyper_parameters"]["config"], "norm_type": "LN"}}
    target = _build(_tiny_values(norm_type="BN"), seed=5)
    target._trainer = SimpleNamespace(state=SimpleNamespace(fn=TrainerFn.FITTING))
    try:
        with pytest.raises(RuntimeError, match="does not rebuild its state dict"):
            target.on_load_checkpoint(checkpoint)
    finally:
        target._trainer = None


def test_esa_refuses_layer_types_it_would_not_build():
    def build(layer_types):
        return ESA(num_outputs=1, dim_output=8, dim_hidden=[8] * len(layer_types),
                   num_heads=[2] * len(layer_types), layer_types=layer_types, node_or_edge="node")

    with pytest.raises(ValueError, match="unknown ESA layer type"):
        build(["M", "X"])
    with pytest.raises(ValueError, match="'M' layer after 'P'"):
        build(["S", "P", "M"])
    without_p = build(["M", "S"])
    assert not hasattr(without_p, "decoder") and not hasattr(without_p, "decoder_linear")
