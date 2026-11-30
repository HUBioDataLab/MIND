"""CPU end-to-end smoke of the W640 series: train step, milestone checkpoint, snapshot, encoder, offline evaluation.

Builds the real 30M module from ``core/pretraining_config_scale_30m.yaml`` (only data paths, loader and logging
settings are replaced) and runs one optimizer step on a four-domain production-contract batch. The CUDA flash kernel
is replaced by the per-sequence SDPA stand-in (``cpu_flash``).
"""

import hashlib
import json
from pathlib import Path

import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from core import evaluate_pretrain as ev
from core import scaling
from core.milestone_checkpoint import MilestoneCheckpoint, epoch_milestone_name
from core import pretraining_model
from core.pretraining_config import create_pretraining_config, load_config_yaml
from core.pretraining_model import PretrainingESAModel
from downstream.common import encoder as enc
from downstream.common import registry

from test_downstream_encoder import _samples
from test_evaluate_pretrain import _write_split
from test_graph_readout_removal import _four_domain_batch

SCALE_CONFIG = Path(__file__).resolve().parents[1] / "core" / "pretraining_config_scale_30m.yaml"
DOMAIN_KEYS = (("pdb", "protein"), ("rna", "rna"), ("unimol", "unimol"), ("metabolite", "coconut"))
ENCODER_PARAMETERS, TOTAL_PARAMETERS = 30_760_154, 32_660_461
WIDTH = 640


def _scale_config(data_root):
    values = load_config_yaml(SCALE_CONFIG)
    values.update(num_workers=0, max_atoms_per_batch=400, use_wandb=False)
    for key, name in DOMAIN_KEYS:
        values["multi_domain"]["datasets"][key]["splits"] = {
            split: {"chunk_dir": str(data_root / f"{name}_{'val' if split == 'train' else split}"),
                    "chunk_range": None}
            for split in ("train", "val", "test")
        }
    return create_pretraining_config(**values)


def _train_one_step(config, batch, run_dir):
    """One epoch of one batch through the real trainer path (optimizer, scheduler, milestone callback)."""
    pl.seed_everything(0, workers=True)
    model = PretrainingESAModel(config)
    loader = DataLoader([batch], batch_size=None, collate_fn=lambda item: item)
    callback = MilestoneCheckpoint(run_dir, epochs=[1])
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, max_epochs=1, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, limit_val_batches=0, num_sanity_val_steps=0,
        gradient_clip_val=config.gradient_clip_val, precision="bf16-mixed" if config.use_bfloat16 else "32",
        callbacks=[callback], default_root_dir=str(run_dir),
    )
    trainer.fit(model, loader)
    assert trainer.global_step == 1
    return model, callback


def test_w640_checkpoint_to_embedding_and_offline_evaluation(cpu_flash, tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_INDEX_MAP_CACHE_DIR", str(tmp_path / "index_maps"))
    monkeypatch.setenv("MIND_MODELS_ROOT", str(tmp_path / "models_root"))
    # the 8-bit optimizer of the production run needs CUDA; the CPU smoke steps with plain AdamW
    monkeypatch.setattr(pretraining_model.bnb.optim, "AdamW8bit", torch.optim.AdamW)
    data = tmp_path / "data"
    data.mkdir()
    _write_split(data, "val", 0)
    _write_split(data, "test", 100)
    config = _scale_config(data)
    assert config.graph_dim == WIDTH and config.layer_types == ["M", "S", "M", "S", "M", "S"]
    configured = MilestoneCheckpoint.from_config(config, tmp_path)
    assert configured.every_n_epochs == 10 and configured.is_epoch_milestone(100)

    # training step on the production-contract batch, milestone checkpoint with the production name
    from torch_geometric.data import Batch
    batch = Batch.from_data_list(_four_domain_batch(tmp_path, monkeypatch, config))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    model, callback = _train_one_step(config, batch, run_dir)
    assert callback.saved == [epoch_milestone_name(1)] == ["epoch-001.ckpt"]
    ckpt = run_dir / "epoch-001.ckpt"
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    # Lightning stores the zero-based epoch index; the file name counts completed epochs
    assert saved["epoch"] == 0 and saved["global_step"] == 1
    for value in model.state_dict().values():
        assert torch.isfinite(value.float()).all()

    # registry snapshot: counts and architecture of the saved hparams
    outputs = tmp_path / "outputs"
    dest = registry.snapshot_model(ckpt, "scale_w640_final", root=outputs)
    card = json.loads((dest / "card.json").read_text())
    assert card["param_counts"]["downstream_encoder"] == ENCODER_PARAMETERS
    assert card["param_counts"]["total"] == TOTAL_PARAMETERS and card["param_counts"]["graph_readout"] == 0
    assert card["arch"]["tag"] == "W640-L6" and card["arch"]["num_heads"] == [40] * 6
    assert card["arch"]["hidden_dims"] == [WIDTH] * 6 and card["arch"]["mlp_hidden_size"] == 1280

    # downstream encoder: strict load, embedding width, parameter counts of the loaded module
    resolved = registry.resolve_model("scale_w640_final", root=outputs)
    encoder = enc.load_mind_encoder(str(resolved.ckpt_path), "cpu")
    counts = encoder.parameter_counts()
    assert (counts["downstream_encoder"], counts["total"]) == (ENCODER_PARAMETERS, TOTAL_PARAMETERS)
    chains = {"c1": (["ALA"] * 8, {}), "c2": (["GLY", "TRP", "SER", "LYS"] * 2, {})}
    pooled = enc.embed_batch(encoder, _samples(tmp_path, encoder.config, chains), "cpu")
    for mode in enc.POOLINGS:
        assert pooled[mode].shape == (2, WIDTH), mode
        assert torch.isfinite(pooled[mode]).all(), mode

    # offline evaluator loads the same checkpoint and reports a finite loss on the tiny split
    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    args = ev.parse_args(["--ckpt", str(ckpt), "--split", "val", "--seed", "5", "--device", "cpu",
                          "--max-batches", "1", "--output-dir", str(tmp_path / "eval")])
    metrics = ev.evaluate(args)
    assert metrics["provenance"]["checkpoint"]["sha256"] == digest
    assert set(metrics["domain_mlm"]) == {"protein", "rna", "unimol", "coconut"}
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == digest

    # resume preflight of the pipeline against the real size configs: the architecture matches 30m, not 6m; a
    # one-batch epoch is not an epoch boundary of the 6400-batch plan
    def inspect(size):
        params = scaling.make_params(size=size, seed=config.seed, lr=config.lr, epochs=100)
        info = scaling.ConfigInfo(path="", sha256="", resolved_sha256="", parameter_counts={},
                                  batches_per_epoch=6400, checkpoint_every_n_epochs=10)
        return scaling.inspect_checkpoint(ckpt, params, info)
    source = inspect("30m")
    assert source.sha256 == digest and source.global_step == 1 and source.completed_epochs == 1
    assert not any("architecture" in p or "state dict" in p or "optimizer" in p for p in source.hard), source.hard
    assert any("1 of 6400 batches" in p for p in source.hard) and any("global_step 1" in p for p in source.hard)
    assert any("architecture differs" in p for p in inspect("6m").hard)
