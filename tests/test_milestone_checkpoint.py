"""Milestone checkpoints at completed epochs and optimizer steps, next to best and last."""

import warnings

import pytest
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

from core.milestone_checkpoint import MilestoneCheckpoint, epoch_milestone_name, step_milestone_name
from core.pretraining_config import create_pretraining_config
from downstream.common.registry import _checkpoint_summary
from tiny_model_helpers import tiny_hparams

BATCHES = 4


class _Toy(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters({"config": tiny_hparams(domains=("pdb",))})
        self.layer = torch.nn.Linear(2, 1)

    def training_step(self, batch, batch_idx):
        return self.layer(batch[0]).pow(2).mean()

    def validation_step(self, batch, batch_idx):
        # Decreasing with the epoch, so every validation improves the best score.
        loss = self.layer(batch[0]).pow(2).mean().detach() * 0 + 1.0 / (self.current_epoch + 1)
        self.log("val_total_loss", loss)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def _loader():
    return DataLoader(TensorDataset(torch.randn(BATCHES, 2)), batch_size=1)


def _production_best_and_last(dirpath):
    """The best + last callback exactly as core/train_pretrain.py builds it."""
    return ModelCheckpoint(
        dirpath=dirpath,
        filename="best-checkpoint-{epoch:02d}-{val_total_loss:.4f}",
        monitor="val_total_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )


def _fit(tmp_path, callbacks, epochs=4, ckpt_path=None):
    trainer = pl.Trainer(
        accelerator="cpu", max_epochs=epochs, logger=False, enable_progress_bar=False,
        enable_model_summary=False, callbacks=callbacks, num_sanity_val_steps=0,
        val_check_interval=0.5, default_root_dir=str(tmp_path),
    )
    trainer.fit(_Toy(), _loader(), _loader(), ckpt_path=ckpt_path)
    return trainer


def _model_checkpoint_states(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint, {key: state for key, state in checkpoint["callbacks"].items() if key.startswith("ModelCheckpoint")}


def test_union_of_milestones_has_exact_names_and_contents(tmp_path):
    milestones = MilestoneCheckpoint(tmp_path, every_n_epochs=2, epochs=[3], steps=[5, 6])
    best = _production_best_and_last(tmp_path)
    trainer = _fit(tmp_path, [best, milestones])

    expected = ["epoch-002.ckpt", "epoch-003.ckpt", "epoch-004.ckpt", "step-00000005.ckpt", "step-00000006.ckpt"]
    assert sorted(milestones.saved) == expected
    files = sorted(path.name for path in tmp_path.glob("*.ckpt"))
    assert files == sorted(expected + ["last.ckpt", "best-checkpoint-epoch=03-val_total_loss=0.2500.ckpt"])
    assert not list(tmp_path.glob(".*partial"))
    assert trainer.global_step == 4 * BATCHES

    for completed in (2, 3, 4):
        checkpoint, states = _model_checkpoint_states(tmp_path / epoch_milestone_name(completed))
        # Lightning stores the zero-based epoch; the name counts completed epochs.
        assert checkpoint["epoch"] == completed - 1
        assert checkpoint["global_step"] == completed * BATCHES
        assert len(states) == 1
        (state,) = states.values()
        assert state["monitor"] == "val_total_loss"
        assert float(state["best_model_score"]) == pytest.approx(1.0 / completed)
    for step in (5, 6):
        checkpoint = torch.load(tmp_path / step_milestone_name(step), map_location="cpu", weights_only=False)
        assert checkpoint["global_step"] == step and checkpoint["epoch"] == 1


def test_registry_reads_the_best_monitor_from_a_milestone_checkpoint(tmp_path):
    _fit(tmp_path, [_production_best_and_last(tmp_path), MilestoneCheckpoint(tmp_path, epochs=[2, 4])])
    for name in ("epoch-002.ckpt", "epoch-004.ckpt", "last.ckpt"):
        summary = _checkpoint_summary(tmp_path / name)
        assert summary["val_metrics"]["monitor"] == "val_total_loss", name
        assert summary["val_metrics"]["best_model_score"] is not None, name
        assert "best-checkpoint" in summary["val_metrics"]["best_model_path"], name


def test_a_second_model_checkpoint_would_hide_the_best_monitor_from_the_registry(tmp_path):
    """Why milestones are not a second ModelCheckpoint: the registry merges every
    ModelCheckpoint state into one dict, and the later, unmonitored callback wins."""
    periodic = ModelCheckpoint(dirpath=tmp_path / "periodic", filename="{epoch:03d}",
                               every_n_epochs=2, save_top_k=-1, save_on_train_epoch_end=True)
    _fit(tmp_path, [_production_best_and_last(tmp_path), periodic])
    checkpoint, states = _model_checkpoint_states(tmp_path / "last.ckpt")
    assert len(states) == 2
    assert _checkpoint_summary(tmp_path / "last.ckpt")["val_metrics"]["monitor"] is None


def test_existing_milestone_is_kept_and_reported(tmp_path):
    (tmp_path / "epoch-001.ckpt").write_bytes(b"first")
    callback = MilestoneCheckpoint(tmp_path, epochs=[1])
    with pytest.warns(UserWarning, match="already exists"):
        _fit(tmp_path, [callback], epochs=1)
    assert (tmp_path / "epoch-001.ckpt").read_bytes() == b"first"
    assert callback.saved == []


def test_resumed_run_saves_later_milestones(tmp_path):
    _fit(tmp_path, [_production_best_and_last(tmp_path), MilestoneCheckpoint(tmp_path, epochs=[1, 3])], epochs=2)
    assert sorted(p.name for p in tmp_path.glob("epoch-*.ckpt")) == ["epoch-001.ckpt"]
    resumed = MilestoneCheckpoint(tmp_path, epochs=[1, 3])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message=".*does not have many workers.*")
        warnings.filterwarnings("ignore", message=".*exists and is not empty.*")
        warnings.filterwarnings("ignore", message=".*GPU available but not used.*")   # CPU test: Lightning warns when a CUDA device is visible
        _fit(tmp_path, [_production_best_and_last(tmp_path), resumed], epochs=3,
             ckpt_path=str(tmp_path / "last.ckpt"))
    assert resumed.saved == ["epoch-003.ckpt"]
    checkpoint = torch.load(tmp_path / "epoch-003.ckpt", map_location="cpu", weights_only=False)
    assert checkpoint["global_step"] == 3 * BATCHES


def test_callback_from_config():
    assert MilestoneCheckpoint.from_config(create_pretraining_config(), "/out") is None
    callback = MilestoneCheckpoint.from_config(create_pretraining_config(
        checkpoint_every_n_epochs=10, checkpoint_milestone_epochs=[75, 25], checkpoint_milestone_steps=[100]), "/out")
    assert [n for n in range(1, 101) if callback.is_epoch_milestone(n)] == [10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100]
    assert callback.steps == frozenset({100})
    for bad in ({"checkpoint_every_n_epochs": -1}, {"checkpoint_milestone_epochs": [0]},
                {"checkpoint_milestone_epochs": [5, 5]}, {"checkpoint_milestone_steps": [2.5]},
                {"checkpoint_milestone_epochs": 25}):
        with pytest.raises((TypeError, ValueError)):
            create_pretraining_config(**bad)
    with pytest.raises(ValueError):
        MilestoneCheckpoint("/out", steps=[0])
    assert step_milestone_name(64000) == "step-00064000.ckpt"
    assert epoch_milestone_name(5) == "epoch-005.ckpt"
