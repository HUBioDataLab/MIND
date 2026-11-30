"""Epoch and per-step LR schedules of the pretraining model (configure_optimizers)."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from core.pretraining_config import check_yaml_keys, create_pretraining_config, load_config_yaml
from core.pretraining_model import (
    PretrainingESAModel,
    build_lr_scheduler,
    epoch_lr_factor,
    step_lr_factor,
    step_warmup_steps,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE = REPO_ROOT / "core"
ROOT_CONFIG = CORE / "pretraining_config_multidomain_1m_coconut.yaml"
BATCHES_PER_EPOCH = 6400


def _previous_epoch_lambda(total_epochs):
    """The epoch schedule as configure_optimizers defined it before the step option existed."""
    warmup_epochs = max(1, int(total_epochs * 0.1))

    def lr_lambda(current_epoch):
        if current_epoch < warmup_epochs:
            return float(current_epoch + 1) / float(warmup_epochs)
        progress = (current_epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return 0.1 + 0.9 * cosine

    return lr_lambda


def _optimizer(lr=1.0):
    return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=lr)


@pytest.mark.parametrize("epochs", [1, 3, 10, 50, 100, 120])
def test_default_epoch_schedule_is_unchanged(epochs):
    config = create_pretraining_config(max_epochs=epochs)
    assert config.lr_schedule_interval == "epoch" and config.lr_warmup_fraction == 0.1
    entry = build_lr_scheduler(_optimizer(), config)
    assert entry["interval"] == "epoch" and entry["monitor"] == config.monitor_loss_name
    reference = _previous_epoch_lambda(epochs)
    scheduler = entry["scheduler"]
    for epoch in range(epochs + 2):
        assert scheduler.get_last_lr()[0] == reference(epoch) == epoch_lr_factor(epoch, epochs)
        scheduler.optimizer.step()
        scheduler.step()


@pytest.mark.parametrize("epochs", [10, 50, 100])
def test_step_schedule_initial_peak_and_last_used_lr(epochs):
    total = epochs * BATCHES_PER_EPOCH
    warmup = step_warmup_steps(total, 0.1)
    assert warmup == epochs * 640
    assert step_lr_factor(0, total, warmup) == pytest.approx(1.0 / warmup)
    assert 0.0 < step_lr_factor(0, total, warmup) < 1e-3
    assert step_lr_factor(warmup - 2, total, warmup) < 1.0
    assert step_lr_factor(warmup - 1, total, warmup) == 1.0
    assert step_lr_factor(warmup, total, warmup) < 1.0
    assert step_lr_factor(total - 1, total, warmup) == pytest.approx(0.1, abs=1e-12)
    # Overrunning the resolved length stays at the floor instead of rising again.
    assert step_lr_factor(total + 500, total, warmup) == pytest.approx(0.1, abs=1e-12)
    factors = [step_lr_factor(step, total, warmup) for step in range(warmup - 1, total, 97)]
    assert all(later <= earlier for earlier, later in zip(factors, factors[1:]))


def test_step_schedule_without_warmup_starts_at_peak():
    assert step_warmup_steps(1000, 0.0) == 0
    assert step_lr_factor(0, 1000, 0) == pytest.approx(1.0, abs=1e-4)
    assert step_lr_factor(999, 1000, 0) == pytest.approx(0.1)


def test_step_schedule_reads_the_resolved_trainer_total():
    config = create_pretraining_config(lr_schedule_interval="step", lr_warmup_fraction=0.1)
    trainer = SimpleNamespace(estimated_stepping_batches=10 * BATCHES_PER_EPOCH)
    entry = build_lr_scheduler(_optimizer(), config, trainer)
    assert entry["interval"] == "step"
    scheduler = entry["scheduler"]
    assert scheduler.get_last_lr()[0] == pytest.approx(1.0 / 6400)
    for _ in range(6399):
        scheduler.optimizer.step()
        scheduler.step()
    assert scheduler.get_last_lr()[0] == 1.0

    for bad in (None, SimpleNamespace(estimated_stepping_batches=float("inf")),
                SimpleNamespace(estimated_stepping_batches=0)):
        with pytest.raises((RuntimeError, ValueError)):
            build_lr_scheduler(_optimizer(), config, bad)


@pytest.mark.parametrize("epochs", [10, 50, 100])
def test_step_schedule_resumes_at_the_same_lr(epochs):
    config = create_pretraining_config(lr_schedule_interval="step", lr=5e-4)
    trainer = SimpleNamespace(estimated_stepping_batches=epochs * BATCHES_PER_EPOCH)
    stop = 3 * BATCHES_PER_EPOCH + 17
    first = build_lr_scheduler(_optimizer(5e-4), config, trainer)["scheduler"]
    for _ in range(stop):
        first.optimizer.step()
        first.step()
    state = first.state_dict()
    resumed = build_lr_scheduler(_optimizer(5e-4), config, trainer)["scheduler"]
    resumed.load_state_dict(state)
    warmup = step_warmup_steps(epochs * BATCHES_PER_EPOCH, 0.1)
    expected = 5e-4 * step_lr_factor(stop, epochs * BATCHES_PER_EPOCH, warmup)
    assert first.get_last_lr()[0] == pytest.approx(expected, rel=1e-12)
    assert resumed.get_last_lr()[0] == pytest.approx(expected, rel=1e-12)
    for _ in range(5):
        for scheduler in (first, resumed):
            scheduler.optimizer.step()
            scheduler.step()
        assert resumed.get_last_lr()[0] == first.get_last_lr()[0]


class _ScheduleProbe(pl.LightningModule):
    """Records the LR each optimizer step uses; the schedule is the production builder."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layer = torch.nn.Linear(2, 1)
        self.used_lrs = {}

    def training_step(self, batch, batch_idx):
        return self.layer(batch[0]).pow(2).mean()

    def on_before_optimizer_step(self, optimizer):
        self.used_lrs[int(self.trainer.global_step)] = optimizer.param_groups[0]["lr"]

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=self.config.lr)
        return [optimizer], [build_lr_scheduler(optimizer, self.config, self.trainer)]


def _loader(batches):
    data = TensorDataset(torch.randn(batches, 2))
    return DataLoader(data, batch_size=1)


def _trainer(tmp_path, **kwargs):
    return pl.Trainer(
        accelerator="cpu", logger=False, enable_progress_bar=False, enable_model_summary=False,
        default_root_dir=str(tmp_path), **kwargs,
    )


def _expected(step, total, lr=0.1, fraction=0.2):
    return lr * step_lr_factor(step, total, step_warmup_steps(total, fraction))


def test_lightning_uses_one_scheduler_step_per_optimizer_step(tmp_path):
    config = create_pretraining_config(lr=0.1, lr_schedule_interval="step", lr_warmup_fraction=0.2, max_epochs=3)
    model = _ScheduleProbe(config)
    _trainer(tmp_path, max_epochs=3, enable_checkpointing=False).fit(model, _loader(5))
    assert sorted(model.used_lrs) == list(range(15))
    for step, lr in model.used_lrs.items():
        assert lr == pytest.approx(_expected(step, 15)), step
    assert model.used_lrs[2] == pytest.approx(0.1) and model.used_lrs[14] == pytest.approx(0.01)


def test_benchmark_style_max_steps_caps_the_schedule_length(tmp_path):
    config = create_pretraining_config(lr=0.1, lr_schedule_interval="step", lr_warmup_fraction=0.2, max_epochs=100)
    model = _ScheduleProbe(config)
    trainer = _trainer(tmp_path, max_epochs=100, max_steps=10, enable_checkpointing=False)
    trainer.fit(model, _loader(5))
    assert trainer.estimated_stepping_batches == 10
    assert sorted(model.used_lrs) == list(range(10))
    for step, lr in model.used_lrs.items():
        assert lr == pytest.approx(_expected(step, 10)), step
    assert model.used_lrs[9] == pytest.approx(0.01)


def test_lightning_resume_continues_the_step_schedule(tmp_path):
    config = create_pretraining_config(lr=0.1, lr_schedule_interval="step", lr_warmup_fraction=0.2, max_epochs=4)

    class SaveAfterFirstEpoch(pl.Callback):
        def on_train_epoch_end(self, trainer, pl_module):
            if trainer.current_epoch == 0:
                trainer.save_checkpoint(str(tmp_path / "after_epoch_1.ckpt"))

    full = _ScheduleProbe(config)
    _trainer(tmp_path, max_epochs=4, enable_checkpointing=False, callbacks=[SaveAfterFirstEpoch()]).fit(
        full, _loader(5))
    resumed = _ScheduleProbe(config)
    _trainer(tmp_path, max_epochs=4, enable_checkpointing=False).fit(
        resumed, _loader(5), ckpt_path=str(tmp_path / "after_epoch_1.ckpt"))
    assert sorted(resumed.used_lrs) == list(range(5, 20))
    for step, lr in resumed.used_lrs.items():
        assert lr == pytest.approx(full.used_lrs[step]), step
        assert lr == pytest.approx(_expected(step, 20)), step


def _tiny_values(**overrides):
    values = load_config_yaml(ROOT_CONFIG)
    layers = len(values["layer_types"])
    values.update(hidden_dims=[32] * layers, num_heads=[4] * layers, graph_dim=32,
                  mlp_hidden_size=64, gaussian_kernels=16)
    values.update(overrides)
    return values


def test_production_configure_optimizers_in_both_modes():
    epoch_model = PretrainingESAModel(create_pretraining_config(**_tiny_values()))
    _, (epoch_entry,) = epoch_model.configure_optimizers()
    assert epoch_entry["interval"] == "epoch"
    assert epoch_entry["scheduler"].get_last_lr()[0] == pytest.approx(0.0005 * 0.1)

    step_model = PretrainingESAModel(create_pretraining_config(**_tiny_values(lr_schedule_interval="step")))
    step_model._trainer = SimpleNamespace(estimated_stepping_batches=100 * BATCHES_PER_EPOCH)
    try:
        _, (step_entry,) = step_model.configure_optimizers()
    finally:
        step_model._trainer = None
    assert step_entry["interval"] == "step"
    assert step_entry["scheduler"].get_last_lr()[0] == pytest.approx(0.0005 / 64000)


def test_schedule_fields_are_validated():
    for bad in ({"lr_schedule_interval": "batch"}, {"lr_warmup_fraction": 1.0},
                {"lr_warmup_fraction": -0.1}, {"lr_warmup_fraction": True}):
        with pytest.raises(ValueError):
            create_pretraining_config(**bad)


def test_child_config_may_override_the_new_root_keys(tmp_path):
    root = load_config_yaml(ROOT_CONFIG)
    assert root["lr_schedule_interval"] == "epoch" and root["lr_warmup_fraction"] == 0.1
    assert root["checkpoint_every_n_epochs"] == 0
    assert root["checkpoint_milestone_epochs"] == [] and root["checkpoint_milestone_steps"] == []
    child = tmp_path / "child.yaml"
    child.write_text(
        f"base_config: {CORE / 'pretraining_config_multidomain_1m_coconut_unimol_hidden.yaml'}\n"
        "lr_schedule_interval: step\nlr_warmup_fraction: 0.05\ncheckpoint_every_n_epochs: 10\n"
        "checkpoint_milestone_epochs: [25, 75]\ncheckpoint_milestone_steps: [1000]\n"
    )
    values = load_config_yaml(child)
    check_yaml_keys(values, child)
    config = create_pretraining_config(**values)
    assert (config.lr_schedule_interval, config.lr_warmup_fraction) == ("step", 0.05)
    assert config.checkpoint_milestone_epochs == [25, 75] and config.checkpoint_milestone_steps == [1000]


def test_existing_configs_keep_the_epoch_schedule_and_no_milestones():
    for path in sorted(CORE.glob("pretraining_config_*.yaml")):
        if path.name.startswith("pretraining_config_scale_"):
            continue
        config = create_pretraining_config(**load_config_yaml(path))
        assert config.lr_schedule_interval == "epoch", path.name
        assert config.lr_warmup_fraction == 0.1, path.name
        assert config.checkpoint_every_n_epochs == 0, path.name
        assert config.checkpoint_milestone_epochs == [] and config.checkpoint_milestone_steps == [], path.name
