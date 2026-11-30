"""Gradient-norm logging, offline CSV metrics, TELEMETRY, CLI overrides and the process record."""

import inspect
import io
import json
import math
import os
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, TensorDataset

from core.batch_statistics_callback import BatchStatisticsCallback
from core.pretraining_config import check_yaml_keys, create_pretraining_config, load_config_yaml
from core.pretraining_model import PretrainingESAModel, build_lr_scheduler, gradient_norm_fp32
from core.train_pretrain import (
    apply_cli_overrides,
    build_arg_parser,
    create_trainer_loggers,
    write_process_record,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT_CONFIG = REPO_ROOT / "core" / "pretraining_config_multidomain_1m_coconut.yaml"
SCALE_6M = REPO_ROOT / "core" / "pretraining_config_scale_6m.yaml"


def _tiny_model():
    values = load_config_yaml(ROOT_CONFIG)
    layers = len(values["layer_types"])
    values.update(hidden_dims=[32] * layers, num_heads=[4] * layers, graph_dim=32,
                  mlp_hidden_size=64, gaussian_kernels=16)
    torch.manual_seed(0)
    return PretrainingESAModel(create_pretraining_config(**values))


def _previous_loop_norm(parameters):
    """The per-tensor ``.item()`` loop on_before_optimizer_step used before."""
    total_norm = 0.0
    for p in parameters:
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    return total_norm ** 0.5


def _random_grads(model, skip_every=7):
    generator = torch.Generator().manual_seed(3)
    for index, parameter in enumerate(model.parameters()):
        parameter.grad = None if index % skip_every == 0 else torch.randn(
            parameter.shape, generator=generator) * (index % 5 + 0.1)


def test_fp32_norm_equals_the_previous_loop_value():
    model = _tiny_model()
    _random_grads(model)
    new = gradient_norm_fp32(model.parameters())
    assert new.dtype == torch.float32 and new.dim() == 0
    assert float(new) == pytest.approx(_previous_loop_norm(model.parameters()), rel=1e-6)
    for parameter in model.parameters():
        parameter.grad = None
    assert gradient_norm_fp32(model.parameters()) is None


def test_fp32_norm_of_bfloat16_gradients_is_accumulated_in_fp32():
    grads = [torch.full((4096,), 3.0, dtype=torch.bfloat16), torch.full((10,), 0.5, dtype=torch.bfloat16)]
    params = [SimpleNamespace(grad=g) for g in grads]
    expected = math.sqrt(4096 * 9.0 + 10 * 0.25)
    assert float(gradient_norm_fp32(params)) == pytest.approx(expected, rel=1e-6)


def test_hook_logs_raw_norm_and_clip_flag_without_item_calls():
    source = inspect.getsource(PretrainingESAModel.on_before_optimizer_step)
    assert ".item(" not in source
    model = _tiny_model()
    _random_grads(model)
    expected = _previous_loop_norm(model.parameters())
    for clip_val, clipped in ((0.5, 1.0), (expected * 2, 0.0)):
        logged = {}
        model.log = lambda name, value, **kwargs: logged.__setitem__(name, (value, kwargs))
        model._trainer = SimpleNamespace(gradient_clip_val=clip_val, gradient_clip_algorithm=None)
        try:
            model.on_before_optimizer_step(optimizer=None)
        finally:
            model._trainer = None
        assert float(logged["grad_norm_before_clip"][0]) == pytest.approx(expected, rel=1e-6)
        assert float(logged["grad_clipped"][0]) == clipped
        assert logged["grad_clipped"][1]["on_epoch"] is True
        assert float(model.last_grad_norm) == pytest.approx(expected, rel=1e-6)
    logged = {}
    model.log = lambda name, value, **kwargs: logged.__setitem__(name, value)
    model._trainer = SimpleNamespace(gradient_clip_val=None, gradient_clip_algorithm=None)
    try:
        model.on_before_optimizer_step(optimizer=None)
    finally:
        model._trainer = None
    assert set(logged) == {"grad_norm_before_clip"}


def test_telemetry_line_carries_the_gradient_norm():
    callback = BatchStatisticsCallback(log_every_n_batches=1)
    trainer = SimpleNamespace(current_epoch=0)
    batch = SimpleNamespace(num_nodes=3, num_graphs=1, batch=torch.zeros(3, dtype=torch.long),
                            edge_index=torch.zeros(2, 2, dtype=torch.long), virtual_template_stats={})
    output = io.StringIO()
    with redirect_stdout(output):
        for module in (SimpleNamespace(last_grad_norm=torch.tensor(2.5)), None):
            callback.on_train_batch_start(trainer, module, batch, 0)
            callback.on_train_batch_end(trainer, module, None, batch, 0)
    lines = [line for line in output.getvalue().splitlines() if line.startswith("TELEMETRY")]
    assert lines[0].endswith("grad_norm=2.5000") and lines[1].endswith("grad_norm=na")


def test_csv_logger_is_always_present_and_never_overwrites(tmp_path):
    loggers = create_trainer_loggers(False, str(tmp_path))
    assert len(loggers) == 1 and isinstance(loggers[0], CSVLogger)
    assert Path(loggers[0].log_dir) == tmp_path / "csv_logs" / "version_0"
    wandb_stand_in = object()
    first, csv = create_trainer_loggers(wandb_stand_in, str(tmp_path))
    assert first is wandb_stand_in and isinstance(csv, CSVLogger)


class _Probe(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.config = create_pretraining_config(lr=0.1, lr_schedule_interval="step")
        self.layer = torch.nn.Linear(2, 1)

    def training_step(self, batch, batch_idx):
        loss = self.layer(batch[0]).pow(2).mean()
        self.log("train_total_loss", loss)
        return loss

    on_before_optimizer_step = PretrainingESAModel.on_before_optimizer_step

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=self.config.lr)
        return [optimizer], [build_lr_scheduler(optimizer, self.config, self.trainer)]


def test_lightning_writes_lr_grad_norm_and_clip_fraction_to_csv_without_wandb(tmp_path):
    loader = DataLoader(TensorDataset(torch.randn(6, 2) * 10), batch_size=1)
    trainer = pl.Trainer(
        accelerator="cpu", max_epochs=2, enable_progress_bar=False, enable_model_summary=False,
        enable_checkpointing=False, log_every_n_steps=1, gradient_clip_val=1e-6,
        logger=create_trainer_loggers(False, str(tmp_path)),
        callbacks=[LearningRateMonitor(logging_interval="step")],
    )
    trainer.fit(_Probe(), loader)
    first_path = tmp_path / "csv_logs" / "version_0" / "metrics.csv"
    first = first_path.read_text()
    lines = first.splitlines()
    header = lines[0].split(",")
    assert {"lr-SGD", "grad_norm_before_clip", "grad_clipped_step", "grad_clipped_epoch",
            "train_total_loss"} <= set(header)
    rows = [dict(zip(header, line.split(","))) for line in lines[1:]]
    assert len([r for r in rows if r["grad_norm_before_clip"]]) == 12
    assert [float(r["grad_clipped_epoch"]) for r in rows if r["grad_clipped_epoch"]] == [1.0, 1.0]

    # A second start in the same output directory (a resume) writes a new version.
    again = pl.Trainer(accelerator="cpu", max_epochs=1, enable_progress_bar=False, enable_model_summary=False,
                       enable_checkpointing=False, log_every_n_steps=1,
                       logger=create_trainer_loggers(False, str(tmp_path)))
    again.fit(_Probe(), loader)
    assert first_path.read_text() == first
    assert (tmp_path / "csv_logs" / "version_1" / "metrics.csv").is_file()


def test_cli_overrides_reach_the_saved_hyperparameters():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--config-yaml-path", str(SCALE_6M), "--lr", "2.5e-4", "--max-epochs", "100",
        "--checkpoint-every-n-epochs", "10", "--checkpoint-epochs", "75,25,50,100",
        "--checkpoint-steps", "500",
    ])
    values = load_config_yaml(SCALE_6M)
    check_yaml_keys(values, SCALE_6M)
    with redirect_stdout(io.StringIO()):
        values = apply_cli_overrides(values, args, parser)
    config = create_pretraining_config(**values)
    assert config.lr == 2.5e-4 and config.max_epochs == 100
    assert config.checkpoint_every_n_epochs == 10
    assert config.checkpoint_milestone_epochs == [25, 50, 75, 100]
    assert config.checkpoint_milestone_steps == [500]
    hparams = dict(vars(config))
    assert hparams["lr"] == 2.5e-4 and hparams["checkpoint_milestone_epochs"] == [25, 50, 75, 100]

    untouched = parser.parse_args(["--config-yaml-path", str(SCALE_6M)])
    with redirect_stdout(io.StringIO()):
        default = create_pretraining_config(**apply_cli_overrides(load_config_yaml(SCALE_6M), untouched, parser))
    assert default.lr == 0.0005 and default.checkpoint_milestone_epochs == []


@pytest.mark.parametrize("argv", [
    ["--lr", "0"], ["--lr", "-1e-4"], ["--lr", "nan"], ["--lr", "inf"],
    ["--checkpoint-epochs", "0,5"], ["--checkpoint-epochs", "5,5"], ["--checkpoint-epochs", "a"],
    ["--checkpoint-every-n-epochs", "-2"], ["--checkpoint-steps", ""],
])
def test_cli_rejects_invalid_values(argv, capsys):
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args(["--config-yaml-path", "x.yaml", *argv])


def test_process_record(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    path = write_process_record(tmp_path, argv=["core/train_pretrain.py", "--lr", "1e-4"])
    record = json.loads(path.read_text())
    assert path == tmp_path / "process.json"
    assert record["pid"] == os.getpid() and record["ppid"] == os.getppid()
    assert record["pgid"] == os.getpgid(0)
    assert record["cuda_visible_devices"] == "3"
    assert record["argv"] == ["core/train_pretrain.py", "--lr", "1e-4"]
    assert record["start_utc"].endswith("+00:00")
    assert {"hostname", "python", "cwd"} <= set(record)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["process.json"]
