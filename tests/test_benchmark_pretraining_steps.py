"""Benchmark report: gradient statistics, finite guards, peak memory and gradient coverage."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from core import benchmark_pretraining_steps as bench
from core import train_pretrain
from core.pretraining_config import create_pretraining_config, load_config_yaml
from core.pretraining_model import PretrainingESAModel

from test_graph_readout_removal import _four_domain_batch, _training_step

REPO_ROOT = Path(__file__).resolve().parents[1]


class _Conditional(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.always = torch.nn.Parameter(torch.ones(3))
        self.sometimes = torch.nn.Parameter(torch.ones(3))
        self.unused = torch.nn.Parameter(torch.ones(3))
        self.zeroed = torch.nn.Parameter(torch.ones(3))
        self.embedding = torch.nn.Embedding(5, 2)
        self.frozen = torch.nn.Parameter(torch.ones(3), requires_grad=False)

    def forward(self, use_branch, rows):
        out = self.always.sum() + 0.0 * self.zeroed.sum() + self.embedding(rows).sum()
        if use_branch:
            out = out + self.sometimes.sum()
        return out


def test_coverage_separates_disconnected_always_zero_conditional_and_inactive_rows():
    module = _Conditional()
    coverage = bench.GradientCoverage()
    for use_branch, rows in ((True, [0, 1]), (False, [1, 2]), (False, [0])):
        module.zero_grad(set_to_none=True)
        module(use_branch, torch.tensor(rows)).backward()
        coverage.update(module.named_parameters())
    summary = coverage.summary()
    assert summary["covered_steps"] == 3 and summary["trainable_tensors"] == 5
    assert summary["disconnected"] == ["unused"]
    assert summary["always_zero"] == ["zeroed"]
    assert summary["conditionally_inactive_active_steps"] == {"sometimes": 1}
    assert summary["inactive_rows"] == {"embedding.weight": {"inactive_rows": 2, "rows": 5}}


def test_production_model_has_no_disconnected_tensor_over_a_mixed_batch(cpu_flash, tmp_path, monkeypatch):
    values = load_config_yaml(REPO_ROOT / "core" / "pretraining_config_scale_6m.yaml")
    torch.manual_seed(0)
    model = PretrainingESAModel(create_pretraining_config(**values))
    samples = _four_domain_batch(tmp_path, monkeypatch, model.config)
    coverage = bench.GradientCoverage()
    for seed in (7, 8):
        _training_step(model, samples, seed=seed)
        coverage.update(model.named_parameters())
    summary = coverage.summary()
    assert summary["trainable_tensors"] == sum(1 for p in model.parameters() if p.requires_grad)
    assert summary["disconnected"] == [] and summary["always_zero"] == []


def _callback(tmp_path, **kwargs):
    defaults = dict(requested_steps=4, warmup_steps=2, coverage_steps=2, expected_domains=["protein", "rna"])
    defaults.update(kwargs)
    return bench.StepTimingCallback(tmp_path / "report.json", **defaults)


def _drive(callback, losses, norms, clipped, domains, disconnect=False):
    """Feed the hooks in Lightning's order with a two-parameter module."""
    module = torch.nn.Linear(2, 1)
    trainer = SimpleNamespace(global_step=0, gradient_clip_val=0.5)
    callback.on_fit_start(trainer, module)
    for index, (loss, norm, flag, batch_domains) in enumerate(zip(losses, norms, clipped, domains)):
        batch = SimpleNamespace(num_nodes=4, num_graphs=len(batch_domains), dataset_type=batch_domains,
                                edge_index=torch.zeros(2, 3, dtype=torch.long))
        callback.on_train_batch_start(trainer, module, batch, index)
        module.weight.grad = torch.ones_like(module.weight)
        module.bias.grad = None if disconnect else torch.ones_like(module.bias)
        callback.on_before_optimizer_step(trainer, module, None)
        module.last_grad_norm = torch.tensor(norm)
        module.last_grad_clipped = torch.tensor(flag)
        trainer.global_step += 1
        callback.on_train_batch_end(trainer, module, {"loss": torch.tensor(loss)}, batch, index)
    callback.on_fit_end(trainer, module)
    return json.loads(callback.output_path.read_text())


def test_report_has_gradient_statistics_memory_and_no_failures(tmp_path):
    callback = _callback(tmp_path)
    report = _drive(callback, [1.0, 0.9, 0.8, 0.7], [4.0, 3.0, 1.0, 0.2], [1.0, 1.0, 1.0, 0.0],
                    [["protein"], ["rna", "pdb"], ["unimol"], ["protein"]])
    assert report["guard_failures"] == [] and callback.guard_failures == []
    assert report["grad_norm_before_clip_all"]["p50"] == 1.0
    assert report["grad_norm_before_clip_all"]["p90"] == 4.0
    assert report["grad_norm_before_clip_after_warmup"]["count"] == 2
    assert report["clipped_step_fraction_all"] == 0.75
    assert report["clipped_step_fraction_after_warmup"] == 0.5
    assert report["host_peak_rss_bytes"] > 0
    assert "cuda_peak_memory_allocated_bytes" in report
    coverage = report["gradient_coverage"]
    assert coverage["covered_steps"] == 2 and coverage["disconnected"] == []
    assert coverage["batches_with_domain"] == {"protein": 2, "rna": 1}


@pytest.mark.parametrize("case, expected", [
    ("nan_loss", "non-finite loss on batches [2]"),
    ("inf_grad", "non-finite gradient norm on steps [1]"),
    ("disconnected", "parameters without any gradient: ['bias']"),
    ("missing_domain", "coverage batches contain no ['rna'] graphs"),
    ("short", "completed 3 of 4 requested steps"),
])
def test_guards_fail_loudly(tmp_path, case, expected):
    losses, norms = [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]
    domains = [["protein"], ["rna"], ["protein"], ["rna"]]
    kwargs = {}
    if case == "nan_loss":
        losses[2] = float("nan")
    elif case == "inf_grad":
        norms[1] = float("inf")
    elif case == "disconnected":
        kwargs["disconnect"] = True
    elif case == "missing_domain":
        domains = [["protein"], ["protein"], ["rna"], ["rna"]]
    elif case == "short":
        losses, norms, domains = losses[:3], norms[:3], domains[:3]
    report = _drive(_callback(tmp_path), losses, norms, [0.0] * len(losses), domains, **kwargs)
    assert any(failure.startswith(expected) for failure in report["guard_failures"]), report["guard_failures"]


def test_coverage_window_must_stay_inside_the_excluded_warmup(tmp_path):
    with pytest.raises(ValueError):
        _callback(tmp_path, coverage_steps=3)


class _ToyBatch:
    def __init__(self, rows):
        self.x = torch.stack([row[0] for row in rows])
        self.num_nodes, self.num_graphs = len(rows), len(rows)


class _Toy(pl.LightningModule):
    def __init__(self, nan_at=None):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)
        self.nan_at = nan_at

    def training_step(self, batch, batch_idx):
        loss = self.layer(batch.x).pow(2).mean()
        if self.nan_at is not None and self.global_step >= self.nan_at:
            loss = loss * float("nan")
        return loss

    on_before_optimizer_step = PretrainingESAModel.on_before_optimizer_step

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


@pytest.mark.parametrize("nan_at, status", [(None, 0), (3, 1)])
def test_main_exit_status_follows_the_guards(tmp_path, monkeypatch, nan_at, status, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("dataset: toy\ndataset_download_dir: none\nwandb_run_name: toy\n")
    seen = {}

    def fake_training(config, dataset_name, dataset_dir, output_dir, wandb_project, wandb_run_name):
        trainer = train_pretrain.pl.Trainer(
            accelerator="cpu", max_epochs=10, logger=False, enable_checkpointing=False,
            enable_progress_bar=False, enable_model_summary=False, gradient_clip_val=0.5,
        )
        seen["max_steps"] = trainer.max_steps
        trainer.fit(_Toy(nan_at), DataLoader(TensorDataset(torch.randn(4, 2)), batch_size=1, collate_fn=_ToyBatch))

    monkeypatch.setattr(train_pretrain, "train_universal_pretraining", fake_training)
    report = tmp_path / "report.json"
    code = bench.main(["--config", str(config), "--steps", "6", "--warmup-steps", "2",
                       "--output-dir", str(tmp_path / "out"), "--report", str(report)])
    assert seen["max_steps"] == 6 and train_pretrain.pl.Trainer is pl.Trainer
    assert code == status
    data = json.loads(report.read_text())
    assert data["completed_steps"] == 6 and data["gradient_coverage"]["covered_steps"] == 2
    if status:
        assert data["non_finite_loss_batches"] == [3, 4, 5]
        assert "BENCHMARK_FAILED: non-finite loss" in capsys.readouterr().err
    else:
        assert data["guard_failures"] == []
