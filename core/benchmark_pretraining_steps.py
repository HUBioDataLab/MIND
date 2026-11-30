#!/usr/bin/env python3
"""Run a bounded MIND training benchmark without changing trainer production code.

Besides step timing the report holds the raw gradient norm (p50/p90), the share of clipped
steps, finite-loss and finite-gradient checks, peak memory and a gradient-coverage check over
the first ``--coverage-steps`` batches. The process exits with status 1 when a check fails.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from pytorch_lightning.callbacks import Callback

from core.pretraining_config import create_pretraining_config, load_config_yaml
from core import train_pretrain


class GradientCoverage:
    """Which parameters receive a gradient over several batches.

    ``disconnected``: no gradient tensor on any covered batch (not in the autograd graph).
    ``always_zero``: a gradient tensor every time it exists, but never a non-zero entry.
    ``conditionally_inactive``: active on some covered batches only (depends on input support,
    e.g. a branch taken only when a batch holds local edges). ``inactive_rows``: tensors that are
    active, but some leading-dimension rows (embedding rows, output units) never received a
    non-zero gradient. Only the first two are failures.
    """

    def __init__(self):
        self.steps = 0
        self._names: list[str] = []
        self._present: dict[str, int] = {}
        self._active: dict[str, torch.Tensor] = {}
        self._rows: dict[str, torch.Tensor] = {}

    def update(self, named_parameters) -> None:
        self.steps += 1
        for name, parameter in named_parameters:
            if not parameter.requires_grad:
                continue
            if name not in self._present:
                self._names.append(name)
                self._present[name] = 0
            grad = parameter.grad
            if grad is None:
                continue
            self._present[name] += 1
            nonzero = grad.detach().ne(0)
            active = nonzero.any().to(torch.int64)
            self._active[name] = self._active[name] + active if name in self._active else active
            if grad.dim() >= 2:
                rows = nonzero.flatten(1).any(dim=1)
                self._rows[name] = self._rows[name] | rows if name in self._rows else rows

    def summary(self) -> dict:
        active = {name: int(count) for name, count in self._active.items()}
        disconnected = [name for name in self._names if self._present[name] == 0]
        always_zero = [name for name in self._names if self._present[name] > 0 and active[name] == 0]
        conditional = {
            name: active[name] for name in self._names
            if 0 < active.get(name, 0) < self.steps
        }
        inactive_rows = {}
        for name, rows in self._rows.items():
            if active.get(name, 0) == 0:
                continue
            never = int((~rows).sum())
            if never:
                inactive_rows[name] = {"inactive_rows": never, "rows": int(rows.numel())}
        return {
            "covered_steps": self.steps,
            "trainable_tensors": len(self._names),
            "disconnected": disconnected,
            "always_zero": always_zero,
            "conditionally_inactive_active_steps": conditional,
            "inactive_rows": inactive_rows,
        }


def _batch_domains(batch) -> set[str]:
    from core.metrics.domain_mlm_metrics import canonical_domain

    types = getattr(batch, "dataset_type", None)
    if types is None:
        return set()
    if isinstance(types, str):
        types = [types]
    return {canonical_domain(value) for value in types}


def enabled_domains(config) -> list[str]:
    from core.metrics.domain_mlm_metrics import canonical_domain

    datasets = ((getattr(config, "multi_domain", None) or {}).get("datasets") or {})
    return sorted({canonical_domain(name) for name, spec in datasets.items() if (spec or {}).get("enabled")})


class StepTimingCallback(Callback):
    """Measure synchronized compute time and end-to-end time between steps."""

    def __init__(
        self,
        output_path: Path,
        requested_steps: int,
        warmup_steps: int,
        coverage_steps: int = 0,
        expected_domains: list[str] | None = None,
    ):
        super().__init__()
        if not 0 <= coverage_steps <= warmup_steps:
            raise ValueError("coverage_steps must be in [0, warmup_steps] so coverage stays out of timing")
        self.output_path = output_path
        self.requested_steps = requested_steps
        self.warmup_steps = warmup_steps
        self.coverage_steps = coverage_steps
        self.expected_domains = sorted(expected_domains or [])
        self.compute_seconds: list[float] = []
        self.inter_step_seconds: list[float] = []
        self.edge_rebuild_ms: list[float] = []
        self.template_total_ms: list[float] = []
        self.data_wait_seconds: list[float] = []
        self.atoms_per_second: list[float] = []
        self.edges_per_second: list[float] = []
        self.graphs_per_second: list[float] = []
        self.grad_norms: list[float] = []
        self.grad_clipped: list[float] = []
        self.non_finite_loss_batches: list[int] = []
        self.non_finite_grad_steps: list[int] = []
        self.coverage = GradientCoverage()
        self.coverage_domains: Counter = Counter()
        self.guard_failures: list[str] = []
        self.report: dict | None = None
        self._batch_counts: tuple[int, int, int] | None = None
        self._step_start: float | None = None
        self._previous_end: float | None = None
        self._fit_start: float | None = None
        self._batches_seen = 0

    @staticmethod
    def _synchronize() -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def on_fit_start(self, trainer, pl_module) -> None:
        self._synchronize()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._fit_start = time.perf_counter()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        self._synchronize()
        now = time.perf_counter()
        if self._previous_end is not None:
            self.data_wait_seconds.append(now - self._previous_end)
        self._step_start = now
        self._batch_counts = (
            int(batch.num_nodes),
            int(batch.edge_index.shape[1]) if hasattr(batch, "edge_index") else 0,
            int(batch.num_graphs),
        )

    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        if self.coverage.steps < self.coverage_steps:
            self.coverage.update(pl_module.named_parameters())

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self._synchronize()
        now = time.perf_counter()
        if self._step_start is not None:
            step_seconds = now - self._step_start
            self.compute_seconds.append(step_seconds)
            if self._batch_counts is not None:
                atoms, edges, graphs = self._batch_counts
                self.atoms_per_second.append(atoms / step_seconds)
                self.edges_per_second.append(edges / step_seconds)
                self.graphs_per_second.append(graphs / step_seconds)
        if self._previous_end is not None:
            self.inter_step_seconds.append(now - self._previous_end)
        template_stats = getattr(batch, "virtual_template_stats", None) or {}
        if "edge_rebuild_ms" in template_stats:
            self.edge_rebuild_ms.append(float(template_stats["edge_rebuild_ms"]))
        if "template_total_ms" in template_stats:
            self.template_total_ms.append(float(template_stats["template_total_ms"]))
        self._record_step_values(pl_module, outputs, batch)
        self._previous_end = time.perf_counter()

    def _record_step_values(self, pl_module, outputs, batch) -> None:
        """Loss, gradient norm and clip flag of the finished step (after the timed window)."""
        index = self._batches_seen
        self._batches_seen += 1
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if loss is None or not math.isfinite(float(loss)):
            self.non_finite_loss_batches.append(index)
        grad_norm = getattr(pl_module, "last_grad_norm", None)
        if grad_norm is not None:
            value = float(grad_norm)
            self.grad_norms.append(value)
            if not math.isfinite(value):
                self.non_finite_grad_steps.append(index)
        clipped = getattr(pl_module, "last_grad_clipped", None)
        if clipped is not None:
            self.grad_clipped.append(float(clipped))
        if index < self.coverage_steps:
            self.coverage_domains.update(_batch_domains(batch))

    @staticmethod
    def _summary(values: list[float]) -> dict[str, float | int | None]:
        if not values:
            return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
        ordered = sorted(values)
        percentile = lambda fraction: ordered[
            min(len(ordered) - 1, max(0, math.ceil(len(ordered) * fraction) - 1))
        ]
        return {
            "count": len(values),
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
            "p50": percentile(0.50),
            "p90": percentile(0.90),
        }

    def _guards(self, completed_steps: int, coverage: dict | None) -> list[str]:
        failures = []
        if completed_steps != self.requested_steps:
            failures.append(f"completed {completed_steps} of {self.requested_steps} requested steps")
        if self.non_finite_loss_batches:
            failures.append(f"non-finite loss on batches {self.non_finite_loss_batches[:10]}")
        if self.non_finite_grad_steps:
            failures.append(f"non-finite gradient norm on steps {self.non_finite_grad_steps[:10]}")
        if len(self.grad_norms) != completed_steps:
            failures.append(f"gradient norm recorded for {len(self.grad_norms)} of {completed_steps} steps")
        if coverage is not None:
            missing = sorted(set(self.expected_domains) - set(self.coverage_domains))
            if missing:
                failures.append(f"coverage batches contain no {missing} graphs; raise --coverage-steps")
            if coverage["covered_steps"] < self.coverage_steps:
                failures.append(f"coverage saw {coverage['covered_steps']} of {self.coverage_steps} steps")
            if coverage["disconnected"]:
                failures.append(f"parameters without any gradient: {coverage['disconnected']}")
            if coverage["always_zero"]:
                failures.append(f"parameters with an all-zero gradient on every step: {coverage['always_zero']}")
        return failures

    def on_fit_end(self, trainer, pl_module) -> None:
        self._synchronize()
        fit_seconds = (
            time.perf_counter() - self._fit_start if self._fit_start is not None else None
        )
        compute_after_warmup = self.compute_seconds[self.warmup_steps :]
        # inter_step[i] ends step i+1, so discard warmup_steps-1 intervals.
        interval_offset = max(0, self.warmup_steps - 1)
        inter_after_warmup = self.inter_step_seconds[interval_offset:]
        completed_steps = int(trainer.global_step)
        coverage = self.coverage.summary() if self.coverage_steps > 0 else None
        if coverage is not None:
            coverage["batches_with_domain"] = dict(sorted(self.coverage_domains.items()))
            coverage["expected_domains"] = self.expected_domains
        self.guard_failures = self._guards(completed_steps, coverage)
        rusage = resource.getrusage(resource.RUSAGE_SELF)
        report = {
            "requested_steps": self.requested_steps,
            "completed_steps": completed_steps,
            "warmup_steps_excluded": self.warmup_steps,
            "fit_seconds_including_initialization_after_fit_start": fit_seconds,
            "compute_step_seconds_all": self._summary(self.compute_seconds),
            "compute_step_seconds_after_warmup": self._summary(compute_after_warmup),
            "end_to_end_inter_step_seconds_after_warmup": self._summary(inter_after_warmup),
            "edge_rebuild_ms_after_warmup": self._summary(
                self.edge_rebuild_ms[self.warmup_steps :]
            ),
            "template_total_ms_after_warmup": self._summary(
                self.template_total_ms[self.warmup_steps :]
            ),
            "data_wait_seconds_after_warmup": self._summary(
                self.data_wait_seconds[max(0, self.warmup_steps - 1) :]
            ),
            "atoms_per_second_after_warmup": self._summary(
                self.atoms_per_second[self.warmup_steps :]
            ),
            "edges_per_second_after_warmup": self._summary(
                self.edges_per_second[self.warmup_steps :]
            ),
            "graphs_per_second_after_warmup": self._summary(
                self.graphs_per_second[self.warmup_steps :]
            ),
            "grad_norm_before_clip_all": self._summary(self.grad_norms),
            "grad_norm_before_clip_after_warmup": self._summary(self.grad_norms[self.warmup_steps :]),
            "gradient_clip_val": getattr(trainer, "gradient_clip_val", None),
            "clipped_step_fraction_all": (
                statistics.fmean(self.grad_clipped) if self.grad_clipped else None
            ),
            "clipped_step_fraction_after_warmup": (
                statistics.fmean(self.grad_clipped[self.warmup_steps :])
                if self.grad_clipped[self.warmup_steps :] else None
            ),
            "non_finite_loss_batches": self.non_finite_loss_batches,
            "non_finite_grad_norm_steps": self.non_finite_grad_steps,
            "gradient_coverage": coverage,
            "guard_failures": self.guard_failures,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cuda_peak_memory_allocated_bytes": (
                torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
            ),
            "cuda_peak_memory_reserved_bytes": (
                torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None
            ),
            # Linux reports ru_maxrss in KiB.
            "host_peak_rss_bytes": int(rusage.ru_maxrss) * 1024,
        }
        self.report = report
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print("STEP_TIMING_JSON=" + json.dumps(report, sort_keys=True), flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--coverage-steps", type=int, default=None,
                        help="Batches checked for gradient coverage (default and maximum: --warmup-steps)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    if not 0 <= args.warmup_steps < args.steps:
        raise ValueError("--warmup-steps must be in [0, steps)")
    coverage_steps = args.warmup_steps if args.coverage_steps is None else args.coverage_steps
    if not 0 <= coverage_steps <= args.warmup_steps:
        raise ValueError("--coverage-steps must be in [0, warmup-steps] so coverage stays out of timing")

    os.environ.setdefault("WANDB_MODE", "offline")
    config_dict = load_config_yaml(args.config)
    config = create_pretraining_config(**config_dict)
    timing_callback = StepTimingCallback(
        args.report, args.steps, args.warmup_steps,
        coverage_steps=coverage_steps, expected_domains=enabled_domains(config),
    )

    original_trainer = train_pretrain.pl.Trainer

    def bounded_trainer(*trainer_args, **trainer_kwargs):
        trainer_kwargs["max_steps"] = args.steps
        trainer_kwargs["callbacks"] = [
            *trainer_kwargs.get("callbacks", []),
            timing_callback,
        ]
        return original_trainer(*trainer_args, **trainer_kwargs)

    train_pretrain.pl.Trainer = bounded_trainer
    try:
        train_pretrain.train_universal_pretraining(
            config=config,
            dataset_name=config.dataset,
            dataset_dir=config.dataset_download_dir,
            output_dir=str(args.output_dir),
            wandb_project=config.wandb_project_name,
            wandb_run_name=config.wandb_run_name + "-timing-100step",
        )
    finally:
        train_pretrain.pl.Trainer = original_trainer

    if timing_callback.report is None:
        print("BENCHMARK_FAILED: the trainer finished without writing a report", file=sys.stderr)
        return 1
    if timing_callback.guard_failures:
        for failure in timing_callback.guard_failures:
            print(f"BENCHMARK_FAILED: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
