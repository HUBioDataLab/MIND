"""Wall-time estimate of a pretraining run from a step benchmark report.

    python -m core.scale_eta --report REPORT.json [--epochs 100] [--batches-per-epoch 6400] [--gpus N]

REPORT.json is the output of ``core.benchmark_pretraining_steps`` (``make bench-steps``). The estimate is

    epoch seconds = batches_per_epoch * p50_step_seconds * data_factor + epoch_overhead_seconds

* ``p50_step_seconds``: median synchronized compute time of a training step after the warmup steps.
* ``data_factor``: share added by waiting for data, the gaps between steps and the spread of step times
  around the median. Calibrated on one measured run (1.18); when the report itself measures a
  larger ratio of mean end-to-end step interval to median compute time, that ratio is used.
* ``epoch_overhead_seconds``: validation and checkpoint writing per epoch (336 s, same calibration).
* band: ``low`` uses a data factor of 1.00; ``high`` multiplies the central data factor by the contention
  allowance (``--contention``, default 1.55, for a run that shares the machine with other runs).

Not modeled: start-up (data index, template cache, first epoch), restarts, queueing, and the benchmark
running on a different batch mix than the training run. The estimate is only as good as these assumptions;
every one is printed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

DATA_FACTOR = 1.18
EPOCH_OVERHEAD_SECONDS = 336.0
CONTENTION = 1.55
BATCHES_PER_EPOCH = 6400
SECONDS_PER_HOUR = 3600.0


class EtaError(RuntimeError):
    """The report cannot be used for an estimate."""


def load_report(path: Path) -> dict:
    report = json.loads(Path(path).read_text())
    if not isinstance(report, dict):
        raise EtaError(f"{path}: not a benchmark report (expected a JSON object)")
    if report.get("guard_failures"):
        raise EtaError(f"{path}: the benchmark failed its own checks: {report['guard_failures']}")
    if not report.get("cuda_available"):
        raise EtaError(f"{path}: measured without CUDA; CPU step times say nothing about a GPU run")
    compute = report.get("compute_step_seconds_after_warmup") or {}
    median = compute.get("p50", compute.get("median"))
    if not compute.get("count") or median is None or not (median > 0 and math.isfinite(median)):
        raise EtaError(f"{path}: no usable compute_step_seconds_after_warmup (count/median missing or not positive)")
    return report


def measured_data_ratio(report: dict) -> Optional[float]:
    """Mean end-to-end step interval over median compute time, when the report holds both."""
    compute = (report.get("compute_step_seconds_after_warmup") or {})
    inter = (report.get("end_to_end_inter_step_seconds_after_warmup") or {})
    median = compute.get("p50", compute.get("median"))
    if not inter.get("count") or inter.get("mean") is None or not median:
        return None
    return inter["mean"] / median


def estimate_run(report: dict, *, epochs: int, batches_per_epoch: int = BATCHES_PER_EPOCH,
                 data_factor: float = DATA_FACTOR, epoch_overhead: float = EPOCH_OVERHEAD_SECONDS,
                 contention: float = CONTENTION) -> dict:
    if epochs < 1 or batches_per_epoch < 1:
        raise EtaError("epochs and batches per epoch must be positive")
    if data_factor < 1.0 or contention < 1.0 or epoch_overhead < 0:
        raise EtaError("data factor and contention must be >= 1 and the epoch overhead >= 0")
    compute = report["compute_step_seconds_after_warmup"]
    step = compute.get("p50", compute.get("median"))
    ratio = measured_data_ratio(report)
    central_factor = max(data_factor, ratio) if ratio is not None else data_factor
    factors = {"low": 1.0, "central": central_factor, "high": central_factor * contention}
    bands = {}
    for name, factor in factors.items():
        epoch_seconds = batches_per_epoch * step * factor + epoch_overhead
        bands[name] = {"data_factor": factor, "epoch_minutes": epoch_seconds / 60.0,
                       "run_hours": epochs * epoch_seconds / SECONDS_PER_HOUR}
        bands[name]["run_days"] = bands[name]["run_hours"] / 24.0
    return {"epochs": epochs, "batches_per_epoch": batches_per_epoch, "p50_step_seconds": step,
            "measured_data_ratio": ratio, "epoch_overhead_seconds": epoch_overhead, "contention": contention,
            "bands": bands, "peak_gpu_allocated_gb": _gigabytes(report.get("cuda_peak_memory_allocated_bytes")),
            "peak_gpu_reserved_gb": _gigabytes(report.get("cuda_peak_memory_reserved_bytes")),
            "device": report.get("cuda_device_name")}


def _gigabytes(value) -> Optional[float]:
    return None if value is None else value / 1024 ** 3


def series_wall(run_hours: float, runs: int, gpus: int) -> dict:
    """Runs share GPUs in waves: ``ceil(runs / gpus)`` runs one after another on the busiest GPU."""
    if runs < 1 or gpus < 1:
        raise EtaError("runs and gpus must be positive")
    waves = math.ceil(runs / gpus)
    return {"runs": runs, "gpus": gpus, "waves": waves, "wall_hours": waves * run_hours,
            "wall_days": waves * run_hours / 24.0, "gpu_hours": runs * run_hours}


def max_step_seconds_for(target_hours: float, epochs: int, batches_per_epoch: int, data_factor: float,
                         epoch_overhead: float) -> float:
    """Largest median step time whose central estimate still fits ``target_hours``."""
    return (target_hours * SECONDS_PER_HOUR / epochs - epoch_overhead) / (batches_per_epoch * data_factor)


def format_estimate(estimate: dict, *, runs: int, gpus: int, target_hours: Optional[float] = None) -> str:
    bands = estimate["bands"]
    lines = ["ASSUMPTIONS",
             f"  step time: median synchronized compute time after warmup = {estimate['p50_step_seconds'] * 1e3:.1f} ms"
             + (f" on {estimate['device']}" if estimate["device"] else ""),
             f"  epoch = {estimate['batches_per_epoch']} steps x median step x data factor + "
             f"{estimate['epoch_overhead_seconds']:.0f} s validation and checkpoint overhead",
             f"  data factor: low 1.00, central {bands['central']['data_factor']:.2f} "
             f"(max of {DATA_FACTOR} and the measured end-to-end ratio "
             + ("not in the report" if estimate["measured_data_ratio"] is None
                else f"{estimate['measured_data_ratio']:.2f}") + "), "
             f"high {bands['high']['data_factor']:.2f} (central x contention {estimate['contention']:.2f})",
             "  not included: start-up, first-epoch cache load, restarts, queueing; the benchmark batch mix is "
             "taken to represent training",
             f"  epochs per run: {estimate['epochs']}"]
    if estimate["peak_gpu_allocated_gb"] is not None:
        lines.append(f"  benchmark peak GPU memory: allocated {estimate['peak_gpu_allocated_gb']:.1f} GB, "
                     f"reserved {estimate['peak_gpu_reserved_gb']:.1f} GB")
    lines += ["", "ONE RUN", f"  {'band':8s} {'epoch (min)':>12s} {'run (h)':>10s} {'run (days)':>11s}"]
    for name in ("low", "central", "high"):
        band = bands[name]
        lines.append(f"  {name:8s} {band['epoch_minutes']:12.1f} {band['run_hours']:10.1f} {band['run_days']:11.2f}")
    lines += ["", f"SERIES OF {runs} RUNS ON {gpus} CONCURRENT GPU(S)",
              f"  {'band':8s} {'waves':>6s} {'wall (h)':>10s} {'wall (days)':>12s} {'GPU-hours':>10s}"]
    for name in ("low", "central", "high"):
        wall = series_wall(bands[name]["run_hours"], runs, gpus)
        lines.append(f"  {name:8s} {wall['waves']:6d} {wall['wall_hours']:10.1f} {wall['wall_days']:12.2f} "
                     f"{wall['gpu_hours']:10.1f}")
    if target_hours is not None:
        limit = max_step_seconds_for(target_hours, estimate["epochs"], estimate["batches_per_epoch"],
                                     bands["central"]["data_factor"], estimate["epoch_overhead_seconds"])
        verdict = "fits" if bands["central"]["run_hours"] <= target_hours else "does not fit"
        lines += ["", f"TARGET {target_hours:g} h per run: central estimate {verdict}; largest median step time "
                      f"that fits at {estimate['epochs']} epochs = {limit * 1e3:.0f} ms"]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, required=True, help="JSON report of core.benchmark_pretraining_steps")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batches-per-epoch", type=int, default=BATCHES_PER_EPOCH)
    parser.add_argument("--gpus", type=int, default=2, help="GPUs running concurrently")
    parser.add_argument("--runs", type=int, default=2, help="runs of the series (two seeds)")
    parser.add_argument("--data-factor", type=float, default=DATA_FACTOR)
    parser.add_argument("--epoch-overhead-seconds", type=float, default=EPOCH_OVERHEAD_SECONDS)
    parser.add_argument("--contention", type=float, default=CONTENTION)
    parser.add_argument("--target-hours", type=float, default=None, help="also print the step-time limit for a run of that many hours")
    args = parser.parse_args(argv)
    try:
        estimate = estimate_run(load_report(args.report), epochs=args.epochs, batches_per_epoch=args.batches_per_epoch,
                                data_factor=args.data_factor, epoch_overhead=args.epoch_overhead_seconds,
                                contention=args.contention)
        print(format_estimate(estimate, runs=args.runs, gpus=args.gpus, target_hours=args.target_hours))
    except EtaError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
