"""Summarize pretraining runs from their offline CSV metrics, to compare pilot learning rates.

    python -m core.scale_pilot_summary --run OUTPUT_DIR [--run OUTPUT_DIR ...] [--expected-steps N]

Each run directory holds ``csv_logs/version_<n>/metrics.csv`` (core.train_pretrain) and, when the run was
started by the trainer, ``process.json`` with the command line. Versions of a resumed run are read in order.

``summarize_run(first_version=n)`` judges one attempt: the last step and the last validation must come from
``version_<n>`` or later (the scaling driver records ``n`` in the manifest before each trainer start).

Per run the table lists the steps completed, the final and minimum validation total loss, the gradient-norm
p50/p90 (raw norm before clipping), the fraction of clipped steps and the learning rate. A run is flagged:

* ``UNFINISHED``  fewer steps than expected (``--expected-steps``, else ``--max-epochs`` of the command line
  times ``--batches-per-epoch``); ``LENGTH_UNKNOWN`` when no expectation is known.
* ``DIVERGED``    a train loss, validation loss or gradient norm is NaN or infinite (``NONFINITE`` in the flags).
* ``SPIKE``       a validation loss above ``--val-spike-factor`` times the previous validation loss
  (``VAL_SPIKE``), or a logged train loss above ``--train-spike-factor`` times the median of the preceding
  ``SPIKE_WINDOW`` logged train losses (at least ``SPIKE_MIN_HISTORY``) (``TRAIN_SPIKE``).
* ``NO_VAL``      no validation loss was logged.
* ``NO_FINAL_VAL``  the last validation row is older than the last planned step (the final epoch was not
  validated, or the run stopped between a train row and its validation); it counts as ``UNFINISHED``.

Rows are sorted unflagged runs first, then by final validation loss rounded to six decimals, then by the
lower learning rate, so equal losses resolve to the lower learning rate; the run directory is the last key.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Optional

CSV_LOG_DIR = "csv_logs"
SPIKE_WINDOW = 100
SPIKE_MIN_HISTORY = 10
LOSS_DECIMALS = 6
VAL_COLUMNS = ("val_total_loss", "val_total_loss_epoch")
TRAIN_COLUMNS = ("train_total_loss_step", "train_total_loss")
GRAD_NORM_COLUMN = "grad_norm_before_clip"
CLIPPED_COLUMNS = ("grad_clipped_step", "grad_clipped")
STATUS_OF_FLAG = {"UNFINISHED": "UNFINISHED", "NO_FINAL_VAL": "UNFINISHED", "NONFINITE": "DIVERGED", "VAL_SPIKE": "SPIKE",
                  "TRAIN_SPIKE": "SPIKE", "NO_VAL": "NO_VAL", "LENGTH_UNKNOWN": "LENGTH_UNKNOWN"}
BLOCKING_STATUSES = ("UNFINISHED", "DIVERGED", "SPIKE", "NO_VAL")


class PilotSummaryError(RuntimeError):
    """A run directory cannot be summarized."""


def _version_number(path: Path) -> int:
    suffix = path.parent.name.rsplit("_", 1)[-1]
    if not suffix.isdigit():
        raise PilotSummaryError(f"{path}: unexpected CSV log directory name {path.parent.name!r}")
    return int(suffix)


def next_version(run_dir: Path) -> int:
    """The number the next trainer start gets: one more than the highest ``version_<n>`` directory (0: none)."""
    versions = [_version_number(path / "metrics.csv") for path in (Path(run_dir) / CSV_LOG_DIR).glob("version_*")]
    return max(versions) + 1 if versions else 0


def read_rows(run_dir: Path) -> list[dict]:
    """Every metrics row of the run in version order; an empty cell stays an empty string.

    Each row also carries ``_version``, the number of the CSV log directory (one per trainer start) it came from.
    """
    files = sorted((Path(run_dir) / CSV_LOG_DIR).glob("version_*/metrics.csv"), key=_version_number)
    if not files:
        raise PilotSummaryError(f"{run_dir}: no {CSV_LOG_DIR}/version_*/metrics.csv")
    rows = []
    for path in files:
        with open(path, newline="") as handle:
            rows.extend({**row, "_version": _version_number(path)} for row in csv.DictReader(handle))
    if not rows:
        raise PilotSummaryError(f"{run_dir}: the metrics files hold no rows")
    return rows


def read_process(run_dir: Path) -> dict:
    path = Path(run_dir) / "process.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def _argv_value(argv: list, flag: str) -> Optional[str]:
    for index, token in enumerate(argv):
        if token == flag and index + 1 < len(argv):
            return argv[index + 1]
        if token.startswith(flag + "="):
            return token.split("=", 1)[1]
    return None


def _number(text: str) -> Optional[float]:
    """A cell as float: None for an empty cell, nan/inf for a logged non-finite value."""
    if text is None or text.strip() == "":
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise PilotSummaryError(f"non-numeric metric cell {text!r}") from exc


def _series(rows: list[dict], columns: tuple) -> tuple[Optional[str], list[tuple[int, float]]]:
    """(step, value) pairs of the first column that exists in the rows."""
    for column in columns:
        if any(column in row for row in rows):
            pairs = []
            for row in rows:
                value = _number(row.get(column))
                if value is not None:
                    step = _number(row.get("step"))
                    pairs.append((int(step) if step is not None else len(pairs), value))
            return column, pairs
    return None, []


def _percentile(values: list[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(len(ordered) * fraction) - 1))]


def _spikes(values: list[float], factor: float, window: int) -> int:
    """Count of values above ``factor`` times the median of the preceding window (finite values only)."""
    count = 0
    history: list[float] = []
    for value in values:
        if not math.isfinite(value):
            continue
        if len(history) >= SPIKE_MIN_HISTORY and value > factor * statistics.median(history[-window:]):
            count += 1
        history.append(value)
    return count


def _val_spikes(values: list[float], factor: float) -> int:
    finite = [value for value in values if math.isfinite(value)]
    return sum(1 for previous, current in zip(finite, finite[1:]) if current > factor * previous)


def expected_steps(process: dict, override: Optional[int], batches_per_epoch: int) -> Optional[int]:
    if override is not None:
        return override
    epochs = _argv_value(process.get("argv") or [], "--max-epochs")
    return int(epochs) * batches_per_epoch if epochs and epochs.isdigit() else None


def learning_rate(process: dict, rows: list[dict]) -> tuple[Optional[float], str]:
    """Peak learning rate: the ``--lr`` of the command line, else the largest logged ``lr-*`` value."""
    cli = _argv_value(process.get("argv") or [], "--lr")
    if cli is not None:
        return float(cli), "cli"
    columns = sorted({key for row in rows for key in row if key.startswith("lr-")})
    values = [v for column in columns for v in (_number(row.get(column)) for row in rows) if v is not None]
    return (max(values), "csv") if values else (None, "unknown")


def summarize_run(run_dir: Path, *, expected: Optional[int] = None, batches_per_epoch: int = 6400,
                  val_spike_factor: float = 1.5, train_spike_factor: float = 3.0,
                  first_version: Optional[int] = None) -> dict:
    """Summary of a run directory.

    ``first_version``: the first CSV log directory of the attempt being judged. The last logged step, the last
    validation (final value, ``NO_VAL``, ``NO_FINAL_VAL``) and ``UNFINISHED`` then come from the rows of that
    attempt only, so a terminal validation of an earlier attempt cannot stand in for it; the non-finite, spike and
    gradient statistics still cover every version. None: every version counts as one attempt.
    """
    run_dir = Path(run_dir)
    rows = read_rows(run_dir)
    attempt = rows if first_version is None else [row for row in rows if row["_version"] >= first_version]
    if not attempt:
        raise PilotSummaryError(f"{run_dir}: no metrics row in {CSV_LOG_DIR}/version_{first_version} or later "
                                "(the attempt logged nothing)")
    process = read_process(run_dir)
    lr, lr_source = learning_rate(process, rows)
    steps = [step for step in (_number(row.get("step")) for row in attempt) if step is not None]
    last_step = int(max(steps)) if steps else None

    _, val_all = _series(rows, VAL_COLUMNS)
    _, val = _series(attempt, VAL_COLUMNS)
    _, train = _series(rows, TRAIN_COLUMNS)
    _, grad = _series(rows, (GRAD_NORM_COLUMN,))
    _, clipped = _series(rows, CLIPPED_COLUMNS)
    val_values, train_values = [v for _, v in val_all], [v for _, v in train]
    grad_values = [v for _, v in grad]
    finite_val = [v for v in val_values if math.isfinite(v)]
    finite_grad = [v for v in grad_values if math.isfinite(v)]

    total = expected_steps(process, expected, batches_per_epoch)
    flags = []
    if total is None:
        flags.append("LENGTH_UNKNOWN")
    elif last_step is None or last_step < total - 1:
        flags.append("UNFINISHED")
    nonfinite = [name for name, values in (("train_loss", train_values), ("val_loss", val_values),
                                           ("grad_norm", grad_values))
                 if any(not math.isfinite(v) for v in values)]
    if nonfinite:
        flags.append("NONFINITE")
    if _val_spikes(val_values, val_spike_factor):
        flags.append("VAL_SPIKE")
    if _spikes(train_values, train_spike_factor, SPIKE_WINDOW):
        flags.append("TRAIN_SPIKE")
    if not val:
        flags.append("NO_VAL")
    elif total is not None and max(step for step, _ in val) < total - 1:
        flags.append("NO_FINAL_VAL")
    statuses = list(dict.fromkeys(STATUS_OF_FLAG[flag] for flag in flags))
    return {
        "run": str(run_dir),
        "lr": lr,
        "lr_source": lr_source,
        "last_logged_step": last_step,
        "expected_steps": total,
        "val_count": len(val_values),
        "last_val_step": max(step for step, _ in val) if val else None,
        "final_val_loss": val[-1][1] if val else None,
        "min_val_loss": min(finite_val) if finite_val else None,
        "val_spikes": _val_spikes(val_values, val_spike_factor),
        "train_spikes": _spikes(train_values, train_spike_factor, SPIKE_WINDOW),
        "nonfinite": nonfinite,
        "grad_norm_p50": _percentile(finite_grad, 0.50),
        "grad_norm_p90": _percentile(finite_grad, 0.90),
        "clipped_fraction": statistics.fmean(v for _, v in clipped) if clipped else None,
        "flags": flags,
        "status": "+".join(statuses) if statuses else "ok",
        "flagged": any(status in BLOCKING_STATUSES for status in statuses),
    }


def _final_key(value: Optional[float]) -> float:
    if value is None or not math.isfinite(value):
        return math.inf
    return round(value, LOSS_DECIMALS)


def sort_key(summary: dict) -> tuple:
    lr = summary["lr"]
    return (summary["flagged"], _final_key(summary["final_val_loss"]),
            lr if lr is not None else math.inf, summary["run"])


def _fmt(value, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def format_table(summaries: list[dict]) -> str:
    header = ("rank", "run", "lr", "steps", "final_val", "min_val", "gn_p50", "gn_p90", "clipped", "status", "flags")
    body = []
    for rank, item in enumerate(sorted(summaries, key=sort_key), start=1):
        steps = "n/a" if item["last_logged_step"] is None else str(item["last_logged_step"])
        if item["expected_steps"] is not None:
            steps += f"/{item['expected_steps']}"
        body.append((str(rank), Path(item["run"]).name or item["run"], _fmt(item["lr"], ".3g"), steps,
                     _fmt(item["final_val_loss"], ".5f"), _fmt(item["min_val_loss"], ".5f"),
                     _fmt(item["grad_norm_p50"], ".3f"), _fmt(item["grad_norm_p90"], ".3f"),
                     _fmt(item["clipped_fraction"], ".3f"), item["status"], ",".join(item["flags"]) or "-"))
    widths = [max(len(header[i]), *(len(row[i]) for row in body)) for i in range(len(header))]
    return "\n".join("  ".join(text.ljust(width) for text, width in zip(row, widths)) for row in (header, *body))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, action="append", required=True, help="run output directory (repeatable)")
    parser.add_argument("--expected-steps", type=int, default=None,
                        help="optimizer steps of a finished run (default: --max-epochs of process.json x batches per epoch)")
    parser.add_argument("--batches-per-epoch", type=int, default=6400)
    parser.add_argument("--val-spike-factor", type=float, default=1.5)
    parser.add_argument("--train-spike-factor", type=float, default=3.0)
    args = parser.parse_args(argv)
    if args.expected_steps is not None and args.expected_steps < 1:
        parser.error("--expected-steps must be positive")
    summaries = [summarize_run(run, expected=args.expected_steps, batches_per_epoch=args.batches_per_epoch,
                               val_spike_factor=args.val_spike_factor, train_spike_factor=args.train_spike_factor)
                 for run in args.run]
    print(format_table(summaries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
