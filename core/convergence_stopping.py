"""Stop a pretraining run when no watched metric improves any more (and optionally anneal the LR first).

The rule, applied at the end of every epoch after ``min_epochs``, on non-overlapping windows of ``window_epochs``:

* each watched metric has a direction (``max`` or ``min``) and a threshold ``min_delta``;
* at an evaluation epoch (a multiple of ``window_epochs``) the mean of the last window is compared with the mean of
  the window before it; the metric improved when it moved in its direction by more than ``min_delta``;
* the run keeps going while ANY watched metric improved; after ``patience_windows`` evaluations in a row in which
  none improved it has converged.

With ``lr_schedule_mode: stable_decay`` convergence starts the final LR decay (``core.lr_schedule``) and the run stops
when the decay ends; with another schedule it stops at once. There is no epoch ceiling in the rule: ``max_epochs`` of
the trainer stays the only ceiling, and a ``stable_decay`` run starts its decay ``lr_decay_epochs`` before it.

Values come from ``trainer.callback_metrics`` (``val_total_loss``, ``val_<domain>_total_loss``, ...) and from the
domain metrics of ``DomainMLMMetricsCallback.last_results`` (``val_protein_mlm/residue_identity_acc``,
``val_rna_mlm/nucleotide_identity_acc``, ...), which are logged to W&B only. Every epoch the watched values, and at
an evaluation the window means and improvements, are written to every logger (so the CSV log holds them) and one line
is printed. The state is part of the checkpoint; a resume with other settings is refused. A run that ended writes
``convergence_stop.json`` (reason and position) into the output directory.
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Optional

from pytorch_lightning.callbacks import Callback

from core import lr_schedule
from core.milestone_checkpoint import epoch_milestone_name
from core.stop_record import STOP_RECORD_NAME, write_stop_record

STATE_KEY = "ConvergenceStopping"
SETTING_KEYS = frozenset({"metrics", "window_epochs", "min_epochs", "patience_windows"})
METRIC_KEYS = frozenset({"name", "mode", "min_delta"})
MODES = ("max", "min")
DOMAIN_METRIC = re.compile(r"^val_(?P<domain>[a-z0-9]+)_mlm/\S+$")
# Starting values read from the 30M scaling runs (half-epoch spread of each metric, two times); not tuned.
DEFAULT_METRICS = (
    {"name": "val_protein_mlm/residue_identity_acc", "mode": "max", "min_delta": 0.007},
    {"name": "val_rna_mlm/nucleotide_identity_acc", "mode": "max", "min_delta": 0.004},
    {"name": "val_total_loss", "mode": "min", "min_delta": 0.003},
)


def _positive_int(value, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"convergence_stopping.{name} must be an integer >= {minimum}, got {value!r}")
    return value


def normalize_convergence_stopping(value) -> Optional[dict]:
    """None (off) or the validated settings with every default filled in."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise TypeError(f"convergence_stopping must be a mapping or null, got {type(value).__name__}")
    unknown = sorted(set(value) - SETTING_KEYS)
    if unknown:
        raise ValueError(f"unknown convergence_stopping key(s) {unknown}; allowed: {sorted(SETTING_KEYS)}")
    metrics = value.get("metrics")
    if metrics is None:
        metrics = [dict(item) for item in DEFAULT_METRICS]
    elif isinstance(metrics, (list, tuple)):
        metrics = [dict(item) if isinstance(item, dict) else item for item in metrics]
    else:
        raise TypeError(f"convergence_stopping.metrics must be a list, got {type(metrics).__name__}")
    if not metrics:
        raise ValueError("convergence_stopping.metrics must not be empty (leave it out for the default list)")
    seen = set()
    for item in metrics:
        if not isinstance(item, dict):
            raise TypeError(f"convergence_stopping.metrics entries must be mappings, got {item!r}")
        if set(item) != METRIC_KEYS:
            raise ValueError(f"a convergence_stopping metric needs exactly {sorted(METRIC_KEYS)}, got {sorted(item)}")
        name, mode, delta = item["name"], item["mode"], item["min_delta"]
        if not isinstance(name, str) or not name.startswith("val_") or any(ch.isspace() for ch in name):
            raise ValueError(f"watched metric names are validation metrics ('val_...'), got {name!r}")
        if name in seen:
            raise ValueError(f"metric {name!r} is watched twice")
        seen.add(name)
        if mode not in MODES:
            raise ValueError(f"metric {name!r}: mode must be one of {MODES}, got {mode!r}")
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta) or delta < 0:
            raise ValueError(f"metric {name!r}: min_delta must be a finite number >= 0, got {delta!r}")
        item["min_delta"] = float(delta)
    return {"metrics": metrics,
            "window_epochs": _positive_int(value.get("window_epochs", 10), "window_epochs", 1),
            "min_epochs": _positive_int(value.get("min_epochs", 0), "min_epochs", 0),
            "patience_windows": _positive_int(value.get("patience_windows", 1), "patience_windows", 1)}


class ConvergenceStopping(Callback):
    """Multi-metric stop rule plus the decay control of the open-ended LR schedules (see the module text).

    ``settings``: normalized ``convergence_stopping`` (None: no metric rule; the callback then only serves the
    LR-schedule duties of ``lr_schedule_mode``). ``config``: the run's PretrainingConfig.
    """

    def __init__(self, settings: Optional[dict], config, output_dir):
        super().__init__()
        self.settings = settings
        self.config = config
        self.output_dir = Path(output_dir)
        self.metrics = [] if settings is None else settings["metrics"]
        self.mode = getattr(config, "lr_schedule_mode", "cosine")
        self.history = {item["name"]: [] for item in self.metrics}
        self.epochs: list = []
        self.stale_windows = 0
        self.phase = "watching"            # watching | decaying | stopped
        self.stop_reason: Optional[str] = None
        self.last_decision: Optional[dict] = None
        self._stopped_epochs: Optional[int] = None
        self._seen_results = None
        self._domain_callback = None
        self._factor: Optional[lr_schedule.OpenEndedLRFactor] = None

    @property
    def state_key(self) -> str:
        return STATE_KEY

    def identity(self) -> dict:
        return {"settings": self.settings, "lr_schedule_mode": self.mode,
                "lr_decay_epochs": getattr(self.config, "lr_decay_epochs", None)}

    # -- checkpoint state --------------------------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {"identity": self.identity(), "history": self.history, "epochs": self.epochs,
                "stale_windows": self.stale_windows, "phase": self.phase, "stop_reason": self.stop_reason,
                "last_decision": self.last_decision}

    def load_state_dict(self, state: dict) -> None:
        if state["identity"] != self.identity():
            raise RuntimeError(
                "the stop-rule settings changed since the checkpoint was written; its recorded window history "
                f"belongs to the recorded settings.\n  checkpoint: {state['identity']}\n  selected:   {self.identity()}\n"
                "Use the settings of the checkpoint, or start a new run")
        if state["phase"] == "stopped":
            raise RuntimeError(f"the checkpoint was written when the run had stopped ({state['stop_reason']}); a "
                               "stopped run is final and is not continued")
        self.history, self.epochs = state["history"], state["epochs"]
        self.stale_windows, self.phase = state["stale_windows"], state["phase"]
        self.stop_reason, self.last_decision = state["stop_reason"], state["last_decision"]

    # -- setup -------------------------------------------------------------------------------------------------

    def setup(self, trainer, pl_module, stage: str) -> None:
        if stage != "fit":
            return
        if int(trainer.world_size) > 1:
            raise RuntimeError("ConvergenceStopping reads process-local domain metrics and supports one process only")
        if self.mode == "stable_decay" and (trainer.max_epochs is None or trainer.max_epochs < 1):
            raise RuntimeError("lr_schedule_mode=stable_decay needs a finite max_epochs (a large number is fine)")
        from core.metrics.domain_mlm_metrics_callback import DomainMLMMetricsCallback, enabled_config_domains

        domain_names = [item["name"] for item in self.metrics if "/" in item["name"]]
        if domain_names:
            domains = enabled_config_domains(pl_module.config)
            self._domain_callback = next((cb for cb in trainer.callbacks if isinstance(cb, DomainMLMMetricsCallback)),
                                         None)
            if self._domain_callback is None or not self._domain_callback.enabled:
                raise RuntimeError(f"watched metrics {domain_names} come from DomainMLMMetricsCallback, which is "
                                   "not enabled for this fit")
            for name in domain_names:
                match = DOMAIN_METRIC.match(name)
                if match is None or match["domain"] not in domains:
                    raise ValueError(f"watched metric {name!r} is not a 'val_<domain>_mlm/<metric>' name of an "
                                     f"enabled domain ({domains})")
        for item in self.metrics:
            if "/" not in item["name"] and not (item["name"] == "val_total_loss" or item["name"].endswith("_loss")):
                raise ValueError(f"watched metric {item['name']!r} is neither a validation loss nor a "
                                 "'val_<domain>_mlm/<metric>' domain metric")

    def on_train_start(self, trainer, pl_module) -> None:
        line = lr_schedule.on_train_start(trainer, self.config)
        scheduler = trainer.lr_scheduler_configs[0].scheduler if trainer.lr_scheduler_configs else None
        self._factor = lr_schedule.open_ended_factor(scheduler) if scheduler is not None else None
        if self._factor is None and self.mode != "cosine":
            raise RuntimeError(f"lr_schedule_mode={self.mode}, but the trainer's scheduler has no open-ended factor")
        if self._factor is not None and (self._factor.decay_start_step is not None) != (self.phase == "decaying"):
            raise RuntimeError(f"the scheduler's decay state (start {self._factor.decay_start_step}) and the stop-rule "
                               f"phase ({self.phase}) in the checkpoint disagree")
        self._warn_if_raised_ceiling_is_unreachable(trainer)
        self._check_warmup_ends_before_decay(trainer)
        self._check_switch_ramp_ends_with_decay(trainer)
        if line:
            print(line)
        if trainer.is_global_zero:
            (self.output_dir / STOP_RECORD_NAME).unlink(missing_ok=True)
        print(f"Convergence stopping: {self.describe()}")

    def _warn_if_raised_ceiling_is_unreachable(self, trainer) -> None:
        """A decay that began at the old epoch ceiling ends the run at its own end; a ceiling raised on resume cannot
        extend it, so say so instead of stopping at the old ceiling without a word."""
        factor = self._factor
        if self.phase != "decaying" or factor is None or factor.decay_reason != "max_epochs":
            return
        batches = trainer.num_training_batches
        if not isinstance(batches, int) or batches < 1 or factor.decay_end_step >= int(trainer.max_epochs) * batches:
            return
        end_epoch = factor.decay_end_step / batches
        print(f"WARNING: the LR decay that began at the earlier epoch ceiling (step {factor.decay_start_step}) ends at "
              f"step {factor.decay_end_step} (epoch {end_epoch:g}) and stops the run there; the requested ceiling of "
              f"{int(trainer.max_epochs)} epochs will not be reached. To train longer, start a new run (or a "
              "convergence-governed decay); this resume ends the run at the decay end")

    def _earliest_decay_start(self, trainer) -> tuple:
        """(epoch, step) at which the decay can begin first: the epoch ceiling or the earliest possible convergence."""
        completed = int(trainer.current_epoch)
        earliest = max(completed + 1, int(trainer.max_epochs) - self.config.lr_decay_epochs)      # the epoch ceiling
        if self.metrics:
            missing = max(0, self.settings["patience_windows"] - self.stale_windows - 1)
            earliest = min(earliest, self._next_evaluation(completed) + missing * self.settings["window_epochs"])
        return earliest, int(trainer.global_step) + (earliest - completed) * trainer.num_training_batches

    def _check_warmup_ends_before_decay(self, trainer) -> None:
        """Refuse a fit whose decay could begin inside the warmup: the warmup factor wins there, so the decay would end
        (and stop the run) without annealing the LR."""
        if self.mode != "stable_decay" or self.phase != "watching":
            return
        earliest, step = self._earliest_decay_start(trainer)
        batches = trainer.num_training_batches
        if step < self._factor.warmup_steps:
            raise RuntimeError(
                f"the LR decay can begin at step {step} (end of epoch {earliest}, {batches} batches per epoch), before "
                f"the warmup of lr_warmup_steps={self._factor.warmup_steps} ends; the decay would end without reaching its "
                "floor. Shorten lr_warmup_steps, or let the decay begin later (a higher epoch ceiling, fewer "
                "lr_decay_epochs, a higher convergence_stopping.min_epochs)")

    def _check_switch_ramp_ends_with_decay(self, trainer) -> None:
        """Refuse a fit whose switch ramp could still be running when the decay ends: the ramp blends the LR towards
        the schedule's target, so a stop at the end of a shorter decay would find the LR above its floor."""
        factor = self._factor
        if self.mode != "stable_decay" or self.phase != "watching" or factor.switch_step is None:
            return
        ramp_end = factor.switch_step + factor.switch_ramp_steps
        earliest, start = self._earliest_decay_start(trainer)
        batches = trainer.num_training_batches
        decay_end = start + self.config.lr_decay_epochs * batches
        if factor.switch_ramp_steps > 0 and ramp_end > decay_end:
            raise RuntimeError(
                f"the switch ramp (lr_switch_ramp_steps={factor.switch_ramp_steps}, from step {factor.switch_step} to "
                f"step {ramp_end}) would still be running when the earliest possible decay ends at step {decay_end} "
                f"(decay from the end of epoch {earliest}, lr_decay_epochs={self.config.lr_decay_epochs}, {batches} "
                "batches per epoch); the run would stop with the LR above its floor. Shorten lr_switch_ramp_steps, or "
                "let the decay begin later or run longer (a higher epoch ceiling, more lr_decay_epochs, a higher "
                "convergence_stopping.min_epochs)")

    def describe(self) -> str:
        if self.settings is None:
            return f"no metric rule, lr_schedule_mode={self.mode} (decay at the epoch ceiling only)"
        rule = ", ".join(f"{m['name']} ({m['mode']}, min_delta {m['min_delta']})" for m in self.metrics)
        return (f"window {self.settings['window_epochs']} epochs, from epoch {self.settings['min_epochs']}, patience "
                f"{self.settings['patience_windows']} window(s), lr_schedule_mode={self.mode}; watching {rule}")

    # -- per epoch ---------------------------------------------------------------------------------------------

    def _collect(self, trainer) -> dict:
        flat = {}
        if self._domain_callback is not None:
            results = self._domain_callback.last_results
            if results is self._seen_results:
                raise RuntimeError("the domain metrics were not recomputed by this epoch's validation (no validation "
                                   "ran, or no masked atom was seen)")
            self._seen_results = results
            from core.metrics.domain_mlm_metrics import flatten_scalar_metrics

            flat = flatten_scalar_metrics(results, "val")
        values = {}
        for item in self.metrics:
            name = item["name"]
            raw = flat.get(name) if "/" in name else trainer.callback_metrics.get(name)
            if raw is None:
                known = sorted(flat) if "/" in name else sorted(trainer.callback_metrics)
                raise RuntimeError(f"watched metric {name!r} is not available at the end of epoch "
                                   f"{trainer.current_epoch + 1}; available: {known[:25]}")
            value = float(raw)
            if not math.isfinite(value):
                raise RuntimeError(f"watched metric {name!r} is {value} at epoch {trainer.current_epoch + 1}")
            values[name] = value
        return values

    def _evaluate(self, completed: int) -> Optional[dict]:
        window = self.settings["window_epochs"]
        if completed < self.settings["min_epochs"] or completed % window or len(self.epochs) < 2 * window:
            return None
        report, improved = {}, False
        for item in self.metrics:
            series = self.history[item["name"]]
            new, old = sum(series[-window:]) / window, sum(series[-2 * window:-window]) / window
            delta = (new - old) if item["mode"] == "max" else (old - new)
            better = delta > item["min_delta"]
            improved = improved or better
            report[item["name"]] = {"previous_window": old, "last_window": new, "improvement": delta,
                                    "min_delta": item["min_delta"], "improved": better}
        self.stale_windows = 0 if improved else self.stale_windows + 1
        return {"epoch": completed, "improved": improved, "stale_windows": self.stale_windows,
                "converged": self.stale_windows >= self.settings["patience_windows"], "metrics": report}

    def _log(self, trainer, values: dict, decision: Optional[dict]) -> None:
        if not trainer.is_global_zero:
            return
        row = {f"watch/{name}": value for name, value in values.items()}
        row["watch/stale_windows"] = float(self.stale_windows)
        if decision is not None:
            for name, entry in decision["metrics"].items():
                row[f"watch_window_mean/{name}"] = entry["last_window"]
                row[f"watch_improvement/{name}"] = entry["improvement"]
            row["watch/improved_any"] = float(decision["improved"])
        for logger in trainer.loggers:
            logger.log_metrics(row, step=int(trainer.global_step))
            logger.save()

    def _next_evaluation(self, completed: int) -> int:
        window, first = self.settings["window_epochs"], self.settings["min_epochs"]
        epoch = completed + 1
        start = self.epochs[0] if self.epochs else epoch
        while epoch % window or epoch < first or epoch - start + 1 < 2 * window:
            epoch += 1
        return epoch

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        completed = int(trainer.current_epoch) + 1
        step = int(trainer.global_step)
        if self.metrics:
            values = self._collect(trainer)
            if self.epochs and completed != self.epochs[-1] + 1:
                raise RuntimeError(f"epoch {completed} follows recorded epoch {self.epochs[-1]}; the metric history "
                                   "must hold every epoch")
            self.epochs.append(completed)
            for name, value in values.items():
                self.history[name].append(value)
            decision = self._evaluate(completed) if self.phase == "watching" else None
            self.last_decision = decision or self.last_decision
            self._log(trainer, values, decision)
            self._print_epoch(completed, values, decision)
            if decision is not None and decision["converged"]:
                self._converged(trainer, completed, step)
        if self.phase == "watching" and self._factor is not None and self.mode == "stable_decay":
            ceiling = int(trainer.max_epochs)
            if completed + self.config.lr_decay_epochs >= ceiling:
                if completed + self.config.lr_decay_epochs > ceiling:
                    print(f"WARNING: the decay of {self.config.lr_decay_epochs} epochs starts at epoch {completed} "
                          f"and is cut at the ceiling of {ceiling} epochs")
                self._begin_decay(trainer, step, "max_epochs")
        if self.phase == "decaying" and step >= self._factor.decay_end_step:
            self._stop(trainer, completed, "convergence" if self._factor.decay_reason == "convergence"
                       else "max_epochs")

    def _print_epoch(self, completed: int, values: dict, decision: Optional[dict]) -> None:
        text = ", ".join(f"{name}={value:.5f}" for name, value in values.items())
        if self.phase != "watching":
            print(f"Convergence check, epoch {completed}: {text}; LR decay running, no further evaluation")
            return
        if decision is None:
            print(f"Convergence check, epoch {completed}: {text}; keeps running, next evaluation at epoch "
                  f"{self._next_evaluation(completed)}")
            return
        parts = "; ".join(f"{name}: {e['previous_window']:.5f} -> {e['last_window']:.5f} (improvement "
                          f"{e['improvement']:+.5f}, needs > {e['min_delta']}, {'IMPROVED' if e['improved'] else 'no'})"
                          for name, e in decision["metrics"].items())
        verdict = ("CONVERGED" if decision["converged"] else
                   "keeps running" if decision["improved"] else
                   f"no metric improved ({decision['stale_windows']} of {self.settings['patience_windows']} windows)")
        print(f"Convergence check, epoch {completed}: window evaluation: {parts}; {verdict}")

    def _converged(self, trainer, completed: int, step: int) -> None:
        if self.mode == "stable_decay":
            self._begin_decay(trainer, step, "convergence")
        else:
            self._stop(trainer, completed, "convergence")

    def _begin_decay(self, trainer, step: int, reason: str) -> None:
        batches = trainer.num_training_batches
        if not isinstance(batches, int) or batches < 1:
            raise RuntimeError(f"cannot size the decay: the trainer reports {batches!r} batches per epoch")
        steps = self.config.lr_decay_epochs * batches
        self._factor.begin_decay(step, steps, reason)
        self.phase = "decaying"
        print(f"LR decay begins at step {step} ({reason}): cosine from {self._factor.stable_fraction} x peak to "
              f"{self._factor.floor_fraction} x peak over {self.config.lr_decay_epochs} epochs ({steps} steps)")

    def _stop(self, trainer, completed: int, reason: str) -> None:
        self.phase, self.stop_reason, self._stopped_epochs = "stopped", reason, completed
        trainer.should_stop = True
        name = epoch_milestone_name(completed)
        final = self.output_dir / name
        if trainer.is_global_zero:
            self._write_record(trainer, completed, reason)      # first: a kill during the checkpoint keeps the record
        if trainer.is_global_zero and not final.exists():
            partial = self.output_dir / f".{name}.partial"
            trainer.save_checkpoint(str(partial))
            os.replace(partial, final)
            print(f"Final checkpoint saved: {final}")
        print(f"Run stops after epoch {completed} (step {trainer.global_step}): {reason}")

    def _write_record(self, trainer, completed: int, reason: str) -> None:
        record = {"reason": reason, "completed_epochs": completed, "global_step": int(trainer.global_step),
                  "settings": self.settings, "lr_schedule_mode": self.mode, "last_decision": self.last_decision,
                  "decay": None if self._factor is None or self._factor.decay_start_step is None else {
                      "reason": self._factor.decay_reason, "start_step": self._factor.decay_start_step,
                      "end_step": self._factor.decay_end_step}}
        print(f"Stop record: {write_stop_record(self.output_dir, record)} ({reason})")

    def on_train_end(self, trainer, pl_module) -> None:
        if not trainer.is_global_zero or self._stopped_epochs is not None:      # a self-stop wrote its record in _stop
            return
        completed = int(trainer.current_epoch)
        if completed >= int(trainer.max_epochs):
            self._write_record(trainer, completed, "max_epochs")
