"""Learning-rate schedules that need no known end of training.

``cosine`` (the default) is the schedule of ``core.pretraining_model`` (warmup, then cosine to 0.1x over a planned
length). The two modes here do not depend on a planned length:

* ``constant``: linear warmup over ``lr_warmup_steps``, then a constant factor ``lr_stable_fraction`` of the peak LR.
* ``stable_decay``: the same warmup and plateau; a decay phase is started later, at a step chosen during the run
  (``begin_decay``: by ``core.convergence_stopping`` when the watched metrics stop improving, or when the epoch
  ceiling is near), and anneals the factor by a cosine from the plateau to ``lr_decay_floor_fraction`` over
  ``lr_decay_epochs`` epochs.

Every factor is a function of the optimizer step. ``OpenEndedLRFactor`` is a callable object: ``LambdaLR`` stores the
``__dict__`` of such an object in the checkpoint, so the decay start, the ramp and every other state below return
with the scheduler when a checkpoint is resumed.

Continuing a checkpoint that was written with the cosine schedule changes the LR at the resume step (the cosine
ended near its floor). That jump is a choice: ``lr_switch_from_cosine`` accepts it, ``lr_switch_ramp_steps`` spreads
it over a number of steps, and the LR before and after is printed when the fit starts.
"""

from __future__ import annotations

import math
from typing import Optional

LR_SCHEDULE_MODES = ("cosine", "constant", "stable_decay")
OPEN_ENDED_MODES = ("constant", "stable_decay")


def open_ended(config) -> bool:
    return getattr(config, "lr_schedule_mode", "cosine") in OPEN_ENDED_MODES


def validate_lr_schedule_fields(config) -> None:
    """Check the open-ended schedule fields in place; the default (cosine) accepts only default values."""
    mode = getattr(config, "lr_schedule_mode", "cosine")
    if mode not in LR_SCHEDULE_MODES:
        raise ValueError(f"lr_schedule_mode must be one of {LR_SCHEDULE_MODES}, got {mode!r}")
    warmup = getattr(config, "lr_warmup_steps", None)
    stable = getattr(config, "lr_stable_fraction", 1.0)
    floor = getattr(config, "lr_decay_floor_fraction", 0.1)
    decay_epochs = getattr(config, "lr_decay_epochs", None)
    switch = getattr(config, "lr_switch_from_cosine", False)
    ramp = getattr(config, "lr_switch_ramp_steps", 0)
    if type(switch) is not bool:
        raise TypeError(f"lr_switch_from_cosine must be a boolean, got {switch!r}")
    if type(ramp) is not int or ramp < 0:
        raise ValueError(f"lr_switch_ramp_steps must be a non-negative integer, got {ramp!r}")
    if mode == "cosine":
        stray = {"lr_warmup_steps": warmup is not None, "lr_decay_epochs": decay_epochs is not None,
                 "lr_stable_fraction": stable != 1.0, "lr_decay_floor_fraction": floor != 0.1,
                 "lr_switch_from_cosine": switch, "lr_switch_ramp_steps": ramp != 0}
        set_fields = sorted(name for name, is_set in stray.items() if is_set)
        if set_fields:
            raise ValueError(f"{', '.join(set_fields)} only apply to lr_schedule_mode constant or stable_decay; "
                             "the cosine schedule ignores them")
        return
    if getattr(config, "lr_schedule_interval", "epoch") != "step":
        raise ValueError(f"lr_schedule_mode={mode} needs lr_schedule_interval: step")
    if type(warmup) is not int or warmup < 0:
        raise ValueError(f"lr_schedule_mode={mode} needs lr_warmup_steps (a non-negative integer; the schedule has "
                         f"no planned length, so a warmup fraction is undefined), got {warmup!r}")
    if isinstance(stable, bool) or not isinstance(stable, (int, float)) or not 0.0 < stable <= 1.0:
        raise ValueError(f"lr_stable_fraction must be a number in (0, 1], got {stable!r}")
    config.lr_stable_fraction = float(stable)
    if mode == "stable_decay":
        if type(decay_epochs) is not int or decay_epochs < 1:
            raise ValueError(f"lr_schedule_mode=stable_decay needs lr_decay_epochs, a positive integer, "
                             f"got {decay_epochs!r}")
        if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not 0.0 <= floor <= stable:
            raise ValueError(f"lr_decay_floor_fraction must be a number in [0, lr_stable_fraction={stable}], "
                             f"got {floor!r}")
        config.lr_decay_floor_fraction = float(floor)
    else:
        if decay_epochs is not None or floor != 0.1:
            raise ValueError("lr_decay_epochs and lr_decay_floor_fraction only apply to lr_schedule_mode=stable_decay")


class OpenEndedLRFactor:
    """LR factor of an optimizer step for ``constant`` and ``stable_decay`` (see the module text).

    The settings are slots and the run state is ``__dict__``: ``LambdaLR`` saves and restores ``__dict__`` only, so a
    resumed run takes its settings from the new config and its state from the checkpoint; ``settings_at_creation``
    (state) is compared with the new settings when a fit starts.
    """

    __slots__ = ("mode", "warmup_steps", "stable_fraction", "floor_fraction", "decay_epochs", "switch_ramp_steps",
                 "__dict__")

    def __init__(self, mode: str, warmup_steps: int, stable_fraction: float, floor_fraction: float,
                 decay_epochs: Optional[int], switch_ramp_steps: int = 0):
        if mode not in OPEN_ENDED_MODES:
            raise ValueError(f"mode must be one of {OPEN_ENDED_MODES}, got {mode!r}")
        self.mode = mode
        self.warmup_steps = int(warmup_steps)
        self.stable_fraction = float(stable_fraction)
        self.floor_fraction = float(floor_fraction)
        self.decay_epochs = decay_epochs
        self.switch_ramp_steps = int(switch_ramp_steps)
        # state below is stored with the scheduler
        self.started = False                  # a step of this schedule ran before (False: fresh object)
        self.decay_start_step: Optional[int] = None
        self.decay_steps: Optional[int] = None
        self.decay_reason: Optional[str] = None
        self.switch_step: Optional[int] = None
        self.switch_from_factor: Optional[float] = None
        self.settings_at_creation = self.settings()

    def settings(self) -> dict:
        return {name: getattr(self, name) for name in self.__slots__ if name != "__dict__"}

    def target(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.stable_fraction * float(step + 1) / float(self.warmup_steps)
        if self.decay_start_step is None or step < self.decay_start_step:
            return self.stable_fraction
        progress = min(1.0, (step - self.decay_start_step + 1) / float(self.decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.floor_fraction + (self.stable_fraction - self.floor_fraction) * cosine

    def __call__(self, step: int) -> float:
        factor = self.target(step)
        if self.switch_step is not None and self.switch_ramp_steps > 0 and step < self.switch_step + self.switch_ramp_steps:
            share = max(0.0, (step - self.switch_step) / float(self.switch_ramp_steps))
            factor = self.switch_from_factor + (factor - self.switch_from_factor) * share
        return factor

    def begin_decay(self, step: int, steps: int, reason: str) -> None:
        if self.mode != "stable_decay":
            raise RuntimeError(f"lr_schedule_mode={self.mode} has no decay phase")
        if self.decay_start_step is not None:
            raise RuntimeError(f"the decay already began at step {self.decay_start_step} ({self.decay_reason})")
        if type(steps) is not int or steps < 1:
            raise ValueError(f"the decay needs a positive number of steps, got {steps!r}")
        self.decay_start_step, self.decay_steps, self.decay_reason = int(step), steps, reason

    @property
    def decay_end_step(self) -> Optional[int]:
        return None if self.decay_start_step is None else self.decay_start_step + self.decay_steps


def build_open_ended_factor(config) -> OpenEndedLRFactor:
    return OpenEndedLRFactor(config.lr_schedule_mode, config.lr_warmup_steps, config.lr_stable_fraction,
                             config.lr_decay_floor_fraction, config.lr_decay_epochs, config.lr_switch_ramp_steps)


def open_ended_factor(scheduler) -> Optional[OpenEndedLRFactor]:
    """The open-ended factor of a ``LambdaLR`` (None for the cosine schedule)."""
    lambdas = getattr(scheduler, "lr_lambdas", None) or []
    found = [fn for fn in lambdas if isinstance(fn, OpenEndedLRFactor)]
    return found[0] if found else None


def on_train_start(trainer, config) -> Optional[str]:
    """Settle the schedule state at the start of a fit; returns a line to print, or None for the cosine schedule.

    A fresh object restored from a cosine checkpoint has ``started == False`` at a step above zero: the schedule is
    being switched. That needs ``lr_switch_from_cosine`` (the resume gate asks for it as well); the ramp starts at
    the checkpoint's own LR, so nothing jumps unless the config says so.
    """
    entry = trainer.lr_scheduler_configs[0] if getattr(trainer, "lr_scheduler_configs", None) else None
    factor = None if entry is None else open_ended_factor(entry.scheduler)
    if factor is None:
        return None
    step = int(trainer.global_step)
    scheduler = entry.scheduler
    base = float(scheduler.base_lrs[0])
    if factor.settings_at_creation != factor.settings():
        raise RuntimeError(
            f"the schedule settings changed since the checkpoint was written: {factor.settings_at_creation} -> "
            f"{factor.settings()}; the restored decay and ramp state belongs to the recorded settings. Use the settings "
            "of the checkpoint, or start a new run")
    if factor.started:
        factor.started = True
        return (f"LR schedule {factor.mode}: resumed at step {step}, factor {factor(step):.6g} "
                f"(decay start {factor.decay_start_step})")
    factor.started = True
    if step == 0:
        if getattr(config, "lr_switch_from_cosine", False):
            raise RuntimeError("lr_switch_from_cosine=true, but the fit begins at the first optimizer step: there is no cosine "
                               "checkpoint to switch from; remove it or pass the checkpoint")
        return f"LR schedule {factor.mode}: new run, warmup {factor.warmup_steps} steps"
    if not getattr(config, "lr_switch_from_cosine", False):
        raise RuntimeError(
            f"the checkpoint at step {step} was written with another LR schedule (cosine); continuing it in "
            f"lr_schedule_mode={factor.mode} changes the LR at the resume step. Set lr_switch_from_cosine: true "
            "(and optionally lr_switch_ramp_steps) to accept the change deliberately")
    stored = float(scheduler.get_last_lr()[0])
    factor.switch_step, factor.switch_from_factor = step, stored / base
    after = base * factor.target(step + 1)
    return (f"LR schedule switched from cosine to {factor.mode} at step {step}: stored LR {stored:.6g}, the "
            f"{factor.mode} level is {after:.6g} (x{after / stored:.3g}); "
            + (f"ramped linearly over {factor.switch_ramp_steps} steps" if factor.switch_ramp_steps
               else "the LR changes at once from the second update after the resume"))
