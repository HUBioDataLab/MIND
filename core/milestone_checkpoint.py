"""Checkpoints at requested completed epochs and optimizer steps, next to best and last.

Names are deterministic: ``epoch-NNN.ckpt`` holds the state after NNN completed epochs
(Lightning's zero-based ``current_epoch`` plus one) and ``step-NNNNNNNN.ckpt`` the state
after NNNNNNNN optimizer steps. A file is written under a temporary name and renamed when
complete, and an existing milestone file is never overwritten. This callback is not a
``ModelCheckpoint``, so it adds no ``ModelCheckpoint`` entry to the callback states that
readers of the best-checkpoint fields inspect.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Iterable, Optional

from pytorch_lightning.callbacks import Callback


def epoch_milestone_name(completed_epochs: int) -> str:
    return f"epoch-{completed_epochs:03d}.ckpt"


def step_milestone_name(global_step: int) -> str:
    return f"step-{global_step:08d}.ckpt"


def _positive_ints(values: Optional[Iterable[int]], name: str) -> frozenset:
    values = list(values or ())
    for value in values:
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must hold positive integers, got {value!r}")
    return frozenset(values)


class MilestoneCheckpoint(Callback):
    """Save the union of every-k, listed completed-epoch and listed global-step milestones."""

    def __init__(
        self,
        dirpath,
        *,
        every_n_epochs: int = 0,
        epochs: Optional[Iterable[int]] = None,
        steps: Optional[Iterable[int]] = None,
    ):
        super().__init__()
        if type(every_n_epochs) is not int or every_n_epochs < 0:
            raise ValueError(f"every_n_epochs must be a non-negative integer, got {every_n_epochs!r}")
        self.dirpath = Path(dirpath)
        self.every_n_epochs = every_n_epochs
        self.epochs = _positive_ints(epochs, "epochs")
        self.steps = _positive_ints(steps, "steps")
        self.saved: list[str] = []
        self._saved_steps: set[int] = set()

    @classmethod
    def from_config(cls, config, dirpath) -> Optional["MilestoneCheckpoint"]:
        """The callback a config asks for, or None when it requests no milestone."""
        every = getattr(config, "checkpoint_every_n_epochs", 0) or 0
        epochs = getattr(config, "checkpoint_milestone_epochs", None) or []
        steps = getattr(config, "checkpoint_milestone_steps", None) or []
        if not (every or epochs or steps):
            return None
        return cls(dirpath, every_n_epochs=every, epochs=epochs, steps=steps)

    def is_epoch_milestone(self, completed_epochs: int) -> bool:
        if completed_epochs in self.epochs:
            return True
        return self.every_n_epochs > 0 and completed_epochs % self.every_n_epochs == 0

    def describe(self) -> str:
        return (
            f"every_n_epochs={self.every_n_epochs}, epochs={sorted(self.epochs)}, "
            f"steps={sorted(self.steps)}, dir={self.dirpath}"
        )

    def _save(self, trainer, name: str) -> None:
        final = self.dirpath / name
        if final.exists():
            warnings.warn(
                f"milestone checkpoint {final} already exists and is kept unchanged "
                "(a resumed run reached the same milestone again)",
                stacklevel=2,
            )
            return
        partial = self.dirpath / f".{name}.partial"
        trainer.save_checkpoint(str(partial))
        if trainer.is_global_zero:
            os.replace(partial, final)
            print(f"Milestone checkpoint saved: {final} (epoch={trainer.current_epoch}, "
                  f"global_step={trainer.global_step})")
        self.saved.append(name)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        step = int(trainer.global_step)
        if step in self.steps and step not in self._saved_steps:
            self._saved_steps.add(step)
            self._save(trainer, step_milestone_name(step))

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        completed = int(trainer.current_epoch) + 1
        if self.is_epoch_milestone(completed):
            self._save(trainer, epoch_milestone_name(completed))
