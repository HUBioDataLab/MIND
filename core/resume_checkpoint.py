"""Epoch-boundary resume checkpoints and the checks a full-state resume must pass.

``ResumeCheckpoint`` writes ``resume-epoch-NNN.ckpt`` after every ``every_n_epochs`` completed epochs (written to a
temporary name and renamed, then a ``resume-epoch-NNN.ready.json`` marker with its size and sha256), keeps the newest
``keep`` of them and never touches milestone checkpoints. Its callback state stores the Python, NumPy, torch and CUDA
random states in every checkpoint the trainer writes; a fit resumed from an epoch-boundary checkpoint restores them at
the start of its first epoch, so data order and random draws continue as in an uninterrupted run.

Lightning saves ``last.ckpt`` and the monitored best checkpoint on validation, which runs twice per epoch; such a
checkpoint can be mid-epoch. Resuming mid-epoch restarts the train loader from the first batch of the sampler's plan
of an earlier epoch (the epoch is set in ``on_train_epoch_start``, which a mid-epoch restart skips), so only checkpoints
written in ``on_train_epoch_end`` are accepted for resume (``epoch_boundary``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from pytorch_lightning.callbacks import Callback

RESUME_PREFIX = "resume-epoch-"
STATE_KEY = "ResumeCheckpoint"
# Config fields that change no model, data or optimisation semantics (logging, workers, checkpoint cadence).
OPERATIONAL_FIELDS = frozenset({
    "seed", "lr", "max_epochs", "checkpoint_every_n_epochs", "checkpoint_milestone_epochs",
    "checkpoint_milestone_steps", "use_wandb", "wandb_project_name", "wandb_run_name", "num_workers", "devices",
    "strategy", "log_every_n_steps", "log_batch_statistics", "batch_stats_log_frequency", "is_node_task",
})
ARCHITECTURE_FIELDS = ("graph_dim", "hidden_dims", "num_heads", "mlp_hidden_size", "layer_types", "num_mlp_layers",
                       "mlp_type", "norm_type", "use_mlps", "pre_or_post", "apply_attention_on",
                       "use_equivariant_features")
# Config fields that change what the model sees as input or what the objective draws; a change between the saved and the
# requested config would continue the same weights on another task, so it refuses the resume (the generic config
# difference is soft). Values are compared after normalisation: an absent key and an explicit "off" are equal.
HARD_CONFIG_FIELDS = ("coconut_masked_geometry_hiding", "protein_block_mlm_ratio_range")
# Top-level checkpoint key holding the corpus identity of the run that wrote it (see ``corpus_resume_problems``).
CORPUS_IDENTITY_KEY = "corpus_identity"
SOFT_CHECKS = ("seed", "schedule_length", "config")
# Open-ended LR schedule settings (core/lr_schedule.py): the decay and ramp state restored with the scheduler belongs
# to them, so they cannot change between a checkpoint and its resume (lr_switch_from_cosine is the way in, not state).
SCHEDULE_SETTING_FIELDS = ("lr_schedule_mode", "lr_warmup_steps", "lr_stable_fraction", "lr_decay_epochs",
                           "lr_decay_floor_fraction", "lr_switch_ramp_steps")
REQUIRED_KEYS = ("state_dict", "optimizer_states", "lr_schedulers", "loops", "hyper_parameters", "epoch",
                 "global_step")


def resume_name(completed_epochs: int) -> str:
    return f"{RESUME_PREFIX}{completed_epochs:03d}.ckpt"


def ready_name(completed_epochs: int) -> str:
    return f"{RESUME_PREFIX}{completed_epochs:03d}.ready.json"


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, record: dict) -> None:
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with open(partial, "w") as handle:
        handle.write(json.dumps(record, indent=1, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def capture_rng_state() -> dict:
    numpy_state = np.random.get_state()
    state = {"python": random.getstate(), "torch": torch.get_rng_state(),
             "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]]}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict) -> list:
    """Restore the saved generators; returns the names restored."""
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    kind, keys, *rest = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), *rest))
    restored = ["python", "torch", "numpy"]
    cuda = state.get("cuda")
    if cuda is not None and torch.cuda.is_available() and len(cuda) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(cuda)
        restored.append("cuda")
    return restored


class ResumeCheckpoint(Callback):
    """Epoch-boundary resume checkpoints (every ``every_n_epochs``; 0 = none) and the random state of every checkpoint."""

    def __init__(self, dirpath, *, every_n_epochs: int = 0, keep: int = 2):
        super().__init__()
        if type(every_n_epochs) is not int or every_n_epochs < 0:
            raise ValueError(f"every_n_epochs must be a non-negative integer, got {every_n_epochs!r}")
        if type(keep) is not int or keep < 1:
            raise ValueError(f"keep must be a positive integer, got {keep!r}")
        self.dirpath = Path(dirpath)
        self.every_n_epochs, self.keep = every_n_epochs, keep
        self.saved: list[str] = []
        self.restored: Optional[list] = None
        self._trainer = None
        self._pending: Optional[dict] = None

    @property
    def state_key(self) -> str:
        return STATE_KEY

    def describe(self) -> str:
        return f"every_n_epochs={self.every_n_epochs}, keep={self.keep}, dir={self.dirpath}"

    def setup(self, trainer, pl_module, stage: str) -> None:
        self._trainer = trainer

    def state_dict(self) -> dict:
        step = int(self._trainer.global_step) if self._trainer is not None else None
        return {"global_step": step, "rng": capture_rng_state()}

    def load_state_dict(self, state_dict: dict) -> None:
        self._pending = state_dict

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        pending, self._pending = self._pending, None
        if pending is None or "rng" not in pending:
            return
        if pending.get("global_step") != int(trainer.global_step):
            warnings.warn(f"random state of the checkpoint (global_step {pending.get('global_step')}) not restored: "
                          f"the fit starts at global_step {trainer.global_step} (a mid-epoch checkpoint)",
                          stacklevel=2)
            return
        self.restored = restore_rng_state(pending["rng"])
        print(f"Random state restored at global_step {trainer.global_step}: {', '.join(self.restored)}")

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        completed = int(trainer.current_epoch) + 1
        if not self.every_n_epochs or completed % self.every_n_epochs or completed >= trainer.max_epochs:
            return
        name = resume_name(completed)
        partial = self.dirpath / f".{name}.partial"
        trainer.save_checkpoint(str(partial))
        if not trainer.is_global_zero:
            return
        final = self.dirpath / name
        os.replace(partial, final)
        _write_json_atomic(self.dirpath / ready_name(completed), {
            "checkpoint": name, "completed_epochs": completed, "global_step": int(trainer.global_step),
            "bytes": final.stat().st_size, "sha256": sha256_file(final)})
        self.saved.append(name)
        print(f"Resume checkpoint saved: {final} (completed epochs {completed}, global_step {trainer.global_step})")
        self._prune()

    def _prune(self) -> None:
        """Delete ready pairs older than the newest ``keep`` intact ones; a pair whose file no longer matches its
        marker (size or sha256) does not count, so a damaged newest file never costs the last intact older one."""
        ready = sorted(ready_resume_checkpoints(self.dirpath), key=lambda item: item["completed_epochs"],
                       reverse=True)
        intact = 0
        for item in ready:
            if intact < self.keep:
                intact += resume_pair_intact(item)
                continue
            (self.dirpath / ready_name(item["completed_epochs"])).unlink()
            (self.dirpath / item["checkpoint"]).unlink(missing_ok=True)


def resume_pair_intact(item: dict) -> bool:
    """The checkpoint file of a ready marker has the recorded size and sha256."""
    path = Path(item["path"])
    return (path.is_file() and path.stat().st_size == item.get("bytes")
            and sha256_file(path) == item.get("sha256"))


def ready_resume_checkpoints(directory) -> list[dict]:
    """Ready markers (with ``path``) of resume checkpoints whose file exists, any order."""
    found = []
    for marker in Path(directory).glob(f"{RESUME_PREFIX}*.ready.json"):
        record = json.loads(marker.read_text())
        path = Path(directory) / record["checkpoint"]
        if path.is_file():
            found.append({**record, "path": str(path)})
    return found


def boundary_candidates(directory) -> list[dict]:
    """Epoch-boundary checkpoints of a training directory, newest first: ready resume checkpoints and milestones.

    A resume checkpoint without its ready marker is not a candidate (it may be incomplete).
    """
    from core.milestone_checkpoint import epoch_milestone_name

    directory = Path(directory)
    found = [{"path": item["path"], "completed_epochs": item["completed_epochs"], "kind": "resume",
              "sha256": item["sha256"]} for item in ready_resume_checkpoints(directory)]
    for path in directory.glob("epoch-*.ckpt"):
        digits = path.stem.split("-", 1)[1]
        if digits.isdigit() and path.name == epoch_milestone_name(int(digits)):
            found.append({"path": str(path), "completed_epochs": int(digits), "kind": "milestone", "sha256": None})
    return sorted(found, key=lambda item: (item["completed_epochs"], item["kind"] == "resume"), reverse=True)


# ---------------------------------------------------------------------------------------------------------------
# Checks of a checkpoint used to continue training
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class ResumeSource:
    path: str
    sha256: str = ""
    completed_epochs: Optional[int] = None
    global_step: Optional[int] = None
    hard: list = field(default_factory=list)
    soft: dict = field(default_factory=dict)
    rng_state: bool = False
    notes: list = field(default_factory=list)

    def record(self) -> dict:
        return {"path": self.path, "sha256": self.sha256, "completed_epochs": self.completed_epochs,
                "global_step": self.global_step, "rng_state": self.rng_state}


def epoch_boundary(checkpoint: dict, batches_per_epoch: int) -> tuple[Optional[int], list]:
    """(completed epochs, problems) of a checkpoint; written in ``on_train_epoch_end`` or after a finished fit."""
    try:
        fit = checkpoint["loops"]["fit_loop"]
        epochs = fit["epoch_progress"]["current"]
        batches = fit["epoch_loop.batch_progress"]["current"]
    except (KeyError, TypeError) as exc:
        return None, [f"no fit-loop progress in the checkpoint ({type(exc).__name__}: {exc})"]
    processed, step = int(epochs["processed"]), int(checkpoint["global_step"])
    problems = []
    if not (epochs["ready"] == epochs["started"] == processed and epochs["completed"] in (processed - 1, processed)):
        problems.append(f"written inside an epoch (epoch progress {dict(epochs)}); only checkpoints written at the "
                        "end of an epoch (epoch-NNN.ckpt, resume-epoch-NNN.ckpt) are exact resume points")
    elif batches["completed"] != batches_per_epoch:
        problems.append(f"the last epoch completed {batches['completed']} of {batches_per_epoch} batches")
    if step != processed * batches_per_epoch:
        problems.append(f"global_step {step} is not {processed} completed epochs x {batches_per_epoch} batches")
    return processed, problems


def _model_layout(config) -> tuple[dict, dict, int]:
    """(state-dict shapes, parameter counts, number of parameter tensors) of the model ``config`` builds."""
    from core.pretraining_model import PretrainingESAModel

    with torch.device("meta"):
        model = PretrainingESAModel(config)
    shapes = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    return shapes, dict(model.parameter_counts()), sum(1 for _ in model.parameters())


def _optimizer_group_keys(config) -> set:
    from core import pretraining_model

    probe = torch.nn.Parameter(torch.zeros(4096))
    optimizer = pretraining_model.bnb.optim.AdamW8bit([probe], lr=config.lr,
                                                     weight_decay=config.optimiser_weight_decay)
    return set(optimizer.state_dict()["param_groups"][0]) - {"params"}


def _next_lr(config, step: int, epochs: int, batches_per_epoch: int) -> float:
    from core.pretraining_model import epoch_lr_factor, step_lr_factor, step_warmup_steps

    fraction = float(config.lr_warmup_fraction)
    if config.lr_schedule_interval == "step":
        total = epochs * batches_per_epoch
        return config.lr * step_lr_factor(step, total, step_warmup_steps(total, fraction))
    return config.lr * epoch_lr_factor(step // batches_per_epoch, epochs, fraction)


def _short(value) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= 60 else text[:57] + "..."


def corpus_identity_record(manifest) -> dict:
    """Identity of the exclusion manifest a run trains on: presence and the sha256 of its bytes (never its path)."""
    return {"manifest_present": manifest is not None,
            "manifest_sha256": getattr(manifest, "sha256", None)}


def _saved_corpus_identity(checkpoint) -> tuple[Optional[dict], list]:
    """``(identity, problems)`` of the corpus a checkpoint was trained on.

    New checkpoints carry ``CORPUS_IDENTITY_KEY``. An older checkpoint carries none: without a manifest path in its
    config it was trained on the unfiltered corpus; with one, the content of the manifest it used was never recorded,
    so its corpus cannot be verified and the resume is refused (start a new run).
    """
    record = checkpoint.get(CORPUS_IDENTITY_KEY)
    if record is not None:
        present = record.get("manifest_present") if isinstance(record, dict) else None
        digest = record.get("manifest_sha256") if isinstance(record, dict) else None
        well_formed = (digest is None if present is False else
                       isinstance(digest, str) and len(digest) == 64 and set(digest) <= set("0123456789abcdef")
                       if present is True else False)
        if not well_formed:
            return None, [f"the corpus identity recorded in the checkpoint is malformed: {record!r}"]
        return record, []
    hparams = checkpoint.get("hyper_parameters") or {}
    config = hparams.get("config", hparams)
    path = ((config.get("multi_domain") if isinstance(config, dict) else None) or {}).get("corpus_exclusions")
    if path is None:
        return corpus_identity_record(None), []
    return None, [f"the checkpoint was written before the corpus manifest digest was recorded and names the manifest "
                  f"{path!r}; the corpus it was trained on cannot be verified, so it cannot be continued (start a new "
                  "run; the corpus_exclusions.json of the original run directory records that run's digest)"]


def corpus_resume_problems(checkpoint, expected_multi_domain) -> list:
    """Why the corpus of the run that would continue differs from the checkpoint's corpus (empty: the same).

    Compared are the presence of an exclusion manifest and the sha256 of its content: a clean run and a current run, or
    two different manifests, never continue each other. The manifest path is no identity: the same content at another
    path is the same corpus.
    """
    from data_loading.corpus_exclusions import corpus_exclusions_from_config_value

    saved, problems = _saved_corpus_identity(checkpoint)
    try:
        current = corpus_identity_record(corpus_exclusions_from_config_value(
            (expected_multi_domain or {}).get("corpus_exclusions")))
    except Exception as exc:  # noqa: BLE001 - an unreadable manifest refuses the resume
        problems.append(f"the corpus exclusion manifest of the requested config cannot be used: "
                        f"{type(exc).__name__}: {exc}")
        return problems
    if saved is None:
        return problems
    if saved["manifest_present"] != current["manifest_present"]:
        names = {True: "with an exclusion manifest (clean corpus)", False: "without an exclusion manifest"}
        problems.append(f"the checkpoint was trained {names[saved['manifest_present']]}, the requested run uses it "
                        f"{names[current['manifest_present']]}; the training corpus cannot change in the middle of a run")
    elif saved["manifest_sha256"] != current["manifest_sha256"]:
        problems.append(f"the checkpoint was trained with the exclusion manifest of sha256 {saved['manifest_sha256']}, "
                        f"the requested run uses sha256 {current['manifest_sha256']}; the training corpus cannot "
                        "change in the middle of a run")
    return problems


def hard_config_problems(found, expected) -> list:
    """The ``HARD_CONFIG_FIELDS`` that differ between two normalised configs."""
    changed = [f"{name} {_short(getattr(found, name, None))} (selected config {_short(getattr(expected, name, None))})"
               for name in HARD_CONFIG_FIELDS if getattr(found, name, None) != getattr(expected, name, None)]
    return (["the model input or objective differs and cannot be changed in the middle of a run: " + "; ".join(changed)]
            if changed else [])


def peak_lr_problems(base_lrs, requested_lr) -> list:
    """Why the requested peak LR cannot continue the checkpoint's (empty: it can, or the checkpoint records none).

    ``base_lrs``: the ``base_lrs`` of the checkpoint's scheduler state (None when absent). The scheduler restores its
    own peak LR, so a different request would be ignored without a trace; both entries (plain resume and scaling
    inspection) refuse it.
    """
    if not base_lrs:
        return []
    recorded = [float(value) for value in base_lrs]
    if all(math.isclose(value, requested_lr, rel_tol=1e-9) for value in recorded):
        return []
    return [f"the checkpoint's peak LR is {recorded[0]:.10g} and is restored with its scheduler, the requested peak LR "
            f"is {float(requested_lr):.10g}; give LR={recorded[0]:.10g} (--lr {recorded[0]:.10g})"]


def seed_and_length_problems(recorded: dict, found, expected) -> list:
    """The seed and the epoch count that differ from the checkpoint's (empty: the same run goes on).

    ``recorded``: the raw config of the checkpoint; a value it does not hold is not compared. The epoch count is the
    length of the cosine schedule; with an open-ended schedule it is only a ceiling and may change.
    """
    problems = []
    if "seed" in recorded and recorded["seed"] != expected.seed:
        problems.append(f"the checkpoint was trained with seed {recorded['seed']}, the requested seed is {expected.seed} "
                        "(the data order would change)")
    if ("max_epochs" in recorded and recorded["max_epochs"] != expected.max_epochs
            and found.lr_schedule_mode == expected.lr_schedule_mode == "cosine"):
        problems.append(f"the checkpoint's schedule spans {recorded['max_epochs']} epochs, the requested max_epochs is "
                        f"{expected.max_epochs} (the cosine LR would be rebuilt for the new length)")
    return problems


def schedule_and_stop_rule_problems(found, expected) -> list:
    """Why the stop rule or the LR schedule of two normalised configs cannot continue each other (empty: they can).

    Compared are configs, not callback state: a request without a stop rule installs no callback, so the callback's own
    check never runs, and the scheduler state would load into another schedule function without an error. A switch from
    the cosine schedule to an open-ended one must be explicit.
    """
    problems = []
    if found.lr_schedule_interval != expected.lr_schedule_interval:
        problems.append(f"lr_schedule_interval {found.lr_schedule_interval!r}, the selected config uses "
                        f"{expected.lr_schedule_interval!r}: the stored scheduler position counts the recorded unit")
    if found.convergence_stopping is not None and found.convergence_stopping != expected.convergence_stopping:
        problems.append(f"convergence_stopping {_short(found.convergence_stopping)} was recorded in the checkpoint, "
                        f"the selected config has {_short(expected.convergence_stopping)}: the window history "
                        "stored in the checkpoint belongs to the recorded rule")
    was, now = found.lr_schedule_mode, expected.lr_schedule_mode
    if was != "cosine" and now == "cosine":
        problems.append(f"the checkpoint uses lr_schedule_mode {was!r}; it cannot return to the cosine schedule")
    elif was != "cosine":
        changed = [f"{name} {_short(getattr(found, name))} -> {_short(getattr(expected, name))}"
                   for name in SCHEDULE_SETTING_FIELDS if getattr(found, name) != getattr(expected, name)]
        if changed:
            problems.append("the LR schedule settings changed since the checkpoint (its decay/ramp state belongs to "
                            "the recorded ones): " + "; ".join(changed))
    elif now != "cosine" and not expected.lr_switch_from_cosine:
        problems.append(f"the checkpoint was written with the cosine schedule, which ended near its floor; "
                        f"lr_schedule_mode {now!r} changes the LR at the resume step. Set lr_switch_from_cosine: "
                        "true (and optionally lr_switch_ramp_steps) to accept that change deliberately")
    return problems


class ResumeIdentityError(ValueError):
    """The checkpoint of a plain resume belongs to another corpus, model input, objective, seed, LR schedule or stop rule."""


def check_resume_identity(path, config, output_dir=None) -> None:
    """Refuse a resume whose corpus, hiding, mask range, peak LR, LR schedule or stop rule differs (raises).

    A checkpoint inside ``output_dir`` continues that very run, so its seed and schedule length must match too. From
    another directory (a new run that continues a finished one) a change of these two is only reported as a WARNING.

    This is the gate of the plain trainer resume (``--ckpt-path``), run before any data is opened or written; the
    scaling inspection applies the same checks. A checkpoint without a nested config (legacy layout) holds none of the
    guarded settings, so its values count as off (the default schedule, no stop rule).
    """
    from core.pretraining_config import create_pretraining_config

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception as exc:  # noqa: BLE001 - an unreadable file refuses the resume
        raise ResumeIdentityError(f"{path} cannot be loaded: {type(exc).__name__}: {exc}") from exc
    hparams = checkpoint.get("hyper_parameters") if isinstance(checkpoint, dict) else None
    if not isinstance(hparams, dict):
        raise ResumeIdentityError(f"{path} is not a Lightning checkpoint with hyper_parameters; cannot resume")
    try:
        found = create_pretraining_config(**(hparams["config"] if "config" in hparams else {}))
    except Exception as exc:  # noqa: BLE001 - a saved config that no longer builds refuses the resume
        raise ResumeIdentityError(f"the config saved in {path} does not build with this code: "
                                  f"{type(exc).__name__}: {exc}") from exc
    schedulers = checkpoint.get("lr_schedulers")
    base_lrs = schedulers[0].get("base_lrs") if isinstance(schedulers, list) and len(schedulers) == 1 else None
    problems = (hard_config_problems(found, config)
                + corpus_resume_problems(checkpoint, getattr(config, "multi_domain", None))
                + peak_lr_problems(base_lrs, config.lr)
                + schedule_and_stop_rule_problems(found, config))
    changed = seed_and_length_problems(hparams.get("config", hparams), found, config)
    if changed and output_dir is not None and Path(output_dir).resolve() in Path(path).resolve().parents:
        problems.append("; ".join(changed) + "; repeat the EPOCHS and SEED of the original launch (--max-epochs, --seed), "
                        "or continue deliberately as a new run: CKPT=<this checkpoint> with a new OUTPUT_DIR")
    elif changed:
        print(f"WARNING: {path} continues with other settings: " + " | ".join(changed), flush=True)
    if problems:
        raise ResumeIdentityError(f"cannot resume from {path}: " + " | ".join(problems))


def _soft_comparable(name, value):
    """A config value without the manifest path: the content digest, not the path, is the corpus identity."""
    if name == "multi_domain" and isinstance(value, dict) and "corpus_exclusions" in value:
        return {key: item for key, item in value.items() if key != "corpus_exclusions"}
    return value


def _note_schedule_and_stop_rule_changes(source: ResumeSource, found, expected, schedulers) -> None:
    """Notes on the accepted changes: a stop rule without history and an explicit switch from the cosine schedule."""
    if found.convergence_stopping is None and expected.convergence_stopping is not None:
        source.notes.append("convergence_stopping starts without history (the checkpoint holds none): the first "
                            "evaluation needs two full windows of new epochs")
    now = expected.lr_schedule_mode
    if found.lr_schedule_mode == "cosine" and now != "cosine" and expected.lr_switch_from_cosine:
        from core.lr_schedule import build_open_ended_factor

        state = schedulers[0] if len(schedulers) == 1 else {}
        if "_last_lr" in state and source.global_step is not None:
            stored = float(state["_last_lr"][0])
            target = expected.lr * build_open_ended_factor(expected).target(source.global_step + 1)
            source.notes.append(
                f"LR schedule switches from cosine to {now}: stored LR {stored:.6g}, {now} level {target:.6g} "
                f"(x{target / stored:.3g}), "
                + (f"ramped over {expected.lr_switch_ramp_steps} steps" if expected.lr_switch_ramp_steps
                   else "applied from the second update after the resume"))


def inspect_resume_checkpoint(path, *, expected_values: dict, expected_counts: dict, batches_per_epoch: int,
                              seed: int, lr: float, epochs: int, milestones=()) -> ResumeSource:
    """Load ``path`` on the CPU and check it against the run that would continue from it.

    ``expected_values``: the YAML values of the selected config; the run applies ``seed``, ``lr``, ``epochs`` (the
    total target) and ``milestones`` on top. Hard problems refuse the resume; ``soft`` problems (``SOFT_CHECKS``)
    refuse it unless they are forced.
    """
    from core.pretraining_config import create_pretraining_config

    path = Path(path)
    source = ResumeSource(path=str(path.resolve()))
    if not path.is_file():
        source.hard.append(f"{path} is not a file")
        return source
    source.sha256 = sha256_file(path)
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception as exc:  # noqa: BLE001 - an unreadable file refuses the resume
        source.hard.append(f"{path} cannot be loaded: {type(exc).__name__}: {exc}")
        return source
    missing = [key for key in REQUIRED_KEYS if key not in checkpoint]
    if missing:
        source.hard.append(f"not a full-state Lightning checkpoint: no {', '.join(missing)} (a weights-only file "
                           "cannot continue the optimizer, scheduler and loop state)")
        return source
    source.global_step = int(checkpoint["global_step"])
    hparams = checkpoint["hyper_parameters"]
    if "config" not in hparams:
        source.hard.append("legacy hyper-parameter layout (no nested config); full resume is supported for the "
                           "shipped checkpoint layout only")
        return source
    try:
        found = create_pretraining_config(**hparams["config"])
        expected = create_pretraining_config(**{**expected_values, "seed": seed, "lr": lr, "max_epochs": epochs,
                                                "checkpoint_milestone_epochs": sorted(milestones) or None})
    except Exception as exc:  # noqa: BLE001 - a config that no longer builds refuses the resume
        source.hard.append(f"the saved config does not build with this code: {type(exc).__name__}: {exc}")
        return source

    # architecture: fields, state-dict keys and shapes, parameter counts
    arch = [f"{name} {_short(getattr(found, name, None))} (selected config {_short(getattr(expected, name, None))})"
            for name in ARCHITECTURE_FIELDS if getattr(found, name, None) != getattr(expected, name, None)]
    if arch:
        source.hard.append("architecture differs: " + "; ".join(arch))
    source.hard += hard_config_problems(found, expected)
    source.hard += corpus_resume_problems(checkpoint, getattr(expected, "multi_domain", None))
    shapes, counts, parameters = _model_layout(expected)
    saved = {key: tuple(value.shape) for key, value in checkpoint["state_dict"].items()}
    if saved != shapes:
        unexpected = sorted(set(saved) - set(shapes))
        absent = sorted(set(shapes) - set(saved))
        resized = sorted(key for key in set(saved) & set(shapes) if saved[key] != shapes[key])
        source.hard.append(f"state dict does not match the selected config: {len(unexpected)} unexpected "
                           f"{unexpected[:4]}, {len(absent)} missing {absent[:4]}, {len(resized)} with another shape "
                           f"{resized[:4]} (legacy layouts load for weights only; full resume needs the shipped layout)")
    if counts != dict(expected_counts):
        source.hard.append(f"the selected config counts {counts}, expected {dict(expected_counts)}")

    # optimizer and scheduler: one group over every parameter, the production optimizer, the same schedule family
    optimizers, schedulers = checkpoint["optimizer_states"], checkpoint["lr_schedulers"]
    if len(optimizers) != 1 or len(optimizers[0].get("param_groups", [])) != 1:
        source.hard.append(f"optimizer layout: {len(optimizers)} optimizer(s); one optimizer with one parameter "
                           "group is supported")
    else:
        group = optimizers[0]["param_groups"][0]
        if len(group["params"]) != parameters:
            source.hard.append(f"optimizer covers {len(group['params'])} parameters, the model has {parameters}")
        keys = set(group) - {"params", "initial_lr", "param_names"}
        wanted = _optimizer_group_keys(expected)
        if keys != wanted:
            source.hard.append(f"another optimizer wrote this checkpoint (parameter-group fields {sorted(keys)}, "
                               f"the production optimizer has {sorted(wanted)})")
    if len(schedulers) != 1 or "base_lrs" not in schedulers[0]:
        source.hard.append(f"{len(schedulers)} LR scheduler state(s); one LambdaLR state is supported")
    else:
        source.hard += peak_lr_problems(schedulers[0]["base_lrs"], lr)
        if found.lr_schedule_interval == "step" and schedulers[0].get("last_epoch") != source.global_step:
            source.hard.append(f"scheduler position {schedulers[0].get('last_epoch')} differs from global_step "
                               f"{source.global_step}")
    source.hard += schedule_and_stop_rule_problems(found, expected)
    _note_schedule_and_stop_rule_changes(source, found, expected, schedulers)
    sampling = ((found.multi_domain or {}).get("atom_sampling") or {}).get("epoch_num_batches")
    if sampling != batches_per_epoch:
        source.hard.append(f"the checkpoint's run planned {sampling} batches per epoch, the selected config "
                           f"{batches_per_epoch}")

    # position: an epoch boundary before the target
    source.completed_epochs, problems = epoch_boundary(checkpoint, batches_per_epoch)
    source.hard += problems
    if source.completed_epochs is not None:
        if epochs <= source.completed_epochs:
            source.hard.append(f"EPOCHS={epochs} is the total target; the checkpoint has completed "
                               f"{source.completed_epochs} epochs already")
        early = sorted(m for m in milestones if m <= source.completed_epochs)
        if early:
            source.notes.append(f"milestones {early} lie at or before the resume point")

    # soft checks
    if found.seed != seed:
        source.soft["seed"] = (f"the checkpoint was trained with seed {found.seed}, the run uses {seed}: later epochs "
                               "follow the data order of the new seed, while the restored random state (when the "
                               "checkpoint holds one) continues the checkpoint's own random stream for masking, dropout and "
                               "random edges")
    if (found.max_epochs != epochs and source.completed_epochs is not None and not source.hard
            and found.lr_schedule_mode == expected.lr_schedule_mode == "cosine"):
        before = _next_lr(found, source.global_step, found.max_epochs, batches_per_epoch)
        after = _next_lr(expected, source.global_step, epochs, batches_per_epoch)
        source.soft["schedule_length"] = (
            f"the checkpoint's schedule spans {found.max_epochs} epochs, EPOCHS={epochs}: the schedule is rebuilt for "
            f"the new length; the first update after the resume still uses the LR stored in the checkpoint "
            f"({before:.6g}) and the new schedule ({after:.6g} at this step) applies from the second update")
    differing = sorted(name for name, value in vars(expected).items()
                       if name not in OPERATIONAL_FIELDS and name not in ARCHITECTURE_FIELDS
                       and name not in HARD_CONFIG_FIELDS
                       and _soft_comparable(name, getattr(found, name, None)) != _soft_comparable(name, value))
    if differing:
        source.soft["config"] = "the saved config differs from the selected one in: " + "; ".join(
            f"{name} {_short(_soft_comparable(name, getattr(found, name, None)))} -> "
            f"{_short(_soft_comparable(name, getattr(expected, name)))}"
            for name in differing[:8]) + (f" (+{len(differing) - 8} more)" if len(differing) > 8 else "")
    state = (checkpoint.get("callbacks") or {}).get(STATE_KEY) or {}
    source.rng_state = "rng" in state and state.get("global_step") == source.global_step
    if not source.rng_state:
        source.notes.append("no random state recorded at this step: data order follows the seed, but random draws "
                            "(masking, dropout, random edges) differ from an uninterrupted run")
    return source
