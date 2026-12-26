"""Multi-metric stop rule, open-ended LR schedules, their checkpoint/resume contract and the scaling driver's reading.

The decision logic is tested with a stand-in trainer; the integration tests train the tiny production-architecture
model of ``test_resume_determinism`` on the CPU through ``core.train_pretrain.train_universal_pretraining`` (six
batches per epoch, two validations per epoch).
"""

import copy
import csv
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from core import convergence_stopping as cs
from core import lr_schedule as lrs
from core import pretraining_model
from core import resume_checkpoint as rc
from core import scaling
from core import train_pretrain as tp
from core.pretraining_config import check_yaml_keys, create_pretraining_config, load_config_yaml
from core.stop_record import STOP_RECORD_NAME, read_stop_record, write_stop_record

from test_evaluate_pretrain import _write_split
from test_resume_determinism import BATCHES, tiny_values

REPO = Path(__file__).resolve().parents[1]
CORE = REPO / "core"


# ---------------------------------------------------------------------------------------------------------------
# Settings and config
# ---------------------------------------------------------------------------------------------------------------

def test_defaults_are_off_and_the_default_metric_list_is_real():
    config = create_pretraining_config()
    assert config.convergence_stopping is None and config.lr_schedule_mode == "cosine"
    assert (config.lr_warmup_steps, config.lr_decay_epochs, config.lr_switch_from_cosine) == (None, None, False)
    settings = cs.normalize_convergence_stopping({})
    assert [m["name"] for m in settings["metrics"]] == [
        "val_protein_mlm/residue_identity_acc", "val_rna_mlm/nucleotide_identity_acc", "val_total_loss"]
    assert [m["mode"] for m in settings["metrics"]] == ["max", "max", "min"]
    assert (settings["window_epochs"], settings["min_epochs"], settings["patience_windows"]) == (10, 0, 1)
    assert cs.normalize_convergence_stopping(None) is None


def test_shipped_configs_are_unchanged_and_default_off():
    for path in sorted(CORE.glob("pretraining_config*.yaml")):
        values = load_config_yaml(path)
        check_yaml_keys(values, path)
        config = create_pretraining_config(**values)
        if path.name == "pretraining_config_scale_30m_open_ended.yaml":     # the one shipped overlay that turns the rule on
            assert config.convergence_stopping is not None and config.lr_schedule_mode == "stable_decay", path
            continue
        assert config.convergence_stopping is None and config.lr_schedule_mode == "cosine", path
        assert (config.lr_warmup_steps, config.lr_decay_epochs, config.lr_switch_from_cosine) == (None, None, False), path


@pytest.mark.parametrize("bad", [
    {"surprise": 1}, {"metrics": []}, {"metrics": "val_total_loss"},
    {"metrics": [{"name": "val_total_loss", "mode": "min"}]},
    {"metrics": [{"name": "val_total_loss", "mode": "up", "min_delta": 0.1}]},
    {"metrics": [{"name": "train_total_loss", "mode": "min", "min_delta": 0.1}]},
    {"metrics": [{"name": "val_total_loss", "mode": "min", "min_delta": -1}]},
    {"metrics": [{"name": "val_total_loss", "mode": "min", "min_delta": float("nan")}]},
    {"metrics": [{"name": "val_total_loss", "mode": "min", "min_delta": 0.1}] * 2},
    {"window_epochs": 0}, {"window_epochs": 2.5}, {"min_epochs": -1}, {"patience_windows": 0},
])
def test_bad_stop_rule_settings_fail_loudly(bad):
    with pytest.raises((ValueError, TypeError)):
        cs.normalize_convergence_stopping(bad)
    with pytest.raises((ValueError, TypeError)):
        create_pretraining_config(convergence_stopping=bad)


@pytest.mark.parametrize("kwargs", [
    {"lr_schedule_mode": "linear"},
    {"lr_warmup_steps": 10},                                                      # cosine ignores it
    {"lr_switch_from_cosine": True},
    {"lr_schedule_mode": "constant", "lr_schedule_interval": "epoch", "lr_warmup_steps": 10},
    {"lr_schedule_mode": "constant", "lr_schedule_interval": "step"},               # no warmup steps
    {"lr_schedule_mode": "constant", "lr_schedule_interval": "step", "lr_warmup_steps": 10, "lr_decay_epochs": 3},
    {"lr_schedule_mode": "stable_decay", "lr_schedule_interval": "step", "lr_warmup_steps": 10},
    {"lr_schedule_mode": "stable_decay", "lr_schedule_interval": "step", "lr_warmup_steps": 10,
     "lr_decay_epochs": 3, "lr_stable_fraction": 0.2, "lr_decay_floor_fraction": 0.5},
    {"lr_schedule_mode": "stable_decay", "lr_schedule_interval": "step", "lr_warmup_steps": 10,
     "lr_decay_epochs": 0},
    {"lr_schedule_mode": "constant", "lr_schedule_interval": "step", "lr_warmup_steps": 10,
     "lr_stable_fraction": 1.5},
    {"lr_schedule_mode": "constant", "lr_schedule_interval": "step", "lr_warmup_steps": 10,
     "lr_switch_ramp_steps": -1},
])
def test_bad_lr_schedule_settings_fail_loudly(kwargs):
    with pytest.raises((ValueError, TypeError)):
        create_pretraining_config(**kwargs)


# ---------------------------------------------------------------------------------------------------------------
# LR factor
# ---------------------------------------------------------------------------------------------------------------

def _factor(mode="stable_decay", warmup=4, stable=1.0, floor=0.1, decay_epochs=2, ramp=0):
    return lrs.OpenEndedLRFactor(mode, warmup, stable, floor, decay_epochs, ramp)


def test_constant_factor_warms_up_then_stays_at_the_fraction_of_peak():
    factor = _factor("constant", stable=0.4, decay_epochs=None)
    assert [factor(step) for step in range(4)] == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert all(factor(step) == 0.4 for step in (4, 100, 10 ** 9))
    with pytest.raises(RuntimeError, match="no decay phase"):
        factor.begin_decay(10, 5, "x")


def test_stable_decay_factor_plateaus_then_anneals_to_the_floor_over_the_given_steps():
    factor = _factor(stable=0.8, floor=0.2)
    assert factor(10 ** 6) == 0.8
    factor.begin_decay(100, 40, "convergence")
    assert factor(99) == 0.8 and factor.decay_end_step == 140
    values = [factor(step) for step in range(100, 140)]
    assert all(a > b for a, b in zip(values, values[1:])) and values[0] < 0.8
    assert values[-1] == pytest.approx(0.2) and factor(139) == pytest.approx(0.2) and factor(500) == pytest.approx(0.2)
    with pytest.raises(RuntimeError, match="already began"):
        factor.begin_decay(120, 40, "again")


def test_switch_ramp_blends_from_the_stored_factor_to_the_target():
    factor = _factor("constant", warmup=2, stable=0.5, decay_epochs=None, ramp=10)
    factor.switch_step, factor.switch_from_factor = 1000, 0.1
    assert factor(1000) == pytest.approx(0.1) and factor(1005) == pytest.approx(0.3)
    assert factor(1010) == pytest.approx(0.5) and factor(2000) == 0.5


def test_scheduler_state_carries_decay_state_but_not_settings():
    first = _factor()
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=first)
    first.started = True
    first.begin_decay(50, 20, "convergence")
    state = copy.deepcopy(scheduler.state_dict())
    other = _factor(stable=0.5, decay_epochs=7)               # a resume with other settings
    restored = torch.optim.lr_scheduler.LambdaLR(torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0),
                                                 lr_lambda=other)
    restored.load_state_dict(state)
    assert (other.decay_start_step, other.decay_steps, other.decay_reason, other.started) == (50, 20, "convergence", True)
    assert (other.stable_fraction, other.decay_epochs) == (0.5, 7)       # settings are not restored
    assert other.settings_at_creation == first.settings() != other.settings()


def _trainer_with(factor, step, last_lr=None, base=1.0):
    scheduler = SimpleNamespace(lr_lambdas=[factor], base_lrs=[base], get_last_lr=lambda: [last_lr or base])
    return SimpleNamespace(global_step=step, lr_scheduler_configs=[SimpleNamespace(scheduler=scheduler)])


def test_a_changed_schedule_setting_is_refused_when_the_fit_starts():
    factor = _factor()
    factor.settings_at_creation = _factor(stable=0.5).settings()     # what the checkpoint recorded
    with pytest.raises(RuntimeError, match="settings changed"):
        lrs.on_train_start(_trainer_with(factor, 100), SimpleNamespace(lr_switch_from_cosine=False))


def test_switching_from_a_cosine_checkpoint_must_be_chosen_and_is_logged():
    config = SimpleNamespace(lr_switch_from_cosine=False)
    with pytest.raises(RuntimeError, match="lr_switch_from_cosine: true"):
        lrs.on_train_start(_trainer_with(_factor("constant", decay_epochs=None, stable=0.4), 640000, 2.5e-5, 2.5e-4),
                           config)
    factor = _factor("constant", decay_epochs=None, stable=0.4, ramp=0)
    line = lrs.on_train_start(_trainer_with(factor, 640000, 2.5e-5, 2.5e-4), SimpleNamespace(lr_switch_from_cosine=True))
    assert "switched from cosine to constant at step 640000" in line and "stored LR 2.5e-05" in line
    assert "0.0001" in line and "x4" in line and factor.switch_step == 640000
    assert factor.switch_from_factor == pytest.approx(0.1)
    with pytest.raises(RuntimeError, match="first optimizer step"):
        lrs.on_train_start(_trainer_with(_factor(), 0), SimpleNamespace(lr_switch_from_cosine=True))
    # a second resume of the switched run is no switch: the state says it started
    assert "resumed at step" in lrs.on_train_start(_trainer_with(factor, 700000), config)


# ---------------------------------------------------------------------------------------------------------------
# Decision rule (stand-in trainer)
# ---------------------------------------------------------------------------------------------------------------

def _callback(metrics, tmp_path=None, mode="cosine", **settings):
    settings = cs.normalize_convergence_stopping({"metrics": metrics, **settings})
    config = SimpleNamespace(lr_schedule_mode=mode, lr_decay_epochs=None)
    return cs.ConvergenceStopping(settings, config, tmp_path or Path("."))


def _feed(callback, series):
    """Run ``evaluate`` over per-epoch value dicts the way on_train_epoch_end does; returns the decisions."""
    decisions = []
    for epoch, values in enumerate(series, start=1):
        callback.epochs.append(epoch)
        for name, value in values.items():
            callback.history[name].append(value)
        decisions.append(callback._evaluate(epoch))
    return decisions


LOSS = {"name": "val_total_loss", "mode": "min", "min_delta": 0.01}
ACC = {"name": "val_protein_mlm/residue_identity_acc", "mode": "max", "min_delta": 0.005}


def test_window_means_threshold_and_direction():
    callback = _callback([LOSS, ACC], window_epochs=2)
    series = [{"val_total_loss": 1.0, "val_protein_mlm/residue_identity_acc": 0.5},
              {"val_total_loss": 0.9, "val_protein_mlm/residue_identity_acc": 0.5},
              {"val_total_loss": 0.8, "val_protein_mlm/residue_identity_acc": 0.5},
              {"val_total_loss": 0.7, "val_protein_mlm/residue_identity_acc": 0.5}]
    decisions = _feed(callback, series)
    assert decisions[:3] == [None, None, None]                   # two full windows are needed
    last = decisions[3]
    assert last["epoch"] == 4 and last["improved"] and not last["converged"]
    loss = last["metrics"]["val_total_loss"]
    assert (loss["previous_window"], loss["last_window"]) == (pytest.approx(0.95), pytest.approx(0.75))
    assert loss["improvement"] == pytest.approx(0.2) and loss["improved"]          # min: lower is better
    assert not last["metrics"][ACC["name"]]["improved"]                            # 0.0 is not > 0.005


def test_a_loss_that_gets_worse_is_not_an_improvement_and_max_mode_is_directional():
    callback = _callback([LOSS, ACC], window_epochs=1)
    decisions = _feed(callback, [{"val_total_loss": 0.5, "val_protein_mlm/residue_identity_acc": 0.6},
                                 {"val_total_loss": 0.6, "val_protein_mlm/residue_identity_acc": 0.5}])
    assert decisions[1]["metrics"]["val_total_loss"]["improvement"] == pytest.approx(-0.1)
    assert decisions[1]["metrics"][ACC["name"]]["improvement"] == pytest.approx(-0.1)
    assert decisions[1]["converged"]


def test_the_run_keeps_going_while_any_one_metric_improves():
    callback = _callback([LOSS, ACC], window_epochs=1)
    flat_loss = [{"val_total_loss": 0.5, "val_protein_mlm/residue_identity_acc": 0.5 + 0.02 * i} for i in range(6)]
    decisions = [d for d in _feed(callback, flat_loss) if d]
    assert all(d["improved"] and not d["converged"] for d in decisions)       # only the accuracy improves
    assert callback.stale_windows == 0
    flat_both = [{"val_total_loss": 0.5, "val_protein_mlm/residue_identity_acc": 0.7}] * 2
    assert _feed(_callback([LOSS, ACC], window_epochs=1), flat_both)[1]["converged"]


def test_patience_counts_consecutive_windows_and_an_improvement_resets_it():
    callback = _callback([LOSS], window_epochs=1, patience_windows=2)
    values = [0.50, 0.50, 0.50, 0.30, 0.30, 0.30]
    decisions = _feed(callback, [{"val_total_loss": v} for v in values])
    assert [d and (d["stale_windows"], d["converged"]) for d in decisions] == [
        None, (1, False), (2, True), (0, False), (1, False), (2, True)]


def test_min_epochs_delays_the_first_evaluation_and_windows_are_non_overlapping():
    callback = _callback([LOSS], window_epochs=2, min_epochs=6)
    decisions = _feed(callback, [{"val_total_loss": 1.0}] * 8)
    assert [d["epoch"] if d else None for d in decisions] == [None] * 5 + [6, None, 8]


def test_next_evaluation_epoch_is_announced_correctly():
    callback = _callback([LOSS], window_epochs=3, min_epochs=10)
    callback.epochs, callback.history[LOSS["name"]] = [1, 2], [1.0, 1.0]
    assert callback._next_evaluation(2) == 12
    callback = _callback([LOSS], window_epochs=3)
    callback.epochs = [101, 102]
    assert callback._next_evaluation(102) == 108                 # a resumed run starts with an empty history


def test_state_round_trip_and_refusals():
    callback = _callback([LOSS, ACC], window_epochs=2)
    _feed(callback, [{"val_total_loss": 1.0 - 0.1 * i, "val_protein_mlm/residue_identity_acc": 0.5} for i in range(4)])
    callback.stale_windows = 1
    state = json.loads(json.dumps(callback.state_dict()))         # what a checkpoint holds survives serialisation
    same = _callback([LOSS, ACC], window_epochs=2)
    same.load_state_dict(state)
    assert (same.history, same.epochs, same.stale_windows) == (callback.history, callback.epochs, 1)
    for changed in (_callback([LOSS, ACC], window_epochs=3), _callback([LOSS], window_epochs=2),
                    _callback([LOSS, {**ACC, "min_delta": 0.01}], window_epochs=2),
                    _callback([LOSS, ACC], window_epochs=2, patience_windows=2),
                    _callback([LOSS, ACC], mode="stable_decay", window_epochs=2)):
        with pytest.raises(RuntimeError, match="settings changed"):
            changed.load_state_dict(state)
    stopped = {**state, "phase": "stopped", "stop_reason": "convergence"}
    with pytest.raises(RuntimeError, match="stopped run is final"):
        same.load_state_dict(stopped)


def _stand_in_trainer(metrics, epoch=0, step=6):
    return SimpleNamespace(callback_metrics={k: torch.tensor(v) for k, v in metrics.items()},
                           current_epoch=epoch, global_step=step)


def test_a_missing_or_non_finite_watched_value_fails_loudly():
    callback = _callback([LOSS])
    with pytest.raises(RuntimeError, match="'val_total_loss' is not available.*available: \\['val_other_loss'\\]"):
        callback._collect(_stand_in_trainer({"val_other_loss": 1.0}))
    with pytest.raises(RuntimeError, match="is nan"):
        callback._collect(_stand_in_trainer({"val_total_loss": float("nan")}))
    assert callback._collect(_stand_in_trainer({"val_total_loss": 0.25})) == {"val_total_loss": 0.25}


def test_domain_metrics_come_from_the_callback_and_stale_results_are_refused():
    callback = _callback([ACC])
    results = {"protein": {"summary": {}, "elements": [], "block_identity": {
        "accuracy": 0.75, "n_blocks": 12, "per_name": {}, "skipped": 0}}}
    callback._domain_callback = SimpleNamespace(last_results=results)
    assert callback._collect(_stand_in_trainer({})) == {ACC["name"]: 0.75}
    with pytest.raises(RuntimeError, match="not recomputed"):
        callback._collect(_stand_in_trainer({}))                  # the same results object a second epoch in a row
    callback._domain_callback.last_results = {}
    with pytest.raises(RuntimeError, match="not available"):
        callback._collect(_stand_in_trainer({}))


def test_the_stop_record_round_trip_and_validation(tmp_path):
    assert read_stop_record(tmp_path) is None
    write_stop_record(tmp_path, {"reason": "convergence", "completed_epochs": 12, "global_step": 76800})
    assert read_stop_record(tmp_path)["completed_epochs"] == 12
    for broken in ('{"reason": "convergence"}', '{"reason": "tired", "completed_epochs": 1, "global_step": 1}',
                   "not json", '{"reason": "max_epochs", "completed_epochs": 0, "global_step": 0}'):
        (tmp_path / STOP_RECORD_NAME).write_text(broken)
        with pytest.raises(ValueError, match="not a valid stop record"):
            read_stop_record(tmp_path)


def test_the_callback_refuses_the_state_of_another_rule():
    state = _callback([LOSS], window_epochs=2).state_dict()
    _callback([LOSS], window_epochs=2).load_state_dict(copy.deepcopy(state))
    with pytest.raises(RuntimeError, match="stop-rule settings changed"):
        _callback([LOSS], window_epochs=3).load_state_dict(state)


def test_a_self_stop_writes_its_record_before_the_final_checkpoint(tmp_path):
    """A kill while the final checkpoint is written must still leave the record of the stop."""
    callback = _callback([LOSS], tmp_path=tmp_path)
    seen = {}

    def save_checkpoint(path):
        seen["record_before_save"] = read_stop_record(tmp_path)
        raise KeyboardInterrupt("killed while the final checkpoint is written")

    trainer = SimpleNamespace(is_global_zero=True, should_stop=False, global_step=12, current_epoch=1, max_epochs=10,
                              save_checkpoint=save_checkpoint)
    with pytest.raises(KeyboardInterrupt):
        callback._stop(trainer, 2, "convergence")
    assert seen["record_before_save"]["reason"] == "convergence"
    assert (seen["record_before_save"]["completed_epochs"], seen["record_before_save"]["global_step"]) == (2, 12)
    assert read_stop_record(tmp_path)["reason"] == "convergence"
    assert not (tmp_path / cs.epoch_milestone_name(2)).exists()           # no final checkpoint, yet the record stands
    callback.on_train_end(trainer, None)                                  # the normal end rewrites nothing different
    assert read_stop_record(tmp_path)["completed_epochs"] == 2


def _decaying_callback(ceiling, reason, decay_epochs=2, batches=5, completed=8, new_ceiling=50):
    config = create_pretraining_config(
        max_epochs=ceiling, lr_schedule_mode="stable_decay", lr_schedule_interval="step", lr_warmup_steps=1,
        lr_decay_epochs=decay_epochs, lr_stable_fraction=0.8, lr_decay_floor_fraction=0.1)
    callback = cs.ConvergenceStopping(None, config, Path("unused"))
    factor = lrs.build_open_ended_factor(config)
    factor.started = True
    factor.begin_decay(completed * batches, decay_epochs * batches, reason)
    callback.phase = "decaying"
    trainer = _trainer_with(factor, completed * batches)
    trainer.__dict__.update(num_training_batches=batches, current_epoch=completed, max_epochs=new_ceiling,
                            is_global_zero=False, should_stop=False)
    return callback, trainer


def test_a_raised_epoch_ceiling_during_the_ceiling_decay_is_announced(capsys):
    callback, trainer = _decaying_callback(ceiling=10, reason="max_epochs")
    callback.on_train_start(trainer, None)
    out = capsys.readouterr().out
    assert "WARNING" in out and "epoch 10" in out and "50" in out and "decay" in out
    # no warning when the ceiling still lies inside the decay, or when a convergence decay governs the end
    callback, trainer = _decaying_callback(ceiling=10, reason="max_epochs", new_ceiling=10)
    callback.on_train_start(trainer, None)
    assert "WARNING" not in capsys.readouterr().out
    callback, trainer = _decaying_callback(ceiling=10, reason="convergence")
    callback.on_train_start(trainer, None)
    assert "WARNING" not in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------------------
# Warmup and decay must not overlap
# ---------------------------------------------------------------------------------------------------------------

def _start_fit(warmup, ceiling, decay_epochs=2, batches=5, completed=0, epochs_seen=(), ramp=0, **rule):
    """``on_train_start`` of the real callback with a stand-in trainer at an epoch boundary.

    ``ramp > 0`` with ``completed > 0`` is the first fit after a switch from a cosine checkpoint (the ramp starts at
    the resume step).
    """
    switching = ramp > 0 and completed > 0
    config = create_pretraining_config(
        max_epochs=ceiling, lr_schedule_mode="stable_decay", lr_schedule_interval="step", lr_warmup_steps=warmup,
        lr_decay_epochs=decay_epochs, lr_stable_fraction=0.8, lr_decay_floor_fraction=0.1,
        lr_switch_from_cosine=switching, lr_switch_ramp_steps=ramp,
        convergence_stopping={"metrics": [LOSS], **rule} if rule else None)
    callback = cs.ConvergenceStopping(config.convergence_stopping, config, Path("unused"))
    callback.epochs = list(epochs_seen)
    factor = lrs.build_open_ended_factor(config)
    factor.started = completed > 0 and not switching
    trainer = _trainer_with(factor, completed * batches)
    trainer.__dict__.update(num_training_batches=batches, current_epoch=completed, max_epochs=ceiling,
                            is_global_zero=False, should_stop=False)
    callback.on_train_start(trainer, None)
    return callback, trainer


def test_a_warmup_that_outlasts_the_decay_start_is_refused_at_fit_start():
    with pytest.raises(RuntimeError, match="decay can begin at step 10 .*lr_warmup_steps=100"):
        _start_fit(warmup=100, ceiling=4)
    with pytest.raises(RuntimeError, match="can begin at step 10 "):
        _start_fit(warmup=11, ceiling=4)
    callback, trainer = _start_fit(warmup=10, ceiling=4)          # the warmup ends exactly where the decay begins
    for epoch in range(4):
        trainer.current_epoch, trainer.global_step = epoch, 5 * (epoch + 1)
        callback.on_train_epoch_end(trainer, None)
    assert trainer.should_stop and callback._factor.decay_start_step == 10
    assert callback._factor(19) == pytest.approx(0.1)              # the run stops at the floor


def test_the_first_possible_convergence_counts_as_a_decay_start():
    rule = {"window_epochs": 2}                                    # first evaluation after epoch 4 = step 20
    _start_fit(warmup=20, ceiling=1000, **rule)
    with pytest.raises(RuntimeError, match="can begin at step 20 "):
        _start_fit(warmup=21, ceiling=1000, **rule)
    _start_fit(warmup=30, ceiling=1000, patience_windows=2, **rule)       # one more window is needed: epoch 6
    with pytest.raises(RuntimeError, match="can begin at step 30 "):
        _start_fit(warmup=31, ceiling=1000, patience_windows=2, **rule)
    _start_fit(warmup=50, ceiling=1000, min_epochs=10, **rule)
    with pytest.raises(RuntimeError, match="can begin at step 20 "):      # a resume keeps its recorded history
        _start_fit(warmup=21, ceiling=1000, completed=3, epochs_seen=(1, 2, 3), **rule)


def test_a_continuation_beyond_the_warmup_is_accepted():
    _start_fit(warmup=100, ceiling=1000, completed=20, window_epochs=2)
    _start_fit(warmup=100, ceiling=21, completed=20)               # even when the ceiling starts the decay at once


def test_a_switch_ramp_longer_than_the_decay_after_it_is_refused_at_fit_start():
    # resume at step 100 (epoch 20, 5 batches per epoch); the ceiling starts a 2-epoch decay (10 steps) at step 105
    with pytest.raises(RuntimeError, match=r"lr_switch_ramp_steps=16, .*lr_decay_epochs"):
        _start_fit(warmup=10, ceiling=21, completed=20, ramp=16)
    _start_fit(warmup=10, ceiling=21, completed=20, ramp=15)       # the ramp ends exactly where the decay ends
    _start_fit(warmup=10, ceiling=21, completed=20, ramp=1)
    _start_fit(warmup=10, ceiling=21, completed=20)                # no ramp, no switch
    with pytest.raises(RuntimeError, match=r"lr_switch_ramp_steps=40, "):    # the first stop-rule window ends earlier
        _start_fit(warmup=10, ceiling=1000, completed=20, ramp=40, window_epochs=2, min_epochs=1)


def test_the_shipped_open_ended_config_passes_the_ramp_check():
    values = load_config_yaml(CORE / "pretraining_config_scale_30m_open_ended.yaml")
    config = create_pretraining_config(**{**values, "max_epochs": 100000, "lr": 0.00025})
    assert config.lr_switch_ramp_steps == 12800 and config.lr_decay_epochs == 25
    callback = cs.ConvergenceStopping(config.convergence_stopping, config, Path("unused"))
    factor = lrs.build_open_ended_factor(config)
    trainer = _trainer_with(factor, 640000, 2.5e-5, 2.5e-4)
    trainer.__dict__.update(num_training_batches=6400, current_epoch=100, max_epochs=100000, is_global_zero=False,
                            should_stop=False)
    callback.on_train_start(trainer, None)
    assert factor.switch_step == 640000                           # the switch was taken and the ramp check passed


# ---------------------------------------------------------------------------------------------------------------
# The resume gate of the plain trainer entry: schedule and stop rule, without any callback
# ---------------------------------------------------------------------------------------------------------------

STEP = {"lr_schedule_interval": "step"}
CONSTANT = {**STEP, "lr_schedule_mode": "constant", "lr_warmup_steps": 3}
NEW_FIELDS = ("lr_schedule_mode", "lr_warmup_steps", "lr_stable_fraction", "lr_decay_epochs", "lr_decay_floor_fraction",
              "lr_switch_from_cosine", "lr_switch_ramp_steps", "convergence_stopping")


def _plain_gate(tmp_path, saved, requested, drop=(), nested=True):
    config = {key: value for key, value in vars(create_pretraining_config(**saved)).items() if key not in drop}
    path = tmp_path / "source.ckpt"
    torch.save({"hyper_parameters": {"config": config} if nested else config}, path)
    rc.check_resume_identity(path, create_pretraining_config(**requested))


@pytest.mark.parametrize("schedule", [STEP, CONSTANT])
def test_the_plain_gate_refuses_a_removed_or_changed_stop_rule(tmp_path, schedule):
    rule = {"metrics": [LOSS], "window_epochs": 2}
    saved = {**schedule, "convergence_stopping": rule}
    _plain_gate(tmp_path, saved, saved)
    _plain_gate(tmp_path, schedule, saved)                         # adding a rule starts an empty history
    for other in (None, {**rule, "window_epochs": 3}):
        with pytest.raises(rc.ResumeIdentityError, match="convergence_stopping .* was recorded in the checkpoint"):
            _plain_gate(tmp_path, saved, {**schedule, "convergence_stopping": other})


def _peak_gate(tmp_path, saved_peak, requested_peak, scheduler=True):
    config = vars(create_pretraining_config(lr=saved_peak))
    checkpoint = {"hyper_parameters": {"config": config}}
    if scheduler:
        checkpoint["lr_schedulers"] = [{"base_lrs": [saved_peak]}]
    path = tmp_path / "peak.ckpt"
    torch.save(checkpoint, path)
    rc.check_resume_identity(path, create_pretraining_config(lr=requested_peak))


def test_the_plain_gate_refuses_a_peak_lr_other_than_the_checkpoints(tmp_path):
    _peak_gate(tmp_path, 0.00025, 0.00025)
    _peak_gate(tmp_path, 0.00025, 0.00025 * (1 + 1e-12))           # float noise is not a change
    _peak_gate(tmp_path, 0.00025, 0.0005, scheduler=False)         # no recorded peak: nothing to compare
    with pytest.raises(rc.ResumeIdentityError, match=r"peak LR is 0.00025 .*requested peak LR is 0.0005"):
        _peak_gate(tmp_path, 0.00025, 0.0005)
    with pytest.raises(rc.ResumeIdentityError, match=r"peak LR is 0.00025 .*requested peak LR is 0.000251"):
        _peak_gate(tmp_path, 0.00025, 0.000251)


def test_the_plain_gate_refuses_a_changed_lr_schedule(tmp_path):
    _plain_gate(tmp_path, CONSTANT, CONSTANT)
    with pytest.raises(rc.ResumeIdentityError, match="'constant'; it cannot return to the cosine schedule"):
        _plain_gate(tmp_path, CONSTANT, STEP)
    with pytest.raises(rc.ResumeIdentityError, match="schedule settings changed .*lr_stable_fraction 1.0 -> 0.5"):
        _plain_gate(tmp_path, CONSTANT, {**CONSTANT, "lr_stable_fraction": 0.5})
    # the scheduler position of a per-epoch schedule counts epochs, also when the switch from cosine is accepted
    for requested in (STEP, {**CONSTANT, "lr_switch_from_cosine": True}):
        with pytest.raises(rc.ResumeIdentityError, match="lr_schedule_interval 'epoch'"):
            _plain_gate(tmp_path, {}, requested)


def test_the_epoch_ceiling_of_an_open_ended_schedule_may_change_inside_the_run_directory(tmp_path):
    def gate(saved, requested):
        path = tmp_path / "epoch-008.ckpt"
        torch.save({"hyper_parameters": {"config": vars(create_pretraining_config(**saved))}}, path)
        rc.check_resume_identity(path, create_pretraining_config(**requested), tmp_path)

    gate({**CONSTANT, "max_epochs": 100}, {**CONSTANT, "max_epochs": 100000})
    gate({**STEP, "max_epochs": 100}, {**CONSTANT, "max_epochs": 100000, "lr_switch_from_cosine": True})
    with pytest.raises(rc.ResumeIdentityError, match="spans 100 epochs, the requested max_epochs is 100000"):
        gate({**STEP, "max_epochs": 100}, {**STEP, "max_epochs": 100000})
    with pytest.raises(rc.ResumeIdentityError, match="seed 42, the requested seed is 43"):
        gate({**CONSTANT, "seed": 42}, {**CONSTANT, "seed": 43})
    flat = tmp_path / "epoch-009.ckpt"                             # nothing recorded: nothing to compare
    torch.save({"hyper_parameters": {}}, flat)
    rc.check_resume_identity(flat, create_pretraining_config(seed=43, max_epochs=7), tmp_path)


def test_the_plain_gate_accepts_only_an_explicit_switch_from_cosine(tmp_path):
    with pytest.raises(rc.ResumeIdentityError, match="lr_switch_from_cosine: true"):
        _plain_gate(tmp_path, STEP, CONSTANT)
    switched = {**CONSTANT, "lr_switch_from_cosine": True, "lr_switch_ramp_steps": 6}
    _plain_gate(tmp_path, STEP, switched)
    _plain_gate(tmp_path, switched, switched)                      # and the switched run resumes itself


def test_checkpoints_older_than_the_schedule_fields_resume_as_before(tmp_path):
    for schedule in ({}, STEP):
        _plain_gate(tmp_path, schedule, schedule, drop=NEW_FIELDS)
    _plain_gate(tmp_path, {}, {}, drop=(*NEW_FIELDS, "lr_schedule_interval"))
    _plain_gate(tmp_path, {}, {}, nested=False)                    # legacy layout without a nested config
    _plain_gate(tmp_path, STEP, {**CONSTANT, "lr_switch_from_cosine": True}, drop=NEW_FIELDS)


# ---------------------------------------------------------------------------------------------------------------
# Tiny real runs
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def env(tmp_path_factory):
    from conftest import sdpa_varlen
    import esa.mha_flash_varlen as flash_module

    tmp = tmp_path_factory.mktemp("convergence")
    patch = pytest.MonkeyPatch()
    patch.setenv("MIND_INDEX_MAP_CACHE_DIR", str(tmp / "index_maps"))
    patch.setattr(flash_module, "flash_attn_varlen_func", sdpa_varlen)
    patch.setattr(pretraining_model.bnb.optim, "AdamW8bit", torch.optim.AdamW)   # the 8-bit optimizer needs CUDA
    patch.setattr(torch.cuda, "is_available", lambda: False)
    threads = torch.get_num_threads()
    torch.set_num_threads(4)
    data = tmp / "data"
    data.mkdir()
    _write_split(data, "val", 0)
    _write_split(data, "test", 100)
    model_cls = pretraining_model.PretrainingESAModel
    runs = {}

    def fit(name, epochs, ckpt=None, **extra):
        values = tiny_values(data, epochs=epochs)
        values.update(checkpoint_milestone_epochs=[1, 2], **extra)
        out = tmp / name
        out.mkdir()
        lr = {}
        before = model_cls.on_before_optimizer_step

        def hook(self, optimizer):
            lr[int(self.trainer.global_step)] = optimizer.param_groups[0]["lr"]
            return before(self, optimizer)

        patch.setattr(model_cls, "on_before_optimizer_step", hook)
        try:
            model, trainer = tp.train_universal_pretraining(
                create_pretraining_config(**values), "PDB", "", str(out), "p", "r", ckpt_path=ckpt, resume_every=1)
        finally:
            patch.setattr(model_cls, "on_before_optimizer_step", before)
        run = SimpleNamespace(values=values, model=model, trainer=trainer, out=out, lr=lr)
        runs[name] = run
        return run

    try:
        yield SimpleNamespace(fit=fit, runs=runs, tmp=tmp, data=data)
    finally:
        torch.set_num_threads(threads)
        patch.undo()


def _csv_rows(out):
    path = sorted((out / "csv_logs").glob("version_*/metrics.csv"))[-1]
    return list(csv.DictReader(open(path)))


def _callbacks(run, kind):
    return [cb for cb in run.trainer.callbacks if isinstance(cb, kind)]


PLATEAU = {"metrics": [{"name": "val_total_loss", "mode": "min", "min_delta": 1000.0},
                       {"name": "val_protein_mlm/residue_identity_acc", "mode": "max", "min_delta": 1000.0}],
           "window_epochs": 2}
STABLE = {"lr_schedule_interval": "step", "lr_schedule_mode": "stable_decay", "lr_warmup_steps": 4,
          "lr_decay_epochs": 2, "lr_decay_floor_fraction": 0.1}


def test_default_configuration_trains_exactly_as_before(env):
    run = env.fit("default_off", 2)
    kinds = [type(cb).__name__ for cb in run.trainer.callbacks]
    assert "ConvergenceStopping" not in kinds and "EarlyStopping" in kinds
    assert not (run.out / STOP_RECORD_NAME).exists()
    assert not any(key.startswith("watch") for key in _csv_rows(run.out)[0])
    lr = run.values["lr"]
    warmup = pretraining_model.step_warmup_steps(2 * BATCHES, run.values["lr_warmup_fraction"])
    assert all(run.lr[step] == pytest.approx(lr * pretraining_model.step_lr_factor(step, 2 * BATCHES, warmup))
               for step in range(2 * BATCHES))


def test_convergence_ends_a_constant_lr_run_after_the_evaluation_epoch(env):
    run = env.fit("constant_stop", 8, lr_schedule_interval="step", lr_schedule_mode="constant", lr_warmup_steps=4,
                  convergence_stopping=PLATEAU)
    kinds = [type(cb).__name__ for cb in run.trainer.callbacks]
    assert "EarlyStopping" not in kinds                           # the several-metric rule replaces the loss-only one
    assert kinds.index("ConvergenceStopping") < kinds.index("MilestoneCheckpoint") < kinds.index("ResumeCheckpoint")
    assert (run.trainer.current_epoch, run.trainer.global_step) == (4, 4 * BATCHES)    # two windows of two epochs
    assert [run.lr[s] for s in range(4)] == pytest.approx([run.values["lr"] * f for f in (0.25, 0.5, 0.75, 1.0)])
    assert all(run.lr[s] == run.values["lr"] for s in range(4, 4 * BATCHES))
    record = read_stop_record(run.out)
    assert (record["reason"], record["completed_epochs"], record["global_step"]) == ("convergence", 4, 4 * BATCHES)
    assert record["decay"] is None and record["last_decision"]["converged"]
    final = torch.load(run.out / "epoch-004.ckpt", map_location="cpu", weights_only=False)   # the final checkpoint
    assert final["global_step"] == 4 * BATCHES and final["callbacks"][cs.STATE_KEY]["phase"] == "stopped"
    assert rc.epoch_boundary(final, BATCHES) == (4, [])
    rows = _csv_rows(run.out)                                      # the watched values exist offline, one per epoch
    watched = [row for row in rows if row.get("watch/val_total_loss")]
    assert len(watched) == 4 and [int(row["step"]) for row in watched] == [BATCHES * k for k in (1, 2, 3, 4)]
    assert any(row.get("watch_window_mean/val_total_loss") for row in rows)
    assert float(watched[-1]["watch/stale_windows"]) == 1.0


def test_stable_decay_is_started_by_convergence_and_ends_the_run_at_the_decay_end(env):
    run = env.fit("decay_stop", 12, convergence_stopping=PLATEAU, **STABLE)
    assert (run.trainer.current_epoch, run.trainer.global_step) == (6, 6 * BATCHES)       # decay: epochs 5 and 6
    peak = run.values["lr"]
    # stable until epoch 4; the LR of the first step after the trigger was set before it, the decay shows from the next
    assert run.lr[4 * BATCHES] == peak and run.lr[4 * BATCHES + 1] < peak
    decay = [run.lr[s] for s in range(4 * BATCHES + 1, 6 * BATCHES)]
    assert all(a > b for a, b in zip(decay, decay[1:])) and decay[-1] == pytest.approx(0.1 * peak)
    record = read_stop_record(run.out)
    assert record["reason"] == "convergence" and record["completed_epochs"] == 6
    assert record["decay"] == {"reason": "convergence", "start_step": 4 * BATCHES, "end_step": 6 * BATCHES}
    final = torch.load(run.out / "epoch-006.ckpt", map_location="cpu", weights_only=False)
    assert final["lr_schedulers"][0]["lr_lambdas"][0]["decay_start_step"] == 4 * BATCHES
    rows = [row for row in _csv_rows(run.out) if row.get("watch/val_total_loss")]
    assert len(rows) == 6                                           # the values are logged during the decay as well


def test_the_epoch_ceiling_starts_the_decay_when_no_metric_rule_is_configured(env):
    run = env.fit("ceiling_decay", 5, **STABLE)
    assert (run.trainer.current_epoch, run.trainer.global_step) == (5, 5 * BATCHES)
    assert run.lr[3 * BATCHES] == run.values["lr"] and run.lr[3 * BATCHES + 1] < run.values["lr"]
    assert run.lr[5 * BATCHES - 1] == pytest.approx(0.1 * run.values["lr"])
    record = read_stop_record(run.out)
    assert record["reason"] == "max_epochs" and record["decay"]["reason"] == "max_epochs"
    assert record["decay"]["start_step"] == 3 * BATCHES
    assert "EarlyStopping" in [type(cb).__name__ for cb in run.trainer.callbacks]     # no stop rule: config governs


def test_a_run_without_an_evaluation_ends_at_its_ceiling_with_no_early_stop(env):
    run = env.fit("ceiling_only", 3, lr_schedule_interval="step", lr_schedule_mode="constant", lr_warmup_steps=2,
                  convergence_stopping={**PLATEAU, "min_epochs": 100})
    assert run.trainer.current_epoch == 3
    record = read_stop_record(run.out)
    assert (record["reason"], record["completed_epochs"], record["decay"]) == ("max_epochs", 3, None)
    assert scaling.early_stop(run.out, SimpleNamespace(epochs=3)) is None


def test_resume_restores_history_decay_state_and_learning_rates_exactly(env):
    full = env.fit("rt_full", 4, lr_schedule_interval="step", lr_schedule_mode="constant", lr_warmup_steps=3,
                   convergence_stopping={**PLATEAU, "min_epochs": 100})
    resumed = env.fit("rt_resumed", 4, ckpt=str(full.out / "epoch-002.ckpt"), lr_schedule_interval="step",
                      lr_schedule_mode="constant", lr_warmup_steps=3, convergence_stopping={**PLATEAU, "min_epochs": 100})
    assert sorted(resumed.lr) == list(range(2 * BATCHES, 4 * BATCHES))
    assert all(resumed.lr[s] == full.lr[s] for s in resumed.lr)
    a, b = _callbacks(full, cs.ConvergenceStopping)[0], _callbacks(resumed, cs.ConvergenceStopping)[0]
    assert b.epochs == a.epochs == [1, 2, 3, 4] and b.history == a.history
    stable = env.fit("rt_stable", 6, convergence_stopping={**PLATEAU, "min_epochs": 100}, **STABLE)
    assert read_stop_record(stable.out)["decay"]["start_step"] == 4 * BATCHES          # ceiling 6 - decay 2
    midway = env.fit("rt_stable_resumed", 6, ckpt=str(stable.out / "epoch-002.ckpt"),
                     convergence_stopping={**PLATEAU, "min_epochs": 100}, **STABLE)
    assert all(midway.lr[s] == stable.lr[s] for s in midway.lr)
    assert read_stop_record(midway.out)["decay"] == read_stop_record(stable.out)["decay"]


def test_resume_with_other_stop_rule_or_schedule_settings_is_refused(env):
    base = {"lr_schedule_interval": "step", "lr_schedule_mode": "constant", "lr_warmup_steps": 3}
    source = env.runs["rt_full"].out / "epoch-002.ckpt"
    other_rule = {**PLATEAU, "min_epochs": 100, "window_epochs": 3}
    with pytest.raises(rc.ResumeIdentityError, match="convergence_stopping .* was recorded"):
        env.fit("rf_rule", 4, ckpt=str(source), convergence_stopping=other_rule, **base)
    with pytest.raises(rc.ResumeIdentityError, match="schedule settings changed"):
        env.fit("rf_schedule", 4, ckpt=str(source), convergence_stopping={**PLATEAU, "min_epochs": 100},
                **{**base, "lr_stable_fraction": 0.5})
    with pytest.raises(RuntimeError, match="stopped run is final"):
        env.fit("rf_stopped", 12, ckpt=str(env.runs["decay_stop"].out / "epoch-006.ckpt"),
                convergence_stopping=PLATEAU, **STABLE)

    with pytest.raises(rc.ResumeIdentityError, match="convergence_stopping .* null"):    # no callback in the request
        env.fit("rf_no_rule", 4, ckpt=str(source), **base)
    with pytest.raises(rc.ResumeIdentityError, match="cannot return to the cosine"):
        env.fit("rf_cosine", 4, ckpt=str(source), lr_schedule_interval="step")

    def inspect(path, **values):
        run = env.runs["rt_full"]
        merged = {**run.values, **values}
        with torch.device("meta"):
            counts = pretraining_model.PretrainingESAModel(create_pretraining_config(**merged)).parameter_counts()
        return rc.inspect_resume_checkpoint(path, expected_values=merged, expected_counts=counts,
                                            batches_per_epoch=BATCHES, seed=merged["seed"], lr=merged["lr"],
                                            epochs=4, milestones=())

    same = {"convergence_stopping": {**PLATEAU, "min_epochs": 100}, **base}
    assert inspect(source, **same).hard == []
    assert any("convergence_stopping" in p for p in inspect(source, **{**same, "convergence_stopping": other_rule}).hard)
    assert len(inspect(source, **{**same, "convergence_stopping": None}).hard) == 1      # one message, not two
    assert any("convergence_stopping" in p for p in inspect(source, **{**same, "convergence_stopping": None}).hard)
    assert any("schedule settings changed" in p for p in inspect(source, **{**same, "lr_warmup_steps": 9}).hard)
    assert any("cannot return to the cosine" in p for p in inspect(source, lr_schedule_mode="cosine",
                                                                    lr_warmup_steps=None, convergence_stopping=None).hard)


def test_a_cosine_checkpoint_continues_in_an_open_ended_mode_only_by_explicit_choice(env):
    cosine = env.fit("cos_src", 3, lr_schedule_interval="step")
    source = cosine.out / "epoch-002.ckpt"
    assert cosine.values.get("lr_schedule_mode", "cosine") == "cosine"
    constant = {"lr_schedule_interval": "step", "lr_schedule_mode": "constant", "lr_warmup_steps": 3,
                "lr_stable_fraction": 0.5}
    peak = cosine.values["lr"]

    def inspect(**values):
        merged = {**cosine.values, **values}
        with torch.device("meta"):
            counts = pretraining_model.PretrainingESAModel(create_pretraining_config(**merged)).parameter_counts()
        return rc.inspect_resume_checkpoint(source, expected_values=merged, expected_counts=counts,
                                            batches_per_epoch=BATCHES, seed=merged["seed"], lr=merged["lr"],
                                            epochs=5, milestones=())

    refused = inspect(**constant)
    assert any("lr_switch_from_cosine: true" in p for p in refused.hard)
    with pytest.raises(rc.ResumeIdentityError, match="lr_switch_from_cosine: true"):   # the plain trainer path as well
        env.fit("cos_refused", 4, ckpt=str(source), **constant)
    accepted = inspect(**constant, lr_switch_from_cosine=True)
    assert accepted.hard == [] and any("switches from cosine to constant" in n and "x" in n for n in accepted.notes)
    jump = env.fit("cos_jump", 4, ckpt=str(source), lr_switch_from_cosine=True, **constant)
    stored = cosine.lr[2 * BATCHES - 1]                                       # last LR before the checkpoint's step
    assert jump.lr[2 * BATCHES] == pytest.approx(cosine.lr[2 * BATCHES])      # first update: the checkpoint's own LR
    assert all(jump.lr[s] == pytest.approx(0.5 * peak) for s in range(2 * BATCHES + 1, 4 * BATCHES))
    ramp = env.fit("cos_ramp", 4, ckpt=str(source), lr_switch_from_cosine=True, lr_switch_ramp_steps=6, **constant)
    start, target = ramp.lr[2 * BATCHES], 0.5 * peak
    assert ramp.lr[2 * BATCHES + 3] == pytest.approx(start + (target - start) * 3 / 6)
    assert ramp.lr[2 * BATCHES + 6] == pytest.approx(target) and ramp.lr[3 * BATCHES] == pytest.approx(target)
    assert stored > 0


def test_a_real_fit_refuses_a_warmup_that_outlasts_the_decay_start_and_a_resume_beyond_it_is_accepted(env):
    settings = {**STABLE, "lr_warmup_steps": 2 * BATCHES + 1}
    with pytest.raises(RuntimeError, match=f"can begin at step {2 * BATCHES} "):
        env.fit("overlap", 4, **settings)
    source = env.fit("no_overlap", 5, **settings)                  # ceiling 5: the decay begins after epoch 3
    resumed = env.fit("beyond_warmup", 5, ckpt=str(source.out / "resume-epoch-004.ckpt"), **settings)
    assert sorted(resumed.lr) == list(range(4 * BATCHES, 5 * BATCHES))
    assert all(resumed.lr[s] == source.lr[s] for s in resumed.lr)


def test_switch_flag_on_a_fresh_run_is_refused(env):
    with pytest.raises(RuntimeError, match="first optimizer step"):
        env.fit("fresh_switch", 2, lr_schedule_interval="step", lr_schedule_mode="constant", lr_warmup_steps=2,
                lr_switch_from_cosine=True)


def test_a_misspelled_or_wrong_domain_metric_fails_at_fit_start(env):
    wrong = {"metrics": [{"name": "val_rna_mlm/nucleotide_idenity_acc", "mode": "max", "min_delta": 0.1}]}
    with pytest.raises(RuntimeError, match="not available at the end of epoch 1"):
        env.fit("typo", 2, lr_schedule_interval="step", lr_schedule_mode="constant", lr_warmup_steps=2,
                convergence_stopping=wrong)
    other = {"metrics": [{"name": "val_qm9_mlm/residue_identity_acc", "mode": "max", "min_delta": 0.1}]}
    with pytest.raises(ValueError, match="enabled domain"):
        env.fit("wrong_domain", 2, lr_schedule_interval="step", lr_schedule_mode="constant", lr_warmup_steps=2,
                convergence_stopping=other)


# ---------------------------------------------------------------------------------------------------------------
# Scaling driver
# ---------------------------------------------------------------------------------------------------------------

def _params(epochs=100, milestones=(25, 100)):
    return scaling.Params(size="30m", seed=1, lr=2.5e-4, epochs=epochs, milestones=tuple(milestones), eval_tasks="all",
                          heads="linear", run="r", pilot=False)


def test_scaling_reads_a_convergence_stop_as_a_finished_training(tmp_path):
    params = _params()
    assert scaling.early_stop(tmp_path, params) is None
    write_stop_record(tmp_path, {"reason": "convergence", "completed_epochs": 60, "global_step": 60 * 6400})
    record = scaling.early_stop(tmp_path, params)
    assert record["completed_epochs"] == 60
    effective = scaling.effective_params(params, record)
    assert (effective.epochs, effective.milestones) == (60, (25, 60))
    assert scaling.snapshot_name("r", effective.epochs) == scaling.snapshot_name("r", 60)
    assert scaling.selected_snapshots(effective, "all") == (25,)
    write_stop_record(tmp_path, {"reason": "max_epochs", "completed_epochs": 100, "global_step": 640000})
    assert scaling.early_stop(tmp_path, params) is None                        # ran to its planned end
    write_stop_record(tmp_path, {"reason": "convergence", "completed_epochs": 100, "global_step": 640000})
    assert scaling.early_stop(tmp_path, params) is None                        # converged exactly at the ceiling
    (tmp_path / STOP_RECORD_NAME).write_text("{")
    with pytest.raises(ValueError, match="not a valid stop record"):
        scaling.early_stop(tmp_path, params)


def test_training_problems_accepts_the_early_end_and_still_rejects_a_missing_one(tmp_path, monkeypatch):
    from core import scale_pilot_summary as pilot

    seen = {}

    def summarize(train_dir, expected, batches_per_epoch, first_version):
        seen["expected"] = expected
        return {"flags": [], "nonfinite": [], "last_val_step": expected - 1, "expected_steps": expected,
                "last_logged_step": expected - 1}

    monkeypatch.setattr(pilot, "summarize_run", summarize)
    config = SimpleNamespace(batches_per_epoch=6400)
    (tmp_path / "process.json").write_text(json.dumps({"pid": 5}))
    commands = SimpleNamespace(checkpoint_progress=lambda path: (59, 60 * 6400) if path.name == "epoch-060.ckpt"
                               else (24, 25 * 6400))
    for epoch in (25, 60):
        (tmp_path / f"epoch-{epoch:03d}.ckpt").write_bytes(b"x")
    params = _params()
    kwargs = dict(params=params, config=config, worker_pid=5, returncode=0, commands=commands, first_csv_version=0)
    problems, _ = scaling.training_problems(tmp_path, **kwargs)
    assert any("epoch-100.ckpt" in p and "missing" in p for p in problems)      # no stop record: epoch 100 is planned
    write_stop_record(tmp_path, {"reason": "convergence", "completed_epochs": 60, "global_step": 60 * 6400})
    problems, warnings = scaling.training_problems(tmp_path, **kwargs)
    assert problems == [] and seen["expected"] == 60 * 6400
    assert any("stop rule ended the run after 60 of 100 epochs" in w for w in warnings)
    write_stop_record(tmp_path, {"reason": "convergence", "completed_epochs": 60, "global_step": 12345})
    problems, _ = scaling.training_problems(tmp_path, **kwargs)
    assert any("records global_step 12345" in p for p in problems)
    (tmp_path / "epoch-060.ckpt").unlink()
    write_stop_record(tmp_path, {"reason": "convergence", "completed_epochs": 60, "global_step": 60 * 6400})
    problems, _ = scaling.training_problems(tmp_path, **kwargs)
    assert any("epoch-060.ckpt" in p and "missing" in p for p in problems)     # the final checkpoint must exist
