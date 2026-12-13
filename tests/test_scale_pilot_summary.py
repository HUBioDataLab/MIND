"""Pilot summary of offline CSV metrics, on synthetic runs."""

import csv
import json
import math

import pytest

from core import scale_pilot_summary as pilot

COLUMNS = ["epoch", "step", "lr-AdamW8bit", "grad_norm_before_clip", "grad_clipped_step", "grad_clipped_epoch",
           "train_total_loss_step", "train_total_loss_epoch", "val_total_loss"]


def _write_version(run, version, rows):
    directory = run / "csv_logs" / f"version_{version}"
    directory.mkdir(parents=True)
    with open(directory / "metrics.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in COLUMNS})


def _make_run(tmp_path, name, *, lr=5e-4, steps=20, val=(1.0, 0.8), train=None, grad=None, clipped=None,
              epochs=1, argv=True, version=0, final_step=None):
    """``steps`` training rows, then one validation row per ``val`` entry at the end."""
    run = tmp_path / name
    rows = []
    for step in range(steps):
        rows.append({"epoch": 0, "step": step, "lr-AdamW8bit": lr * (step + 1) / steps,
                     "grad_norm_before_clip": (grad[step] if grad else 1.0 + step),
                     "grad_clipped_step": (clipped[step] if clipped else float(step % 2)),
                     "train_total_loss_step": (train[step] if train else 2.0 - 0.01 * step)})
    for index, value in enumerate(val):
        rows.append({"epoch": 0, "step": steps if final_step is None else final_step + index,
                     "val_total_loss": value})
    _write_version(run, version, rows)
    if argv:
        (run / "process.json").write_text(json.dumps(
            {"argv": ["train_pretrain.py", "--max-epochs", str(epochs), "--lr", repr(lr)]}))
    return run


def _name(item):
    return item["run"].rsplit("/", 1)[-1]


def _summary(run, **kwargs):
    return pilot.summarize_run(run, expected=kwargs.pop("expected", 20), **kwargs)


def test_statistics_of_one_finished_run(tmp_path):
    run = _make_run(tmp_path, "r", lr=5e-4, val=(1.0, 0.7, 0.75))
    summary = _summary(run)
    assert summary["status"] == "ok" and not summary["flagged"] and summary["flags"] == []
    assert summary["lr"] == 5e-4 and summary["lr_source"] == "cli"
    assert summary["last_logged_step"] == 20
    assert summary["final_val_loss"] == 0.75 and summary["min_val_loss"] == 0.7 and summary["val_count"] == 3
    # grad norms 1..20, nearest-rank percentiles
    assert summary["grad_norm_p50"] == 10.0 and summary["grad_norm_p90"] == 18.0
    assert summary["clipped_fraction"] == pytest.approx(0.5)


def test_table_is_sorted_by_final_validation_loss(tmp_path):
    runs = [_make_run(tmp_path, "a", lr=1e-3, val=(0.9,)), _make_run(tmp_path, "b", lr=5e-4, val=(0.7,)),
            _make_run(tmp_path, "c", lr=2.5e-4, val=(0.8,))]
    summaries = [_summary(run) for run in runs]
    order = [_name(item) for item in sorted(summaries, key=pilot.sort_key)]
    assert order == ["b", "c", "a"]
    table = pilot.format_table(summaries).splitlines()
    assert table[0].split()[:3] == ["rank", "run", "lr"]
    assert [line.split()[1] for line in table[1:]] == ["b", "c", "a"]


def test_equal_final_loss_resolves_to_the_lower_learning_rate(tmp_path):
    runs = [_make_run(tmp_path, "high", lr=1e-3, val=(0.8,)), _make_run(tmp_path, "low", lr=2.5e-4, val=(0.8,)),
            _make_run(tmp_path, "mid", lr=5e-4, val=(0.8,))]
    order = [_name(item) for item in sorted((_summary(run) for run in runs), key=pilot.sort_key)]
    assert order == ["low", "mid", "high"]
    # a difference below the rounding of the loss is a tie as well
    near = [_make_run(tmp_path, "n_high", lr=1e-3, val=(0.8000001,)),
            _make_run(tmp_path, "n_low", lr=2.5e-4, val=(0.8000003,))]
    assert [_name(i) for i in sorted((_summary(r) for r in near), key=pilot.sort_key)] == ["n_low", "n_high"]


def test_nonfinite_values_mark_the_run_diverged_and_sort_it_last(tmp_path):
    bad_grad = [1.0] * 19 + [float("inf")]
    nan_loss = [1.0] * 10 + [float("nan")] + [1.0] * 9
    good = _make_run(tmp_path, "good", lr=5e-4, val=(0.9,))
    inf_grad = _make_run(tmp_path, "inf_grad", lr=1e-3, val=(0.1,), grad=bad_grad)
    nan_train = _make_run(tmp_path, "nan_train", lr=2e-3, val=(0.2,), train=nan_loss)
    nan_val = _make_run(tmp_path, "nan_val", lr=4e-3, val=(0.5, float("nan")))
    summaries = {_name(s): s for s in map(_summary, (good, inf_grad, nan_train, nan_val))}
    assert summaries["good"]["status"] == "ok"
    for name, what in (("inf_grad", "grad_norm"), ("nan_train", "train_loss"), ("nan_val", "val_loss")):
        assert summaries[name]["status"] == "DIVERGED" and summaries[name]["nonfinite"] == [what]
        assert summaries[name]["flagged"]
    assert summaries["nan_val"]["min_val_loss"] == 0.5
    assert [_name(s) for s in sorted(summaries.values(), key=pilot.sort_key)][0] == "good"
    assert math.isfinite(summaries["inf_grad"]["grad_norm_p90"])


def test_unfinished_run_is_flagged_from_the_command_line_epochs(tmp_path):
    short = _make_run(tmp_path, "short", steps=10, epochs=1, val=(0.5,))
    done = _make_run(tmp_path, "done", steps=10, epochs=1, val=(0.9,))
    summary = pilot.summarize_run(short, batches_per_epoch=20)
    assert summary["expected_steps"] == 20 and summary["status"] == "UNFINISHED" and summary["flagged"]
    assert pilot.summarize_run(done, batches_per_epoch=10)["status"] == "ok"
    order = [_name(i) for i in sorted([pilot.summarize_run(short, batches_per_epoch=20),
                                           pilot.summarize_run(done, batches_per_epoch=10)], key=pilot.sort_key)]
    assert order == ["done", "short"]


def test_missing_process_record_leaves_the_length_unknown(tmp_path):
    run = _make_run(tmp_path, "noproc", argv=False, lr=5e-4)
    summary = pilot.summarize_run(run)
    assert summary["status"] == "LENGTH_UNKNOWN" and summary["flags"] == ["LENGTH_UNKNOWN"] and not summary["flagged"]
    assert summary["lr_source"] == "csv" and summary["lr"] == pytest.approx(5e-4)
    assert pilot.summarize_run(run, expected=20)["status"] == "ok"


def test_validation_and_train_spikes(tmp_path):
    val_spike = _make_run(tmp_path, "vs", val=(1.0, 0.9, 1.5))
    assert _summary(val_spike)["status"] == "SPIKE" and _summary(val_spike)["val_spikes"] == 1
    mild = _make_run(tmp_path, "mild", val=(1.0, 0.9, 1.2))
    assert _summary(mild)["status"] == "ok"
    train = [1.0] * 30
    train[25] = 10.0
    spike = _make_run(tmp_path, "ts", steps=30, train=train, val=(0.9,))
    summary = _summary(spike, expected=30)
    assert summary["train_spikes"] == 1 and summary["status"] == "SPIKE" and "TRAIN_SPIKE" in summary["flags"]
    # a spike threshold is a flag setting
    assert _summary(spike, expected=30, train_spike_factor=20.0)["status"] == "ok"


def test_run_without_validation_is_flagged(tmp_path):
    summary = _summary(_make_run(tmp_path, "nv", val=()))
    assert summary["status"] == "NO_VAL" and summary["final_val_loss"] is None and summary["flagged"]
    assert [_name(i) for i in sorted([summary, _summary(_make_run(tmp_path, "v", val=(0.9,)))],
                                         key=pilot.sort_key)] == ["v", "nv"]


def test_resumed_versions_are_read_in_numeric_order(tmp_path):
    run = _make_run(tmp_path, "res", steps=10, val=(0.9,), version=2)
    rows = [{"epoch": 1, "step": 10 + i, "grad_norm_before_clip": 5.0, "grad_clipped_step": 1.0,
             "train_total_loss_step": 1.0} for i in range(10)] + [{"epoch": 1, "step": 20, "val_total_loss": 0.6}]
    _write_version(run, 10, rows)  # version_10 sorts after version_2 numerically, before it as text
    summary = _summary(run)
    assert summary["final_val_loss"] == 0.6 and summary["last_logged_step"] == 20 and summary["status"] == "ok"


def test_lr_falls_back_to_the_logged_peak_and_equals_form_is_parsed(tmp_path):
    run = _make_run(tmp_path, "eq", lr=1e-3, argv=False)
    (run / "process.json").write_text(json.dumps({"argv": ["x", "--lr=2.5e-4", "--max-epochs=1"]}))
    assert _summary(run)["lr"] == 2.5e-4
    assert pilot.expected_steps({"argv": ["--max-epochs=3"]}, None, 100) == 300
    assert pilot.expected_steps({"argv": []}, None, 100) is None


def test_missing_metrics_and_bad_cells_fail_loud(tmp_path):
    with pytest.raises(pilot.PilotSummaryError, match="no csv_logs"):
        pilot.summarize_run(tmp_path / "nothing")
    run = tmp_path / "empty"
    _write_version(run, 0, [])
    with pytest.raises(pilot.PilotSummaryError, match="no rows"):
        pilot.summarize_run(run)
    broken = _make_run(tmp_path, "broken")
    path = broken / "csv_logs" / "version_0" / "metrics.csv"
    path.write_text(path.read_text().replace("val_total_loss", "val_total_loss", 1).replace(",0.8\n", ",abc\n"))
    with pytest.raises(pilot.PilotSummaryError, match="non-numeric"):
        pilot.summarize_run(broken, expected=20)


def test_cli_prints_one_row_per_run(tmp_path, capsys):
    a = _make_run(tmp_path, "a", lr=1e-3, val=(0.9,))
    b = _make_run(tmp_path, "b", lr=5e-4, val=(0.7,))
    assert pilot.main(["--run", str(a), "--run", str(b), "--expected-steps", "20"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3 and lines[1].split()[1] == "b" and lines[2].split()[1] == "a"
    assert "ok" in lines[1].split()


def test_a_validation_older_than_the_last_planned_step_is_unfinished(tmp_path):
    run = _make_run(tmp_path, "stale", steps=20, val=(1.0,), final_step=9, argv=False)   # validated at step 9 of 20
    summary = pilot.summarize_run(run, expected=20)
    assert "NO_FINAL_VAL" in summary["flags"] and summary["status"] == "UNFINISHED" and summary["flagged"]
    assert summary["last_val_step"] == 9
    done = pilot.summarize_run(_make_run(tmp_path, "full", steps=20, val=(1.0,), final_step=19, argv=False),
                               expected=20)
    assert "NO_FINAL_VAL" not in done["flags"] and not done["flagged"]


def test_first_version_takes_the_terminal_validation_only_from_the_judged_attempt(tmp_path):
    run = _make_run(tmp_path, "resumed", steps=20, val=(0.9,), final_step=19)       # version_0: terminal validation
    _write_version(run, 1, [{"epoch": 0, "step": 19, "train_total_loss_step": 0.5}])  # version_1: a last train row
    assert _summary(run)["status"] == "ok"                                           # all versions: the old pass
    summary = _summary(run, first_version=1)
    assert "NO_VAL" in summary["flags"] and summary["flagged"] and summary["final_val_loss"] is None
    _write_version(run, 2, [{"epoch": 0, "step": 5, "val_total_loss": 0.7}])
    summary = _summary(run, first_version=2)
    assert "NO_FINAL_VAL" in summary["flags"] and summary["last_val_step"] == 5
    with pytest.raises(pilot.PilotSummaryError, match="no metrics row"):
        _summary(run, first_version=3)
    assert pilot.next_version(run) == 3 and pilot.next_version(tmp_path / "none") == 0
