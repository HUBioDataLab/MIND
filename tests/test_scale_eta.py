"""Wall-time estimator on synthetic benchmark reports."""

import json

import pytest

from core import scale_eta as eta


def _report(path, *, p50=0.249, e2e_mean=None, cuda=True, failures=(), count=280):
    compute = {"count": count, "mean": p50, "median": p50, "min": p50 / 2, "max": p50 * 2, "p50": p50, "p90": p50 * 1.1}
    report = {"compute_step_seconds_after_warmup": compute, "cuda_available": cuda,
              "cuda_device_name": "Test GPU", "cuda_peak_memory_allocated_bytes": 10 * 1024 ** 3,
              "cuda_peak_memory_reserved_bytes": 12 * 1024 ** 3, "guard_failures": list(failures)}
    if e2e_mean is not None:
        report["end_to_end_inter_step_seconds_after_warmup"] = {"count": count, "mean": e2e_mean}
    path.write_text(json.dumps(report))
    return path


def test_calibration_run_gives_the_measured_epoch_time(tmp_path):
    estimate = eta.estimate_run(eta.load_report(_report(tmp_path / "r.json", p50=0.249)), epochs=100)
    central = estimate["bands"]["central"]
    # 6400 x 0.249 s x 1.18 + 336 s = 36.9 min, the value the factors were calibrated on
    assert central["epoch_minutes"] == pytest.approx((6400 * 0.249 * 1.18 + 336) / 60)
    assert central["epoch_minutes"] == pytest.approx(36.9, abs=0.1)
    assert central["run_hours"] == pytest.approx(100 * central["epoch_minutes"] / 60)
    assert central["run_days"] == pytest.approx(central["run_hours"] / 24)


def test_bands_are_ordered_and_follow_their_factors(tmp_path):
    report = eta.load_report(_report(tmp_path / "r.json", p50=0.4))
    bands = eta.estimate_run(report, epochs=50, batches_per_epoch=1000)["bands"]
    assert bands["low"]["run_hours"] < bands["central"]["run_hours"] < bands["high"]["run_hours"]
    assert bands["low"]["data_factor"] == 1.0 and bands["central"]["data_factor"] == eta.DATA_FACTOR
    assert bands["high"]["data_factor"] == pytest.approx(eta.DATA_FACTOR * eta.CONTENTION)
    assert bands["low"]["epoch_minutes"] == pytest.approx((1000 * 0.4 + 336) / 60)


def test_a_larger_measured_end_to_end_ratio_replaces_the_calibrated_factor(tmp_path):
    report = eta.load_report(_report(tmp_path / "r.json", p50=0.5, e2e_mean=0.75))
    estimate = eta.estimate_run(report, epochs=10)
    assert estimate["measured_data_ratio"] == pytest.approx(1.5)
    assert estimate["bands"]["central"]["data_factor"] == pytest.approx(1.5)
    smaller = eta.estimate_run(eta.load_report(_report(tmp_path / "s.json", p50=0.5, e2e_mean=0.51)), epochs=10)
    assert smaller["bands"]["central"]["data_factor"] == eta.DATA_FACTOR


def test_series_wall_runs_in_waves_over_the_gpus():
    two = eta.series_wall(100.0, runs=2, gpus=2)
    assert (two["waves"], two["wall_hours"], two["gpu_hours"]) == (1, 100.0, 200.0)
    one = eta.series_wall(100.0, runs=2, gpus=1)
    assert (one["waves"], one["wall_hours"], one["wall_days"]) == (2, 200.0, pytest.approx(200 / 24))
    assert eta.series_wall(10.0, runs=2, gpus=8)["waves"] == 1
    assert eta.series_wall(10.0, runs=3, gpus=2)["waves"] == 2
    with pytest.raises(eta.EtaError):
        eta.series_wall(10.0, runs=2, gpus=0)


def test_step_time_limit_of_the_run_length_target():
    limit = eta.max_step_seconds_for(96, 100, 6400, 1.18, 336)
    assert limit == pytest.approx(0.413, abs=0.001)
    assert eta.max_step_seconds_for(96, 50, 6400, 1.18, 336) == pytest.approx(0.871, abs=0.001)


def test_unusable_reports_are_refused(tmp_path):
    with pytest.raises(eta.EtaError, match="without CUDA"):
        eta.load_report(_report(tmp_path / "cpu.json", cuda=False))
    with pytest.raises(eta.EtaError, match="failed its own checks"):
        eta.load_report(_report(tmp_path / "bad.json", failures=["non-finite loss"]))
    with pytest.raises(eta.EtaError, match="no usable"):
        eta.load_report(_report(tmp_path / "empty.json", count=0))
    (tmp_path / "list.json").write_text("[]")
    with pytest.raises(eta.EtaError, match="not a benchmark report"):
        eta.load_report(tmp_path / "list.json")
    report = eta.load_report(_report(tmp_path / "ok.json"))
    for kwargs in ({"epochs": 0}, {"epochs": 1, "data_factor": 0.9}, {"epochs": 1, "contention": 0.5}):
        with pytest.raises(eta.EtaError):
            eta.estimate_run(report, **kwargs)


def test_cli_prints_assumptions_bands_and_the_series(tmp_path, capsys):
    path = _report(tmp_path / "r.json", p50=0.45, e2e_mean=0.5)
    assert eta.main(["--report", str(path), "--epochs", "100", "--gpus", "2", "--target-hours", "96"]) == 0
    out = capsys.readouterr().out
    for text in ("ASSUMPTIONS", "ONE RUN", "SERIES OF 2 RUNS ON 2 CONCURRENT GPU(S)", "low", "central", "high",
                 "not included: start-up", "contention 1.55", "TARGET 96 h", "allocated 10.0 GB"):
        assert text in out, text
    assert "does not fit" in out  # 0.45 s per step is above the 413 ms limit
    assert eta.main(["--report", str(path), "--gpus", "1"]) == 0
    assert "2      " in capsys.readouterr().out.split("SERIES")[1]


def test_cli_reports_errors_with_a_nonzero_exit(tmp_path, capsys):
    assert eta.main(["--report", str(_report(tmp_path / "cpu.json", cuda=False))]) == 1
    assert "ERROR" in capsys.readouterr().err
    assert eta.main(["--report", str(_report(tmp_path / "ok.json")), "--gpus", "0"]) == 1
    assert capsys.readouterr().out == ""
