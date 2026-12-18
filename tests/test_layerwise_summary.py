"""Layer-wise probe summary: primary-cell extraction, decision rule, sanity check and written tables (synthetic results)."""

import csv
import json

import pytest

from downstream import ledger, layerwise_summary as lw
from ledger_helpers import ec_metrics, fold_metrics, molnet_reg_metrics

CATALOG = ledger.load_catalog()
LAST = 6
MODELS = [lw.ModelSpec("short", "m_short", "short"), lw.ModelSpec("long", "m_long", "long"),
          lw.ModelSpec("rand", "m_long.random_init", "untrained")]


def _write(root, metrics, depth, pooling=None):
    pooling = pooling or f"mean_atoms_d{depth}"
    out = root / "downstream" / metrics["task"] / metrics["model_id"] / f"{metrics['protocol']}.{pooling}" / f"seed{metrics['seed']}"
    out.mkdir(parents=True)
    (out / "metrics.json").write_text(json.dumps(dict(metrics, pooling=pooling)))


def _ec(root, model_id, values, *, head="mlp", seed=0):
    for depth, value in enumerate(values):
        _write(root, ec_metrics(model_id, seed, value, protocol=f"{head}_probe"), depth)


def test_primary_cells_follow_the_ledger_catalog(tmp_path):
    _write(tmp_path, ec_metrics("m", 0, 0.5, protocol="mlp_probe"), 3)
    _write(tmp_path, fold_metrics("m", 0, (0.2, 0.3, 0.7)), 3)
    _write(tmp_path, molnet_reg_metrics("m", 0, 1.25), 3)
    path = lambda task, head="mlp": tmp_path / "downstream" / task / "m" / f"{head}_probe.mean_atoms_d3" / "seed0" / "metrics.json"  # noqa: E731
    ec = lw.primary_cell(path("ec"), CATALOG)
    assert (ec["metric"], ec["direction"]) == ("fmax", "higher") and ec["value"] == pytest.approx(0.5)
    fold = lw.primary_cell(path("fold"), CATALOG)
    assert fold["metric"] == "accuracy" and fold["value"] == pytest.approx((0.2 + 0.3 + 0.7) / 3)
    esol = lw.primary_cell(path("mn_esol"), CATALOG)
    assert (esol["metric"], esol["direction"]) == ("rmse", "lower") and esol["value"] == pytest.approx(1.25)


def _cells(trained_short, trained_long, random):
    rows = []
    for model, values in zip(MODELS, (trained_short, trained_long, random)):
        for depth, value in enumerate(values):
            rows.append({"model": model.label, "task": "ec", "head": "mlp", "depth": depth, "value": value,
                         "metric": "fmax", "direction": "higher", "probe_seed": 0})
    return lw.cell_means(rows)


def test_decision_rule_verdicts():
    flat = [0.2] * 6 + [0.5]
    middle_gain = [0.2, 0.3, 0.4, 0.6, 0.5, 0.45, 0.5]  # depth 3 beats depth 6 by 0.1 = 5 noise units of 0.02
    verdict = lw.decide(_cells(middle_gain, middle_gain, flat), MODELS, "ec", "mlp", LAST, 0.02)
    assert verdict["verdict"] == "READOUT PROBLEM" and verdict["best_middle_depth"] == 3
    assert verdict["trained_gain"]["long"] == pytest.approx(5.0)
    same_for_random = lw.decide(_cells(middle_gain, middle_gain, middle_gain), MODELS, "ec", "mlp", LAST, 0.02)
    assert same_for_random["verdict"].startswith("NOT SPECIFIC TO TRAINING")
    mixed = lw.decide(_cells(flat, middle_gain, flat), MODELS, "ec", "mlp", LAST, 0.02)
    assert mixed["verdict"].startswith("MIXED")
    best_last = [0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5]  # last depth best: no middle depth gains anything
    none = lw.decide(_cells(best_last, best_last, flat), MODELS, "ec", "mlp", LAST, 0.02)
    assert none["verdict"] == "NO READOUT PROBLEM"
    within_noise = [0.5] * 4 + [0.51, 0.5, 0.5]  # +0.01 = 0.5 noise unit
    assert lw.decide(_cells(within_noise, within_noise, flat), MODELS, "ec", "mlp", LAST, 0.02)["verdict"] == "NO READOUT PROBLEM"


def test_decision_rule_flips_the_sign_for_lower_is_better_and_reports_missing_cells():
    rows = []
    for model, values in zip(MODELS, ([1.0, 0.8, 0.9, 0.9, 0.9, 0.9, 0.9], [1.0, 0.8, 0.9, 0.9, 0.9, 0.9, 0.9],
                                      [1.3] * 7)):
        for depth, value in enumerate(values):
            rows.append({"model": model.label, "task": "mn_esol", "head": "mlp", "depth": depth, "value": value,
                         "metric": "rmse", "direction": "lower", "probe_seed": 0})
    verdict = lw.decide(lw.cell_means(rows), MODELS, "mn_esol", "mlp", LAST, 0.04)
    assert verdict["verdict"] == "READOUT PROBLEM" and verdict["best_middle_depth"] == 1
    assert verdict["trained_gain"]["long"] == pytest.approx(2.5)  # (0.9 - 0.8) / 0.04
    incomplete = lw.decide({k: v for k, v in lw.cell_means(rows).items() if k[0] != "rand"}, MODELS, "mn_esol", "mlp", LAST, 0.04)
    assert incomplete["verdict"] == "INCOMPLETE" and "rand depth 0" in incomplete["detail"]


def test_main_writes_tables_and_checks_the_last_depth_against_earlier_results(tmp_path, capsys):
    root, earlier, out = tmp_path / "root", tmp_path / "earlier", tmp_path / "out"
    middle_gain = [0.2, 0.3, 0.4, 0.6, 0.5, 0.45, 0.5]
    for model_id, values in (("m_short", middle_gain), ("m_long", middle_gain), ("m_long.random_init", [0.2] * 6 + [0.3])):
        _ec(root, model_id, values)
    # earlier result of m_long at the same seed: equal; of m_short: differs by more than one probe sd (0.0025)
    _write(earlier, ec_metrics("m_long", 0, 0.5, protocol="mlp_probe"), 0, pooling="mean_atoms")
    _write(earlier, ec_metrics("m_short", 0, 0.51, protocol="mlp_probe"), 0, pooling="mean_atoms")
    noise = tmp_path / "noise.json"
    noise.write_text(json.dumps({"ec/mlp": {"s_t": 0.02, "probe_sd": 0.0025}}))
    args = ["--root", str(root), "--out", str(out), "--tasks", "ec", "--heads", "mlp", "--noise-units", str(noise),
            "--model", "short:m_short:short", "--model", "long:m_long:long", "--model", "rand:m_long.random_init:untrained",
            "--reference", f"long={earlier}", "--reference", f"short={earlier}"]
    assert lw.main(args) == 0
    text = capsys.readouterr().out
    assert "VERDICT ec/mlp: READOUT PROBLEM" in text and "WARNING sanity check: short ec mlp seed 0" in text
    assert text.count("WARNING sanity check") == 1  # only the short model's earlier result is off
    with open(out / "results_long.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == ["model", "task", "head", "depth", "metric", "probe_seed", "value"]
    assert len(rows) == 3 * 7
    markdown = (out / "summary.md").read_text()
    for needle in ("READOUT PROBLEM", "Decision rule", "Short vs long training", "EXACT", "WARNING", "| long (long) |"):
        assert needle in markdown
    assert "None." in markdown.split("## Missing cells")[1]
    # a missing depth is listed, not filled
    (root / "downstream" / "ec" / "m_long" / "mlp_probe.mean_atoms_d2" / "seed0" / "metrics.json").unlink()
    assert lw.main(args) == 0
    assert "long ec mlp depth 2 seed 0" in (out / "summary.md").read_text()
