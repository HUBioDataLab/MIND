"""Parameter counts and architecture tag travel from the snapshot card into the ledger."""

import json

from downstream import ledger
from downstream.common import registry
from ledger_helpers import SHA_A, card, ec_metrics, write_probe
from test_downstream_registry import _fake_checkpoint

SIZE_FIELDS = ("model_params_downstream_encoder", "model_params_total", "model_arch_tag")


def _rows(root, **where):
    return [r for r in ledger.read_records(root, "measurements") if all(r.get(k) == v for k, v in where.items())]


def _snapshot_with_probes(tmp_path):
    outputs, root = tmp_path / "outputs", tmp_path / "results"
    dest = registry.snapshot_model(_fake_checkpoint(tmp_path / "run"), "snap", root=outputs)
    sha = json.loads((dest / "card.json").read_text())["sha256"]
    write_probe(outputs, ec_metrics("snap", 0, 0.5), sha=sha)
    write_probe(outputs, ec_metrics("snap.random_init", 0, 0.3), sha=sha, random_init=True)
    return outputs, root, dest, sha


def test_rows_and_models_carry_counts_of_a_real_snapshot(tmp_path):
    outputs, root, dest, sha = _snapshot_with_probes(tmp_path)
    ledger.ingest(root, outputs_root=outputs, command="test")
    ledger.verify(root)
    counts = json.loads((dest / "card.json").read_text())["param_counts"]
    model, = ledger.read_records(root, "models")
    assert model["param_counts"] == counts and model["arch"]["tag"] == "W32-L2"
    assert model["arch"]["graph_dim"] == 32 and model["arch"]["layer_types"] == ["M", "S"]
    for key in ("snap", "snap.random_init"):
        rows = _rows(root, model_key=key)
        assert rows
        for row in rows:
            assert row["model_params_downstream_encoder"] == counts["downstream_encoder"]
            assert row["model_params_total"] == counts["total"] and row["model_arch_tag"] == "W32-L2"
    assert _rows(root, model_key="snap.random_init")[0]["model_kind"] == "mind_random_init"


def test_old_card_and_old_rows_read_null(tmp_path):
    outputs, root = tmp_path / "outputs", tmp_path / "results"
    card(outputs, "model_a", SHA_A)  # a card written before the size fields existed
    write_probe(outputs, ec_metrics("model_a", 0, 0.5))
    ledger.ingest(root, outputs_root=outputs, command="test")
    ledger.verify(root)
    model, = ledger.read_records(root, "models")
    assert model["param_counts"] is None and model["arch"] is None
    for row in _rows(root):
        assert all(row[field] is None for field in SIZE_FIELDS)
    old_row = {key: value for key, value in _rows(root)[0].items() if key not in SIZE_FIELDS}
    assert all(old_row.get(field) is None for field in SIZE_FIELDS)
    assert ledger.SCHEMA_VERSION == 1


def test_reingesting_a_snapshot_with_counts_adds_nothing(tmp_path):
    outputs, root, dest, sha = _snapshot_with_probes(tmp_path)
    ledger.ingest(root, outputs_root=outputs, command="test")
    again = ledger.ingest(root, outputs_root=outputs, command="test")
    assert again["rows_added"] == 0
