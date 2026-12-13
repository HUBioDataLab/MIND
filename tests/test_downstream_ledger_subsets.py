"""``downstream.ledger_subsets``: stored test predictions rescored on the targets without pretraining overlap.

RSR runs are synthetic probe trees (``ledger_helpers``) whose metrics are computed by the task's own function, so the
reproduction check passes; the RNA-ligand case uses the real probe on the synthetic release of the rnalig tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from downstream import ledger, ledger_compare, ledger_report, ledger_subsets as LS
from downstream.common import metrics as M
from ledger_helpers import SHA_A, SHA_B, card, write_probe
from test_downstream_rnalig import pair_results, processed, tree  # noqa: F401  (fixtures of the RNA-ligand case)

PUZZLES = ("p18", "p19", "p20", "p21")
DECOYS = 40


def _levels(**hits):
    return {key: hits.get(key, []) for key in ("1.00", "0.90", "0.80", "0.70")}


CORPUS = {"plan": "/data/rna/plan.csv", "chains": 12, "chains_by_split": {"train": 8, "val": 2, "test": 2}}


def _audit(path, *, mode="exhaustive", drop=(), all_hit=False, change=None):
    rows = [{"query": "test|p18|v0|full", "splits_by_level": _levels(**{"1.00": ["train"], "0.90": ["train"],
                                                                         "0.80": ["train"], "0.70": ["train"]})},
            {"query": "test|p19|v0|full", "splits_by_level": _levels(**{"0.80": ["test"], "0.70": ["test"]})},
            {"query": "test|p20|v0|full", "splits_by_level": _levels(**{"0.70": ["train"]})},
            {"query": "test|p21|v0|full", "splits_by_level": _levels()},
            {"query": "val|p21|v0|full", "splits_by_level": _levels(**{"1.00": ["train"]})}]
    if all_hit:
        for row in rows:
            row["splits_by_level"]["0.80"] = ["train"]
    rows = [row for row in rows if row["query"].split("|")[1] not in drop or not row["query"].startswith("test|")]
    record = {"mode": mode, "min_coverage": 0.9, "levels": [1.0, 0.9, 0.8, 0.7], "queries": len(rows),
              "reference_audit": dict(CORPUS), "rows": rows}
    path.write_text(json.dumps(change(record) if change else record))
    return path


def _rsr_run(outputs, model, seed, sha, quality, revision="rev_v2"):
    rng = np.random.default_rng(100 * seed + int(quality * 10))
    chains = [f"{p}/{i:06d}" for p in PUZZLES for i in range(DECOYS)]
    groups = np.array([c.split("/")[0] for c in chains])
    # one test set: the same targets in every run (rounded, so some are tied)
    labels = np.random.default_rng(7).uniform(2, 20, len(chains)).round(1).astype(np.float32)
    scores = (labels + rng.normal(0, 1 / quality, len(chains))).astype(np.float32)
    test = M.evaluate_ranking_regression(labels, scores, groups)
    metrics = {"task": "rsr", "kind": "ranking_regression", "model_id": model, "protocol": "mlp_probe",
               "pooling": "mean_atoms", "seed": seed, "best_epoch": 3, "split_tag": None, "representation": None,
               "val": test, "test": test,
               "target_standardization": {"mean": [10.0], "std": [5.0], "primary_metric": "spearman_rho"}}
    predictions = {"test_chains": np.array(chains), "test_scores": scores, "test_labels": labels.reshape(-1, 1),
                   "valid_scores": scores}
    return write_probe(outputs, metrics, sha=sha, predictions=predictions, revision=revision)


@pytest.fixture()
def rsr(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    card(outputs, "model_b", SHA_B)
    dirs = {(m, s): _rsr_run(outputs, m, s, sha, q) for m, sha, q in (("model_a", SHA_A, 0.5), ("model_b", SHA_B, 0.2))
            for s in (0, 1, 2)}
    ledger.ingest(root, outputs_root=outputs, command="test")
    return root, dirs, _audit(tmp_path / "audit.json")


def _run(root, audit, out, *extra, level="0.8"):
    return LS.main(["--results-root", str(root), "--task", "rsr", "--audit", str(audit), "--level", level,
                    "--models", "model_a", "model_b", "--control", "model_b", "--n-boot", "200",
                    "--output-dir", str(out), *extra])


def _subset_rows(root, name="test_nonoverlap_ge80"):
    return [r for r in ledger.read_records(root, "measurements") if r["eval_split"] == name]


def _fingerprint_sets(rows):
    """Data fingerprint inputs keyed by source file, computed from every row as a reader without the parent rule does."""
    found = {}
    for row in rows:
        found.setdefault((row["source_metrics_path"], row["source_metrics_sha256"]), set()).add(
            (row["eval_split"], row["eval_processed_sha256"]))
    return found


def test_subset_rows_are_the_task_metric_on_the_kept_puzzles(rsr, tmp_path):
    root, dirs, audit = rsr
    before = _fingerprint_sets(ledger.read_records(root, "measurements"))
    assert _run(root, audit, tmp_path / "out") == 0
    rows = _subset_rows(root)
    assert len(rows) == 2 * 3 * 7 and ledger.verify(root)
    after = _fingerprint_sets(ledger.read_records(root, "measurements"))
    assert {key: after[key] for key in before} == before           # no ingested file gains an eval split
    for row in rows:
        parent = row["rescored_subset"]
        assert row["source_metrics_path"] == str((dirs[row["model_key"], row["run_seed"]] / "predictions.npz").resolve())
        assert row["source_metrics_sha256"] == ledger.sha256_path(Path(row["source_metrics_path"]))
        assert parent["parent_metrics_path"] == str((dirs[row["model_key"], row["run_seed"]] / "metrics.json").resolve())
        assert (parent["parent_metrics_path"], parent["parent_metrics_sha256"]) in before
        with np.load(dirs[row["model_key"], row["run_seed"]] / "predictions.npz") as data:
            groups = np.array([c.split("/")[0] for c in data["test_chains"]])
            keep = np.isin(groups, ["p20", "p21"])
            expected = M.evaluate_ranking_regression(data["test_labels"].reshape(-1)[keep], data["test_scores"][keep],
                                                     groups[keep])[row["subset"]][row["metric"]]
        assert row["value"] == pytest.approx(expected, abs=1e-12) and row["n_samples"] == 2 * DECOYS
        definition = row["rescored_subset"]
        assert definition["kept_targets"] == ["p20", "p21"] and definition["removed_targets"] == ["p18", "p19"]
        assert definition["audit_sha256"] == ledger.sha256_path(audit) and definition["equals_full_set"] is False
        assert row["is_primary"] is False and "predictions_sha256=" in row["recomputed_from"]
        if row["metric"] in ("spearman_rho", "pearson_r"):
            ci = row["context"]["bootstrap"]["decoys"]
            assert ci["ci95_low"] <= ci["ci95_high"] and ci["n_boot"] == 200 and ci["n_failed"] == 0
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    cell = next(c for c in summary["splits"]["None"]["cells"]
                if (c["model"], c["block"], c["metric"]) == ("model_a", "mean_per_puzzle", "spearman_rho"))
    assert cell["minus_control"]["same_settings"] and cell["minus_control"]["common_seeds"] == [0, 1, 2]
    assert ledger.read_records(root, "ingests")[-1]["rows_added"] == len(rows)


def test_level_090_removes_only_the_exact_puzzle(rsr, tmp_path):
    root, _, audit = rsr
    assert _run(root, audit, tmp_path / "out", level="0.9") == 0
    rows = _subset_rows(root, "test_nonoverlap_ge90")
    assert rows and {tuple(r["rescored_subset"]["kept_targets"]) for r in rows} == {("p19", "p20", "p21")}


def test_report_keeps_full_set_cells_and_sections_and_shows_subset_rows_beside_them(rsr, tmp_path):
    root, _, audit = rsr
    before_state = ledger_report.load_state(root)
    before, _ = ledger_report.task_report(before_state, "rsr")
    before_compare = ledger_compare.compare(before_state, "model_b", "model_a", n_boot=50)
    assert _run(root, audit, tmp_path / "out") == 0
    state = ledger_report.load_state(root)
    after, _ = ledger_report.task_report(state, "rsr")
    body = lambda text: [line for line in text.splitlines() if not line.startswith("Generated:")]  # noqa: E731
    assert set(body(before)) <= set(body(after))          # every full-set line and footnote is unchanged
    assert after.count("### Setting") == before.count("### Setting") == 1
    lines = body(after)
    first_subset = next(i for i, line in enumerate(lines) if line.startswith("| test_nonoverlap_ge80 |"))
    assert all(not line.startswith("| test |") for line in lines[first_subset:])
    assert first_subset < next(i for i, line in enumerate(lines) if line.startswith("| val |"))
    assert "◊" in lines[first_subset] and any(line.startswith("◊ test_nonoverlap_ge80: ") for line in lines)
    primary = ledger.task_spec(state["catalog"], "rsr")["primary"]
    for model in ("model_a", "model_b"):  # the summary cell still reads the full test set only
        assert (ledger_report.lookup(state, "rsr", model, "mlp_probe", primary)
                == ledger_report.lookup(before_state, "rsr", model, "mlp_probe", primary))
    after_compare = ledger_compare.compare(state, "model_b", "model_a", n_boot=50)
    full = lambda result: [p for p in result["pairs"] if p["eval_split"] != "test_nonoverlap_ge80"]  # noqa: E731
    assert full(after_compare) == full(before_compare)
    subset = [p for p in after_compare["pairs"] if p["eval_split"] == "test_nonoverlap_ge80"]
    assert subset and all("rescored" in p["ci_reason"] for p in subset)


def test_dry_run_appends_nothing_and_an_identical_repeat_is_idempotent(rsr, tmp_path):
    root, _, audit = rsr
    before = ledger.verify(root)
    assert _run(root, audit, tmp_path / "dry", "--dry-run") == 0
    assert ledger.verify(root) == before and (tmp_path / "dry" / "summary.md").is_file()
    with pytest.raises(SystemExit):                    # an existing output directory is never reused
        _run(root, audit, tmp_path / "dry")
    assert _run(root, audit, tmp_path / "out") == 0
    after = ledger.verify(root)
    assert after != before
    assert _run(root, audit, tmp_path / "again") == 0   # every parent is complete and matches: nothing is appended
    assert ledger.verify(root) == after and len(ledger.read_records(root, "ingests")) == 2
    summary = json.loads((tmp_path / "again" / "summary.json").read_text())
    assert summary["rows_new"] == 0 and summary["parents_already_rescored"] == 6 and summary["rows"] == 42


@pytest.mark.parametrize("change, message", [
    ("heuristic", "only an exhaustive screen"),
    ("level", "has no level 0.85"),
    ("uncovered", r"test targets \['p21'\] have no query"),
    ("all_hit", "every test target overlaps"),
    ("metrics_edited", "changed since it was ingested"),
    ("predictions_edited", "the ledger has"),
])
def test_refusals_write_nothing(rsr, tmp_path, change, message):
    root, dirs, audit = rsr
    level = "0.8"
    if change == "heuristic":
        audit = _audit(tmp_path / "h.json", mode="heuristic")
    elif change == "level":
        level = "0.85"
    elif change == "uncovered":
        audit = _audit(tmp_path / "u.json", drop=("p21",))
    elif change == "all_hit":
        audit = _audit(tmp_path / "a.json", all_hit=True)
    elif change == "metrics_edited":
        path = dirs["model_a", 1] / "metrics.json"
        path.write_text(path.read_text() + "\n")
    else:
        path = dirs["model_a", 1] / "predictions.npz"
        with np.load(path) as data:
            arrays = dict(data)
        arrays["test_scores"] = arrays["test_scores"][::-1].copy()
        np.savez_compressed(path, **arrays)
    before = ledger.verify(root)
    with pytest.raises(LS.SubsetError, match=message):
        _run(root, audit, tmp_path / "out", level=level)
    assert ledger.verify(root) == before


def test_report_refuses_a_rescored_row_whose_parent_is_not_in_the_ledger(rsr, tmp_path):
    root, _, audit = rsr
    assert _run(root, audit, tmp_path / "out") == 0
    row = dict(_subset_rows(root)[0], row_id="orphan")
    row["rescored_subset"] = {**row["rescored_subset"], "parent_metrics_sha256": "0" * 64}
    ledger.append_records(root, "measurements", [row])
    with pytest.raises(ValueError, match="has no measurement row"):
        ledger_report.load_state(root)


def test_resampled_values_equal_the_metric_functions_on_the_resampled_samples():
    rng = np.random.default_rng(3)
    groups = np.repeat(np.array(["g1", "g2"]), 30)
    targets = rng.integers(0, 8, 60).astype(np.float64)          # ties in the targets
    scores = np.round(targets + rng.normal(0, 2, 60), 1)
    plan = LS.draw_resamples("ranking_regression", "decoys", groups, 5, 0)
    values = LS.ranking_resample_values(targets, scores, groups, plan)
    for r in range(5):
        idx = np.concatenate([plan[g][r] for g in sorted(plan)])
        assert set(groups[plan["g1"][r]]) == {"g1"}             # stratified within the puzzle
        reference = M.evaluate_ranking_regression(targets[idx], scores[idx], groups[idx])
        for (block, metric), series in values.items():
            assert series[r] == pytest.approx(reference[block][metric], abs=1e-12)
    labels = (rng.random(50) < 0.3).astype(np.float32)
    pair_scores = np.round(rng.normal(size=50), 1)               # tied scores
    rnas = np.array([f"r{i % 7}" for i in range(50)])
    for design in ("pairs", "targets"):
        counts = LS.draw_resamples("pair_classification", design, rnas, 6, 1)
        values = LS.pair_resample_values(labels, pair_scores, counts)
        for r in range(6):
            idx = np.repeat(np.arange(50), counts[:, r].astype(int))
            if design == "targets":                              # whole RNAs: every pair of a drawn RNA, equally often
                for name in set(rnas):
                    assert len(set(counts[rnas == name, r])) == 1
            try:
                reference = M.evaluate_pair_classification(labels[idx], pair_scores[idx])
            except ValueError:
                assert np.isnan(values["all", "roc_auc"][r])
                continue
            for metric in ("roc_auc", "prc_auc"):
                assert values["all", metric][r] == pytest.approx(reference[metric], abs=1e-12)


def test_pair_results_are_rescored_per_split_tag(pair_results, tmp_path):
    root, outputs = pair_results
    rows = [{"query": f"Robin|RNA_{c}", "splits_by_level": _levels(**hits)} for c, hits in
            (("A", {"0.90": ["train"], "0.80": ["train"]}), ("B", {"0.80": ["val"]}), ("C", {}), ("D", {}),
             ("E", {}), ("F", {}))]
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"summary": {"mode": "exhaustive", "min_coverage": 0.9, "queries": len(rows),
                                             "levels": ["1.00", "0.90", "0.80", "0.70"], "reference_chains": 12,
                                             "reference_by_split": CORPUS["chains_by_split"]},
                                 "reference": CORPUS, "rows": rows}))
    sections = len(ledger_report.sections(ledger_report.load_state(root), "rnalig_robin"))
    assert LS.main(["--results-root", str(root), "--task", "rnalig_robin", "--audit", str(audit), "--level", "0.9",
                    "--models", "snap", "--n-boot", "50", "--output-dir", str(tmp_path / "out")]) == 0
    added = _subset_rows(root, "test_nonoverlap_ge90")
    assert {r["split_tag"] for r in added} == {"random", "rna", "mol", "both"}
    assert {(r["subset"], r["metric"]) for r in added} == {("all", "roc_auc"), ("all", "prc_auc")}
    for row in added:
        source = (outputs / "downstream/rnalig_robin/snap" / f"mlp_probe.{row['split_tag']}.mean_atoms"
                  / f"seed{row['run_seed']}")
        with np.load(source / "predictions.npz") as data:
            rnas = np.array([c.rpartition("|")[0] for c in data["test_chains"]])
            keep = rnas != "RNA_A"
            assert sorted(row["rescored_subset"]["kept_targets"]) == sorted(set(rnas[keep]))
            try:
                expected = M.evaluate_pair_classification(data["test_labels"].reshape(-1)[keep],
                                                          data["test_logits"][keep])[row["metric"]]
            except ValueError as exc:
                assert row["value"] is None and row["undefined_reason"] == str(exc)
                continue
        assert row["value"] == pytest.approx(expected, abs=1e-12)
        assert set(row["context"]["bootstrap"]) == {"pairs", "targets"}
        assert row["rescored_subset"]["equals_full_set"] == bool(keep.all())
    assert len(ledger_report.sections(ledger_report.load_state(root), "rnalig_robin")) == sections


def test_two_data_revisions_of_one_seed_stay_two_cells(rsr, tmp_path):
    root, _, audit = rsr
    second = tmp_path / "outputs_v3"                    # same model, protocol and seed 0, another processed revision
    for model, sha, quality in (("model_a", SHA_A, 0.5), ("model_b", SHA_B, 0.2)):
        card(second, model, sha)
        _rsr_run(second, model, 0, sha, quality * 1.5, revision="rev_v3")
    ledger.ingest(root, outputs_root=second, command="test")
    assert len({s["data_revision"] for s in ledger_report.sections(ledger_report.load_state(root), "rsr")}) == 2
    assert _run(root, audit, tmp_path / "out", "--dry-run") == 0
    cells = json.loads((tmp_path / "out" / "summary.json").read_text())["splits"]["None"]["cells"]
    assert all(len(set(c["seeds"])) == len(c["seeds"]) for c in cells)
    wanted = [c for c in cells if (c["model"], c["block"], c["metric"]) == ("model_a", "mean_per_puzzle", "spearman_rho")]
    assert sorted((c["data_revision"], c["seeds"]) for c in wanted) == [("rev_v2", [0, 1, 2]), ("rev_v3", [0])]
    controls = {c["data_revision"]: c["minus_control"]["common_seeds"] for c in wanted}
    assert controls == {"rev_v2": [0, 1, 2], "rev_v3": [0]}


def test_two_probe_settings_of_one_seed_stay_two_cells_with_their_own_control(rsr, tmp_path):
    root, _, audit = rsr
    second = tmp_path / "outputs_lr"                    # same model, protocol, data and seed 0, another probe learning rate
    for model, sha, quality in (("model_a", SHA_A, 0.5), ("model_b", SHA_B, 0.2)):
        card(second, model, sha)
        folder = _rsr_run(second, model, 0, sha, quality * 1.5)
        config = json.loads((folder / "config.json").read_text())
        config["probe"]["lr"] = config["probe"]["lr"] * 2
        (folder / "config.json").write_text(json.dumps(config))
    ledger.ingest(root, outputs_root=second, command="test")
    settings = ledger_report.sections(ledger_report.load_state(root), "rsr")
    assert len({s["protocol_settings_sha256"] for s in settings}) == 2
    assert len({s["data_fingerprint"] for s in settings}) == 1
    assert _run(root, audit, tmp_path / "out", "--dry-run") == 0
    cells = json.loads((tmp_path / "out" / "summary.json").read_text())["splits"]["None"]["cells"]
    wanted = [c for c in cells if (c["model"], c["block"], c["metric"]) == ("model_a", "mean_per_puzzle", "spearman_rho")]
    assert sorted(c["seeds"] for c in wanted) == [[0], [0, 1, 2]]
    assert len({c["settings_sha256"] for c in wanted}) == 2
    for cell in wanted:                                  # each cell is compared with the control of its own setting
        assert cell["minus_control"]["same_settings"] is True
        assert cell["minus_control"]["common_seeds"] == cell["seeds"]


def test_a_duplicate_seed_inside_one_setting_is_refused(rsr, monkeypatch):
    root, _, _ = rsr
    real = ledger_report.sections

    def doubled(state, task, **kwargs):                  # the same seed read from a second metrics file
        out = real(state, task, **kwargs)
        extra = [dict(r, source_metrics_path=r["source_metrics_path"] + ".copy") for r in out[0]["rows"]
                 if r["model_key"] == "model_a" and r["run_seed"] == 0]
        out[0] = dict(out[0], rows=out[0]["rows"] + extra)
        return out

    monkeypatch.setattr(ledger_report, "sections", doubled)
    with pytest.raises(LS.SubsetError, match="two valid test sources in one setting"):
        LS.report_sources(ledger_report.load_state(root), "rsr", ["model_a", "model_b"])


def _children(state):
    return [r for r in state["rows"] if r.get("rescored_subset")]


@pytest.mark.parametrize("status", ["invalid", "smoke", "superseded"])
def test_a_parent_that_is_not_valid_takes_its_subset_rows_with_it(rsr, tmp_path, status):
    root, dirs, audit = rsr
    assert _run(root, audit, tmp_path / "out") == 0
    parent = str((dirs["model_a", 1] / "metrics.json").resolve())
    ledger.annotate(root, {"source_metrics_path": parent}, status, "parent is not usable")
    state = ledger_report.load_state(root)
    children = [r for r in _children(state) if r["rescored_subset"]["parent_metrics_path"] == parent]
    assert len(children) == 7 and {r["status"] for r in children} == {status}
    assert all("parent is not usable" in r["status_reason"] for r in children)
    others = [r for r in _children(state) if r["rescored_subset"]["parent_metrics_path"] != parent]
    assert others and {r["status"] for r in others} == {"valid"}
    shown = [row for section in ledger_report.sections(state, "rsr") for row in section["rows"]
             if row.get("rescored_subset") and row["run_seed"] == 1 and row["model_key"] == "model_a"]
    assert shown == []                                   # no seed-1 subset row of model_a is shown as valid


def test_a_full_set_caveat_is_not_inherited_by_the_clean_subset(rsr, tmp_path):
    root, dirs, audit = rsr
    assert _run(root, audit, tmp_path / "out") == 0
    parent = str((dirs["model_a", 1] / "metrics.json").resolve())
    ledger.annotate(root, {"source_metrics_path": parent}, "caveat", "full test set overlaps the pretraining corpus")
    ledger.annotate(root, {"task": "rsr", "model_key": "model_a", "eval_split": "test"}, "caveat", "overlap, test split")
    state = ledger_report.load_state(root)
    assert any(r["caveats"] for r in state["rows"] if not r.get("rescored_subset") and r["eval_split"] == "test")
    assert all(r["caveats"] == [] and r["status"] == "valid" for r in _children(state))


def _swap_puzzles(path, first="p20", second="p21"):
    with np.load(path) as data:
        arrays = dict(data)
    chains = arrays["test_chains"].astype(str)
    swap = {first: second, second: first}
    arrays["test_chains"] = np.array([f"{swap.get(c.split('/')[0], c.split('/')[0])}/{c.split('/')[1]}" for c in chains])
    np.savez_compressed(path, **arrays)


def test_exchanged_puzzle_ids_in_the_predictions_are_refused_although_full_scalars_agree(rsr, tmp_path):
    root, dirs, audit = rsr
    originals = {}
    for key, directory in dirs.items():                  # every source carries the same exchange, so they still agree
        with np.load(directory / "predictions.npz") as data:
            originals[key] = dict(data)
        _swap_puzzles(directory / "predictions.npz")
    key = ("model_a", 1)
    with np.load(dirs[key] / "predictions.npz") as data:
        groups = np.array([c.split("/")[0] for c in data["test_chains"].astype(str)])
    swapped = M.evaluate_ranking_regression(originals[key]["test_labels"].reshape(-1), originals[key]["test_scores"], groups)
    recorded = json.loads((dirs[key] / "metrics.json").read_text())["test"]
    for block, metric in (("mean_per_puzzle", "spearman_rho"), ("global", "spearman_rho"), ("global", "pearson_r")):
        assert swapped[block][metric] == pytest.approx(recorded[block][metric], abs=1e-12)   # scalars cannot tell
    by_name = lambda block: dict(zip(block["puzzles"], block["per_puzzle_spearman_rho"]))  # noqa: E731
    assert by_name(swapped["mean_per_puzzle"])["p20"] != pytest.approx(by_name(recorded["mean_per_puzzle"])["p20"])
    before = ledger.verify(root)
    with pytest.raises(LS.SubsetError, match=r"puzzle p2[01] spearman_rho is .*do not belong to the recorded puzzles"):
        _run(root, audit, tmp_path / "out")
    assert ledger.verify(root) == before and not (tmp_path / "out").exists()


def _pop(key):
    return lambda record: {k: v for k, v in record.items() if k != key}


def _set(**fields):
    return lambda record: {**record, **fields}


@pytest.mark.parametrize("name, change, message", [
    ("no_coverage", _pop("min_coverage"), "'min_coverage' must be a number in"),
    ("zero_coverage", _set(min_coverage=0), "'min_coverage' must be a number in"),
    ("no_corpus", _pop("reference_audit"), "no 'reference_audit' / 'reference' record"),
    ("empty_corpus", _set(reference_audit={}), "corpus record needs a 'plan' path"),
    ("corpus_sum", _set(reference_audit={**CORPUS, "chains": 13}), "corpus record needs a 'plan' path"),
    ("corpus_split", _set(reference_audit={**CORPUS, "chains_by_split": {"train": 12, "dev": 0}}),
     "corpus record needs a 'plan' path"),
    ("no_levels", _pop("levels"), "'levels' must be the non-empty list"),
    ("other_levels", _set(levels=[1.0, 0.9, 0.8]), "has levels"),
    ("query_count", _set(queries=3), "declares 3 queries but has"),
    ("hit_split", lambda r: {**r, "reference_audit": {"plan": "p", "chains": 10, "chains_by_split": {"train": 10}}},
     "not a list of splits of the screened corpus"),
])
def test_a_malformed_or_corpus_less_audit_is_refused(rsr, tmp_path, name, change, message):
    root, _, _ = rsr
    audit = _audit(tmp_path / f"{name}.json", change=change)
    before = ledger.verify(root)
    with pytest.raises(LS.SubsetError, match=message):
        _run(root, audit, tmp_path / "out")
    assert ledger.verify(root) == before and not (tmp_path / "out").exists()


def test_a_model_without_the_rna_domain_is_not_screened_against_an_rna_corpus(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    card(outputs, "model_b", SHA_B)
    for model in ("model_a", "model_b"):  # model_b: a protein-only pretraining
        path = outputs / "models" / model / "card.json"
        record = json.loads(path.read_text())
        record["domains"] = ["pdb"] if model == "model_b" else record["domains"]
        path.write_text(json.dumps(record))
        for seed in (0, 1, 2):
            _rsr_run(outputs, model, seed, SHA_A if model == "model_a" else SHA_B, 0.5)
    ledger.ingest(root, outputs_root=outputs, command="test")
    with pytest.raises(LS.SubsetError, match=r"model 'model_b' was pretrained on domains \['pdb'\], not RNA"):
        _run(root, _audit(tmp_path / "audit.json"), tmp_path / "out")


def _ingest_new_parent(root, tmp_path):
    """A fourth model_a seed of the same setting, added after the first rescoring."""
    second = tmp_path / "outputs_new"
    card(second, "model_a", SHA_A)
    card(second, "model_b", SHA_B)
    for model, sha, quality in (("model_a", SHA_A, 0.5), ("model_b", SHA_B, 0.2)):
        _rsr_run(second, model, 3, sha, quality)
    ledger.ingest(root, outputs_root=second, command="test")


def test_a_repeat_after_new_parents_appends_only_the_new_ones(rsr, tmp_path):
    root, _, audit = rsr
    assert _run(root, audit, tmp_path / "first") == 0
    _ingest_new_parent(root, tmp_path)
    before = ledger.read_records(root, "measurements")
    assert _run(root, audit, tmp_path / "second") == 0
    added = ledger.read_records(root, "measurements")[len(before):]
    assert len(added) == 2 * 7 and {r["run_seed"] for r in added} == {3}
    assert len(_subset_rows(root)) == 2 * 4 * 7 and ledger.verify(root)
    assert ledger.read_records(root, "ingests")[-1]["rows_added"] == len(added)
    assert _run(root, audit, tmp_path / "third") == 0
    assert len(ledger.read_records(root, "measurements")) == len(before) + len(added)


def test_another_audit_for_the_same_level_refuses_the_run_before_any_output(rsr, tmp_path):
    root, _, audit = rsr
    assert _run(root, audit, tmp_path / "first") == 0
    _ingest_new_parent(root, tmp_path)
    other = _audit(tmp_path / "other.json", change=_set(note="same screen, other file"))   # another sha256
    path = root / "ledger" / "measurements.jsonl"
    size = path.stat().st_size
    with pytest.raises(LS.SubsetError, match=r"already have test_nonoverlap_ge80 rows that do not match.*nothing is written"):
        _run(root, other, tmp_path / "second")
    assert path.stat().st_size == size and not (tmp_path / "second").exists()


@pytest.mark.parametrize("damage", ["incomplete", "other_value", "duplicate", "other_predictions"])
def test_plan_append_skips_complete_parents_and_rejects_the_others(rsr, tmp_path, damage):
    root, _, audit = rsr
    result = LS.rescore(root, task="rsr", audit_path=audit, level=0.8, models=["model_a", "model_b"],
                        query_prefix=None, n_boot=20, rng_seed=0, control=None)
    rows = result["rows"]
    stored = [dict(r, row_id=f"id{i}") for i, r in enumerate(json.loads(json.dumps(rows)))]
    assert LS.plan_append([], rows, "test_nonoverlap_ge80") == (rows, [])
    new, skipped = LS.plan_append(stored, rows, "test_nonoverlap_ge80")      # everything stored: a pure repeat
    assert new == [] and len(skipped) == 6
    older = [dict(r, rescored_subset={k: v for k, v in r["rescored_subset"].items() if k != "audit_corpus"}
                  | {"rule": "an older wording"}) for r in stored]            # rows written before the corpus record
    assert LS.plan_append(older, rows, "test_nonoverlap_ge80") == ([], skipped)
    victim = stored[0]
    if damage == "incomplete":
        stored.remove(victim)
    elif damage == "other_value":
        victim["value"] += 0.01
    elif damage == "duplicate":
        stored.append(dict(victim, row_id="again"))
    else:
        victim["source_metrics_sha256"] = "e" * 64
    with pytest.raises(LS.SubsetError, match="rows that do not match this rescoring"):
        LS.plan_append(stored, rows, "test_nonoverlap_ge80")
    kept = [r for r in stored if r["rescored_subset"]["parent_metrics_path"] != victim["rescored_subset"]["parent_metrics_path"]]
    new, skipped = LS.plan_append(kept, rows, "test_nonoverlap_ge80")        # the damaged parent is simply new
    assert len(skipped) == 5 and {r["rescored_subset"]["parent_metrics_path"] for r in new} == {
        victim["rescored_subset"]["parent_metrics_path"]}
