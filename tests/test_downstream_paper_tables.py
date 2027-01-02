"""Paper tables generated from a results ledger: aggregation, gaps, provenance, determinism (synthetic ledger only)."""

from __future__ import annotations

import csv
import hashlib
import json
import re

import numpy as np
import pytest
import yaml

from downstream import ledger, ledger_compare, ledger_report, paper_tables
from ledger_helpers import (SHA_A, SHA_B, card, ec_metrics, ec_predictions, lba_metrics, molnet_cls_metrics, write_probe)

SHA_C = "c" * 64
SEEDS = (0, 1, 2)
# one pretraining configuration "base" with two pretraining seeds (A, B) and a larger one (C)
FMAX = {"A": 0.50, "B": 0.60, "C": 0.70}
ROC = {"A": 0.50, "B": 0.60, "C": 0.55}
RMSE = {"A": 1.0, "B": 1.2, "C": 1.5}


def _exclude_corpus(card_path):
    record = json.loads(card_path.read_text())
    record["wandb_runs"]["x"]["args"] += ["--corpus-exclusions", "/lists/clean_v3.json"]
    card_path.write_text(json.dumps(record))


def _build(tmp_path, *, with_roc_for_c=True, revision_c=None, target_excluded=()):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    for name, sha in (("A", SHA_A), ("B", SHA_B), ("C", SHA_C)):
        path = card(outputs, name, sha)
        if name in target_excluded:
            _exclude_corpus(path)
    for name, sha in (("A", SHA_A), ("B", SHA_B), ("C", SHA_C)):
        for seed in SEEDS:
            kwargs = {"revision": revision_c} if (name == "C" and revision_c) else {}
            write_probe(outputs, ec_metrics(name, seed, FMAX[name]), sha=sha, **kwargs)
            write_probe(outputs, lba_metrics(name, seed, RMSE[name]), sha=sha, splits=("train", "val", "test"))
            if name != "C" or with_roc_for_c:
                write_probe(outputs, molnet_cls_metrics(name, seed, ROC[name]), sha=sha)
    ledger.ingest(root, outputs_root=outputs, command="test")
    return root, outputs


def _spec(tmp_path, tables, *, groups=None, known_gaps=None, footnotes=None, task_notes=None):
    spec = {"schema_version": 1,
            "groups": groups or [{"id": "base", "label": "Base", "members": ["A", "B"]},
                                 {"id": "big", "label": "Big", "members": ["C"]}],
            "footnotes": footnotes or {}, "task_notes": task_notes or {}, "known_gaps": known_gaps or [], "tables": tables}
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path


def _patch_state(monkeypatch, mutate):
    """Run ``mutate(state)`` on the ledger state every time the generator loads it (the ledger files stay untouched)."""
    real = ledger_report.load_state

    def load(root):
        state = real(root)
        mutate(state)
        return state
    monkeypatch.setattr(ledger_report, "load_state", load)


def _rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


PROBE_TABLE = {"id": "probe", "kind": "cells", "columns": ["base", "big"], "tasks": ["ec", "mn_bace", "lba"]}


def _run(tmp_path, tables, root, **kwargs):
    out = tmp_path / "out"
    spec = _spec(tmp_path, tables, **{k: kwargs.pop(k) for k in ("groups", "known_gaps", "footnotes", "task_notes") if k in kwargs})
    manifest = paper_tables.run(spec, out, root=root, **kwargs)
    return out, manifest


# -- aggregation: across pretraining seeds, never over probe seeds only -----------------------------------------

def test_group_value_is_the_mean_over_pretraining_seeds_with_sample_std(tmp_path):
    root, _ = _build(tmp_path)
    out, manifest = _run(tmp_path, [PROBE_TABLE], root)
    ec = next(r for r in _rows(out / "probe.csv") if r["task"] == "ec")
    assert float(ec["base_mean"]) == pytest.approx(0.55)
    assert float(ec["base_std_pretrain"]) == pytest.approx(np.std([0.5, 0.6], ddof=1))
    assert ec["base_n_pretrain"] == "2" and ec["base_status"] == "complete"
    assert float(ec["big_mean"]) == pytest.approx(0.70)
    assert ec["big_std_pretrain"] == "" and ec["big_n_pretrain"] == "1"   # one pretraining seed: no seed spread is invented
    assert manifest["complete"] is True and manifest["n_gaps"] == 0


def test_long_table_keeps_every_member_with_its_probe_seed_statistics(tmp_path):
    root, _ = _build(tmp_path)
    out, _ = _run(tmp_path, [PROBE_TABLE], root)
    rows = [r for r in _rows(out / "probe_long.csv") if r["task"] == "ec"]
    assert sorted(r["member"] for r in rows) == ["A", "B", "C"]
    assert {r["n_probe_seeds"] for r in rows} == {"3"} and {r["expected_probe_seeds"] for r in rows} == {"3"}
    assert next(r for r in rows if r["member"] == "B")["mean_probe_seeds"] == "0.6"
    lba = next(r for r in _rows(out / "probe.csv") if r["task"] == "lba")
    assert lba["direction"] == "lower" and lba["protocol_id"] == "mlp_probe.identity30.joint"


def test_latex_table_marks_single_seed_columns_and_notes(tmp_path):
    root, _ = _build(tmp_path)
    out, _ = _run(tmp_path, [PROBE_TABLE], root, footnotes={"lba": "LBA overlap note."}, task_notes={"lba": ["lba"]})
    tex = (out / "probe.tex").read_text()
    assert r"ec & fmax $\uparrow$ & 0.550 $\pm$ 0.071 & 0.700 \\" in tex
    assert "LBA overlap note." in tex and r"$n{=}2$" in tex and r"$n{=}1$" in tex
    assert f"% ledger {manifest_ledger_sha(out)}" in tex


def manifest_ledger_sha(out):
    return json.loads((out / "manifest.json").read_text())["ledger"]["sha256"]


# -- regression tests for mutations of the generator that earlier passed the suite ---------------------------------

def test_bold_marks_the_best_column_in_the_direction_of_the_metric(tmp_path):
    root, _ = _build(tmp_path)
    table = {**PROBE_TABLE, "bold_best": ["base", "big"]}
    out, _ = _run(tmp_path, [table], root)
    lines = {l.split(" & ")[0]: l for l in (out / "probe.tex").read_text().splitlines() if " & " in l}
    ec, lba = lines["ec"].split(" & "), lines["lba"].split(" & ")
    assert r"\textbf{" not in ec[2] and r"\textbf{0.700}" in ec[3]                  # higher is better: the large model
    assert r"\textbf{1.100" in lba[2] and r"\textbf{" not in lba[3]                 # lower is better (rmse): the base model


def test_a_table_pooling_selects_one_of_several_poolings_of_a_model(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    for name, sha in (("A", SHA_A), ("B", SHA_B), ("C", SHA_C)):
        card(outputs, name, sha)
        for seed in SEEDS:
            write_probe(outputs, ec_metrics(name, seed, FMAX[name]), sha=sha)
            if name == "A":
                write_probe(outputs, ec_metrics(name, seed, 0.10, pooling="max_atoms"), sha=sha)
    ledger.ingest(root, outputs_root=outputs, command="test")
    table = {**PROBE_TABLE, "tasks": ["ec"]}
    with pytest.raises(paper_tables.PaperTablesError, match="AMBIGUOUS"):
        _run(tmp_path, [table], root)
    out, _ = _run(tmp_path, [{**table, "pooling": "mean_atoms"}], root)
    assert float(_rows(out / "probe.csv")[0]["base_mean"]) == pytest.approx(0.55)      # mean(0.5, 0.6): the max_atoms rows are not mixed in


def test_ledger_caveats_reach_the_long_table_and_the_caveat_register(tmp_path):
    root, _ = _build(tmp_path)
    ledger.annotate(root, {"model_key": "C", "task": "lba", "eval_split": "test"}, "caveat", "chains overlap")
    out, _ = _run(tmp_path, [PROBE_TABLE], root)
    row = next(r for r in _rows(out / "probe_long.csv") if r["task"] == "lba" and r["member"] == "C")
    assert row["caveat_flag"] == "ledger" and row["ledger_caveat"]
    assert [r["text"] for r in _rows(out / "caveats.csv")] == ["chains overlap"]
    assert paper_tables.TEX_CAVEAT_MARK in (out / "probe.tex").read_text()


# -- gaps are loud ---------------------------------------------------------------------------------------------

def test_a_missing_cell_stops_the_run_and_writes_nothing(tmp_path):
    root, _ = _build(tmp_path, with_roc_for_c=False)
    with pytest.raises(paper_tables.PaperTablesError, match=r"mn_bace.*MISSING:not-run"):
        _run(tmp_path, [PROBE_TABLE], root)
    assert not (tmp_path / "out").exists()


def test_a_declared_gap_is_shown_as_not_run_with_its_reason(tmp_path):
    root, _ = _build(tmp_path, with_roc_for_c=False)
    gap = {"group": "big", "task": "mn_bace", "reason": "Not run for the large model."}
    out, manifest = _run(tmp_path, [PROBE_TABLE], root, known_gaps=[gap])
    row = next(r for r in _rows(out / "probe.csv") if r["task"] == "mn_bace")
    assert row["big_status"] == "missing" and row["big_mean"] == ""
    assert "n/r" in (out / "probe.tex").read_text() and "Not run for the large model." in (out / "probe.tex").read_text()
    assert manifest["complete"] is True and manifest["n_gaps"] == 1 and manifest["n_undeclared_gaps"] == 0
    gaps = _rows(out / "gaps.csv")
    assert len(gaps) == 1 and gaps[0]["declared"] == "True" and gaps[0]["reason"] == "Not run for the large model."


def test_allow_gaps_writes_a_draft_marked_incomplete(tmp_path, capsys):
    root, _ = _build(tmp_path, with_roc_for_c=False)
    out, manifest = _run(tmp_path, [PROBE_TABLE], root, allow_gaps=True)
    assert manifest["complete"] is False and manifest["n_undeclared_gaps"] == 1
    assert "% INCOMPLETE" in (out / "probe.tex").read_text()
    assert "INCOMPLETE" in capsys.readouterr().err


def test_a_partial_group_is_flagged_not_averaged_silently(tmp_path):
    root, outputs = _build(tmp_path)
    # group "base" now names a model that has no rows at all
    groups = [{"id": "base", "label": "Base", "members": ["A", "NOPE"]}, {"id": "big", "label": "Big", "members": ["C"]}]
    with pytest.raises(paper_tables.PaperTablesError, match="NOPE"):
        _run(tmp_path, [PROBE_TABLE], root, groups=groups)
    out, manifest = _run(tmp_path, [PROBE_TABLE], root, groups=groups, allow_gaps=True)
    ec = next(r for r in _rows(out / "probe.csv") if r["task"] == "ec")
    assert ec["base_status"] == "partial" and ec["base_n_pretrain"] == "1" and ec["base_std_pretrain"] == ""
    assert (out / "probe.tex").read_text().count(r"\ensuremath{^{*}}") >= 1


def test_fewer_probe_seeds_than_expected_is_a_partial_gap(tmp_path):
    root, outputs = _build(tmp_path)
    import shutil
    shutil.rmtree(outputs / "downstream" / "ec" / "C" / "mlp_probe.mean_atoms" / "seed2")
    ledger.ingest(tmp_path / "results2", outputs_root=outputs, command="test")
    with pytest.raises(paper_tables.PaperTablesError, match=r"ec.*MISSING:seeds 2/3"):
        _run(tmp_path, [PROBE_TABLE], tmp_path / "results2")


def test_rows_read_in_different_settings_are_not_put_side_by_side(tmp_path):
    root, _ = _build(tmp_path, revision_c="rev_v3")
    with pytest.raises(paper_tables.PaperTablesError, match="SETTING-DIFFERS"):
        _run(tmp_path, [PROBE_TABLE], root)


def _undefine_probe_seeds(model, task, seeds=(1, 2)):
    def mutate(state):
        for row in state["rows"]:
            if (row["model_key"], row["task"]) == (model, task) and row["run_seed"] in seeds and row["metric"] == "fmax" \
                    and row["eval_split"] == "test":
                row["value"], row["undefined_reason"] = None, "undefined in this seed"
    return mutate


def test_a_cell_with_an_undefined_probe_seed_is_a_gap_not_a_complete_mean(tmp_path, monkeypatch):
    root, _ = _build(tmp_path)
    _patch_state(monkeypatch, _undefine_probe_seeds("C", "ec"))
    with pytest.raises(paper_tables.PaperTablesError, match=r"ec.*UNDEFINED-SEEDS"):
        _run(tmp_path, [PROBE_TABLE], root)
    out, manifest = _run(tmp_path, [PROBE_TABLE], root, allow_gaps=True)
    ec = next(r for r in _rows(out / "probe.csv") if r["task"] == "ec")
    assert ec["big_status"] == "partial"                      # the mean of the one defined seed is marked, never "complete"
    assert (out / "probe.tex").read_text().count(r"\ensuremath{^{*}}") >= 1
    assert any("UNDEFINED-SEEDS" in g["category"] for g in _rows(out / "gaps.csv"))
    assert manifest["complete"] is False


def test_a_known_gap_declares_an_absent_cell_only_not_a_partial_or_undefined_one(tmp_path, monkeypatch):
    root, _ = _build(tmp_path)
    _patch_state(monkeypatch, _undefine_probe_seeds("C", "ec"))
    gap = {"group": "big", "task": "ec", "reason": "Not run for the large model."}
    with pytest.raises(paper_tables.PaperTablesError, match=r"UNDEFINED-SEEDS"):
        _run(tmp_path, [PROBE_TABLE], root, known_gaps=[gap])     # the declared reason says "not run", the cell has data: still an error
    out, manifest = _run(tmp_path, [PROBE_TABLE], root, known_gaps=[{**gap, "reason": "Two of three probe seeds undefined.", "category": "UNDEFINED-SEEDS"}])
    assert manifest["complete"] is True
    gaps = _rows(out / "gaps.csv")
    assert gaps[0]["declared"] == "True" and gaps[0]["reason"] == "Two of three probe seeds undefined."
    assert "Two of three probe seeds undefined." in (out / "probe.tex").read_text() and "Not run" not in (out / "probe.tex").read_text()


def test_range_rule_does_not_count_a_cell_with_an_undefined_probe_seed(tmp_path, monkeypatch):
    root, _ = _build(tmp_path)
    _patch_state(monkeypatch, _undefine_probe_seeds("C", "ec"))
    table = {"id": "range", "kind": "range_rule", "candidate": "big", "references": "base"}
    with pytest.raises(paper_tables.PaperTablesError, match=r"ec.*range rule"):
        _run(tmp_path, [table], root)


def _build_with_c_pooling(tmp_path, pooling):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    for name, sha in (("A", SHA_A), ("B", SHA_B), ("C", SHA_C)):
        card(outputs, name, sha)
        for seed in SEEDS:
            write_probe(outputs, ec_metrics(name, seed, FMAX[name], **({"pooling": pooling} if name == "C" else {})), sha=sha)
    ledger.ingest(root, outputs_root=outputs, command="test")
    return root


def test_range_rule_refuses_models_read_in_different_settings(tmp_path):
    root, _ = _build(tmp_path, revision_c="rev_v3")        # the candidate's EC rows come from another data revision
    table = {"id": "range", "kind": "range_rule", "candidate": "big", "references": "base", "protocol_family": "frozen_probe"}
    with pytest.raises(paper_tables.PaperTablesError, match=r"SETTING-DIFFERS"):
        _run(tmp_path, [table], root)


def test_range_rule_and_cells_refuse_models_read_with_different_poolings(tmp_path):
    root = _build_with_c_pooling(tmp_path, "max_atoms")
    range_table = {"id": "range", "kind": "range_rule", "candidate": "big", "references": "base"}
    with pytest.raises(paper_tables.PaperTablesError, match=r"SETTING-DIFFERS"):
        _run(tmp_path, [range_table], root)
    with pytest.raises(paper_tables.PaperTablesError, match=r"SETTING-DIFFERS"):
        _run(tmp_path, [{**PROBE_TABLE, "tasks": ["ec"]}], root)


def test_a_range_cell_in_two_settings_is_a_gap_row_not_a_verdict(tmp_path):
    root, _ = _build(tmp_path, revision_c="rev_v3")
    table = {"id": "range", "kind": "range_rule", "candidate": "big", "references": "base"}
    out, manifest = _run(tmp_path, [table], root, allow_gaps=True)
    rows = {(r["task"], r["protocol_id"]): r for r in _rows(out / "range_long.csv")}
    assert rows[("ec", "mlp_probe")]["status"] == "gap" and rows[("ec", "mlp_probe")]["verdict"] == ""
    assert manifest["n_undeclared_gaps"] >= 1


def test_compare_table_refuses_a_pair_whose_models_were_read_in_different_settings(tmp_path):
    root, _ = _ec_compare_root(tmp_path, revision_c="rev_v3")    # the report has no EC pair: ledger_compare drops the cell
    with pytest.raises(paper_tables.PaperTablesError, match=r"SETTING-DIFFERS"):
        _run(tmp_path, [COMPARE_TABLE], root, groups=COMPARE_GROUPS)


# -- caveats and leak flags in every table kind -----------------------------------------------------------------

CAVEAT_TASKS = {"ec": "EC test chains overlap the pretraining corpus.", "lba": "LBA chains overlap the pretraining corpus."}


def _caveat_root(tmp_path, **kwargs):
    root, outputs = _build(tmp_path, **kwargs)
    ledger.annotate(root, {"model_key": "A", "task": "ec", "eval_split": "test"}, "caveat", "pretraining overlap (annotated for A)")
    return root


def _run_with_caveat_tasks(tmp_path, tables, root, **kwargs):
    spec = _spec(tmp_path, tables, **{k: kwargs.pop(k) for k in ("groups", "known_gaps", "footnotes", "task_notes") if k in kwargs})
    data = yaml.safe_load(spec.read_text())
    data["caveat_tasks"] = CAVEAT_TASKS
    spec.write_text(yaml.safe_dump(data))
    out = tmp_path / "out"
    return out, paper_tables.run(spec, out, root=root, **kwargs)


def test_cells_table_marks_ledger_caveats_and_expected_missing_annotations(tmp_path):
    root = _caveat_root(tmp_path)
    out, manifest = _run_with_caveat_tasks(tmp_path, [PROBE_TABLE], root)
    rows = {r["task"]: r for r in _rows(out / "probe.csv")}
    assert rows["ec"]["base_caveat"] == "ledger+expected-missing"    # A is annotated, B is not
    assert rows["ec"]["big_caveat"] == "expected-missing"            # C: known caveat task, current corpus, no annotation
    assert rows["lba"]["base_caveat"] == "expected-missing" and rows["mn_bace"]["base_caveat"] == ""
    tex = (out / "probe.tex").read_text()
    assert paper_tables.TEX_CAVEAT_MARK in tex and paper_tables.TEX_EXPECTED_MARK in tex
    assert "pretraining overlap (annotated for A)" in tex and "CAVEAT EXPECTED, ANNOTATION MISSING" in tex   # the texts are in the fragment
    assert any("CAVEAT EXPECTED, ANNOTATION MISSING" in r["text"] for r in _rows(out / "caveats.csv"))
    assert manifest["caveat_expected_annotation_missing"]
    long = [r for r in _rows(out / "probe_long.csv") if r["task"] == "ec" and r["member"] == "C"]
    assert long[0]["caveat_flag"] == "expected-missing" and long[0]["ledger_caveat"]


def test_target_excluded_corpus_expects_no_caveat_but_shows_a_ledger_caveat(tmp_path):
    root = _caveat_root(tmp_path, target_excluded=("C",))
    out, _ = _run_with_caveat_tasks(tmp_path, [PROBE_TABLE], root)
    rows = {r["task"]: r for r in _rows(out / "probe.csv")}
    assert rows["ec"]["big_caveat"] == "" and rows["lba"]["big_caveat"] == ""     # C is target-excluded: nothing expected
    assert rows["ec"]["base_caveat"] == "ledger+expected-missing"
    assert "target-excluded corpus" in (out / "probe.tex").read_text()


def test_range_rule_carries_the_caveat_flags(tmp_path):
    root = _caveat_root(tmp_path)
    table = {"id": "range", "kind": "range_rule", "candidate": "big", "references": "base"}
    out, _ = _run_with_caveat_tasks(tmp_path, [table], root)
    rows = {r["task"]: r for r in _rows(out / "range_long.csv")}
    assert rows["ec"]["caveat_cell"] == "ledger+expected-missing" and "A:ledger" in rows["ec"]["caveat_models"]
    assert rows["mn_bace"]["caveat_cell"] == ""
    summary = {r["domain"]: r for r in _rows(out / "range.csv")}
    assert summary["all"]["cells_with_ledger_caveat"] == "1" and summary["all"]["cells_caveat_expected_annotation_missing"] == "2"
    tex = (out / "range.tex").read_text()
    assert "Caveat" in tex and "pretraining overlap (annotated for A)" in tex


def test_compare_table_carries_the_caveat_flags(tmp_path):
    root, _ = _ec_compare_root(tmp_path)
    ledger.annotate(root, {"model_key": "A", "task": "ec", "eval_split": "test"}, "caveat", "pretraining overlap (annotated for A)")
    ledger_compare.write_compare(root, "A", "C", n_boot=100)
    out, _ = _run_with_caveat_tasks(tmp_path, [COMPARE_TABLE], root, groups=COMPARE_GROUPS)
    rows = [r for r in _rows(out / "cmp_long.csv") if r["task"] == "ec"]
    assert rows and all(r["reference_caveat"] == "ledger" and r["candidate_caveat"] == "expected-missing" for r in rows)
    summary = next(r for r in _rows(out / "cmp.csv") if r["domain"] == "protein")
    assert int(summary["cells_with_ledger_caveat"]) == len(rows) and int(summary["cells_caveat_expected_annotation_missing"]) == len(rows)
    assert "pretraining overlap (annotated for A)" in (out / "cmp.tex").read_text()


def test_literature_table_carries_task_notes_and_caveat_flags(tmp_path):
    root = _caveat_root(tmp_path)
    (root / "literature").mkdir()
    (root / "literature" / "literature.csv").write_text(LITERATURE_HEADER + "ec,Paper A,M1,fmax,test,all,0.80,,fraction,fine-tune,,,a.pdf,1,Table 1\n")
    table = {"id": "lit", "kind": "literature", "ours": "base", "tasks": ["ec", "lba"]}
    out, _ = _run_with_caveat_tasks(tmp_path, [table], root, footnotes={"lba": "LBA overlap note."}, task_notes={"lba": ["lba"]})
    rows = {r["task"]: r for r in _rows(out / "lit.csv")}
    assert rows["ec"]["ours_caveat"] == "ledger+expected-missing" and rows["lba"]["notes"] == "LBA overlap note."
    tex = (out / "lit.tex").read_text()
    assert "LBA overlap note." in tex and paper_tables.TEX_CAVEAT_MARK in tex


def test_caveat_tasks_must_be_catalog_tasks(tmp_path):
    root = _caveat_root(tmp_path)
    spec = _spec(tmp_path, [PROBE_TABLE])
    data = yaml.safe_load(spec.read_text())
    data["caveat_tasks"] = {"no_such_task": "x"}
    spec.write_text(yaml.safe_dump(data))
    with pytest.raises(paper_tables.PaperTablesError, match="no_such_task"):
        paper_tables.run(spec, tmp_path / "out", root=root)


# -- draft marks, output folder, manifest inputs -----------------------------------------------------------------

def test_allow_gaps_marks_the_draft_visibly_in_every_table_and_the_manifest(tmp_path):
    root, _ = _build(tmp_path, with_roc_for_c=False)
    out, manifest = _run(tmp_path, [PROBE_TABLE, {"id": "models", "kind": "models", "columns": ["base", "big"]}], root, allow_gaps=True)
    for name in ("probe.tex", "models.tex"):
        visible = [l for l in (out / name).read_text().splitlines() if not l.startswith("%")]
        assert any("DRAFT" in l and "INCOMPLETE" in l for l in visible), name         # in the table itself, not in a TeX comment
    assert manifest["draft"] is True and manifest["allow_gaps"] is True and "DRAFT_INCOMPLETE.txt" in manifest["outputs"]
    assert "mn_bace" in (out / "DRAFT_INCOMPLETE.txt").read_text()


def test_a_complete_run_with_allow_gaps_is_not_marked_as_a_draft(tmp_path):
    root, _ = _build(tmp_path)
    out, manifest = _run(tmp_path, [PROBE_TABLE], root, allow_gaps=True)
    assert manifest["draft"] is False and manifest["allow_gaps"] is True
    assert "DRAFT" not in (out / "probe.tex").read_text() and not (out / "DRAFT_INCOMPLETE.txt").exists()


def test_a_rerun_removes_the_files_of_the_previous_run_and_refuses_foreign_files(tmp_path):
    root, _ = _build(tmp_path)
    spec = _spec(tmp_path, [PROBE_TABLE, {"id": "models", "kind": "models", "columns": ["base", "big"]}])
    out = tmp_path / "out"
    paper_tables.run(spec, out, root=root)
    assert (out / "models.tex").exists()
    spec = _spec(tmp_path, [PROBE_TABLE])                      # the table "models" leaves the spec
    paper_tables.run(spec, out, root=root)
    assert not (out / "models.tex").exists() and not (out / "models.csv").exists()
    (out / "notes_by_hand.tex").write_text("stale")
    with pytest.raises(paper_tables.PaperTablesError, match="notes_by_hand.tex"):
        paper_tables.run(spec, out, root=root)
    assert (out / "notes_by_hand.tex").read_text() == "stale"


def test_a_failed_run_leaves_an_existing_output_folder_untouched(tmp_path):
    root, _ = _build(tmp_path)
    out, _ = _run(tmp_path, [PROBE_TABLE], root)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(paper_tables.PaperTablesError):
        paper_tables.run(_spec(tmp_path, [PROBE_TABLE], groups=[{"id": "base", "label": "Base", "members": ["A", "NOPE"]},
                                                                {"id": "big", "label": "Big", "members": ["C"]}]), out, root=root)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_a_manifest_naming_a_file_outside_the_output_folder_is_refused_and_nothing_is_deleted(tmp_path):
    root, _ = _build(tmp_path)
    out, _ = _run(tmp_path, [PROBE_TABLE], root)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    manifest = json.loads((out / "manifest.json").read_text())
    for bad in ("../victim.txt", "sub/x.csv", "..", ""):
        manifest["outputs"][bad] = "0" * 64
        (out / "manifest.json").write_text(json.dumps(manifest))
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        with pytest.raises(paper_tables.PaperTablesError, match="plain file names"):
            paper_tables.run(_spec(tmp_path, [PROBE_TABLE]), out, root=root)
        assert victim.read_text() == "keep" and {p.name: p.read_bytes() for p in out.iterdir()} == before
        del manifest["outputs"][bad]


def test_an_error_while_writing_leaves_the_previous_output_folder_as_it_was(tmp_path, monkeypatch):
    root, _ = _build(tmp_path)
    out, _ = _run(tmp_path, [PROBE_TABLE], root)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    original = paper_tables.csv_text
    calls = []

    def failing(rows):
        calls.append(1)
        if len(calls) > 1:                       # the first table file is written, the second write fails
            raise OSError("no space left on device")
        return original(rows)
    monkeypatch.setattr(paper_tables, "csv_text", failing)
    with pytest.raises(OSError, match="no space"):
        paper_tables.run(_spec(tmp_path, [PROBE_TABLE]), out, root=root)
    assert len(calls) > 1
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".partial")]      # no staging folder is left behind


def test_an_unknown_table_id_in_the_selection_is_an_error(tmp_path):
    root, _ = _build(tmp_path)
    with pytest.raises(paper_tables.PaperTablesError, match="typo"):
        _run(tmp_path, [PROBE_TABLE], root, only=["probe", "typo"])


def test_manifest_hashes_the_scope_and_comparison_files_the_cell_status_depends_on(tmp_path):
    root, _ = _build(tmp_path)
    reason = sorted(ledger.load_catalog()["scope_reasons"])[0]
    (root / "planned_scope.yaml").write_text(yaml.safe_dump({"schema_version": 1, "planned_out_of_scope": [
        {"model": "C", "protocol_family": "frozen_probe", "tasks": ["mn_bace"], "reason": reason}]}))
    (root / "comparisons.yaml").write_text(yaml.safe_dump({"summary_models": ["A", "B", "C"]}))
    _, manifest = _run(tmp_path, [PROBE_TABLE], root)
    assert manifest["inputs"]["planned_scope.yaml"] == hashlib.sha256((root / "planned_scope.yaml").read_bytes()).hexdigest()
    assert manifest["inputs"]["comparisons.yaml"] == hashlib.sha256((root / "comparisons.yaml").read_bytes()).hexdigest()


# -- corpus labels are derived from the model cards ---------------------------------------------------------------

def _all_output_text(out):
    return "\n".join(path.read_text() for path in sorted(out.iterdir()) if path.is_file())


def test_the_corpus_of_a_column_comes_from_the_model_cards_and_the_word_clean_is_never_written(tmp_path):
    root, _ = _build(tmp_path, target_excluded=("C",))
    models = {"id": "models", "kind": "models", "columns": ["base", "big"]}
    out, _ = _run(tmp_path, [PROBE_TABLE, models], root)
    corpus = {r["model_key"]: r["corpus"] for r in _rows(out / "models.csv")}
    assert corpus == {"A": "current", "B": "current", "C": "target-excluded"}
    header = [l for l in (out / "probe.tex").read_text().splitlines() if l.startswith("Task")][0]
    assert "target-excluded-corpus control" in header and "Base" in header
    assert "target-excluded-corpus control" not in header.split("&")[2]            # the current-corpus column carries no such tag
    assert not re.search(r"\bclean\b", _all_output_text(out), re.IGNORECASE)


def test_a_group_label_that_says_clean_is_refused(tmp_path):
    root, _ = _build(tmp_path)
    groups = [{"id": "base", "label": "Base", "members": ["A", "B"]}, {"id": "big", "label": "Big clean corpus", "members": ["C"]}]
    with pytest.raises(paper_tables.PaperTablesError, match="clean"):
        _run(tmp_path, [PROBE_TABLE], root, groups=groups)


def test_a_group_must_not_mix_corpora(tmp_path):
    root, _ = _build(tmp_path, target_excluded=("B",))
    with pytest.raises(paper_tables.PaperTablesError, match="mixes corpora"):
        _run(tmp_path, [PROBE_TABLE], root)


# -- fine-tune settings and pins ----------------------------------------------------------------------------------

def _finetune_ledger(tmp_path):
    """Model A fine-tuned in three settings (selection unrecorded), its random-init control in a fourth one."""
    from ledger_helpers import write_finetune
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "A", SHA_A)
    for epochs, value in ((50, 0.537), (60, 0.589), (70, 0.637)):
        for seed in SEEDS:
            out = write_finetune(outputs, ec_metrics("A", seed, value, protocol="finetune"))
            config = json.loads((out / "config.json").read_text())
            config["finetune"]["epochs"] = epochs
            (out / "config.json").write_text(json.dumps(config))
        ledger.ingest(root, outputs_root=outputs, command="test")
    for seed in SEEDS:
        out = write_finetune(outputs, ec_metrics("A.random_init", seed, 0.140, protocol="finetune"), random_init=True, init_fingerprint="9" * 64)
        config = json.loads((out / "config.json").read_text())
        config["finetune"]["epochs"] = 80
        (out / "config.json").write_text(json.dumps(config))
    ledger.ingest(root, outputs_root=outputs, command="test")
    hashes = {}
    for row in ledger.read_records(root, "measurements"):
        if row["protocol_family"] == "finetune" and row["task"] == "ec" and row["metric"] == "fmax" and row["eval_split"] == "test":
            hashes[(row["model_key"], row["value"])] = row["protocol_settings_sha256"]
    return root, hashes


FT_GROUPS = [{"id": "ft", "label": "Fine-tuned", "members": ["A"]},
             {"id": "ri", "label": "Random init", "init": "random_init", "members": ["A.random_init"]}]


def test_a_setting_pin_labels_the_cell_and_does_not_drop_a_column_in_another_setting(tmp_path):
    root, hashes = _finetune_ledger(tmp_path)
    pin = hashes[("A", 0.637)][:10]
    table = {"id": "ft", "kind": "cells", "protocol_family": "finetune", "columns": ["ft", "ri"], "tasks": ["ec"], "setting_pins": {"ec": pin}}
    out, manifest = _run(tmp_path, [table], root, groups=FT_GROUPS)
    row = _rows(out / "ft.csv")[0]
    assert float(row["ft_mean"]) == pytest.approx(0.637) and row["ft_status"] == "complete"
    assert pin in row["ft_setting_note"] and hashes[("A", 0.537)][:10] in row["ft_setting_note"] and hashes[("A", 0.589)][:10] in row["ft_setting_note"]
    assert "0.537" in row["ft_setting_note"] and "0.589" in row["ft_setting_note"]      # the other settings are shown, not hidden
    assert float(row["ri_mean"]) == pytest.approx(0.140) and row["ri_status"] == "complete"
    assert hashes[("A.random_init", 0.14)][:10] in row["ri_setting_note"] and pin in row["ri_setting_note"]
    assert manifest["n_gaps"] == 0 and "other-pooling" not in (out / "gaps.csv").read_text()
    assert hashes[("A.random_init", 0.14)][:10] in (out / "ft.tex").read_text()


def test_a_pin_that_matches_nothing_of_a_model_with_several_settings_names_the_real_reason(tmp_path):
    root, hashes = _finetune_ledger(tmp_path)
    table = {"id": "ft", "kind": "cells", "protocol_family": "finetune", "columns": ["ft"], "tasks": ["ec"], "setting_pins": {"ec": "ffffffffff"}}
    with pytest.raises(paper_tables.PaperTablesError, match=r"AMBIGUOUS"):
        _run(tmp_path, [table], root, groups=FT_GROUPS)


# -- provenance, determinism, read-only ------------------------------------------------------------------------

def test_outputs_are_byte_identical_for_identical_inputs_and_the_ledger_is_untouched(tmp_path):
    root, _ = _build(tmp_path)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "ledger").iterdir() if p.is_file()}
    spec = _spec(tmp_path, [PROBE_TABLE, {"id": "models", "kind": "models", "columns": ["base", "big"]}])
    paper_tables.run(spec, tmp_path / "o1", root=root)
    paper_tables.run(spec, tmp_path / "o2", root=root)
    for path in sorted((tmp_path / "o1").iterdir()):
        assert path.read_bytes() == (tmp_path / "o2" / path.name).read_bytes(), path.name
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "ledger").iterdir() if p.is_file()}
    assert before == after
    assert not (root / "reports").exists()


def test_manifest_stamps_code_ledger_spec_and_outputs(tmp_path):
    root, _ = _build(tmp_path)
    out, manifest = _run(tmp_path, [PROBE_TABLE], root)
    on_disk = json.loads((out / "manifest.json").read_text())
    assert on_disk == manifest
    assert manifest["code"]["commit"] is None or len(manifest["code"]["commit"]) >= 40
    assert manifest["ledger"]["files"]["measurements"]["sha256"] == ledger._manifest(root)["measurements"]["sha256"]
    assert manifest["spec_sha256"] == hashlib.sha256((tmp_path / "spec.yaml").read_bytes()).hexdigest()
    assert manifest["catalog_sha256"] == ledger.load_catalog()["sha256"]
    for name, digest in manifest["outputs"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest


def test_require_clean_code_refuses_a_dirty_checkout(tmp_path, monkeypatch):
    root, _ = _build(tmp_path)
    monkeypatch.setattr(paper_tables, "code_identity", lambda: {"commit": "f" * 40 + "+dirty", "tag": None})
    with pytest.raises(paper_tables.PaperTablesError, match="clean"):
        _run(tmp_path, [PROBE_TABLE], root, require_clean_code=True)
    _run(tmp_path, [PROBE_TABLE], root)   # without the flag: a warning only


# -- range rule ------------------------------------------------------------------------------------------------

def test_range_rule_is_direction_aware_and_counts_by_domain(tmp_path):
    root, _ = _build(tmp_path)
    table = {"id": "range", "kind": "range_rule", "candidate": "big", "references": "base"}
    out, _ = _run(tmp_path, [table], root)
    verdicts = {(r["task"], r["protocol_id"]): r["verdict"] for r in _rows(out / "range_long.csv")}
    assert verdicts[("ec", "mlp_probe")] == "BETTER"             # 0.70 above both references (higher is better)
    assert verdicts[("mn_bace", "mlp_probe")] == "INSIDE"        # 0.55 between 0.50 and 0.60
    assert verdicts[("lba", "mlp_probe.identity30.joint")] == "WORSE"   # rmse 1.5 above both 1.0 and 1.2 (lower is better)
    summary = {r["domain"]: r for r in _rows(out / "range.csv")}
    assert (summary["all"]["BETTER"], summary["all"]["INSIDE"], summary["all"]["WORSE"]) == ("1", "1", "1")
    assert "not a significance test" in (out / "range.tex").read_text()


def test_range_rule_needs_two_reference_models(tmp_path):
    root, _ = _build(tmp_path)
    groups = [{"id": "base", "label": "Base", "members": ["A"]}, {"id": "big", "label": "Big", "members": ["C"]}]
    with pytest.raises(paper_tables.PaperTablesError, match="at least two members"):
        _run(tmp_path, [{"id": "range", "kind": "range_rule", "candidate": "big", "references": "base"}], root, groups=groups)


def test_verdict_ties_count_as_inside():
    assert paper_tables.verdict_of(0.6, [0.5, 0.6], "higher") == "INSIDE"
    assert paper_tables.verdict_of(0.4, [0.5, 0.6], "lower") == "BETTER"
    assert paper_tables.verdict_of(0.7, [0.5, 0.6], "lower") == "WORSE"


# -- compare reports -------------------------------------------------------------------------------------------

def _ec_compare_root(tmp_path, revision_c=None):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "A", SHA_A)
    card(outputs, "C", SHA_C)
    for seed in SEEDS:
        predictions = ec_predictions(np.random.default_rng(seed))
        for name, sha, quality in (("A", SHA_A, 0.3), ("C", SHA_C, 0.8)):
            predictions = ec_predictions(np.random.default_rng(seed), quality=quality)
            from downstream.common.metrics import evaluate
            metrics = ec_metrics(name, seed, 0.5)
            block = evaluate(predictions["test_labels"], predictions["test_scores"])
            metrics["test"], metrics["val"] = {"all": block}, block
            write_probe(outputs, metrics, sha=sha, predictions=predictions, **({"revision": revision_c} if name == "C" and revision_c else {}))
    ledger.ingest(root, outputs_root=outputs, command="test")
    ledger_compare.write_compare(root, "A", "C", n_boot=100)
    return root, outputs


COMPARE_TABLE = {"id": "cmp", "kind": "compare", "pairs": [{"reference": "ref", "candidate": "cand"}]}
COMPARE_GROUPS = [{"id": "ref", "label": "Ref", "members": ["A"]}, {"id": "cand", "label": "Cand", "members": ["C"]}]


def test_compare_table_counts_the_decisions_of_the_ledger_report(tmp_path):
    root, _ = _ec_compare_root(tmp_path)
    out, manifest = _run(tmp_path, [COMPARE_TABLE], root, groups=COMPARE_GROUPS)
    rows = _rows(out / "cmp_long.csv")
    fmax = next(r for r in rows if r["task"] == "ec" and r["metric"] == "fmax")
    assert fmax["decision"] == "B better" and float(fmax["ci_low"]) > 0 and fmax["n_boot"] == "100"
    assert manifest["compare_report_modes"] == {"A__vs__C": "exact"}
    summary = next(r for r in _rows(out / "cmp.csv") if r["domain"] == "protein")
    assert int(summary["cells"]) == int(summary["B better"]) + int(summary["B worse"]) + int(summary["indistinguishable"]) + int(summary["no decision"])
    assert "does NOT cover the variation between pretraining runs" in (out / "cmp.tex").read_text()


def test_compare_report_survives_rows_of_other_models_but_not_of_its_pair(tmp_path):
    root, outputs = _ec_compare_root(tmp_path)
    card(outputs, "D", SHA_B)
    for seed in SEEDS:
        write_probe(outputs, ec_metrics("D", seed, 0.4), sha=SHA_B)
    ledger.ingest(root, outputs_root=outputs, command="test")
    _, manifest = _run(tmp_path, [COMPARE_TABLE], root, groups=COMPARE_GROUPS)
    assert manifest["compare_report_modes"] == {"A__vs__C": "model-scoped"}
    for seed in SEEDS:   # a new row of the pair itself makes the report stale
        write_probe(outputs, ec_metrics("C", seed, 0.9, protocol="linear_probe"), sha=SHA_C)
    ledger.ingest(root, outputs_root=outputs, command="test")
    with pytest.raises(paper_tables.PaperTablesError, match="STALE compare report"):
        _run(tmp_path, [COMPARE_TABLE], root, groups=COMPARE_GROUPS)


def test_compare_table_counts_only_the_primary_cell_of_each_task(tmp_path):
    root, _ = _ec_compare_root(tmp_path)
    report = list(csv.DictReader(open(root / "reports" / "compare" / "A__vs__C.csv", newline="")))
    assert {r["metric"] for r in report if r["task"] == "ec"} > {"fmax"}               # the report carries more than the primary metric
    out, _ = _run(tmp_path, [COMPARE_TABLE], root, groups=COMPARE_GROUPS)
    assert {r["metric"] for r in _rows(out / "cmp_long.csv") if r["task"] == "ec"} == {"fmax"}


def test_missing_compare_report_is_a_gap(tmp_path):
    root, _ = _build(tmp_path)
    with pytest.raises(paper_tables.PaperTablesError, match="no compare report"):
        _run(tmp_path, [COMPARE_TABLE], root, groups=[{"id": "ref", "label": "Ref", "members": ["A"]},
                                                      {"id": "cand", "label": "Cand", "members": ["B"]}])


# -- literature, models ----------------------------------------------------------------------------------------

LITERATURE_HEADER = ("task,paper,model,metric,eval_split,subset,value,std,unit,protocol,n_seeds,split_note,pdf,page,table\n")


def test_literature_table_takes_the_best_direction_aware_value_and_flags_unit_differences(tmp_path):
    root, _ = _build(tmp_path)
    (root / "literature").mkdir()
    (root / "literature" / "literature.csv").write_text(LITERATURE_HEADER + "\n".join([
        "ec,Paper A,M1,fmax,test,all,0.80,,fraction,fine-tune,,,a.pdf,1,Table 1",
        "ec,Paper B,M2,fmax,test,all,0.90,,fraction,fine-tune,,,b.pdf,2,Table 2",
        "lba,Paper C,M3,rmse,test,all,1.4,,native,from scratch,,,c.pdf,3,Table 3",
        "lba,Paper D,M4,rmse,test,all,1.3,,native,from scratch,,,d.pdf,4,Table 4"]) + "\n")
    out, manifest = _run(tmp_path, [{"id": "lit", "kind": "literature", "ours": "big", "tasks": ["ec", "mn_bace", "lba"]}], root)
    rows = {r["task"]: r for r in _rows(out / "lit.csv")}
    assert rows["ec"]["literature_model"] == "M2" and rows["ec"]["unit_matches"] == "True"
    assert rows["lba"]["literature_model"] == "M4" and rows["lba"]["literature_unit"] == "native"
    assert rows["lba"]["unit_matches"] == "False"                    # ours is pK, the literature value is "native"
    assert rows["mn_bace"]["literature_model"] == ""                  # no literature value: an empty, visible cell
    assert "literature/literature.csv" in manifest["inputs"]
    assert "not a like-for-like comparison" in (out / "lit.tex").read_text()


def test_models_table_falls_back_to_the_card_of_a_random_init_control(tmp_path):
    root, _ = _build(tmp_path)
    groups = [{"id": "base", "label": "Base", "members": ["A"]},
              {"id": "ri", "label": "Base random init", "init": "random_init", "members": ["A.random_init"]}]
    out, manifest = _run(tmp_path, [{"id": "models", "kind": "models", "columns": ["base", "ri"]}], root, groups=groups,
                         allow_gaps=True)
    assert manifest["n_undeclared_gaps"] == 1       # the control has no measurement rows in this ledger; its card is still listed
    rows = _rows(out / "models.csv")
    assert [r["init"] for r in rows] == ["pretrained", "random_init"] and rows[1]["sha256"] == rows[0]["sha256"]


# -- spec validation -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mutate,message", [
    (lambda s: s["groups"].append(dict(s["groups"][0])), "repeated"),
    (lambda s: s["tables"][0].update(columns=["nope"]), "known group ids"),
    (lambda s: s["tables"][0].update(kind="pie"), "kind must be one of"),
    (lambda s: s.update(task_notes={"ec": ["missing_note"]}), "not defined"),
    (lambda s: s.update(known_gaps=[{"group": "base"}]), "needs a reason"),
    (lambda s: s.update(known_gaps=[{"group": "base", "reason": "r", "category": 5}]), "category"),
    (lambda s: s.update(caveat_tasks=["ec"]), "caveat_tasks"),
    (lambda s: s.update(schema_version=2), "schema_version"),
    (lambda s: s.update(extra=1), "unknown top-level keys"),
])
def test_invalid_specs_are_rejected_with_the_offending_key(tmp_path, mutate, message):
    spec = yaml.safe_load(_spec(tmp_path, [dict(PROBE_TABLE)]).read_text())
    mutate(spec)
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(paper_tables.PaperTablesError, match=message):
        paper_tables.load_spec(path)


def test_setting_pins_must_name_tasks_of_the_table(tmp_path):
    root, _ = _build(tmp_path)
    table = {**PROBE_TABLE, "setting_pins": {"fold": "abc"}}
    with pytest.raises(paper_tables.PaperTablesError, match="setting_pins"):
        _run(tmp_path, [table], root)


def test_cli_prints_an_error_and_exits_with_one(tmp_path, capsys):
    root, _ = _build(tmp_path, with_roc_for_c=False)
    spec = _spec(tmp_path, [PROBE_TABLE])
    code = paper_tables.main(["--spec", str(spec), "--out", str(tmp_path / "out"), "--results-root", str(root)])
    assert code == 1 and "ERROR:" in capsys.readouterr().err
    assert paper_tables.main(["--spec", str(spec), "--out", str(tmp_path / "out"), "--results-root", str(root), "--allow-gaps"]) == 0


def test_formatting_helpers():
    assert paper_tables.decimals_for([0.01, 0.02]) == 4 and paper_tables.decimals_for([0.5]) == 3
    assert paper_tables.decimals_for([52.2]) == 2 and paper_tables.decimals_for([120.0]) == 1
    assert paper_tables.tex_escape("a_b & 50%") == r"a\_b \& 50\%"
    assert paper_tables.fmt(None, 3) == "" and paper_tables.fmt(0.12345, 3) == "0.123"
