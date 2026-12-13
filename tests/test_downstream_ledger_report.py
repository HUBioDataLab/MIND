"""Reports generated from the results ledger: task tables, timeline, summary page, missing cells."""

from __future__ import annotations

import csv
import re

import pytest

from downstream import ledger, ledger_report
from ledger_helpers import SHA_A, SHA_B, card, ec_metrics, write_embeddings_only, write_probe

LITERATURE_HEADER = ("task,paper,model,metric,eval_split,subset,value,std,unit,protocol,n_seeds,split_note,pdf,page,"
                     "table\n")


def _ingest(tmp_path, build):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    card(outputs, "po", SHA_B)
    build(outputs)
    ledger.ingest(root, outputs_root=outputs, command="test")
    return root


def _table_cells(markdown: str) -> list:
    cells = []
    for line in markdown.splitlines():
        if line.startswith("|") and not set(line) <= set("|-: "):
            cells += [cell.strip() for cell in line.strip().strip("|").split("|")]
    return cells


# -- different pooling or data revision never share a column ------------------------------------------

def test_pooling_and_data_revision_split_sections(tmp_path):
    def build(outputs):
        for seed in (0, 1, 2):
            write_probe(outputs, ec_metrics("model_a", seed, 0.50))
            write_probe(outputs, ec_metrics("model_a", seed, 0.40, pooling="ca"))
            write_probe(outputs, ec_metrics("po", seed, 0.45), sha=SHA_B, revision="rev_v1")
    state = ledger_report.load_state(_ingest(tmp_path, build))
    sections = ledger_report.sections(state, "ec")
    keys = {(s["pooling"], s["data_revision"], tuple(s["models"])) for s in sections}
    assert keys == {("mean_atoms", "rev_v2", ("model_a",)), ("ca", "rev_v2", ("model_a",)), ("mean_atoms", "rev_v1", ("po",))}
    markdown, _ = ledger_report.task_report(state, "ec")
    assert markdown.count("### Setting") == 3


def test_frozen_probe_and_finetune_are_separate_blocks(tmp_path):
    from ledger_helpers import write_finetune

    def build(outputs):
        write_probe(outputs, ec_metrics("model_a", 0, 0.50))
        write_finetune(outputs, ec_metrics("model_a", 0, 0.60, protocol="finetune"))
    state = ledger_report.load_state(_ingest(tmp_path, build))
    families = [s["protocol_family"] for s in ledger_report.sections(state, "ec")]
    assert sorted(families) == ["finetune", "frozen_probe"]


# -- every missing cell says why; no cell is empty -----------------------------------------------------

def test_missing_cells_carry_a_category_and_no_cell_is_empty(tmp_path):
    def build(outputs):
        for seed in (0, 1):  # 2 of 3 expected seeds
            write_probe(outputs, ec_metrics("model_a", seed, 0.50, macro=False))
    state = ledger_report.load_state(_ingest(tmp_path, build))
    markdown, rows = ledger_report.task_report(state, "ec")
    cells = _table_cells(markdown)
    assert cells and all(cells), "an empty table cell was rendered"
    assert "MISSING:seeds 2/3" in markdown
    assert "MISSING:metric-not-in-file" in markdown  # macro AUPR absent from the files
    assert any(r["cell"] == "MISSING:metric-not-in-file" and r["metric"] == "coverage" for r in rows)  # coded, not in the file
    assert any(r["cell"] == "MISSING:metric-not-in-file" and r["metric"] == "macro_aupr" for r in rows)


def test_undefined_values_render_with_their_reason(tmp_path):
    def build(outputs):
        metrics = ec_metrics("model_a", 0, 0.5)
        metrics["test"]["cutoff_30"] = None
        write_probe(outputs, metrics)
    state = ledger_report.load_state(_ingest(tmp_path, build))
    markdown, _ = ledger_report.task_report(state, "ec")
    assert "UNDEFINED:empty subset (no evaluated sample)" in markdown


def test_missing_list_categories(tmp_path):
    def build(outputs):
        for seed in (0, 1, 2):
            write_probe(outputs, ec_metrics("model_a", seed, 0.50))
            write_probe(outputs, ec_metrics("po", seed, 0.45), sha=SHA_B, revision="rev_v1")
        write_embeddings_only(outputs, "go_mf", "model_a")
    root = _ingest(tmp_path, build)
    ledger.annotate(root, {"model_key": "po"}, "superseded", "old test set")
    state = ledger_report.load_state(root)
    missing = ledger_report.missing_cells(state, ["model_a", "po", "ghost"])
    by = {(m["task"], m["model_key"], m["metric"], m["subset"]): m["category"] for m in missing}
    assert by[("ec", "model_a", "coverage", "all")] == "MISSING:metric-not-in-file"  # code exists, files predate it
    assert ("ec", "model_a", "fmax", "all") not in by
    assert by[("ec", "po", "fmax", "all")] == "OLD-REVISION-ONLY"
    assert by[("go_mf", "model_a", "fmax", "all")] == "MISSING:embedding-only"
    assert by[("go_mf", "po", "fmax", "all")] == "MISSING:not-run"  # po is in the ledger, never run on go_mf
    assert by[("go_mf", "ghost", "fmax", "all")] == "MISSING:model-not-in-ledger"  # listed, never skipped silently
    assert by[("ec", "ghost", "fmax", "all")] == "MISSING:model-not-in-ledger"
    hint = next(m["hint"] for m in missing if m["task"] == "go_mf" and m["model_key"] == "model_a")
    assert "make ds-probe TASK=go_mf MODEL_ID=model_a HEAD=mlp" in hint
    assert all(m["category"] for m in missing)


# -- literature is its own column, in its own unit -------------------------------------------------------

def test_literature_column_keeps_unit_and_protocol(tmp_path):
    root = _ingest(tmp_path, lambda outputs: write_probe(outputs, ec_metrics("model_a", 0, 0.5)))
    state = ledger_report.load_state(root)
    markdown, _ = ledger_report.task_report(state, "ec")
    assert "no literature file" in markdown
    (root / "literature").mkdir()
    (root / "literature" / "literature.csv").write_text(
        LITERATURE_HEADER + "ec,SaProt,SaProt,fmax,test,all,88.2,,percent,full fine-tune,1,,saprot.pdf,7,T2\n"
        "ec,GearNet,GearNet-Edge,fmax,test,all,81.0,,percent,full fine-tune,1,,gearnet.pdf,6,T2\n")
    markdown, _ = ledger_report.task_report(ledger_report.load_state(root), "ec")
    assert "88.2 percent (SaProt, SaProt, full fine-tune" in markdown
    header = next(line for line in markdown.splitlines() if line.startswith("| eval_split"))
    assert header.rstrip(" |").endswith("literature (best; separate protocol)")


def test_malformed_literature_rows_are_refused(tmp_path):
    root = _ingest(tmp_path, lambda outputs: write_probe(outputs, ec_metrics("model_a", 0, 0.5)))
    (root / "literature").mkdir()
    (root / "literature" / "literature.csv").write_text(
        LITERATURE_HEADER + "ec,SaProt,SaProt,fmax,test,all,88.2,,,full fine-tune,1,,saprot.pdf,7,T2\n")
    with pytest.raises(ValueError, match="unit"):
        ledger_report.load_state(root)


# -- superseded rows leave the main table but stay in the timeline -------------------------------------

def test_superseded_rows_only_in_timeline(tmp_path):
    def build(outputs):
        write_probe(outputs, ec_metrics("model_a", 0, 0.50))
        write_probe(outputs, ec_metrics("po", 0, 0.45), sha=SHA_B, revision="rev_v1")
    root = _ingest(tmp_path, build)
    ledger.annotate(root, {"data_revision": "rev_v1"}, "superseded", "46 chains lost", replaced_by="rev_v2")
    state = ledger_report.load_state(root)
    markdown, _ = ledger_report.task_report(state, "ec")
    assert "po" not in _table_cells(markdown)
    timeline, timeline_rows = ledger_report.timeline_report(state, "ec")
    assert "po" in timeline and "superseded" in timeline
    assert {r["status"] for r in timeline_rows if r["model_key"] == "po"} == {"superseded"}


def test_recomputed_value_shows_newest_and_footnotes_the_old_one(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    write_probe(outputs, ec_metrics("model_a", 0, 0.50))
    ledger.ingest(root, outputs_root=outputs, command="test")
    other = tmp_path / "outputs2"
    card(other, "model_a", SHA_A)
    write_probe(other, ec_metrics("model_a", 0, 0.52))
    ledger.ingest(root, outputs_root=other, command="test")
    markdown, _ = ledger_report.task_report(ledger_report.load_state(root), "ec")
    assert "0.520" in markdown and "previous value 0.500" in markdown


# -- summary page counts match a hand count -----------------------------------------------------------

def test_summary_page_counts(tmp_path):
    root = _ingest(tmp_path, lambda outputs: [write_probe(outputs, ec_metrics("model_a", s, 0.5)) for s in (0, 1, 2)])
    state = ledger_report.load_state(root)
    page = ledger_report.summary_page(state, ["model_a"])
    catalog = state["catalog"]
    tasks = [t for t, spec in catalog["tasks"].items() if spec["family"] not in ("pretraining", "diagnostic")]
    required = sum(len(catalog["tasks"][t]["required"]) for t in tasks)
    coded = sum(1 for t in tasks for c in catalog["tasks"][t]["required"] if c.get("code", "present") == "present")
    expected = sum(len(catalog["tasks"][t]["required_protocols"]) * sum(
        1 for c in catalog["tasks"][t]["required"] if c.get("code", "present") == "present") for t in tasks)
    assert f"{required} required metric cells" in page and f"computes {coded} of them" in page
    assert f"{required - coded} NO-CODE" in page
    # EC: test/all fmax, cutoff_30 fmax, cutoff_95 fmax, pair_aupr, macro_aupr present (5 of 8 coded cells)
    assert f"expected {expected} cells, filled 5, missing {expected - 5}" in page
    ec_line = next(line for line in page.splitlines() if line.startswith("| ec "))
    assert "0.500 ± 0.000" in ec_line
    assert "pretraining-seed noise was not measured" in page


# -- every report names the ledger state it came from --------------------------------------------------

def test_report_header_names_ledger_hash(tmp_path):
    root = _ingest(tmp_path, lambda outputs: write_probe(outputs, ec_metrics("model_a", 0, 0.5)))
    state = ledger_report.load_state(root)
    sha = ledger.verify(root)["measurements_sha256"]
    markdown, _ = ledger_report.task_report(state, "ec")
    assert sha in markdown and f"{len(state['rows'])} rows" in markdown
    assert "std: ddof=1 (sample std)" in markdown
    written = ledger_report.write_reports(root, models=["model_a"], state=state)
    assert (root / "reports" / "tasks" / "ec.md").read_text() == markdown
    assert (root / "reports" / "summary.md") in written
    with open(root / "reports" / "missing_cells.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and all(r["category"] for r in rows)
    assert re.search(r"sha256 [0-9a-f]{64}", (root / "reports" / "summary.md").read_text())


def test_summary_models_default_then_comparisons_yaml_then_cli(tmp_path):
    root = _ingest(tmp_path, lambda outputs: write_probe(outputs, ec_metrics("model_a", 0, 0.5)))
    state = ledger_report.load_state(root)
    assert ledger_report.report_models(root, None, state["models"]) == ["model_a"]  # default: the ledger's models
    with pytest.raises(ValueError, match="no models in the ledger"):
        ledger_report.report_models(root, None, [])
    (root / "comparisons.yaml").write_text("summary_models: [model_a, model_b]\n")
    assert ledger_report.report_models(root, None, state["models"]) == ["model_a", "model_b"]
    assert ledger_report.report_models(root, ["po"], state["models"]) == ["po"]
    page = ledger_report.summary_page(state, ["model_a", "model_b"])
    assert "`model_b`" in page and "MISSING:model-not-in-ledger" in page


def test_std_is_the_sample_std_and_undefined_for_one_seed(tmp_path):
    def build(outputs):
        write_probe(outputs, ec_metrics("model_a", 0, 0.50))
        write_probe(outputs, ec_metrics("model_a", 1, 0.52))
        write_probe(outputs, ec_metrics("po", 0, 0.45), sha=SHA_B)
    markdown, rows = ledger_report.task_report(ledger_report.load_state(_ingest(tmp_path, build)), "ec")
    cell = next(r for r in rows if r["model_key"] == "model_a" and r["metric"] == "fmax" and r["subset"] == "all")
    assert cell["std"] == pytest.approx(0.0141421, abs=1e-6)  # ddof=1; ddof=0 would give 0.010
    single = next(r for r in rows if r["model_key"] == "po" and r["metric"] == "fmax" and r["subset"] == "all")
    assert single["std"] is None and "std undefined (n=1)" in single["cell"]


# -- S1: a recomputed row (new ingest) stays in the setting of the file it was computed from ----------------

def test_recomputed_row_stays_in_the_same_setting(tmp_path):
    import uuid

    root = _ingest(tmp_path, lambda outputs: [write_probe(outputs, ec_metrics("model_a", s, 0.5, macro=False))
                                              for s in (0, 1, 2)])
    templates = [r for r in ledger.read_records(root, "measurements")
                 if (r["eval_split"], r["subset"], r["metric"]) == ("test", "all", "fmax")]
    new_ingest = str(uuid.uuid4())
    ledger.append_records(root, "measurements", [
        dict(row, metric="macro_aupr", value=0.4, row_id=str(uuid.uuid4()), ingest_id=new_ingest,
             ingested_utc=ledger.now_utc(), recomputed_from="predictions.npz") for row in templates])
    sections = ledger_report.sections(ledger_report.load_state(root), "ec")
    assert len(sections) == 1
    assert {r["metric"] for r in sections[0]["rows"] if r["subset"] == "all" and r["eval_split"] == "test"} >= {
        "fmax", "macro_aupr"}


def test_a_catalog_note_is_printed_beside_the_score(tmp_path):
    state = ledger_report.load_state(_ingest(tmp_path, lambda outputs: write_probe(outputs, ec_metrics("model_a", 0, 0.5))))
    primary = state["catalog"]["tasks"]["ec"]["primary"]
    state["catalog"]["tasks"]["ec"]["primary"] = {**primary, "note": "the test split shares one chain with train"}
    cell = "/".join((primary["eval_split"], primary["subset"], primary["metric"]))
    summary = ledger_report.summary_page(state, ["model_a"])
    assert re.search(r"\| ec \| [^|]* ¶ \|", summary)
    assert f"¶ ec {cell}: the test split shares one chain with train" in summary
    markdown, _ = ledger_report.task_report(state, "ec")
    assert f"¶ {cell}: the test split shares one chain with train" in markdown


def test_the_cb513_cells_disclose_the_chain_shared_with_train(tmp_path):
    catalog = ledger.load_catalog()
    for task in ("ss_q3", "ss_q8"):
        primary = catalog["tasks"][task]["primary"]
        assert primary["eval_split"] == "cb513" and "1tii-C" in primary["note"]
        assert "structurally mapped subset of the published split" in primary["note"]
        assert "kept as published" not in primary["note"]
    import yaml

    values = yaml.safe_load(ledger.CATALOG_PATH.read_text())
    values["tasks"]["ss_q3"]["primary"]["note"] = " "
    path = tmp_path / "catalog.yaml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="note must be a non-empty string"):
        ledger.load_catalog(path)


# -- random-init identity: one cell never averages different initial encoders -------------------------------

def _random_init_probe(outputs, seed, value, weights, **kwargs):
    write_probe(outputs, ec_metrics("model_a.random_init", seed, value), random_init=True, init_fingerprint=weights,
                **kwargs)


def _cell(state, model, metric="fmax"):
    section, = [s for s in ledger_report.sections(state, "ec") if model in s["models"]]
    return ledger_report.cell_stats([r for r in section["rows"] if r["model_key"] == model and
                                     (r["eval_split"], r["subset"], r["metric"]) == ("test", "all", metric)])


def test_seeds_of_one_init_seed_from_different_initial_weights_are_not_averaged(tmp_path):
    from downstream import ledger_compare

    root = tmp_path / "results"
    first, second = tmp_path / "outputs_1", tmp_path / "outputs_2"
    for outputs, seed, value, weights in ((first, 0, 0.7, "a" * 64), (second, 1, 0.9, "b" * 64)):
        card(outputs, "model_a", SHA_A)
        _random_init_probe(outputs, seed, value, weights)
        write_probe(outputs, ec_metrics("model_a", seed, 0.5))
        write_probe(outputs, ec_metrics("model_b", seed, 0.6), sha=SHA_B)
        write_probe(outputs, ec_metrics("model_c", seed, 0.65), sha="c" * 64)
        card(outputs, "model_b", SHA_B)
        card(outputs, "model_c", "c" * 64)
        ledger.ingest(root, outputs_root=outputs, command="test")
    ledger.verify(root)
    state = ledger_report.load_state(root)
    stats = _cell(state, "model_a.random_init")
    assert stats["mean"] is None and stats["n_seeds"] == 0 and stats["n_rows"] == 2
    assert re.search(r"init seed 0 start from different initial weights .*'a{64}', 'b{64}'", stats["unavailable"])
    assert _cell(state, "model_a")["mean"] == pytest.approx(0.5)  # the same section, another model: unaffected
    markdown, rows = ledger_report.task_report(state, "ec")
    assert "UNAVAILABLE:mixed-init-weights (2 rows) †" in markdown and "not averaged: random-init rows" in markdown
    cell, = [r for r in rows if (r["model_key"], r["eval_split"], r["subset"], r["metric"]) ==
             ("model_a.random_init", "test", "all", "fmax")]
    assert cell["mean"] is None and "different initial weights" in cell["unavailable"]
    _, timeline = ledger_report.timeline_report(state, "ec")
    assert any(r["model_key"] == "model_a.random_init" and r["cell"].startswith("UNAVAILABLE") for r in timeline)
    summary = ledger_report.summary_page(state, ["model_a", "model_a.random_init"])
    assert "UNAVAILABLE:mixed-init-weights" in summary
    missing = ledger_report.missing_cells(state, ["model_a.random_init"], tasks=["ec"])
    assert any(m["category"] == "UNAVAILABLE:mixed-init-weights" and "superseded" in m["hint"] for m in missing)
    unrelated = ledger_compare.compare(state, "model_b", "model_c", tasks=["ec"], n_boot=10)["pairs"]
    assert unrelated and all(p["mean_a"] is not None for p in unrelated if p["metric"] == "fmax")
    against = ledger_compare.compare(state, "model_a", "model_a.random_init", tasks=["ec"], n_boot=10)["pairs"]
    fmax, = [p for p in against if (p["eval_split"], p["subset"], p["metric"]) == ("test", "all", "fmax")]
    assert fmax["mean_b"] is None and fmax["decision"].startswith("no decision: random-init rows")
    ledger_report.write_reports(root, models=["model_a", "model_a.random_init"])
    ledger.annotate(root, {"init_fingerprint": "b" * 64}, "superseded", "other initial weights")
    state = ledger_report.load_state(root)
    stats = _cell(state, "model_a.random_init")
    assert stats["seeds"] == [0] and stats["missing_provenance"] == [] and stats["unavailable"] is None
    pretrained = _cell(state, "model_a")
    assert pretrained["seeds"] == [0, 1] and "init_fingerprint" not in pretrained["missing_provenance"]


def test_finetune_seeds_start_from_their_own_weights_and_are_averaged(tmp_path):
    from ledger_helpers import write_finetune

    def build(outputs):
        for seed in (0, 1, 2):
            write_finetune(outputs, ec_metrics("model_a.random_init", seed, 0.4 + 0.01 * seed, protocol="finetune"),
                           random_init=True, init_fingerprint=f"{seed}" * 64)
    state = ledger_report.load_state(_ingest(tmp_path, build))
    stats = _cell(state, "model_a.random_init")
    assert stats["seeds"] == [0, 1, 2] and stats["missing_provenance"] == []


def test_a_rerun_of_one_finetune_seed_with_other_weights_cannot_mix_with_its_older_cells(tmp_path):
    from ledger_helpers import write_finetune

    root = tmp_path / "results"
    for name, macro, weights in (("outputs_1", True, "a" * 64), ("outputs_2", False, "b" * 64)):
        outputs = tmp_path / name
        card(outputs, "model_a", SHA_A)
        write_finetune(outputs, ec_metrics("model_a.random_init", 0, 0.4, protocol="finetune", macro=macro),
                       random_init=True, init_fingerprint=weights)
        ledger.ingest(root, outputs_root=outputs, command="test")
    stats = _cell(ledger_report.load_state(root), "model_a.random_init")
    assert stats["mean"] is None and "init seed 0 start from different initial weights" in stats["unavailable"]


def test_random_init_rows_without_a_fingerprint_are_unknown_provenance(tmp_path):
    import uuid

    root = _ingest(tmp_path, lambda outputs: _random_init_probe(outputs, 0, 0.7, "a" * 64))
    template = ledger.read_records(root, "measurements")
    ingest_id = str(uuid.uuid4())
    ledger.append_records(root, "measurements", [  # a row written before the field existed (no key at all)
        {**{k: v for k, v in row.items() if k != "init_fingerprint"}, "run_seed": 1, "row_id": str(uuid.uuid4()),
         "ingest_id": ingest_id, "ingested_utc": ledger.now_utc(), "source_metrics_path": "/legacy/seed1/metrics.json"}
        for row in template])
    state = ledger_report.load_state(root)
    stats = _cell(state, "model_a.random_init")
    assert stats["seeds"] == [0, 1] and stats["missing_provenance"] == ["init_fingerprint"]
    # a known encoder next to a row that records none is not averaged
    assert stats["mean"] is None and "mix init_fingerprint " + "a" * 64 + " with 1 row(s)" in stats["unavailable"]
    markdown, _ = ledger_report.task_report(state, "ec")
    assert "missing provenance ['init_fingerprint']" in markdown and "UNAVAILABLE:mixed-init-weights" in markdown
    ledger.annotate(root, {"init_fingerprint": "a" * 64}, "superseded", "keep the historical encoder only")
    legacy = _cell(ledger_report.load_state(root), "model_a.random_init")
    assert legacy["unavailable"] is None and legacy["seeds"] == [1] and legacy["mean"] is not None
    assert legacy["missing_provenance"] == ["init_fingerprint"]


def test_random_init_cells_whose_rows_all_lack_a_fingerprint_keep_their_mean_with_the_dagger(tmp_path):
    def build(outputs):
        for seed in (0, 1):
            _random_init_probe(outputs, seed, 0.6 + 0.1 * seed, None)

    state = ledger_report.load_state(_ingest(tmp_path, build))
    stats = _cell(state, "model_a.random_init")
    assert stats["unavailable"] is None and stats["mean"] == pytest.approx(0.65)
    assert stats["missing_provenance"] == ["init_fingerprint"] and ledger_report.format_cell(stats).endswith("†")


# -- random-init fine-tune not run yet; scaling models in the summary ----------------------------------

def test_a_random_init_control_without_fine_tune_rows_reads_not_run_yet(tmp_path):
    from ledger_helpers import write_finetune

    def build(outputs):
        write_probe(outputs, ec_metrics("model_a", 0, 0.50))
        write_probe(outputs, ec_metrics("model_a.random_init", 0, 0.40), random_init=True, init_fingerprint="a" * 64)
        write_finetune(outputs, ec_metrics("model_a", 0, 0.60, protocol="finetune"))
    state = ledger_report.load_state(_ingest(tmp_path, build))
    markdown, rows = ledger_report.task_report(state, "ec")
    finetune_part = markdown.split("finetune / finetune")[1]
    assert "model_a.random_init" in finetune_part.splitlines()[2] and "not run yet" in finetune_part
    assert any(r["model_key"] == "model_a.random_init" and r["cell"] == "not run yet" for r in rows)
    probe_part = markdown.split("frozen_probe /")[1].split("finetune /")[0]
    assert "not run yet" not in probe_part


def test_summary_models_gain_the_scaling_models_once_and_only_with_a_comparisons_file(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    assert ledger_report.add_summary_models(root, ["m", "m.random_init"]) == []
    assert not (root / "comparisons.yaml").exists()
    (root / "comparisons.yaml").write_text("summary_models:\n  - a\n  - m\n")
    assert ledger_report.add_summary_models(root, ["m", "m.random_init"]) == ["m.random_init"]
    assert ledger_report.add_summary_models(root, ["m", "m.random_init"]) == []
    import yaml
    assert yaml.safe_load((root / "comparisons.yaml").read_text())["summary_models"] == ["a", "m", "m.random_init"]


# -- rows of a task another checkout added are left out of the reports, loudly -----------------------------

def _ingest_with_foreign_task(tmp_path, task="futuretask"):
    """Ledger of one ``ec`` probe seed plus the same run under ``task``, ingested with a catalog that knows both."""
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    write_probe(outputs, ec_metrics("model_a", 0, 0.5))
    write_probe(outputs, {**ec_metrics("model_a", 0, 0.5), "task": task})
    catalog = ledger.load_catalog()
    catalog["tasks"][task] = catalog["tasks"]["ec"]
    ledger.ingest(root, outputs_root=outputs, command="test", catalog=catalog)
    foreign = sum(row["task"] == task for row in ledger.read_records(root, "measurements"))
    assert foreign > 0
    return root, foreign


def test_ledger_rows_of_a_task_outside_the_catalog_are_skipped_with_a_warning(tmp_path, capsys):
    root, foreign = _ingest_with_foreign_task(tmp_path)
    state = ledger_report.load_state(root)  # this checkout's catalog does not know the task
    assert {row["task"] for row in state["rows"]} == {"ec"}
    assert state["unknown_tasks"] == {"rows": {"futuretask": foreign}, "literature": {}}
    assert state["header"]["n_rows"] == len(ledger.read_records(root, "measurements"))  # the ledger file, not the view
    warning = capsys.readouterr().err
    assert "WARNING" in warning and f"futuretask ({foreign})" in warning
    written = ledger_report.write_reports(root)
    names = {path.name for path in written}
    assert "ec.md" in names and "futuretask.md" not in names
    note = "Not shown: unknown task"
    assert all(note in path.read_text() for path in written if path.suffix == ".md")
    assert f"futuretask ({foreign})" in (root / "reports" / "summary.md").read_text()


def test_the_report_command_exits_zero_when_the_ledger_holds_a_task_outside_the_catalog(tmp_path):
    root, _ = _ingest_with_foreign_task(tmp_path)
    assert ledger_report.main(["report", "--results-root", str(root)]) == 0
    assert (root / "reports" / "tasks" / "ec.md").is_file()


def test_literature_rows_of_a_task_outside_the_catalog_are_skipped_other_defects_stay_errors(tmp_path, capsys):
    root = _ingest(tmp_path, lambda outputs: write_probe(outputs, ec_metrics("model_a", 0, 0.5)))
    (root / "literature").mkdir()
    literature = root / "literature" / "literature.csv"
    good = "ec,SaProt,SaProt,fmax,test,all,88.2,,percent,full fine-tune,1,,saprot.pdf,7,T2\n"
    literature.write_text(LITERATURE_HEADER + good
                          + "futuretask,P,M,spearman,test,all,0.5,,ratio,probe,1,,p.pdf,1,T1\n"
                          + "futuretask,P,M,spearman,val,all,0.4,,ratio,probe,1,,p.pdf,1,T1\n")
    state = ledger_report.load_state(root)
    assert [row["task"] for row in state["literature"]] == ["ec"]
    assert state["unknown_tasks"]["literature"] == {"futuretask": 2}
    assert "literature rows: futuretask (2)" in capsys.readouterr().err
    assert "literature rows: futuretask (2)" in "\n".join(ledger_report.header_lines(state, "t"))
    literature.write_text(LITERATURE_HEADER + good.replace(",fmax,", ",no_such_metric,"))
    with pytest.raises(ValueError, match="no_such_metric"):
        ledger_report.load_state(root)


def test_a_task_that_became_unknown_loses_its_stale_generated_task_and_timeline_files(tmp_path):
    root, _ = _ingest_with_foreign_task(tmp_path)
    catalog = ledger.load_catalog()
    catalog["tasks"]["futuretask"] = catalog["tasks"]["ec"]
    known = ledger_report.write_reports(root, state=ledger_report.load_state(root, catalog=catalog))
    stale = [root / "reports" / kind / f"futuretask.{ext}" for kind in ("tasks", "timeline") for ext in ("md", "csv")]
    assert set(stale) <= set(known) and all(path.is_file() for path in stale)
    bystander = root / "reports" / "tasks" / "notes.md"  # not generated for any task of the ledger
    bystander.write_text("kept")
    ledger_report.write_reports(root)  # this checkout's catalog lacks the task
    assert not any(path.exists() for path in stale), "a report of a task this checkout cannot read stays in place"
    assert (root / "reports" / "tasks" / "ec.md").is_file() and (root / "reports" / "timeline" / "ec.csv").is_file()
    assert bystander.read_text() == "kept"
    assert "futuretask (" in (root / "reports" / "summary.md").read_text()  # the note still names the task
    ledger_report.write_reports(root)  # nothing left to remove: no error


def test_stale_task_reports_are_removed_only_by_the_report_kinds_that_regenerate_them(tmp_path):
    root, _ = _ingest_with_foreign_task(tmp_path)
    catalog = ledger.load_catalog()
    catalog["tasks"]["futuretask"] = catalog["tasks"]["ec"]
    ledger_report.write_reports(root, state=ledger_report.load_state(root, catalog=catalog))
    ledger_report.write_reports(root, which=("summary",))
    assert (root / "reports" / "tasks" / "futuretask.md").is_file()
    ledger_report.write_reports(root, which=("timeline",))
    assert not (root / "reports" / "timeline" / "futuretask.md").exists()
    assert (root / "reports" / "tasks" / "futuretask.md").is_file()


def test_an_unknown_task_name_that_is_not_a_plain_file_name_never_reaches_outside_the_reports_tree(tmp_path):
    root, _ = _ingest_with_foreign_task(tmp_path)
    ledger_report.write_reports(root)
    outside = root / "reports" / "tasks" / ".." / "outside.md"
    outside.write_text("keep")
    state = ledger_report.load_state(root)
    state["unknown_tasks"]["rows"]["../outside"] = 1
    ledger_report.write_reports(root, state=state)
    assert outside.read_text() == "keep"


# -- stale cleanup stays inside the reports namespace and removes only generated files ----------------------

def test_stale_cleanup_never_follows_a_symlinked_report_directory_to_delete_outside_the_reports_tree(tmp_path):
    root, _ = _ingest_with_foreign_task(tmp_path)
    external = tmp_path / "external"
    external.mkdir()
    outside = {name: external / name for name in ("futuretask.md", "futuretask.csv")}
    for path in outside.values():
        path.write_text("# Task table: futuretask\nhand-written, even with a generated-looking title\n")
    (root / "reports").mkdir()
    (root / "reports" / "tasks").symlink_to(external, target_is_directory=True)
    (root / "reports" / "timeline").symlink_to(external, target_is_directory=True)
    ledger_report.write_reports(root, which=("tasks", "timeline"))
    assert all(path.read_text().endswith("title\n") for path in outside.values())


def test_stale_cleanup_refuses_a_symlinked_reports_directory(tmp_path):
    root, _ = _ingest_with_foreign_task(tmp_path)
    external = tmp_path / "external_reports"
    (external / "tasks").mkdir(parents=True)
    keep = external / "tasks" / "futuretask.md"
    keep.write_text("# Task table: futuretask\n")
    (root / "reports").symlink_to(external, target_is_directory=True)
    ledger_report.write_reports(root, which=("tasks",))
    assert keep.is_file()


def test_stale_cleanup_removes_only_the_link_of_a_leaf_symlink(tmp_path):
    root, _ = _ingest_with_foreign_task(tmp_path)
    target = tmp_path / "target.md"
    target.write_text("keep")
    directory = root / "reports" / "tasks"
    directory.mkdir(parents=True)
    link = directory / "futuretask.md"
    link.symlink_to(target)
    ledger_report.write_reports(root, which=("tasks",))
    assert not link.is_symlink() and target.read_text() == "keep"


def test_stale_cleanup_keeps_a_file_it_never_generated_under_the_name_of_an_unknown_task(tmp_path, capsys):
    root, _ = _ingest_with_foreign_task(tmp_path)
    directory = root / "reports" / "tasks"
    timeline = root / "reports" / "timeline"
    directory.mkdir(parents=True)
    timeline.mkdir(parents=True)
    manual = {directory / "futuretask.md": "hand-written notes\n", directory / "futuretask.csv": "a,b\n1,2\n",
              timeline / "futuretask.md": "# Task table: futuretask\n"}  # a task-table title in the timeline directory
    for path, text in manual.items():
        path.write_text(text)
    ledger_report.write_reports(root, which=("tasks", "timeline"))
    assert {path: path.read_text() for path in manual} == manual
    assert "was not generated by this tool" in capsys.readouterr().err


def test_stale_cleanup_removes_generated_files_and_an_empty_generated_csv_and_leaves_known_tasks(tmp_path):
    root, _ = _ingest_with_foreign_task(tmp_path)
    catalog = ledger.load_catalog()
    catalog["tasks"]["futuretask"] = catalog["tasks"]["ec"]
    ledger_report.write_reports(root, state=ledger_report.load_state(root, catalog=catalog))
    (root / "reports" / "tasks" / "futuretask.csv").write_text("")  # what a task without rows leaves
    ledger_report.write_reports(root)
    reports = root / "reports"
    assert not any((reports / kind / f"futuretask.{ext}").exists() for kind in ("tasks", "timeline")
                   for ext in ("md", "csv"))
    assert (reports / "tasks" / "ec.md").is_file() and (reports / "timeline" / "ec.csv").is_file()
