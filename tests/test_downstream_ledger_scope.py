"""Cells planned out of scope by design: declaration, validation, report, missing list, summary and comparison."""

from __future__ import annotations

import copy

import pytest
import yaml

from downstream import ledger, ledger_compare, ledger_report
from ledger_helpers import SHA_A, SHA_B, card, ec_metrics, write_finetune, write_probe

REASON = "random_init_finetune_not_scheduled"
CONTROL = "model_a.random_init"


def _write_scope(root, *entries):
    root.mkdir(parents=True, exist_ok=True)
    (root / ledger_report.SCOPE_FILE).write_text(
        yaml.safe_dump({"schema_version": 1, "planned_out_of_scope": list(entries)}, sort_keys=False))


def _entry(model=CONTROL, family="finetune", tasks=("ec",), reason=REASON):
    return {"model": model, "protocol_family": family, "tasks": list(tasks), "reason": reason}


def _ingest(tmp_path, build, *, scope=()):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    card(outputs, "po", SHA_B)
    build(outputs)
    ledger.ingest(root, outputs_root=outputs, command="test")
    if scope:
        _write_scope(root, *scope)
    return root


def _control_without_finetune(outputs):
    write_probe(outputs, ec_metrics("model_a", 0, 0.50))
    write_probe(outputs, ec_metrics(CONTROL, 0, 0.40), random_init=True, init_fingerprint="a" * 64)
    write_finetune(outputs, ec_metrics("model_a", 0, 0.60, protocol="finetune"))


def _finetune_part(markdown):
    return markdown.split("finetune / finetune")[1]


# -- the report -------------------------------------------------------------------------------------------

def test_a_declared_cell_reads_planned_out_of_scope_with_its_reason_and_an_undeclared_one_stays_not_run_yet(tmp_path):
    undeclared = ledger_report.load_state(_ingest(tmp_path / "u", _control_without_finetune))
    markdown, _ = ledger_report.task_report(undeclared, "ec")
    assert "not run yet" in _finetune_part(markdown) and "planned out of scope" not in markdown

    state = ledger_report.load_state(_ingest(tmp_path / "d", _control_without_finetune, scope=[_entry()]))
    markdown, rows = ledger_report.task_report(state, "ec")
    part = _finetune_part(markdown)
    assert CONTROL in part.splitlines()[2] and "| planned out of scope by design |" in part
    assert "not run yet" not in part
    assert any(r["model_key"] == CONTROL and r["cell"] == "planned out of scope by design" and r["mean"] is None
               for r in rows)
    reason = state["catalog"]["scope_reasons"][REASON]
    assert f"planned out of scope by design, {CONTROL}: {reason}" in markdown
    # the unmeasured parts are named as such
    assert "Not established" in reason and "lower encoder learning rate makes the protein controls sound" in reason
    probe_part = markdown.split("frozen_probe /")[1].split("finetune /")[0]
    assert "planned out of scope" not in probe_part


def test_the_declaration_is_per_task_and_per_family(tmp_path):
    for entry in (_entry(tasks=["fold"]), _entry(family="frozen_probe"), _entry(model="other.random_init")):
        state = ledger_report.load_state(_ingest(tmp_path / str(id(entry)), _control_without_finetune, scope=[entry]))
        markdown, _ = ledger_report.task_report(state, "ec")
        assert "planned out of scope" not in markdown and "not run yet" in _finetune_part(markdown)


def test_a_result_replaces_the_label(tmp_path):
    def build(outputs):
        _control_without_finetune(outputs)
        write_finetune(outputs, ec_metrics(CONTROL, 0, 0.30, protocol="finetune"), random_init=True,
                       init_fingerprint="a" * 64)
    state = ledger_report.load_state(_ingest(tmp_path, build, scope=[_entry()]))
    markdown, rows = ledger_report.task_report(state, "ec")
    assert "planned out of scope" not in markdown and "not run yet" not in markdown
    assert any(r["model_key"] == CONTROL and r["mean"] == pytest.approx(0.30) for r in rows)


# -- the missing list and the summary ---------------------------------------------------------------------

_FINETUNE_CELL = {"eval_split": "test", "subset": "all", "metric": "fmax"}


def _control_with_finetune_result(outputs):
    _control_without_finetune(outputs)
    write_finetune(outputs, ec_metrics(CONTROL, 0, 0.30, protocol="finetune"), random_init=True,
                   init_fingerprint="a" * 64)


@pytest.mark.parametrize("status", ["superseded", "invalid", "smoke"])
def test_a_non_valid_result_is_never_reported_as_planned_or_not_run_by_report_compare_or_lookup(tmp_path, status):
    root = _ingest(tmp_path, _control_with_finetune_result, scope=[_entry()])
    ledger.annotate(root, {"model_key": CONTROL, "protocol_family": "finetune"}, status, "result exists, old data")
    state = ledger_report.load_state(root)
    markdown, rows = ledger_report.task_report(state, "ec")
    resulted = {r["metric"] for r in state["rows"] if r["model_key"] == CONTROL and r["protocol_family"] == "finetune"}
    cells = {r["metric"]: r["cell"] for r in rows if r["model_key"] == CONTROL and r["protocol_family"] == "finetune"}
    assert resulted and all(cells[m] == "OLD-REVISION-ONLY" for m in resulted)  # the old result is shown as such
    # the family ran for this model and task, so the declaration no longer holds: the rest is a real absence
    assert all(c == "MISSING:metric-not-in-file" for m, c in cells.items() if m not in resulted)
    assert ledger_report.PLANNED_OUT_OF_SCOPE not in markdown and ledger_report.NOT_RUN_YET not in _finetune_part(markdown)
    result = ledger_compare.compare(state, "model_a", CONTROL, tasks=["ec"], n_boot=10)
    only_a = [e for e in result["only_a"] if e["protocol_id"] == "finetune"]
    assert only_a and all(e["scope_reason"] is None for e in only_a)
    for entry in only_a:
        if entry["metric"] in resulted:  # B has a result of this cell, only not a valid one
            assert entry["reason"].startswith("OLD-REVISION-ONLY in B") and status in entry["reason"]
        else:
            assert entry["reason"] == "not in B"
    assert ledger_report.PLANNED_OUT_OF_SCOPE not in ledger_compare.compare_markdown(state, copy.deepcopy(result))
    assert ledger_report.lookup(state, "ec", CONTROL, "finetune", _FINETUNE_CELL)["category"] == "OLD-REVISION-ONLY"


def test_a_superseded_cell_of_a_control_with_other_valid_cells_reads_old_revision_only(tmp_path):
    root = _ingest(tmp_path, _control_with_finetune_result, scope=[_entry()])
    ledger.annotate(root, {"model_key": CONTROL, "protocol_family": "finetune", "metric": "fmax"}, "superseded", "old")
    state = ledger_report.load_state(root)
    _, rows = ledger_report.task_report(state, "ec")
    cells = {r["metric"]: r["cell"] for r in rows if r["model_key"] == CONTROL and r["protocol_family"] == "finetune"}
    assert cells["fmax"] == "OLD-REVISION-ONLY"
    assert ledger_report.lookup(state, "ec", CONTROL, "finetune", _FINETUNE_CELL)["category"] == "OLD-REVISION-ONLY"


def _models_state(tmp_path, scope):
    def build(outputs):
        write_probe(outputs, ec_metrics("model_a", 0, 0.5))
    return ledger_report.load_state(_ingest(tmp_path, build, scope=scope))


def test_a_declared_absence_is_not_missing_and_an_unplanned_one_still_is(tmp_path):
    state = _models_state(tmp_path, [_entry(model="ghost", family="frozen_probe", tasks=["ec"])])
    planned: list = []
    missing = ledger_report.missing_cells(state, ["model_a", "ghost", "po"], tasks=["ec"], planned=planned)
    assert {m["model_key"] for m in missing} >= {"po"} and "ghost" not in {m["model_key"] for m in missing}
    assert planned and {p["model_key"] for p in planned} == {"ghost"} and {p["reason"] for p in planned} == {REASON}
    assert len(planned) == len(ledger.task_spec(state["catalog"], "ec")["required"])
    assert ledger_report.missing_cells(state, ["ghost"], tasks=["ec"]) == []  # the default call lists no planned cell
    markdown = ledger_report.missing_markdown(state, ["model_a", "ghost", "po"], missing, planned)
    assert f"## Planned out of scope by design ({len(planned)}; not missing, not counted above)" in markdown
    assert "ghost" not in markdown.split("| task | model | protocol | eval_split | subset | metric | category")[1].split("## ")[0]
    assert f"planned out of scope by design, ghost: {state['catalog']['scope_reasons'][REASON]}" in markdown


def test_a_partial_or_metric_less_cell_is_never_taken_for_scope(tmp_path):
    def build(outputs):
        for seed in (0, 1):  # 2 of 3 expected seeds
            write_probe(outputs, ec_metrics("model_a", seed, 0.50, macro=False))
    state = ledger_report.load_state(_ingest(tmp_path, build, scope=[_entry(model="model_a", family="frozen_probe")]))
    planned: list = []
    categories = {m["category"] for m in ledger_report.missing_cells(state, ["model_a"], tasks=["ec"], planned=planned)}
    assert "MISSING:seeds 2/3" in categories and "MISSING:metric-not-in-file" in categories and planned == []


def test_the_summary_leaves_planned_cells_out_of_the_expected_count_and_names_them(tmp_path):
    state = _models_state(tmp_path, [_entry(model="ghost", family="frozen_probe", tasks=["ec"])])
    plain = ledger_report.summary_page(_models_state(tmp_path / "p", []), ["model_a", "ghost"])
    page = ledger_report.summary_page(state, ["model_a", "ghost"])
    assert "planned out of scope by design" in page and "planned out of scope" not in plain
    assert f"planned out of scope by design, ghost: {state['catalog']['scope_reasons'][REASON]}" in page

    def counts(text):
        line = next(l for l in text.splitlines() if l.startswith("- For the 2 selected models"))
        return [int(n) for n in __import__("re").findall(r"expected (\d+) cells, filled (\d+), missing (\d+)", line)[0]]
    expected_plain, filled_plain, missing_plain = counts(plain)
    expected, filled, missing = counts(page)
    assert filled == filled_plain and expected < expected_plain and missing < missing_plain
    assert "Not counted:" in page and "planned out of scope by design" in page


def test_write_reports_writes_the_planned_section_and_keeps_the_csv_to_missing_cells(tmp_path):
    root = _ingest(tmp_path, lambda outputs: write_probe(outputs, ec_metrics("model_a", 0, 0.5)),
                   scope=[_entry(model="ghost", family="frozen_probe", tasks=["ec"])])
    ledger_report.write_reports(root, models=["model_a", "ghost"])
    assert "## Planned out of scope by design" in (root / "reports" / "missing_cells.md").read_text()
    csv_lines = (root / "reports" / "missing_cells.csv").read_text().splitlines()
    assert not any(line.startswith("ec,ghost,") for line in csv_lines)  # declared for ec only
    assert any(line.startswith("go_mf,ghost,") for line in csv_lines)   # every other task is still missing


# -- the declaration file ----------------------------------------------------------------------------------

@pytest.mark.parametrize("content, message", [
    ({"schema_version": 2, "planned_out_of_scope": []}, "schema_version: 1"),
    ({"schema_version": 1}, "schema_version: 1"),
    ({"schema_version": 1, "planned_out_of_scope": {}}, "planned_out_of_scope list"),
    ({"schema_version": 1, "planned_out_of_scope": [{"model": "m"}]}, "exactly model, protocol_family, tasks and reason"),
    ({"schema_version": 1, "planned_out_of_scope": [_entry(family="evaluation")]}, "protocol_family 'evaluation'"),
    ({"schema_version": 1, "planned_out_of_scope": [_entry(tasks=[])]}, "non-empty list of task names"),
    ({"schema_version": 1, "planned_out_of_scope": [{**_entry(), "tasks": "ec"}]}, "non-empty list of task names"),
    ({"schema_version": 1, "planned_out_of_scope": [_entry(reason="because")]}, "not a catalog scope_reasons key"),
    ({"schema_version": 1, "planned_out_of_scope": [_entry(), _entry(tasks=["fold"])]}, "declared twice"),
])
def test_a_bad_declaration_stops_the_report_loudly(tmp_path, content, message):
    root = _ingest(tmp_path, lambda outputs: write_probe(outputs, ec_metrics("model_a", 0, 0.5)))
    (root / ledger_report.SCOPE_FILE).write_text(yaml.safe_dump(content))
    with pytest.raises(ValueError, match=message):
        ledger_report.load_state(root)


def test_a_task_this_catalog_does_not_know_is_kept_without_effect(tmp_path):
    root = _ingest(tmp_path, lambda outputs: write_probe(outputs, ec_metrics("model_a", 0, 0.5)),
                   scope=[_entry(tasks=["futuretask", "ec"])])
    state = ledger_report.load_state(root)
    assert state["planned_scope"][CONTROL, "finetune", "futuretask"] == REASON


def test_declare_replaces_the_entry_of_a_model_and_family_removes_it_and_changes_nothing_twice(tmp_path):
    root = tmp_path / "results"
    declare = lambda tasks, **kw: ledger_report.declare_planned_scope(root, CONTROL, "finetune", tasks, REASON, **kw)
    assert declare([]) is False and not (root / ledger_report.SCOPE_FILE).exists()
    assert declare(["ec", "fold", "ec"]) is True and declare(["ec", "fold"]) is False
    assert ledger_report.declare_planned_scope(root, "other", "frozen_probe", ["ss_q3"], REASON) is True
    assert declare(["fold"]) is True  # the latest scope replaces, never accumulates
    content = yaml.safe_load((root / ledger_report.SCOPE_FILE).read_text())
    assert content["planned_out_of_scope"] == [_entry(model="other", family="frozen_probe", tasks=["ss_q3"]),
                                               _entry(tasks=["fold"])]
    assert declare([]) is True
    assert [e["model"] for e in yaml.safe_load((root / ledger_report.SCOPE_FILE).read_text())["planned_out_of_scope"]] \
        == ["other"]
    assert not list(root.glob("*.partial"))


def test_declare_refuses_an_unknown_reason_or_family_and_leaves_the_file_unchanged(tmp_path):
    root = tmp_path / "results"
    ledger_report.declare_planned_scope(root, CONTROL, "finetune", ["ec"], REASON)
    before = (root / ledger_report.SCOPE_FILE).read_bytes()
    with pytest.raises(ValueError, match="not a catalog scope_reasons key"):
        ledger_report.declare_planned_scope(root, CONTROL, "finetune", ["fold"], "because")
    with pytest.raises(ValueError, match="protocol_family 'evaluation'"):
        ledger_report.declare_planned_scope(root, CONTROL, "evaluation", ["fold"], REASON)
    assert (root / ledger_report.SCOPE_FILE).read_bytes() == before and not list(root.glob("*.partial"))
    (root / ledger_report.SCOPE_FILE).write_text("schema_version: 1\nplanned_out_of_scope: oops\n")
    with pytest.raises(ValueError, match="planned_out_of_scope list"):
        ledger_report.declare_planned_scope(root, CONTROL, "finetune", ["ec"], REASON)  # a bad file is never rewritten


def test_the_declare_scope_command_writes_the_entry(tmp_path, capsys):
    root = tmp_path / "results"
    argv = ["declare-scope", "--results-root", str(root), "--model", CONTROL, "--protocol-family", "finetune",
            "--tasks", "ec", "fold", "--reason", REASON]
    assert ledger_report.main(argv) == 0
    assert '"changed": true' in capsys.readouterr().out
    assert yaml.safe_load((root / ledger_report.SCOPE_FILE).read_text())["planned_out_of_scope"] == [
        _entry(tasks=["ec", "fold"])]
    with pytest.raises(SystemExit):
        ledger_report.main(["declare-scope", "--results-root", str(root), "--model", CONTROL])


def test_the_catalog_refuses_an_empty_scope_reason(tmp_path):
    catalog = ledger.CATALOG_PATH.read_text()
    text = catalog.replace("scope_reasons:\n  random_init_finetune_not_scheduled: >-",
                           "scope_reasons:\n  random_init_finetune_not_scheduled: ''\n  other: >-")
    assert text != catalog
    path = tmp_path / "catalog.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="scope_reasons.random_init_finetune_not_scheduled"):
        ledger.load_catalog(path)


# -- the comparison -----------------------------------------------------------------------------------------

def test_a_cell_only_in_one_model_names_a_declared_scope_and_an_undeclared_one_stays_not_in(tmp_path):
    def build(outputs):
        _control_without_finetune(outputs)
        write_finetune(outputs, ec_metrics("model_a", 1, 0.61, protocol="finetune"))
    for scope, expected in (([_entry()], "planned out of scope by design in A"), ([], "not in A")):
        root = _ingest(tmp_path / expected.replace(" ", "_"), build, scope=scope)
        state = ledger_report.load_state(root)
        result = ledger_compare.compare(state, CONTROL, "model_a", n_boot=10)
        finetune_only = [e for e in result["only_b"] if e["protocol_id"] == "finetune"]
        assert finetune_only and {e["reason"] for e in finetune_only} == {expected}
        # the other direction never calls the declared model's own cells a scope
        assert all(e["scope_reason"] is None for e in result["only_a"])
        markdown = ledger_compare.compare_markdown(state, copy.deepcopy(result))
        legend = f"planned out of scope by design, {CONTROL}: {state['catalog']['scope_reasons'][REASON]}"
        assert (legend in markdown) == bool(scope)


# -- one declaration never loses another --------------------------------------------------------------------

def test_two_interleaved_declarations_of_different_models_keep_both(tmp_path, monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    root = tmp_path / "results"
    a_inside = threading.Event()
    original = ledger_report._parse_scope

    def slow_parse(content, catalog, path):
        parsed = original(content, catalog, path)
        if [e["model"] for e in content["planned_out_of_scope"]] == ["a"]:
            a_inside.set()   # the second declaration starts while the first still holds what it read
            time.sleep(0.5)
        return parsed
    monkeypatch.setattr(ledger_report, "_parse_scope", slow_parse)

    def declare(model):
        if model == "b":
            assert a_inside.wait(timeout=10)
        return ledger_report.declare_planned_scope(root, model, "finetune", ["ec"], REASON)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(declare, "a"), pool.submit(declare, "b")]
        assert [f.result(timeout=30) for f in futures] == [True, True]
    declared = yaml.safe_load((root / ledger_report.SCOPE_FILE).read_text())["planned_out_of_scope"]
    assert {e["model"] for e in declared} == {"a", "b"}
    assert not list(root.glob("*.partial"))
