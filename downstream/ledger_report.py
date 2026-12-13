"""Reports generated from the results ledger (rewritten on every run; the ledger is the source).

    python -m downstream.ledger_report report  [--models A B ...]   tasks/, timeline/, summary.md, missing_cells.*
    python -m downstream.ledger_report summary [--models A B ...]   summary.md only
    python -m downstream.ledger_report missing [--models A B ...]   missing_cells.md/.csv only
    python -m downstream.ledger_report declare-scope --model M --protocol-family F --tasks T ... --reason KEY

Reports go to ``$MIND_RESULTS_ROOT/reports/``. A column only ever holds one comparable setting: rows are
grouped by (task, protocol family, protocol id, pooling, data revision, split tag, representation,
protocol-settings hash, per-run data fingerprint over the evaluated processed files); a different value of
any of these starts a new "Setting" section (a task with one split per seed, catalog ``split_replicates``, groups the runs
of its split tags ``seed<k>`` into one setting: they are the repeats of a cell). Superseded / invalid / smoke rows leave the task tables and stay in
the timeline. No cell is left empty: a missing cell names its category (MISSING:..., UNDEFINED:..., NO-CODE,
OLD-REVISION-ONLY). Literature numbers (``<root>/literature/literature.csv``) are shown in a
separate column in their own unit and protocol; they are never mixed into model columns.

A cell with no result that ``<root>/planned_scope.yaml`` declares for its (model, protocol family, task) reads
"planned out of scope by design" with the written reason of the catalog (``scope_reasons``); it is not a missing cell and
is not counted in ``missing_cells.md``. Any other absence stays missing, and a result always replaces the label. The
declaration is a versioned file of the results root, written by ``declare_planned_scope`` (the scaling evaluation stage
and the ``declare-scope`` command above), and is validated when the state is loaded.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import stat
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from downstream import ledger

STD_DDOF = 1  # sample std (n-1); downstream.report keeps ddof=0, so the same seeds can show two std values
LITERATURE_COLUMNS = ("task", "paper", "model", "metric", "eval_split", "subset", "value", "std", "unit", "protocol",
                      "n_seeds", "split_note", "pdf", "page", "table")
LITERATURE_REQUIRED = ("task", "paper", "model", "metric", "eval_split", "subset", "value", "unit", "protocol", "pdf",
                       "page", "table")
NON_SUMMARY_FAMILIES = ("pretraining", "diagnostic")
PRETRAIN_SEED_WARNING = ("pretraining-seed noise was not measured: every model comes from a single pretraining run "
                         "(one seed); how different the result of a model trained with the same settings and another "
                         "seed would be is unknown.")
_SECTION_FIELDS = ("task", "protocol_family", "protocol_id", "pooling", "data_revision", "split_tag", "representation",
                   "protocol_settings_sha256")
NOT_RUN_YET = "not run yet"
PLANNED_OUT_OF_SCOPE = "planned out of scope by design"
SCOPE_FILE = "planned_scope.yaml"
SCOPE_FAMILIES = ("frozen_probe", "finetune")
# categories of a cell that has no result at all; a stale (OLD-REVISION-ONLY), partial or undefined cell is never scope
_ABSENT_CATEGORIES = ("MISSING:not-run", "MISSING:model-not-in-ledger", "MISSING:embedding-only")
_FAMILY_ORDER = {"frozen_probe": 0, "finetune": 1, "evaluation": 2}


# ---------------------------------------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------------------------------------

def load_literature(root: Path, catalog: dict, unknown_tasks: Optional[dict] = None) -> Optional[list]:
    """Rows of ``<root>/literature/literature.csv`` (None when the file does not exist yet).

    The file is shared by every checkout, so it can hold rows of a task this checkout's catalog does not know. Those
    rows are left out and counted per task in ``unknown_tasks`` (when given); every other defect of a row is an error.
    """
    path = Path(root) / "literature" / "literature.csv"
    if not path.exists():
        return None
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != LITERATURE_COLUMNS:
            raise ValueError(f"{path}: columns must be {','.join(LITERATURE_COLUMNS)}, got {reader.fieldnames}")
        rows = list(reader)
    shown = []
    for number, row in enumerate(rows, start=2):
        where = f"{path} line {number}"
        for field in LITERATURE_REQUIRED:
            if not (row.get(field) or "").strip():
                raise ValueError(f"{where}: field {field!r} is empty (unit, protocol and pdf/page/table are required)")
        if row["task"] not in catalog["tasks"]:
            if unknown_tasks is None:
                raise ValueError(f"{where}: task {row['task']!r} is not in the ledger catalog")
            unknown_tasks[row["task"]] = unknown_tasks.get(row["task"], 0) + 1
            continue
        if row["metric"] not in catalog["metrics"]:
            raise ValueError(f"{where}: metric {row['metric']!r} is not in the ledger catalog")
        try:
            row["value_float"] = float(row["value"])
            row["std_float"] = float(row["std"]) if row["std"].strip() else None
        except ValueError as exc:
            raise ValueError(f"{where}: value/std must be numbers ({exc})") from exc
        shown.append(row)
    return shown


REPLICATE_SPLIT_TAG = "per-seed splits"


def _group_split_replicates(rows: list, catalog: dict) -> None:
    """Make the runs of a task with one split per seed one setting.

    The runs of the tags ``seed0``, ``seed1`` ... are the repeats of one cell, so their split tag and data fingerprint
    (both differ by construction) are replaced by constants in the report state (``run_split_tag`` keeps the real
    tag). What the fingerprint would guard stays guarded: all valid rows of one task, data revision, split tag and
    evaluated split must come from one processed file, otherwise this raises.
    """
    replicated = {task for task, spec in catalog["tasks"].items() if spec.get("split_replicates")}
    files = {}
    for row in rows:
        if row["task"] not in replicated:
            continue
        if row["status"] == "valid" and row["eval_processed_sha256"] is not None:
            key = (row["task"], row["data_revision"], row["split_tag"], row["eval_split"])
            if files.setdefault(key, row["eval_processed_sha256"]) != row["eval_processed_sha256"]:
                raise ValueError(f"{key}: valid rows were evaluated on two different processed files; mark the "
                                 "superseded rows with `ledger annotate` or use another processed revision")
        row["run_split_tag"] = row["split_tag"]
        row["split_tag"] = REPLICATE_SPLIT_TAG
        row["data_fingerprint"] = ledger.sha256_json([REPLICATE_SPLIT_TAG, row["task"], row["data_revision"]])


def _unknown_task_note(unknown: dict) -> Optional[str]:
    """One line naming the tasks left out of a report because the catalog lacks them (None when there are none)."""
    parts = []
    for source, label in (("rows", "ledger rows"), ("literature", "literature rows")):
        if unknown[source]:
            parts.append(label + ": " + ", ".join(f"{task} ({count})" for task, count in sorted(unknown[source].items())))
    if not parts:
        return None
    return ("Not shown: unknown task (not in this checkout's catalog; use a checkout whose catalog has it to see them) - "
            + "; ".join(parts))


def load_planned_scope(root: Path, catalog: dict) -> dict:
    """``{(model, protocol_family, task): reason_key}`` declared in ``<root>/planned_scope.yaml`` (empty without it).

    Every defect is an error: an unreadable file, a wrong shape, a protocol family outside ``SCOPE_FAMILIES``, a reason
    the catalog (``scope_reasons``) does not write out, a repeated (model, family). A task this checkout's catalog does
    not know is kept: the file is shared by every checkout, and the entry changes nothing here.
    """
    path = Path(root) / SCOPE_FILE
    if not path.exists():
        return {}
    return _parse_scope(yaml.safe_load(path.read_text()), catalog, path)


def _parse_scope(content, catalog: dict, path: Path) -> dict:
    if (not isinstance(content, dict) or content.get("schema_version") != 1
            or set(content) != {"schema_version", "planned_out_of_scope"}
            or not isinstance(content["planned_out_of_scope"], list)):
        raise ValueError(f"{path}: expected a mapping with schema_version: 1 and a planned_out_of_scope list")
    reasons = catalog.get("scope_reasons") or {}
    scope: dict = {}
    declared = set()
    for entry in content["planned_out_of_scope"]:
        if not isinstance(entry, dict) or set(entry) != {"model", "protocol_family", "tasks", "reason"}:
            raise ValueError(f"{path}: every entry needs exactly model, protocol_family, tasks and reason, got {entry!r}")
        model, family, tasks, reason = entry["model"], entry["protocol_family"], entry["tasks"], entry["reason"]
        if not isinstance(model, str) or not model:
            raise ValueError(f"{path}: entry model must be a non-empty string, got {model!r}")
        if family not in SCOPE_FAMILIES:
            raise ValueError(f"{path}: entry for {model!r}: protocol_family {family!r} is not one of {SCOPE_FAMILIES}")
        if not isinstance(tasks, list) or not tasks or not all(isinstance(t, str) and t for t in tasks):
            raise ValueError(f"{path}: entry for {model!r}: tasks must be a non-empty list of task names, got {tasks!r}")
        if reason not in reasons:
            raise ValueError(f"{path}: entry for {model!r}: reason {reason!r} is not a catalog scope_reasons key "
                             f"({sorted(reasons)})")
        if (model, family) in declared:
            raise ValueError(f"{path}: {model!r} is declared twice for protocol_family {family!r}")
        declared.add((model, family))
        for task in tasks:
            scope[model, family, task] = reason
    return scope


def declare_planned_scope(root: Optional[Path], model: str, protocol_family: str, tasks: list, reason: str,
                          catalog: Optional[dict] = None) -> bool:
    """Record that ``model`` is planned out of scope for ``tasks`` of ``protocol_family``; True when the file changed.

    The entry of (model, protocol_family) is replaced, so the file always holds the latest scope; no tasks removes it.
    The existing file and the new content are both validated before anything is written; the file is replaced
    atomically from a unique temporary sibling. The whole read, validate and replace runs under the exclusive root lock
    of the ledger, so two declarations of different models never lose one another. Without a file one is created.
    """
    root = ledger.results_root(root)
    catalog = catalog or ledger.load_catalog()
    path = root / SCOPE_FILE
    with ledger._locked(root):  # the ledger's exclusive root lock: read, validate and replace are one step
        load_planned_scope(root, catalog)
        content = (yaml.safe_load(path.read_text()) if path.exists()
                   else {"schema_version": 1, "planned_out_of_scope": []})
        entries = [e for e in content["planned_out_of_scope"]
                   if (e["model"], e["protocol_family"]) != (model, protocol_family)]
        if tasks:
            entries.append({"model": model, "protocol_family": protocol_family, "tasks": list(dict.fromkeys(tasks)),
                            "reason": reason})
        updated = {"schema_version": 1, "planned_out_of_scope": entries}
        _parse_scope(updated, catalog, path)
        if updated == content:
            return False
        fd, partial = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".partial")
        try:
            with os.fdopen(fd, "w") as handle:
                handle.write(yaml.safe_dump(updated, sort_keys=False))
            os.replace(partial, path)
        except BaseException:
            Path(partial).unlink(missing_ok=True)
            raise
    return True


def planned_scope(state: dict, task: str, model: str, protocol_family: Optional[str]) -> Optional[str]:
    """Reason key when the results root declares this (model, family, task) planned out of scope, else None."""
    return state["planned_scope"].get((model, protocol_family, task))


OLD_REVISION_ONLY = "OLD-REVISION-ONLY"


def result_rows_of_any_status(state: dict, task: str, model: str, *, protocol_family: Optional[str] = None,
                              protocol_id: Optional[str] = None, cell: Optional[tuple] = None) -> list:
    """Ledger rows of ``model`` on ``task`` of any status (valid, superseded, invalid, smoke), narrowed by the given
    protocol family, protocol id and (eval_split, subset, metric) cell."""
    return [r for r in state["rows"] if r["task"] == task and r["model_key"] == model
            and (protocol_family is None or r["protocol_family"] == protocol_family)
            and (protocol_id is None or r["protocol_id"] == protocol_id)
            and (cell is None or (r["eval_split"], r["subset"], r["metric"]) == tuple(cell))]


def absence_of_valid_cell(state: dict, task: str, model: str, protocol_family: Optional[str], *,
                          protocol_id: Optional[str] = None, cell: Optional[tuple] = None) -> tuple:
    """The one decision of the task table, ``ds-compare`` and ``lookup`` for a cell without a valid result:
    ``(statuses, planned_reason, family_ran)``.

    ``statuses``: the sorted statuses of the ledger rows of this very cell (superseded, invalid, smoke, old data
    revision); when there are any, the cell is ``OLD_REVISION_ONLY``. ``family_ran``: the model has a row of any status
    for this task and protocol family. A declaration says the family was not scheduled for the model and task, so it
    holds only while ``family_ran`` is False; ``planned_reason`` is then the declared reason key, else None. A result of
    any status therefore never reads as a planned absence, and a cell it lacks is a real absence. The caller has
    already established that the cell has no valid result."""
    in_family = result_rows_of_any_status(state, task, model, protocol_family=protocol_family)
    statuses = sorted({r["status"] for r in in_family
                       if (protocol_id is None or r["protocol_id"] == protocol_id)
                       and (cell is None or (r["eval_split"], r["subset"], r["metric"]) == tuple(cell))})
    family_ran = bool(in_family)
    return statuses, (None if family_ran else planned_scope(state, task, model, protocol_family)), family_ran


def scope_legend(state: dict, used: set) -> list:
    """One legend line per (model, reason) shown as planned out of scope: ``planned out of scope by design, <model>: <reason>``."""
    reasons = state["catalog"]["scope_reasons"]
    return [f"{PLANNED_OUT_OF_SCOPE}, {model}: {reasons[reason]}" for model, reason in sorted(used)]


def load_state(root: Optional[Path] = None, *, catalog: Optional[dict] = None) -> dict:
    """Verified ledger with annotations applied, plus the header every report prints.

    The ledger and the literature file are shared by every checkout, so they can hold rows of a task this checkout's
    catalog does not know (a task added on another branch). Those rows are left out of ``rows`` and ``literature``,
    counted in ``unknown_tasks``, named in a warning on stderr and in the header of every report; any other defect
    still raises.
    """
    root = ledger.results_root(root)
    summary = ledger.verify(root)
    catalog = catalog or ledger.load_catalog()
    records = {name: ledger.read_records(root, name) for name in ledger.LEDGER_FILES}
    all_rows = ledger.apply_annotations(records["measurements"], records["annotations"])
    rows = [row for row in all_rows if row["task"] in catalog["tasks"]]
    unknown = {"rows": {}, "literature": {}}
    for row in all_rows:
        if row["task"] not in catalog["tasks"]:
            unknown["rows"][row["task"]] = unknown["rows"].get(row["task"], 0) + 1
    literature = load_literature(root, catalog, unknown["literature"])
    note = _unknown_task_note(unknown)
    if note:
        print(f"WARNING: {note}", file=sys.stderr)
    baselines = catalog.get("fingerprint_baselines") or {}
    for row in rows:  # a fingerprint probe is tabulated beside the encoder probes of its task (see the catalog)
        if row.get("model_kind") == "fingerprint_baseline":
            if row["model_key"] not in baselines:
                raise ValueError(f"model {row['model_key']!r} is a fingerprint baseline but the catalog has no "
                                 f"fingerprint_baselines.{row['model_key']}")
            row["input_pooling"], row["pooling"] = row["pooling"], baselines[row["model_key"]]["table_pooling"]
        if row.get("model_kind") == "mind_random_init" and not row.get("init_fingerprint"):
            # no recorded fingerprint: the initial weights are unknown, never assumed to match another row's
            row["missing_provenance"] = sorted(set(row["missing_provenance"]) | {"init_fingerprint"})
    # Keyed by the source file and its content hash, not by the ingest: a row recomputed later from the same
    # file (``ledger recompute-macro-aupr``) keeps the setting of that file's other rows. A subset rescoring
    # (``downstream.ledger_subsets``) names its predictions file as source and takes the fingerprint of its parent
    # metrics file without adding to it, so its rows sit in the parent's section and leave that section unchanged.
    fingerprints = defaultdict(set)
    for row in rows:
        if not row.get("rescored_subset"):
            fingerprints[row["source_metrics_path"], row["source_metrics_sha256"]].add(
                (row["eval_split"], row["eval_processed_sha256"]))
    for row in rows:
        subset = row.get("rescored_subset")
        source = ((subset["parent_metrics_path"], subset["parent_metrics_sha256"]) if subset
                  else (row["source_metrics_path"], row["source_metrics_sha256"]))
        if subset and source not in fingerprints:
            raise ValueError(f"rescored row {row['row_id']}: its parent {source[0]} (sha256 {source[1]}) has no "
                             "measurement row in the ledger")
        row["data_fingerprint"] = ledger.sha256_json(sorted(fingerprints[source], key=str))
    _group_split_replicates(rows, catalog)
    header = {"generated_utc": ledger.now_utc(), "n_rows": len(all_rows), "measurements_sha256": summary["measurements_sha256"],
              "catalog_sha256": catalog["sha256"], "code_git": ledger._code_git(),
              "n_annotations": len(records["annotations"])}
    embedding_sets = {(entry["task"], entry["model_key"]) for ingest in records["ingests"]
                      for entry in ingest.get("embedding_sets", [])}
    return {"root": root, "rows": rows, "models": records["models"], "annotations": records["annotations"],
            "catalog": catalog, "header": header, "literature": literature, "unknown_tasks": unknown,
            "embedding_sets": embedding_sets, "planned_scope": load_planned_scope(root, catalog)}


def header_lines(state: dict, title: str) -> list:
    h = state["header"]
    lines = [f"# {title}", "",
             f"Generated: {h['generated_utc']} | ledger: measurements.jsonl {h['n_rows']} rows, sha256 "
             f"{h['measurements_sha256']} | catalog sha256 {h['catalog_sha256']} | code {h['code_git']} | "
             f"applied annotations: {h['n_annotations']} | std: ddof={STD_DDOF} (sample std) across seeds; ds-report "
             "uses ddof=0", ""]
    note = _unknown_task_note(state["unknown_tasks"])
    return lines + ([f"> {note}", ""] if note else [])


# ---------------------------------------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------------------------------------

def _latest(rows: list) -> tuple[list, dict]:
    """Newest row per (model, seed, cell) within one setting; older values are returned for a footnote."""
    newest, older = {}, defaultdict(list)
    for row in sorted(rows, key=lambda r: r["ingested_utc"]):
        key = (row["model_key"], row["run_seed"], row["eval_split"], row["subset"], row["metric"])
        if key in newest:
            older[key].append(newest[key])
        newest[key] = row
    return list(newest.values()), older


def init_identity_problem(rows: list) -> Optional[str]:
    """Why the random-init rows of one cell cannot be pooled, or None.

    Rows are compared per (snapshot, checkpoint sha256, init seed): a fine-tune starts each run seed from its own init
    seed. Two recorded ``init_fingerprint`` values are two encoders; a recorded value next to rows without one (written
    before the field existed) is a known encoder mixed with unknown ones. Rows that all lack the field are kept (their
    missing provenance is listed by ``load_state``).
    """
    known, unknown = defaultdict(set), defaultdict(int)
    for row in rows:
        if row.get("model_kind") != "mind_random_init":
            continue
        key = (row["template_model_key"], row["model_sha256"], row["init_seed"])
        if row.get("init_fingerprint"):
            known[key].add(row["init_fingerprint"])
        else:
            unknown[key] += 1
    problems = []
    for key in sorted(known, key=str):
        snapshot, sha, init_seed = key
        where = f"random-init rows of snapshot {snapshot!r} (sha256 {sha}), init seed {init_seed}"
        if len(known[key]) > 1:
            problems.append(f"{where} start from different initial weights (init_fingerprint {sorted(known[key])})")
        elif unknown[key]:
            problems.append(f"{where} mix init_fingerprint {next(iter(known[key]))} with {unknown[key]} row(s) that "
                            "record none")
    if not problems:
        return None
    return ("; ".join(problems) + "; they are not averaged. Mark the rows of all but one encoder superseded with "
            "`ledger annotate` (selector init_fingerprint=<value>, or source_metrics_path=<file> for rows without one)")


def rows_init_problem(rows: list) -> Optional[str]:
    """``init_identity_problem`` of the rows, or the one ``sections`` attached to their model in this setting."""
    return init_identity_problem(rows) or next((r["init_problem"] for r in rows if r.get("init_problem")), None)


def cell_stats(rows: list) -> dict:
    """Mean/std over seeds of one (setting, model, cell); undefined seeds are counted with their reasons.

    A cell whose random-init rows, or the rows of its model in the setting, come from more than one initial encoder
    (``init_identity_problem``) has no mean or std; ``unavailable`` holds the reason.
    """
    unavailable = rows_init_problem(rows)
    values = [r["value"] for r in rows if r["value"] is not None] if unavailable is None else []
    reasons = sorted({r["undefined_reason"] for r in rows if r["value"] is None})
    expected = rows[0]["expected_seeds"] or []
    samples = sorted({r["n_samples"] for r in rows if r["n_samples"] is not None})
    return {"n_seeds": len(values), "n_rows": len(rows), "expected": len(expected),
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=STD_DDOF)) if len(values) > STD_DDOF else None, "reasons": reasons,
            "n_samples": samples, "seeds": sorted(r["run_seed"] for r in rows),
            "missing_provenance": sorted({m for r in rows for m in r["missing_provenance"]}),
            "caveats": sorted({c for r in rows for c in r["caveats"]}), "unavailable": unavailable}


def format_cell(stats: dict) -> str:
    if stats.get("unavailable"):
        return f"UNAVAILABLE:mixed-init-weights ({stats['n_rows']} rows) †"
    if stats["mean"] is None:
        return "UNDEFINED:" + "; ".join(stats["reasons"])
    samples = stats["n_samples"]
    n = "?" if not samples else str(samples[0]) if len(samples) == 1 else f"{samples[0]}-{samples[-1]}"
    spread = f"± {stats['std']:.3f}" if stats["std"] is not None else f"(std undefined (n={stats['n_seeds']}))"
    text = f"{stats['mean']:.3f} {spread} (n_seeds={stats['n_seeds']}, n_samples={n})"
    if stats["expected"] and stats["n_rows"] < stats["expected"]:
        text += f" MISSING:seeds {stats['n_rows']}/{stats['expected']}"
    if stats["reasons"]:
        text += f" UNDEFINED in {stats['n_rows'] - stats['n_seeds']} seeds: {'; '.join(stats['reasons'])}"
    if stats["missing_provenance"]:
        text += " †"
    if stats["caveats"]:
        text += " ‡"
    return text


def sections(state: dict, task: str, *, statuses=("valid",)) -> list:
    """Comparable settings of ``task`` (see module docstring), each with its models and rows."""
    groups = defaultdict(list)
    for row in state["rows"]:
        if row["task"] == task and row["status"] in statuses:
            groups[tuple(row[f] for f in _SECTION_FIELDS) + (row["data_fingerprint"],)].append(row)
    out = []
    for key, rows in groups.items():
        latest, older = _latest(rows)
        # one initial encoder per model and setting: a model whose cells disagree loses its values, the others stay
        by_model = defaultdict(list)
        for row in latest:
            by_model[row["model_key"]].append(row)
        unavailable = {model: problem for model, model_rows in by_model.items()
                       if (problem := init_identity_problem(model_rows))}
        if unavailable:
            latest = [dict(r, init_problem=unavailable[r["model_key"]]) if r["model_key"] in unavailable else r
                      for r in latest]
        entry = dict(zip(_SECTION_FIELDS + ("data_fingerprint",), key))
        entry.update(models=sorted({r["model_key"] for r in latest}), rows=latest, older=older, unavailable=unavailable)
        out.append(entry)
    return sorted(out, key=lambda s: (_FAMILY_ORDER.get(s["protocol_family"], 9), s["protocol_id"], str(s["pooling"]),
                                      str(s["data_revision"]), s["data_fingerprint"]))


def _cell_order(spec: dict, rows: list) -> list:
    required = [(c["eval_split"], c["subset"], c["metric"]) for c in spec["required"]]
    present = sorted({(r["eval_split"], r["subset"], r["metric"]) for r in rows} - set(required),
                     key=lambda c: (c[0] != "test", c[0], c[1], not any(r["is_catalog_metric"] for r in rows
                                                                         if r["metric"] == c[2]), c[2]))
    return required + present


_LITERATURE_SPLIT_TAG = re.compile(r"^split_tag=([^;]+);")


def _cell_notes(spec: dict) -> dict:
    """Catalog ``note`` of each cell (e.g. a known overlap of the published splits), shown beside its score."""
    notes = {}
    for cell in list(spec["required"]) + ([spec["primary"]] if spec.get("primary") else []):
        if cell.get("note"):
            notes[(cell["eval_split"], cell["subset"], cell["metric"])] = cell["note"]
    return notes


def _literature_cell(state: dict, task: str, eval_split: str, subset: str, metric: str,
                     split_tag: Optional[str] = None) -> str:
    """Best literature value of a cell. A row whose ``split_note`` starts with ``split_tag=<tag>;`` belongs to that fixed
    split only (RNA-ligand: one value per shipped split) and is shown beside results of that tag; other rows apply to all."""
    if state["literature"] is None:
        return "no literature file"
    rows = [r for r in state["literature"] if (r["task"], r["eval_split"], r["subset"], r["metric"]) ==
            (task, eval_split, subset, metric)]
    rows = [r for r in rows if not (tagged := _LITERATURE_SPLIT_TAG.match(r["split_note"])) or tagged.group(1) == split_tag]
    if not rows:
        return "NONE"
    direction = state["catalog"]["metrics"][metric]["direction"]
    parts = []
    for unit in sorted({r["unit"] for r in rows}):
        candidates = [r for r in rows if r["unit"] == unit]
        best = (max if direction == "higher" else min)(candidates, key=lambda r: r["value_float"])
        seeds = f", n_seeds={best['n_seeds']}" if best["n_seeds"].strip() else ""
        parts.append(f"{best['value']} {unit} ({best['model']}, {best['paper']}, {best['protocol']}{seeds}; "
                     f"{best['pdf']} p.{best['page']} {best['table']})")
    return "; ".join(parts)


def _describe_feature(row: dict) -> str:
    feature = row["input_feature"]
    return (f"{feature['algorithm']}, radius {feature['radius']}, {feature['n_bits']} {feature['variant']}, "
            f"RDKit {feature['rdkit_version']}, feature scaling {feature['feature_scaling']}")


def _section_title(index: int, section: dict) -> str:
    return (f"### Setting {index}: {section['protocol_family']} / {section['protocol_id']} / pooling={section['pooling']}"
            f" / data={section['data_revision']} / split_tag={section['split_tag']} / "
            f"representation={section['representation']} / settings-sha={str(section['protocol_settings_sha256'])[:12]}"
            f" / data-fingerprint={section['data_fingerprint'][:12]}")


def task_report(state: dict, task: str) -> tuple[str, list]:
    """Markdown and long-format rows of one task's tables (valid rows only)."""
    spec = ledger.task_spec(state["catalog"], task)
    lines = header_lines(state, f"Task table: {task}")
    lines += [f"Family: {spec['family']} | kind: {spec['kind']} | required protocols: {spec['required_protocols']}",
              "Cell: mean ± std (n_seeds, n_samples). † missing provenance (footnote), ‡ note/caveat, ¶ catalog note on "
              "the data or protocol of the cell, NO-CODE: the "
              "paper asks for it but our code does not compute it. The literature column is a separate protocol "
              "(mostly full fine-tuning), in its own unit.", ""]
    out_rows = []
    task_sections = sections(state, task)
    if not task_sections:
        lines += ["No valid measurement for this task. For the missing cells see missing_cells.md.", ""]
    for index, section in enumerate(task_sections, start=1):
        models = section["models"]
        not_run = []
        if section["protocol_family"] == "finetune":  # a random-init control without fine-tune rows: not run yet
            not_run = [f"{m}{ledger.RANDOM_INIT_ID_SUFFIX}" for m in models if not m.endswith(ledger.RANDOM_INIT_ID_SUFFIX)
                       and f"{m}{ledger.RANDOM_INIT_ID_SUFFIX}" not in models and _known_model(state, f"{m}{ledger.RANDOM_INIT_ID_SUFFIX}")]
        models = models + not_run
        features = {r["model_key"]: r for r in section["rows"] if r.get("input_feature")}
        lines += [_section_title(index, section), "",
                  "| eval_split | subset | metric | direction | unit | "
                  + " | ".join(m + (" §" if m in features else "") for m in models)
                  + " | literature (best; separate protocol) |", "|" + "---|" * (6 + len(models))]
        by_cell = defaultdict(list)
        for row in section["rows"]:
            by_cell[(row["eval_split"], row["subset"], row["metric"]), row["model_key"]].append(row)
        code_missing = {(c["eval_split"], c["subset"], c["metric"]) for c in spec["required"]
                        if c.get("code", "present") == "missing"}
        footnotes = [f"§ {m}: input is a fingerprint, not a pooled embedding ({_describe_feature(r)}); listed in this "
                     f"setting beside the encoder probes (the ledger keeps pooling {r['input_pooling']})"
                     for m, r in sorted(features.items())]
        notes = _cell_notes(spec)
        scope_used: set = set()
        for cell in _cell_order(spec, section["rows"]):
            info = ledger.metric_info(state["catalog"], task, cell[2])
            if cell in notes:
                footnotes.append(f"¶ {'/'.join(cell)}: {notes[cell]}")
            texts = []
            for model in models:
                cell_rows = by_cell.get((cell, model))
                if cell in code_missing:
                    text, stats = "NO-CODE", None
                elif model in not_run:
                    statuses, reason, family_ran = absence_of_valid_cell(
                        state, task, model, section["protocol_family"], protocol_id=section["protocol_id"], cell=cell)
                    text, stats = (OLD_REVISION_ONLY if statuses else PLANNED_OUT_OF_SCOPE if reason
                                   else "MISSING:metric-not-in-file" if family_ran else NOT_RUN_YET), None
                    if reason:
                        scope_used.add((model, reason))
                elif not cell_rows:
                    old_result = result_rows_of_any_status(state, task, model, protocol_id=section["protocol_id"],
                                                           cell=cell)  # as lookup: a non-valid result is not absence
                    text, stats = (OLD_REVISION_ONLY if old_result else "MISSING:metric-not-in-file"), None
                else:
                    stats = cell_stats(cell_rows)
                    text = format_cell(stats)
                    previous = [(old["value"], old["ingested_utc"]) for r in cell_rows
                                for old in section["older"].get((model, r["run_seed"]) + cell, [])]
                    if previous:
                        text += " *"
                        footnotes.append(f"* {model} {'/'.join(cell)}: previous value "
                                         + ", ".join(f"{v:.3f} ({t})" if v is not None else f"undefined ({t})"
                                                     for v, t in previous))
                    if stats["missing_provenance"]:
                        footnotes.append(f"† {model} {'/'.join(cell)}: missing provenance {stats['missing_provenance']}")
                    if stats["unavailable"]:
                        footnotes.append(f"† {model} {'/'.join(cell)}: not averaged: {stats['unavailable']}")
                    if stats["caveats"]:
                        footnotes.append(f"‡ {model} {'/'.join(cell)}: {'; '.join(stats['caveats'])}")
                    rescored = sorted({r["rescored_subset"]["description"] for r in cell_rows if r.get("rescored_subset")})
                    if rescored:
                        text += " ◊"
                        footnotes += [f"◊ {description}" for description in rescored]
                texts.append(text)
                out_rows.append({"task": task, "section": index, **{f: section[f] for f in _SECTION_FIELDS[1:]},
                                 "data_fingerprint": section["data_fingerprint"], "model_key": model,
                                 "eval_split": cell[0], "subset": cell[1], "metric": cell[2],
                                 "unit": info["unit"], "direction": info["direction"],
                                 "mean": stats["mean"] if stats else None, "std": stats["std"] if stats else None,
                                 "n_seeds": stats["n_seeds"] if stats else 0,
                                 "expected_seeds": stats["expected"] if stats else None, "cell": text,
                                 "unavailable": stats["unavailable"] if stats else None})
            label = "not in catalog" if not info["is_catalog_metric"] else info["direction"]
            label += " ¶" if cell in notes else ""
            lines.append(f"| {cell[0]} | {cell[1]} | {cell[2]} | {label} | {info['unit'] or '-'} | "
                         + " | ".join(texts) + f" | {_literature_cell(state, task, *cell, split_tag=section['split_tag'])} |")
        lines.append("")
        footnotes += scope_legend(state, scope_used)
        lines += sorted(set(footnotes)) + ([""] if footnotes else [])
    return "\n".join(lines) + "\n", out_rows


def timeline_report(state: dict, task: str) -> tuple[str, list]:
    """Every status (superseded included), ordered by model date, then by measurement date."""
    model_dates = {m["model_key"]: m.get("created_utc") for m in state["models"]}
    groups = defaultdict(list)
    for row in state["rows"]:
        if row["task"] == task:
            groups[tuple(row[f] for f in _SECTION_FIELDS) + (row["data_fingerprint"], row["model_key"], row["status"],
                                                             row["eval_split"], row["subset"], row["metric"])].append(row)
    problems = {(tuple(s[f] for f in _SECTION_FIELDS) + (s["data_fingerprint"],), model): problem
                for s in sections(state, task) for model, problem in s["unavailable"].items()}
    out_rows = []
    for key, rows in groups.items():
        latest, _ = _latest(rows)
        problem = problems.get((key[:9], key[9])) if key[10] == "valid" else None
        stats = cell_stats([dict(r, init_problem=problem) for r in latest] if problem else latest)
        out_rows.append({"model_key": key[9], "model_created_utc": model_dates.get(key[9]),
                         "train_epoch": latest[0]["train_epoch"], "first_ingested_utc": min(r["ingested_utc"] for r in rows),
                         "status": key[10], "status_reason": latest[0]["status_reason"], "protocol_family": key[1],
                         "protocol_id": key[2], "pooling": key[3], "data_revision": key[4],
                         "eval_split": key[11], "subset": key[12], "metric": key[13], "is_primary": latest[0]["is_primary"],
                         "mean": stats["mean"], "std": stats["std"], "n_seeds": stats["n_seeds"], "cell": format_cell(stats),
                         "unavailable": stats["unavailable"]})
    out_rows.sort(key=lambda r: (str(r["model_created_utc"]), r["first_ingested_utc"], r["model_key"], r["protocol_id"],
                                 r["eval_split"], r["subset"], r["metric"]))
    lines = header_lines(state, f"Timeline: {task}")
    lines += ["All statuses included (superseded/invalid/smoke rows appear here, not in the task table). Primary "
              "metric only; all metrics are in the CSV.", "",
              "| model | model date | pretraining epoch | first ingested | status | protocol | pooling | data | cell |",
              "|---|---|---|---|---|---|---|---|---|"]
    for row in out_rows:
        if row["is_primary"]:
            status = row["status"] + (f" ({row['status_reason']})" if row["status_reason"] else "")
            lines.append(f"| {row['model_key']} | {row['model_created_utc'] or '-'} | {row['train_epoch'] if row['train_epoch'] is not None else '-'} | "
                         f"{row['first_ingested_utc']} | {status} | {row['protocol_id']} | {row['pooling']} | "
                         f"{row['data_revision']} | {row['cell']} |")
    return "\n".join(lines) + "\n", out_rows


# ---------------------------------------------------------------------------------------------------------
# Expected cells: summary page and missing list
# ---------------------------------------------------------------------------------------------------------

def summary_tasks(catalog: dict) -> list:
    return [task for task, spec in catalog["tasks"].items() if spec["family"] not in NON_SUMMARY_FAMILIES]


def _hint(task: str, model: str, protocol: str, category: str, baseline_command: Optional[str] = None,
          replicated: bool = False) -> str:
    head, *qualifiers = protocol.split(".")
    lba = (f" SPLIT_TAG={qualifiers[0]} REPRESENTATION={qualifiers[1]}" if len(qualifiers) == 2
           else f" SPLIT_TAG={qualifiers[0]}" if len(qualifiers) == 1 else "")
    embed_tag = f" SPLIT_TAG={qualifiers[0]}" if len(qualifiers) == 1 else ""
    probe = (f"make ds-probe TASK={task} MODEL_ID={model} HEAD={ledger.PROBE_HEADS.get(head, head)}{lba}"
             if head in ledger.PROBE_HEADS else f"make ds-finetune TASK={task} MODEL={model} GPU=<id>")
    if replicated and not baseline_command and category.startswith(("MISSING:not-run", "MISSING:model-not-in-ledger",
                                                                     "MISSING:embedding-only", "MISSING:seeds",
                                                                     "OLD-REVISION-ONLY")):
        # one embedding set per split tag: ds-run schedules a job per tag and skips what exists
        return (f"make ds-run MODEL={model} TASKS={task} GPU=<ids> (one embed / probe job per seed-specific split; "
                "finished seeds are skipped)")
    if category == "NO-CODE":
        return "no metric code: add it to downstream/common/metrics.py (separate task)"
    if category.startswith("UNAVAILABLE:mixed-init-weights"):
        return (f"random-init rows from more than one initial encoder (named in tasks/{task}.md): mark all but one "
                "encoder superseded with make ds-ledger-annotate")
    if baseline_command and category.startswith(("MISSING:not-run", "MISSING:model-not-in-ledger",
                                                 "MISSING:embedding-only", "MISSING:seeds")):
        return baseline_command.format(task=task)
    if category == "MISSING:model-not-in-ledger":
        return (f"model not in the ledger: make ds-snapshot CKPT=<ckpt> NAME={model}, make ds-embed TASK={task} "
                f"MODEL={model} GPU=<id>{embed_tag}, {probe}, then make ds-ledger-add")
    if category == "MISSING:not-run":
        return f"make ds-embed TASK={task} MODEL={model} GPU=<id>{embed_tag}, then {probe}, then make ds-ledger-add"
    if category == "MISSING:embedding-only":
        return f"{probe}, then make ds-ledger-add"
    if category == "MISSING:metric-not-in-file":
        return "recompute from predictions.npz, or rerun the probe with the current code"
    if category == "OLD-REVISION-ONLY":
        return f"rerun on the current data revision: {probe}"
    if category.startswith("MISSING:seeds"):
        return f"run the missing seeds: {probe} SEEDS=\"...\""
    return "-"


def lookup(state: dict, task: str, model: str, protocol: str, cell: dict) -> dict:
    """State of one expected cell: ``category`` None when complete, else the missing category. A cell without any
    result that the results root declares planned out of scope has category None, ``filled`` False and ``planned`` set
    to its reason key."""
    key = (cell["eval_split"], cell["subset"], cell["metric"])
    if cell.get("code", "present") == "missing":
        return {"category": "NO-CODE", "text": "NO-CODE", "filled": False}
    candidates = [s for s in sections(state, task) if s["protocol_id"] == protocol and model in s["models"]]
    found = []
    for section in candidates:
        rows = [r for r in section["rows"] if r["model_key"] == model and (r["eval_split"], r["subset"], r["metric"]) == key]
        if rows:
            found.append(cell_stats(rows))
    if found:
        best = max(found, key=lambda s: (s["n_seeds"], s["n_rows"]))
        category = None
        if best["unavailable"]:
            category = "UNAVAILABLE:mixed-init-weights"
        elif best["mean"] is None:
            category = "UNDEFINED:" + "; ".join(best["reasons"])
        elif best["expected"] and best["n_rows"] < best["expected"]:
            category = f"MISSING:seeds {best['n_rows']}/{best['expected']}"
        text = format_cell(best) if len(found) == 1 else f"MULTIPLE-SETTINGS({len(found)}): see tasks/{task}.md"
        return {"category": category, "text": text, "filled": best["mean"] is not None}
    if result_rows_of_any_status(state, task, model, protocol_id=protocol, cell=key):
        category = OLD_REVISION_ONLY
    elif candidates:
        category = "MISSING:metric-not-in-file"
    elif (task, model) in state["embedding_sets"]:
        category = "MISSING:embedding-only"
    elif not _known_model(state, model):
        category = "MISSING:model-not-in-ledger"
    else:
        category = "MISSING:not-run"
    reason = (absence_of_valid_cell(state, task, model, _protocol_family(protocol), protocol_id=protocol, cell=key)[1]
              if category in _ABSENT_CATEGORIES else None)
    if reason:  # declared by the results root: a planned absence, neither missing nor counted as expected
        return {"category": None, "text": PLANNED_OUT_OF_SCOPE, "filled": False, "planned": reason}
    return {"category": category, "text": category, "filled": False}


def _protocol_family(protocol: str) -> Optional[str]:
    """Protocol family of a required protocol id; only probe heads are required protocols of the catalog."""
    return "frozen_probe" if protocol.split(".")[0] in ledger.PROBE_HEADS else None


def _known_model(state: dict, model: str) -> bool:
    """A model the ledger has seen at all (any row, any status, a card or an embedding set)."""
    return (any(r["model_key"] == model for r in state["rows"]) or any(m["model_key"] == model for m in state["models"])
            or any(entry[1] == model for entry in state["embedding_sets"]))


def applicable(catalog: dict, task: str, model: str) -> bool:
    """False for a fingerprint baseline on a task family the catalog does not list for it."""
    entry = (catalog.get("fingerprint_baselines") or {}).get(model)
    return entry is None or catalog["tasks"][task]["family"] in entry["families"]


def model_protocols(catalog: dict, task: str, model: str) -> list:
    """Required protocols of ``model`` on ``task``: the catalog's, or the one protocol of a baseline that names it."""
    protocol = ((catalog.get("fingerprint_baselines") or {}).get(model) or {}).get("protocol")
    return [protocol] if protocol else list(catalog["tasks"][task]["required_protocols"])


def summary_protocol(catalog: dict, task: str, model: str) -> str:
    protocol = ((catalog.get("fingerprint_baselines") or {}).get(model) or {}).get("protocol")
    return protocol or catalog["tasks"][task]["summary_protocol"]


def missing_cells(state: dict, models: list, tasks: Optional[list] = None, planned: Optional[list] = None) -> list:
    """Expected cells without a complete result; cells planned out of scope are left out and, when ``planned`` is a
    list, appended to it as ``{task, model_key, protocol_id, eval_split, subset, metric, reason}``."""
    out = []
    for task in tasks or summary_tasks(state["catalog"]):
        spec = state["catalog"]["tasks"][task]
        for model in models:
            if not applicable(state["catalog"], task, model):
                continue
            baseline_command = ((state["catalog"].get("fingerprint_baselines") or {}).get(model) or {}).get("command")
            for protocol in model_protocols(state["catalog"], task, model):
                for cell in spec["required"]:
                    found = lookup(state, task, model, protocol, cell)
                    if found.get("planned") and planned is not None:
                        planned.append({"task": task, "model_key": model, "protocol_id": protocol,
                                        "eval_split": cell["eval_split"], "subset": cell["subset"],
                                        "metric": cell["metric"], "reason": found["planned"]})
                    if found["category"] is not None:
                        out.append({"task": task, "model_key": model, "protocol_id": protocol,
                                    "eval_split": cell["eval_split"], "subset": cell["subset"], "metric": cell["metric"],
                                    "category": found["category"], "source": cell.get("source", ""),
                                    "hint": _hint(task, model, protocol, found["category"], baseline_command,
                                                      bool(spec.get("split_replicates")))})
    return out


def _summary_split_tag(spec: dict) -> Optional[str]:
    """Split tag of a task's summary protocol (``mlp_probe.rna`` -> ``rna``) when the task has fixed split tags."""
    if not spec.get("protocol_split_tags"):
        return None
    return spec["summary_protocol"].split(".")[1]


def summary_page(state: dict, models: list) -> str:
    catalog = state["catalog"]
    tasks = summary_tasks(catalog)
    lines = header_lines(state, "Summary")
    lines += ["Primary metric of each task, with a frozen encoder + small head (probe); cell = mean ± std over "
              "seeds. The literature column is a different protocol (mostly full fine-tuning) and in its own unit; it "
              "is not a direct comparison. All metrics: tasks/<task>.md.", "", f"> WARNING: {PRETRAIN_SEED_WARNING}", "",
              "| task | primary metric | " + " | ".join(f"`{m}`" for m in models)
              + " | literature (best; separate protocol) |",
              "|" + "---|" * (3 + len(models))]
    notes = []
    scope_used: set = set()

    def shown_text(task, model, cell):
        found = lookup(state, task, model, summary_protocol(catalog, task, model), cell)
        if found.get("planned"):
            scope_used.add((model, found["planned"]))
        return found["text"]

    for task in tasks:
        spec = catalog["tasks"][task]
        primary = spec["primary"]
        cells = [shown_text(task, model, primary)
                 if applicable(catalog, task, model) else "n/a (no baseline for this family)" for model in models]
        label = f"{primary['metric']} ({primary['eval_split']}/{primary['subset']}, {spec['summary_protocol']})"
        for context in spec.get("summary_context") or []:   # e.g. the prior baselines a headline must be read against
            shown = [shown_text(task, model, context)
                     if applicable(catalog, task, model) else "n/a" for model in models]
            cells = [f"{cell} [{context['label']}: {text}]" for cell, text in zip(cells, shown)]
        if spec.get("summary_context"):
            label += f"; context cells beside each value, all splits in tasks/{task}.md (baseline_* rows)"
        if primary.get("note"):
            label += " ¶"
            notes.append(f"¶ {task} {primary['eval_split']}/{primary['subset']}/{primary['metric']}: {primary['note']}")
        lines.append(f"| {task} | {label} | " + " | ".join(cells) + " | "
                     + _literature_cell(state, task, primary["eval_split"], primary["subset"], primary["metric"],
                                        split_tag=_summary_split_tag(spec)) + " |")
    if notes:
        lines += [""] + notes
    legend = scope_legend(state, scope_used)
    if legend:
        lines += [""] + legend
    baselines = catalog.get("fingerprint_baselines") or {}
    own = [(m, baselines[m]["protocol"]) for m in models if m in baselines and baselines[m].get("protocol")]
    if own:
        lines += [""] + [f"`{m}` is read with its own protocol `{p}` (scikit-learn fit, one seed, validation-tuned), not "
                         "the probe protocol of the other columns." for m, p in own]
    required = sum(len(catalog["tasks"][t]["required"]) for t in tasks)
    coded = sum(1 for t in tasks for c in catalog["tasks"][t]["required"] if c.get("code", "present") == "present")
    expected = filled = planned = 0
    for task in tasks:
        spec = catalog["tasks"][task]
        for model in models:
            if not applicable(catalog, task, model):
                continue
            for protocol in model_protocols(catalog, task, model):
                for cell in spec["required"]:
                    if cell.get("code", "present") == "present":
                        found = lookup(state, task, model, protocol, cell)
                        if found.get("planned"):
                            planned += 1  # a planned absence is not an expected result
                            continue
                        expected += 1
                        filled += found["filled"]
    lines += ["", "## Counts", "",
              f"- Catalog: {required} required metric cells over {len(tasks)} tasks (task x split x subset x metric; "
              f"required when a paper reports it). Our code computes {coded} of them, {required - coded} NO-CODE.",
              f"- For the {len(models)} selected models (required protocols included): expected {expected} cells, "
              f"filled {filled}, missing {expected - filled}. List: missing_cells.md."
              + (f" Not counted: {planned} cell(s) planned out of scope by design." if planned else ""),
              f"- Total measurement rows in the ledger (seed x metric x split, all statuses): {state['header']['n_rows']}.", ""]
    return "\n".join(lines) + "\n"


def missing_markdown(state: dict, models: list, missing: list, planned: Optional[list] = None) -> str:
    lines = header_lines(state, "Missing cells")
    counts = defaultdict(int)
    for entry in missing:
        counts[entry["category"].split(" ")[0] if entry["category"].startswith("MISSING:seeds") else entry["category"]] += 1
    lines += [f"Models: {', '.join(models)}. Expected = the catalog's required cells x required protocols.", "",
              "Category counts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())), "",
              "| task | model | protocol | eval_split | subset | metric | category | how to complete |", "|---|---|---|---|---|---|---|---|"]
    for entry in missing:
        lines.append(f"| {entry['task']} | {entry['model_key']} | {entry['protocol_id']} | {entry['eval_split']} | "
                     f"{entry['subset']} | {entry['metric']} | {entry['category']} | {entry['hint']} |")
    if planned:
        lines += ["", f"## Planned out of scope by design ({len(planned)}; not missing, not counted above)", ""]
        lines += scope_legend(state, {(entry["model_key"], entry["reason"]) for entry in planned}) + [""]
        lines += ["| task | model | protocol | eval_split | subset | metric |", "|---|---|---|---|---|---|"]
        lines += [f"| {e['task']} | {e['model_key']} | {e['protocol_id']} | {e['eval_split']} | {e['subset']} | "
                  f"{e['metric']} |" for e in planned]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------------------

def report_models(root: Path, models: Optional[list], ledger_models: list) -> list:
    """``--models``, else ``summary_models`` in <root>/comparisons.yaml, else every model of the ledger."""
    if models:
        return list(models)
    path = Path(root) / "comparisons.yaml"
    if not path.exists():
        keys = sorted({m["model_key"] for m in ledger_models})
        if not keys:
            raise ValueError(f"no models in the ledger at {root}; pass --models or write {path}")
        return keys
    listed = (yaml.safe_load(path.read_text()) or {}).get("summary_models")
    if not listed:
        raise ValueError(f"{path} has no summary_models list")
    return list(listed)


def add_summary_models(root: Optional[Path], models: list) -> list:
    """Append ``models`` to ``summary_models`` of <root>/comparisons.yaml; the models added.

    Without that file the report already lists every model of the ledger, so nothing is written. The file is
    rewritten atomically; other keys are kept, comments are not.
    """
    path = ledger.results_root(root) / "comparisons.yaml"
    if not path.exists():
        return []
    content = yaml.safe_load(path.read_text()) or {}
    listed = list(content.get("summary_models") or [])
    added = [m for m in dict.fromkeys(models) if m not in listed]
    if added:
        content["summary_models"] = listed + added
        partial = path.with_name(path.name + ".partial")
        partial.write_text(yaml.safe_dump(content, sort_keys=False))
        partial.replace(path)
    return added


def _csv_text(rows: list) -> str:
    buffer = io.StringIO()
    if rows:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return buffer.getvalue()


def _write(path: Path, text: str, written: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text)
    partial.replace(path)
    written.append(path)


# What the generator writes first in each stale-removable file, per report kind: the markdown title line and the first
# CSV header cells. Only a regular file that starts this way (or an empty CSV, written for a task without rows) is
# proven to be this tool's output and may be removed.
_GENERATED_MARKERS = {"tasks": ("# Task table: {task}", "task,section,"),
                      "timeline": ("# Timeline: {task}", "model_key,model_created_utc,")}


def _open_directory_below(parent_fd: int, name: str) -> Optional[int]:
    """Open ``name`` below ``parent_fd`` without following a symlink; None when absent or not a real directory."""
    try:
        return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    except FileNotFoundError:
        return None
    except OSError:  # a symlink (ELOOP) or a non-directory (ENOTDIR)
        print(f"WARNING: {name!r} below the results root is not a plain directory (symlink or file); the stale task "
              "reports in it are not touched.", file=sys.stderr)
        return None


def _is_generated_report(directory_fd: int, name: str, kind: str, task: str) -> bool:
    markdown_title, csv_header = _GENERATED_MARKERS[kind]
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
    except OSError:
        return False
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return False
        head = os.read(fd, 4096).decode("utf-8", errors="replace")
    finally:
        os.close(fd)
    first_line = head.split("\n", 1)[0]
    if name.endswith(".md"):
        return first_line == markdown_title.format(task=task)
    return head == "" or first_line.startswith(csv_header)


def _remove_stale_task_reports(root: Path, kind: str, unknown_tasks) -> None:
    """Delete the task reports (``<task>.md|.csv``) an earlier run wrote for tasks this checkout's catalog lacks.

    The reports root is shared by every checkout. A checkout that knows a task writes its task and timeline files;
    a checkout that does not know it leaves the rows out, so files written by a checkout that knows the task would
    stay in place with their numbers and without the "Not shown" note.

    Ownership contract: ``<root>/reports/<kind>/`` (kind ``tasks`` or ``timeline``) is a namespace this tool
    generates, but a file is removed only when it is proven to be its output: a regular file that starts with the
    generated title line (markdown) or header cells (CSV), or an empty CSV. A symlink at such a name is not a
    generated file; only the link is removed, never its target. Any other file, even with a matching name, stays.
    Nothing is deleted outside the namespace: the task name must be a plain file name, ``reports`` and ``<kind>``
    must be real directories (a symlink there is refused with a warning), and every access is relative to the opened
    directory (no path is resolved again between the check and the unlink).
    """
    names = [(task, extension) for task in sorted(unknown_tasks)
             if task and task == Path(task).name and not task.startswith(".") for extension in ("md", "csv")]
    if not names:
        return
    try:
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    except FileNotFoundError:
        return
    opened = [root_fd]
    try:
        reports_fd = _open_directory_below(root_fd, "reports")
        if reports_fd is None:
            return
        opened.append(reports_fd)
        directory_fd = _open_directory_below(reports_fd, kind)
        if directory_fd is None:
            return
        opened.append(directory_fd)
        for task, extension in names:
            name = f"{task}.{extension}"
            try:
                mode = os.stat(name, dir_fd=directory_fd, follow_symlinks=False).st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(mode) or _is_generated_report(directory_fd, name, kind, task):
                os.unlink(name, dir_fd=directory_fd)
            else:
                print(f"WARNING: reports/{kind}/{name} has the name of a stale task report but was not generated by "
                      "this tool; it is kept.", file=sys.stderr)
    finally:
        for fd in opened:
            os.close(fd)


def write_reports(root: Optional[Path] = None, *, models: Optional[list] = None, which=("tasks", "timeline", "summary",
                                                                                       "missing"),
                  state: Optional[dict] = None) -> list:
    root = ledger.results_root(root)
    state = state or load_state(root)
    reports = root / "reports"
    written: list = []
    tasks = sorted({row["task"] for row in state["rows"]})
    if "tasks" in which:
        _remove_stale_task_reports(root, "tasks", state["unknown_tasks"]["rows"])
        for task in tasks:
            markdown, rows = task_report(state, task)
            _write(reports / "tasks" / f"{task}.md", markdown, written)
            _write(reports / "tasks" / f"{task}.csv", _csv_text(rows), written)
    if "timeline" in which:
        _remove_stale_task_reports(root, "timeline", state["unknown_tasks"]["rows"])
        for task in tasks:
            markdown, rows = timeline_report(state, task)
            _write(reports / "timeline" / f"{task}.md", markdown, written)
            _write(reports / "timeline" / f"{task}.csv", _csv_text(rows), written)
    if "summary" in which or "missing" in which:
        selected = report_models(root, models, state["models"])
        if "summary" in which:
            _write(reports / "summary.md", summary_page(state, selected), written)
        if "missing" in which:
            planned: list = []
            missing = missing_cells(state, selected, planned=planned)
            _write(reports / "missing_cells.md", missing_markdown(state, selected, missing, planned), written)
            _write(reports / "missing_cells.csv", _csv_text(missing), written)
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("report", "summary", "missing", "declare-scope"))
    parser.add_argument("--results-root", type=Path, default=None, help=f"default: ${ledger.ENV_VAR}")
    parser.add_argument("--models", nargs="*", default=None,
                        help="default: summary_models in <root>/comparisons.yaml, else every model of the ledger")
    parser.add_argument("--model", help="declare-scope: the model (for example <snapshot>.random_init)")
    parser.add_argument("--protocol-family", choices=SCOPE_FAMILIES, help="declare-scope: protocol family of the cells")
    parser.add_argument("--tasks", nargs="*", default=None,
                        help="declare-scope: tasks planned out of scope (replaces the entry of the model and family; "
                             "no task removes it)")
    parser.add_argument("--reason", help="declare-scope: a scope_reasons key of the catalog")
    args = parser.parse_args(argv)
    if args.command == "declare-scope":
        if not (args.model and args.protocol_family and args.tasks is not None and args.reason):
            parser.error("declare-scope needs --model, --protocol-family, --tasks and --reason")
        changed = declare_planned_scope(args.results_root, args.model, args.protocol_family, args.tasks, args.reason)
        print(json.dumps({"file": str(ledger.results_root(args.results_root) / SCOPE_FILE), "changed": changed}))
        return 0
    which = {"report": ("tasks", "timeline", "summary", "missing"), "summary": ("summary",),
             "missing": ("missing",)}[args.command]
    written = write_reports(args.results_root, models=args.models, which=which)
    print(json.dumps([str(p) for p in written], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
