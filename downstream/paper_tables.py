"""Paper tables generated from the results ledger (read only), one run per tagged commit.

    python -m downstream.paper_tables --spec <spec.yaml> --out <output dir> [--results-root <root>]
                                      [--tables id,id] [--allow-gaps] [--require-clean-code]

The ledger, its catalog, the literature file and the compare reports are the only inputs; the module reuses the
cell logic of ``downstream.ledger_report`` (settings, probe-seed statistics, missing-cell categories) and the
paired-bootstrap reports of ``downstream.ledger_compare`` and adds what a paper needs on top: columns that pool several
pretraining seeds of one configuration, fixed table layouts, CSV + LaTeX output and a provenance manifest. Nothing is
typed by hand: a number that is not in the ledger does not appear.

Spec file (YAML; it names ledger models, so it stays outside Git)::

    schema_version: 1
    groups:                          # one column group = one model configuration
      - {id: base, label: "Base", init: pretrained, members: [<ledger model key>, ...]}   # one key per pretraining seed
    footnotes: {leak: "text"}        # texts a task note can point at
    task_notes: {<task>: [leak]}     # row notes (all columns of the row)
    caveat_tasks: {<task>: "text"}   # tasks with a known pretraining overlap: a cell of a model without target exclusion and without
                                     # a ledger caveat is marked "caveat expected, annotation missing"
    known_gaps:                      # cells that are expected to be empty, with the reason shown in the table
      - {group: base, task: <task>, reason: "not run"}      # optional keys: table, group, member, task, protocol, category
    tables:
      - {id: probe, kind: cells, protocol_family: frozen_probe, columns: [base], tasks: all}
      - {id: scale_range, kind: range_rule, candidate: big, references: base}
      - {id: scale_compare, kind: compare, pairs: [{reference: base, candidate: big}]}
      - {id: literature, kind: literature, ours: big, protocol_family: frozen_probe}
      - {id: models, kind: models, columns: [base, big]}

Aggregation: a cell of one ledger model is the mean over its probe seeds. A column group with several members reports the
mean of the member cells and the sample std (ddof=1) ACROSS MEMBERS (pretraining seeds) with ``n_pretrain``; a group with one
member shows its value without spread (the spread over probe seeds alone is never presented as a seed spread; it stays in
the long CSV). A cell is complete only when every member has a defined value from all expected probe seeds. Any other
cell is a gap: it is listed in ``gaps.csv`` and the run stops with an error unless the spec declares it in ``known_gaps``
(a known gap declares absent cells only, unless it names the ``category`` it covers). ``--allow-gaps`` writes the tables
anyway as a draft: a visible DRAFT row in every table, ``draft: true`` in the manifest, ``DRAFT_INCOMPLETE.txt`` and a banner.
The output folder keeps only the files of the latest invocation (those of the previous invocation are replaced, foreign files are refused).

Output files per table: ``<id>.csv`` (wide), ``<id>_long.csv`` (one line per member), ``<id>.tex`` (a tabular fragment
with its notes); run level: ``gaps.csv``, ``caveats.csv``, ``manifest.json`` (code commit, ledger / catalog / literature /
spec / compare-report hashes, output hashes, counts). Identical inputs give byte-identical outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Optional

import yaml

from downstream import ledger, ledger_compare, ledger_report

SPEC_SCHEMA_VERSION = 1
TABLE_KINDS = ("cells", "range_rule", "compare", "literature", "models")
PROTOCOL_FAMILIES = ("frozen_probe", "finetune")
DOMAIN_OF_FAMILY = {"protein_function": "protein", "protein_structure": "protein", "protein_ligand": "protein",
                    "protein_property": "protein", "rna_structure": "rna", "rna_ligand": "rna",
                    "molecule_property": "small_molecule"}
DOMAIN_ORDER = ("protein", "rna", "small_molecule")
DOMAIN_LABEL = {"protein": "Protein", "rna": "RNA", "small_molecule": "Small molecule"}
VERDICTS = ("BETTER", "INSIDE", "WORSE")
SEED_NOTE = ("Group value = mean over pretraining seeds of the per-seed means over probe seeds; the spread is the sample std "
             "(ddof=1) across pretraining seeds and is shown only for groups with at least two pretraining seeds.")
CAVEAT_MARK = "\u2021"      # CSV / plain text marks
EXPECTED_MARK = "\u2021?"   # a caveat is expected for this cell, the ledger has no annotation
PARTIAL_MARK = "*"
CAVEAT_FLAGS = ("ledger", "expected-missing")
CORPUS_TEXT = {"current": "current corpus (no exclusion of downstream targets)",
               "target-excluded": "target-excluded corpus (downstream targets removed from pretraining)",
               "none": "no pretraining", "unknown": "corpus not recorded in the model card"}
CORPUS_SHORT = {"current": "current", "target-excluded": "target-excluded", "none": "none", "unknown": "not recorded"}
TEX_CAVEAT_MARK = r"\ensuremath{^{\ddagger}}"
TEX_EXPECTED_MARK = r"\ensuremath{^{\ddagger?}}"
TEX_PARTIAL_MARK = r"\ensuremath{^{*}}"


class PaperTablesError(RuntimeError):
    """A spec, ledger or report problem that makes a table unsafe; nothing is written."""


# ---------------------------------------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PaperTablesError(message)


def load_spec(path: Path) -> dict:
    """Parse and validate a spec file; every problem raises with the key that is wrong."""
    spec = yaml.safe_load(Path(path).read_text())
    _require(isinstance(spec, dict), f"{path}: the spec must be a mapping")
    _require(spec.get("schema_version") == SPEC_SCHEMA_VERSION,
             f"{path}: schema_version must be {SPEC_SCHEMA_VERSION}, got {spec.get('schema_version')!r}")
    unknown = set(spec) - {"schema_version", "groups", "footnotes", "task_notes", "caveat_tasks", "known_gaps", "tables"}
    _require(not unknown, f"{path}: unknown top-level keys {sorted(unknown)}")
    groups = {}
    for entry in spec.get("groups") or []:
        _require(isinstance(entry, dict) and {"id", "label", "members"} <= set(entry), f"{path}: a group needs id, label, members: {entry}")
        _require(entry["id"] not in groups, f"{path}: group id {entry['id']!r} is repeated")
        _require(isinstance(entry["members"], list) and entry["members"] and all(isinstance(m, str) for m in entry["members"]),
                 f"{path}: group {entry['id']!r}: members must be a non-empty list of ledger model keys")
        _require(len(set(entry["members"])) == len(entry["members"]), f"{path}: group {entry['id']!r} repeats a member")
        _require(not re.search(r"\bclean\b", str(entry["label"]), re.IGNORECASE),
                 f"{path}: group {entry['id']!r}: the label {entry['label']!r} says 'clean'; the corpus of a column is derived from the model cards "
                 "(a target-excluded corpus is labelled 'target-excluded-corpus control', a current-corpus model is never called clean)")
        groups[entry["id"]] = {"init": "pretrained", **entry}
    _require(groups, f"{path}: no groups")
    spec["groups"] = groups
    spec["footnotes"] = dict(spec.get("footnotes") or {})
    spec["task_notes"] = {task: list(keys) for task, keys in (spec.get("task_notes") or {}).items()}
    for task, keys in spec["task_notes"].items():
        for key in keys:
            _require(key in spec["footnotes"], f"{path}: task_notes of {task!r} names footnote {key!r} that is not defined")
    caveat_tasks = spec.get("caveat_tasks") or {}
    _require(isinstance(caveat_tasks, dict) and all(isinstance(k, str) and isinstance(v, str) and v for k, v in caveat_tasks.items()),
             f"{path}: caveat_tasks must map a task id to the text of its known pretraining-overlap caveat")
    spec["caveat_tasks"] = dict(caveat_tasks)
    spec["known_gaps"] = list(spec.get("known_gaps") or [])
    for gap in spec["known_gaps"]:
        _require(isinstance(gap, dict) and gap.get("reason") and set(gap) <= {"table", "group", "member", "task", "protocol", "reason", "category"}
                 and set(gap) - {"reason", "category"}, f"{path}: a known gap needs a reason and at least one of table/group/member/task/protocol "
                 f"(optional: category): {gap}")
        category = gap.get("category")
        _require(category is None or (isinstance(category, str) and category) or (
            isinstance(category, list) and category and all(isinstance(c, str) and c for c in category)),
            f"{path}: known gap category must be a category prefix or a list of them (for example 'MISSING:seeds'): {gap}")
        if "group" in gap:
            _require(gap["group"] in groups, f"{path}: known gap names unknown group {gap['group']!r}")
    tables = {}
    for entry in spec.get("tables") or []:
        _require(isinstance(entry, dict) and {"id", "kind"} <= set(entry), f"{path}: a table needs id and kind: {entry}")
        _require(entry["id"] not in tables and re.fullmatch(r"[a-z0-9_]+", entry["id"]), f"{path}: bad or repeated table id {entry['id']!r}")
        _require(entry["kind"] in TABLE_KINDS, f"{path}: table {entry['id']!r}: kind must be one of {TABLE_KINDS}")
        entry.setdefault("title", entry["id"])
        entry.setdefault("protocol_family", "frozen_probe")
        for name in ("columns",) if entry["kind"] in ("cells", "models") else ():
            _require(entry.get(name) and all(g in groups for g in entry[name]), f"{path}: table {entry['id']!r}: {name} must list known group ids")
        if entry["kind"] == "range_rule":
            _require(entry.get("candidate") in groups and entry.get("references") in groups, f"{path}: table {entry['id']!r}: candidate and references must be group ids")
            _require(len(groups[entry["references"]]["members"]) >= 2, f"{path}: table {entry['id']!r}: the reference group needs at least two members (the range rule compares with the spread of the references)")
        if entry["kind"] == "compare":
            _require(entry.get("pairs") and all(p.get("reference") in groups and p.get("candidate") in groups for p in entry["pairs"]),
                     f"{path}: table {entry['id']!r}: pairs need reference and candidate group ids")
        if entry["kind"] == "literature":
            _require(entry.get("ours") in groups, f"{path}: table {entry['id']!r}: ours must be a group id")
        _require(entry.get("tasks", "all") == "all" or isinstance(entry["tasks"], list), f"{path}: table {entry['id']!r}: tasks must be 'all' or a list")
        tables[entry["id"]] = entry
    _require(tables, f"{path}: no tables")
    spec["tables"] = tables
    return spec


# ---------------------------------------------------------------------------------------------------------
# Context and cell resolution
# ---------------------------------------------------------------------------------------------------------

class Context:
    """Ledger state, spec and the lists every table fills (gaps, footnotes, files read)."""

    def __init__(self, state: dict, spec: dict, root: Path, allow_gaps: bool):
        self.state, self.spec, self.root, self.allow_gaps = state, spec, Path(root), allow_gaps
        self.catalog = state["catalog"]
        self.gaps: list = []
        self.caveats: dict = {}
        self.inputs: dict = {}
        self._sections: dict = {}
        self.models = {m["model_key"]: m for m in state["models"]}
        self.used_gaps: set = set()
        self.compare_modes: dict = {}
        self.init_of = {m: g["init"] for g in spec["groups"].values() for m in g["members"]}
        self.expected_missing: dict = {}   # (model, task) -> caveat id: known caveat task, no ledger annotation
        for task in spec["caveat_tasks"]:
            _require(task in self.catalog["tasks"], f"caveat_tasks names task {task!r} that is not in the catalog")
        for gid in spec["groups"]:
            self.group_corpus(gid)

    def sections(self, task: str) -> list:
        if task not in self._sections:
            self._sections[task] = ledger_report.sections(self.state, task)
        return self._sections[task]

    def tasks(self, table: dict) -> list:
        summary = ledger_report.summary_tasks(self.catalog)
        chosen = summary if table.get("tasks", "all") == "all" else list(table["tasks"])
        for task in chosen:
            _require(task in summary, f"table {table['id']!r}: task {task!r} is not a summary task of the catalog")
        return sorted(chosen, key=lambda task: DOMAIN_ORDER.index(self.domain(task)))   # stable: catalog order inside a domain

    def domain(self, task: str) -> str:
        family = self.catalog["tasks"][task]["family"]
        _require(family in DOMAIN_OF_FAMILY, f"task {task!r}: family {family!r} has no domain in paper_tables.DOMAIN_OF_FAMILY")
        return DOMAIN_OF_FAMILY[family]

    def primary(self, task: str) -> tuple:
        cell = self.catalog["tasks"][task]["primary"]
        return cell["eval_split"], cell["subset"], cell["metric"]

    def direction(self, metric: str) -> str:
        return self.catalog["metrics"][metric]["direction"]

    def corpus_of(self, model: str) -> str:
        """Pretraining corpus of a model, derived from its ledger model card (never typed in the spec): ``target-excluded`` when
        the training arguments name a corpus exclusion list, ``current`` when the card records arguments without one, ``none`` for
        random-init and baseline groups, ``unknown`` without a card."""
        if self.init_of.get(model) in ("random_init", "baseline"):
            return "none"
        args = (self.models.get(model) or {}).get("train_args") or []
        if not args:
            return "unknown"
        return "target-excluded" if "--corpus-exclusions" in args else "current"

    def group_corpus(self, gid: str) -> str:
        """Corpus of a column group; a group whose pretraining seeds were trained on different corpora cannot be averaged."""
        corpora = sorted({self.corpus_of(m) for m in self.spec["groups"][gid]["members"]} - {"unknown"})   # a member without a card is a gap
        _require(len(corpora) <= 1, f"group {gid!r} mixes corpora ({', '.join(corpora)}): the members cannot be averaged into one column")
        return corpora[0] if corpora else "unknown"

    def label(self, gid: str) -> str:
        """Column label: the spec label, plus the derived tag of a target-excluded corpus."""
        label = self.spec["groups"][gid]["label"]
        if self.group_corpus(gid) == "target-excluded" and "target-excluded" not in label:
            label += " (target-excluded-corpus control)"
        return label

    def flags(self, model: str, task: str, caveats: list) -> list:
        """Caveat flags of one model cell: ``ledger`` (the ledger carries a caveat for the cell) or ``expected-missing`` (a known
        pretraining-overlap task of the spec, a model trained on a corpus without target exclusion, and no ledger caveat)."""
        if caveats:
            return ["ledger"]
        if task in self.spec["caveat_tasks"] and self.corpus_of(model) in ("current", "unknown"):
            self.expected_missing[(model, task)] = register_expected_missing(self, task)
            return ["expected-missing"]
        return []

    def add_gap(self, table: str, group: str, member: str, task: str, protocol: str, category: str) -> dict:
        reason = self.declared_reason(table, group, member, task, protocol, category)
        gap = {"table": table, "group": group, "member": member, "task": task, "protocol_id": protocol,
               "category": category, "declared": reason is not None, "reason": reason or ""}
        self.gaps.append(gap)
        return gap

    def declared_reason(self, table, group, member, task, protocol, category) -> Optional[str]:
        """Reason of the known gap that covers this cell, or None. A known gap declares a cell without any result (the categories
        MISSING:not-run / embedding-only / model-not-in-ledger) unless it names ``category`` (prefix or list of prefixes) itself;
        a cell with data that is partial, undefined, ambiguous or in another setting is never declared by accident."""
        values = {"table": table, "group": group, "member": member, "task": task, "protocol": protocol}
        for index, gap in enumerate(self.spec["known_gaps"]):
            wanted = gap.get("category")
            prefixes = ledger_report._ABSENT_CATEGORIES if wanted is None else tuple([wanted] if isinstance(wanted, str) else wanted)
            if not category.startswith(prefixes):
                continue
            if all(values[key] == gap[key] or (isinstance(gap[key], list) and values[key] in gap[key]) for key in gap if key not in ("reason", "category")):
                self.used_gaps.add(index)
                return gap["reason"]
        return None


def protocol_for(ctx: Context, table: dict, task: str, model: str) -> str:
    """Protocol id of ``task`` for this table: the catalog summary protocol of the model, with the head replaced by
    ``head`` (probe tables) or by ``finetune`` (fine-tune tables)."""
    base = ledger_report.summary_protocol(ctx.catalog, task, model)
    qualifiers = base.split(".")[1:]
    if table["protocol_family"] == "finetune":
        return ".".join(["finetune"] + qualifiers)
    if table.get("head"):
        return ".".join([table["head"]] + qualifiers)
    return base


def member_cell(ctx: Context, task: str, model: str, protocol: str, key: tuple, pooling: Optional[str], pin: Optional[str] = None) -> dict:
    """One ledger model on one cell: ``status`` complete / partial / undefined / unavailable / ambiguous / missing /
    not_applicable / planned, with the value statistics when rows exist."""
    if not ledger_report.applicable(ctx.catalog, task, model):
        return {"status": "not_applicable", "category": "not applicable to this model"}
    hits = []
    for section in ctx.sections(task):
        if section["protocol_id"] != protocol or (pooling and section["pooling"] != pooling):
            continue
        rows = [r for r in section["rows"] if r["model_key"] == model and (r["eval_split"], r["subset"], r["metric"]) == key]
        if rows:
            hits.append((section, ledger_report.cell_stats(rows), rows))
    setting_note, unpinned, pin_missed = "", False, False
    if pin and hits:
        pinned = [h for h in hits if h[0]["protocol_settings_sha256"].startswith(pin)]
        if pinned:   # the pinned setting is used; the values of the other settings stay visible on the cell
            others = [h for h in hits if h not in pinned]
            if others:
                setting_note = (f"setting {pin} chosen among {len(hits)} settings of this model in the ledger; the others: "
                                + "; ".join(f"{h[0]['protocol_settings_sha256'][:10]} ({_short(h[1]['mean'])})" for h in others))
            hits = pinned
        elif len(hits) == 1:   # the model has one setting, and it is not the pinned one: shown, with its setting named
            unpinned = True
            setting_note = f"setting {hits[0][0]['protocol_settings_sha256'][:10]}, not the pinned {pin} of the other columns"
        else:
            pin_missed = True
    if len(hits) > 1:
        return {"status": "ambiguous", "category": (f"AMBIGUOUS: the pin {pin!r} matches none of the settings of this model; pin one of them" if pin_missed
                                                    else "AMBIGUOUS: pin one with setting_pins (protocol_settings_sha256 prefix)") + ": " + "; ".join(
            f"{s['protocol_settings_sha256'][:10]} ({s['pooling']}, {s['data_revision']})" for s, _, _ in hits)}
    if not hits:
        found = ledger_report.lookup(ctx.state, task, model, protocol, {"eval_split": key[0], "subset": key[1], "metric": key[2]})
        if found.get("planned"):
            return {"status": "planned", "category": ledger_report.PLANNED_OUT_OF_SCOPE}
        if found["filled"]:   # rows exist, but not with the requested pooling
            return {"status": "missing", "category": f"MISSING:other-pooling (requested {pooling})"}
        return {"status": "missing", "category": found["category"]}
    section, stats, rows = hits[0]
    cell = {"mean": stats["mean"], "std_probe": stats["std"], "n_probe_seeds": stats["n_seeds"], "n_rows": stats["n_rows"],
            "expected_seeds": stats["expected"], "n_samples": stats["n_samples"][0] if stats["n_samples"] else None,
            "caveats": stats["caveats"], "missing_provenance": stats["missing_provenance"],
            "setting": (section["data_revision"], section["protocol_settings_sha256"], section["data_fingerprint"], section["pooling"]),
            "unit": rows[0]["unit"], "category": "", "setting_note": setting_note, "unpinned": unpinned}
    if stats["unavailable"]:
        return {**cell, "status": "unavailable", "category": "UNAVAILABLE:mixed-init-weights"}
    if stats["mean"] is None:
        return {**cell, "status": "undefined", "category": "UNDEFINED:" + "; ".join(stats["reasons"])}
    problem = seed_problem(stats)
    if problem:
        return {**cell, "status": "partial", "category": problem}
    return {**cell, "status": "complete"}


def _short(value) -> str:
    return "undefined" if value is None else f"{value:.4g}"


def seed_problem(stats: dict) -> Optional[str]:
    """Why a cell is not a complete mean over its expected probe seeds (None when it is): fewer seed rows than expected, or
    seed rows without a defined value (``cell_stats`` takes the mean over the defined ones only)."""
    parts = []
    if stats["expected"] and stats["n_rows"] < stats["expected"]:
        parts.append(f"MISSING:seeds {stats['n_rows']}/{stats['expected']}")
    if stats["n_seeds"] < stats["n_rows"]:
        parts.append(f"UNDEFINED-SEEDS:{stats['n_rows'] - stats['n_seeds']} of {stats['n_rows']} probe seed value(s) undefined "
                     f"({'; '.join(stats['reasons']) or 'no reason recorded'}); the mean covers the defined seeds only")
    return "; ".join(parts) or None


def pin_of(table: dict, task: str, gid: str) -> Optional[str]:
    """Protocol-settings pin of a task: a hash prefix for every column, or a ``{group id: prefix}`` mapping."""
    pin = (table.get("setting_pins") or {}).get(task)
    return pin.get(gid) if isinstance(pin, dict) else pin


def group_cell(ctx: Context, table: dict, task: str, gid: str, key: tuple) -> dict:
    """Aggregate over the pretraining seeds (members) of one group; every gap is recorded."""
    group = ctx.spec["groups"][gid]
    members = []
    for model in group["members"]:
        protocol = protocol_for(ctx, table, task, model)
        cell = member_cell(ctx, task, model, protocol, key, table.get("pooling"), pin_of(table, task, gid))
        cell.update(model=model, protocol=protocol)
        if cell["status"] not in ("complete", "not_applicable", "planned"):
            cell["reason"] = ctx.add_gap(table["id"], gid, model, task, protocol, cell["category"])["reason"]
        members.append(cell)
    usable = [m for m in members if m["status"] in ("complete", "partial")]
    for member in usable:
        member["flags"] = ctx.flags(member["model"], task, member["caveats"])
    values = [m["mean"] for m in usable]
    state = "complete" if all(m["status"] == "complete" for m in members) else None
    if state is None:
        if all(m["status"] == "not_applicable" for m in members):
            state = "not_applicable"
        elif all(m["status"] == "planned" for m in members):
            state = "planned"
        elif usable:
            state = "partial"
        else:
            state = "missing"
    return {"status": state, "members": members, "n_pretrain": len(values), "n_members": len(members),
            "mean": statistics.fmean(values) if values else None,
            "std_pretrain": statistics.stdev(values) if len(values) >= 2 else None,
            "caveats": sorted({c for m in usable for c in m["caveats"]}),
            "flags": [f for f in CAVEAT_FLAGS if any(f in m["flags"] for m in usable)],
            "setting_notes": sorted({m["setting_note"] for m in usable if m.get("setting_note")}),
            "settings": {m["setting"] for m in usable}, "unit": next((m["unit"] for m in usable), None)}


def check_settings(ctx: Context, table_id: str, task: str, cells: dict) -> None:
    """All columns of one row must be read in one comparable setting (data revision, protocol settings, evaluated files)."""
    by_setting = defaultdict(list)
    for gid, cell in cells.items():
        for member in cell["members"]:
            if "setting" in member and member["status"] in ("complete", "partial") and not member.get("unpinned"):
                by_setting[member["setting"][:4]].append(member["model"])
    if len(by_setting) > 1:
        detail = "; ".join(f"{len(models)} model(s) in setting {i}" for i, (_, models) in enumerate(sorted(by_setting.items(), key=str)))
        for gid, cell in cells.items():
            for member in cell["members"]:
                protocol = member["protocol"]
                ctx.add_gap(table_id, gid, member["model"], task, protocol, f"SETTING-DIFFERS: {detail}")


# ---------------------------------------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------------------------------------

def decimals_for(values: list) -> int:
    magnitude = max((abs(v) for v in values if v is not None), default=1.0)
    return 1 if magnitude >= 100 else 2 if magnitude >= 10 else 3 if magnitude >= 0.1 else 4


def fmt(value: Optional[float], decimals: int) -> str:
    return "" if value is None else f"{value:.{decimals}f}"


def num(value) -> str:
    return "" if value is None else format(value, ".10g") if isinstance(value, float) else str(value)


def tex_escape(text: str) -> str:
    table = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
             "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(table.get(ch, ch) for ch in text)


class Notes:
    """Footnotes of one table, lettered in order of first use."""

    def __init__(self):
        self.texts: list = []

    def mark(self, text: str) -> str:
        if text not in self.texts:
            self.texts.append(text)
        index = self.texts.index(text)
        return "abcdefghijklmnopqrstuvwxyz"[index] if index < 26 else str(index + 1)

    def tex(self) -> list:
        return [rf"\textsuperscript{{{self.mark(t)}}} {tex_escape(t)}\\" for t in self.texts]


def csv_text(rows: list) -> str:
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    return buffer.getvalue()


def tex_table(columns: str, header: list, body: list, notes: list, footer: list) -> str:
    """A tabular fragment: ``body`` items are lists of cells or the string ``"\\midrule"``."""
    lines = [r"\begin{tabular}{" + columns + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for row in body:
        lines.append(row if isinstance(row, str) else " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip{\footnotesize"] + notes + ["}"] + [f"% {line}" for line in footer]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------
# Table kind: cells
# ---------------------------------------------------------------------------------------------------------

def build_cells(ctx: Context, table: dict) -> dict:
    notes, long_rows, wide_rows, tex_body = Notes(), [], [], []
    columns = table["columns"]
    labels = [ctx.label(g) for g in columns]
    _require(set(table.get("setting_pins") or {}) <= set(ctx.tasks(table)), f"table {table['id']!r}: setting_pins names a task that is not in the table")
    wide_header = ["domain", "task", "protocol_id", "metric", "eval_split", "subset", "direction", "unit", "notes"]
    for gid in columns:
        wide_header += [f"{gid}_mean", f"{gid}_std_pretrain", f"{gid}_n_pretrain", f"{gid}_status", f"{gid}_caveat", f"{gid}_setting_note"]
    long_header = ["table", "domain", "task", "protocol_id", "pooling", "eval_split", "subset", "metric", "direction", "unit", "group",
                   "member", "pretrain_seed", "status", "mean_probe_seeds", "std_probe_seeds", "n_probe_seeds", "expected_probe_seeds",
                   "n_samples", "ledger_caveat", "caveat_flag", "setting_note", "missing_provenance", "category"]
    last_domain, used_caveats = None, []
    for task in ctx.tasks(table):
        domain, key = ctx.domain(task), ctx.primary(task)
        cells = {gid: group_cell(ctx, table, task, gid, key) for gid in columns}
        check_settings(ctx, table["id"], task, cells)
        direction = ctx.direction(key[2])
        protocols = sorted({m["protocol"] for c in cells.values() for m in c["members"]})
        values = [c["mean"] for c in cells.values()] + [c["std_pretrain"] for c in cells.values()]
        places = decimals_for(values)
        row_notes = row_notes_of(ctx, task)
        best = None
        if table.get("bold_best"):
            pool = [(cells[g]["mean"], g) for g in table["bold_best"] if g in cells and cells[g]["mean"] is not None]
            if pool:
                best = (max if direction == "higher" else min)(pool)[1]
        wide = [domain, task, "|".join(protocols), key[2], key[0], key[1], direction, next((c["unit"] for c in cells.values() if c["unit"]), ""),
                " / ".join(row_notes)]
        tex_cells = []
        for gid in columns:
            cell = cells[gid]
            wide += [num(cell["mean"]), num(cell["std_pretrain"]), cell["n_pretrain"], cell["status"], "+".join(cell["flags"]),
                     " | ".join(cell["setting_notes"])]
            tex_cells.append(tex_cell(ctx, table, task, gid, cell, places, notes, best == gid))
            for member in cell["members"]:
                long_rows.append([table["id"], domain, task, member["protocol"], (member.get("setting") or [None] * 4)[3] or "", key[0], key[1], key[2],
                                  direction, member.get("unit") or cell["unit"] or "", gid, member["model"],
                                  (ctx.models.get(member["model"]) or {}).get("train_seed", ""), member["status"], num(member.get("mean")),
                                  num(member.get("std_probe")), member.get("n_probe_seeds", ""), member.get("expected_seeds", ""),
                                  member.get("n_samples") if member.get("n_samples") is not None else "",
                                  " | ".join(caveat_ids(ctx, task, member.get("caveats", []), member.get("flags", []), used_caveats)), "+".join(member.get("flags", [])),
                                  member.get("setting_note", ""), ",".join(member.get("missing_provenance", [])), member.get("category", "")])
        wide_rows.append(wide)
        arrow = "$\\uparrow$" if direction == "higher" else "$\\downarrow$"
        label = tex_escape(task) + "".join(f"\\textsuperscript{{{notes.mark(t)}}}" for t in row_notes)
        if domain != last_domain:
            tex_body.append(r"\midrule" if last_domain else "")
            tex_body.append(rf"\multicolumn{{{2 + len(columns)}}}{{l}}{{\emph{{{DOMAIN_LABEL[domain]}}}}} \\")
            last_domain = domain
        tex_body.append([label, tex_escape(key[2]) + " " + arrow] + tex_cells)
    plain = [rf"{tex_escape(SEED_NOTE)} $n$ = number of pretraining seeds of the column.\\",
             rf"{TEX_CAVEAT_MARK} the ledger carries a caveat for this cell.\\",
             rf"{TEX_EXPECTED_MARK} a pretraining-overlap caveat is expected for this task and model, but the ledger has no annotation.\\",
             rf"{TEX_PARTIAL_MARK} fewer pretraining or probe seeds than expected, or undefined probe seeds (listed in gaps.csv).\\",
             r"n/r = no ledger result (reason in the notes or in gaps.csv); n/a = not applicable.\\"]
    plain += caveat_lines(used_caveats) + corpus_lines(ctx, columns)
    return {"wide": [wide_header] + wide_rows, "long": [long_header] + long_rows,
            "tex": tex_table("ll" + "r" * len(columns), ["Task", "Metric"] + [tex_escape(x) + f" ($n{{=}}{len(ctx.spec['groups'][g]['members'])}$)"
                                                                         for x, g in zip(labels, columns)],
                             [r for r in tex_body if r != ""], notes.tex() + plain, []),
            "n_cells": len(wide_rows) * len(columns)}


def expected_missing_text(ctx: Context, task: str) -> str:
    """Caveat text of a known caveat task without a ledger annotation (tasks with the same description share one text)."""
    return (f"CAVEAT EXPECTED, ANNOTATION MISSING in the ledger: {ctx.spec['caveat_tasks'][task]} "
            "The ledger has no caveat annotation for the cell of this model; add one with `ledger annotate` or read the cell as caveated.")


def register_expected_missing(ctx: Context, task: str) -> str:
    return register_caveats(ctx, [expected_missing_text(ctx, task)])[0]


def caveat_ids(ctx: Context, task: str, caveats: list, flags: list, used: list) -> list:
    """Caveat ids of one model cell (ledger caveat texts, and the expected-but-unannotated caveat of a known caveat task);
    the texts are appended to ``used`` for the caveat lines of the table."""
    texts = list(caveats)
    if "expected-missing" in flags:
        texts.append(expected_missing_text(ctx, task))
    used += [t for t in texts if t not in used]
    return register_caveats(ctx, texts)


def caveat_lines(used: list) -> list:
    """LaTeX note lines carrying the caveat texts themselves, so a table fragment is readable without caveats.csv."""
    return [rf"{TEX_CAVEAT_MARK if not t.startswith('CAVEAT EXPECTED') else TEX_EXPECTED_MARK} {tex_escape(t)}\\" for t in used]


def corpus_lines(ctx: Context, columns: list) -> list:
    """One note line naming the pretraining corpus of every column, derived from the model cards."""
    parts = [f"{ctx.label(gid)}: {CORPUS_TEXT[ctx.group_corpus(gid)]}" for gid in columns]
    return [rf"Pretraining corpus per column (from the model cards): {tex_escape('; '.join(parts))}.\\"]


def row_notes_of(ctx: Context, task: str) -> list:
    """Footnote texts of a task row: the spec's task notes, then the catalog note of the primary cell."""
    notes = [ctx.spec["footnotes"][k] for k in ctx.spec["task_notes"].get(task, [])]
    primary_note = ctx.catalog["tasks"][task]["primary"].get("note")
    return notes + ([primary_note] if primary_note else [])


def register_caveats(ctx: Context, texts: list) -> list:
    ids = []
    for text in texts:
        cid = "C" + hashlib.sha256(text.encode()).hexdigest()[:8]
        ctx.caveats[cid] = text
        ids.append(cid)
    return ids


def tex_cell(ctx, table, task, gid, cell, places, notes, bold) -> str:
    status = cell["status"]
    if status == "not_applicable":
        return "n/a"
    if status == "planned":
        return "n/r" + f"\\textsuperscript{{{notes.mark(ledger_report.PLANNED_OUT_OF_SCOPE)}}}"
    if cell["mean"] is None:
        reason = next((m["reason"] for m in cell["members"] if m.get("reason")), None)
        mark = f"\\textsuperscript{{{notes.mark(reason)}}}" if reason else ""
        return "n/r" + mark
    text = fmt(cell["mean"], places)
    if cell["std_pretrain"] is not None:
        text += f" $\\pm$ {fmt(cell['std_pretrain'], places)}"
    if bold:
        text = f"\\textbf{{{text}}}"
    if "ledger" in cell["flags"]:
        text += TEX_CAVEAT_MARK
    if "expected-missing" in cell["flags"]:
        text += TEX_EXPECTED_MARK
    text += "".join(f"\\textsuperscript{{{notes.mark(note)}}}" for note in cell["setting_notes"])
    if status == "partial":
        text += TEX_PARTIAL_MARK
        reason = next((m["reason"] for m in cell["members"] if m["status"] == "partial" and m.get("reason")), None)
        if reason:
            text += f"\\textsuperscript{{{notes.mark(reason)}}}"
    return text


# ---------------------------------------------------------------------------------------------------------
# Table kind: range_rule
# ---------------------------------------------------------------------------------------------------------

def _norm_setting(values) -> tuple:
    return tuple("" if v is None else str(v) for v in values)


def primary_cells(ctx: Context, models: list, eval_split_only: Optional[str] = None) -> dict:
    """Primary frozen-probe cells of the catalog tasks, keyed by (task, protocol id), with the cell of every model: mean,
    ``problem`` (None when the cell is a complete mean over all expected defined probe seeds), ledger caveats and the setting
    tuple (data revision, protocol settings hash, data fingerprint, pooling)."""
    cells = defaultdict(dict)
    for task in ledger_report.summary_tasks(ctx.catalog):
        key = ctx.primary(task)
        if eval_split_only and key[0] != eval_split_only:
            continue
        for section in ctx.sections(task):
            if section["protocol_family"] != "frozen_probe":
                continue
            for model in models:
                rows = [r for r in section["rows"] if r["model_key"] == model and (r["eval_split"], r["subset"], r["metric"]) == key]
                if not rows:
                    continue
                stats = ledger_report.cell_stats(rows)
                if stats["mean"] is None or stats["unavailable"]:
                    continue
                if model in cells[(task, section["protocol_id"])]:
                    raise PaperTablesError(f"{task} {section['protocol_id']}: model {model!r} has the primary cell in two settings")
                cells[(task, section["protocol_id"])][model] = {
                    "mean": stats["mean"], "problem": seed_problem(stats), "pooling": section["pooling"], "caveats": stats["caveats"],
                    "setting": _norm_setting((section["data_revision"], section["protocol_settings_sha256"], section["data_fingerprint"],
                                              section["pooling"]))}
    return cells


def settings_differ(settings) -> Optional[str]:
    """None when all ``settings`` (data revision, protocol settings hash, data fingerprint, pooling) are equal, else a description."""
    distinct = sorted(set(settings))
    if len(distinct) < 2:
        return None
    return "SETTING-DIFFERS: " + " vs ".join(f"[revision {r}, protocol settings {h[:10]}, files {f[:10]}, pooling {p}]" for r, h, f, p in distinct)


def verdict_of(candidate: float, references: list, direction: str) -> str:
    sign = 1.0 if direction == "higher" else -1.0
    scores = [sign * r for r in references]
    value = sign * candidate
    return "BETTER" if value > max(scores) else "WORSE" if value < min(scores) else "INSIDE"


def build_range_rule(ctx: Context, table: dict) -> dict:
    candidate, references = ctx.spec["groups"][table["candidate"]], ctx.spec["groups"][table["references"]]
    models = candidate["members"] + references["members"]
    cells = primary_cells(ctx, models, table.get("eval_split_only"))
    long_header = ["table", "domain", "task", "protocol_id", "metric", "direction", "candidate_mean", "reference_min_best_side",
                   "reference_max_best_side", "verdict", "member_verdicts", "status", "caveat_cell", "caveat_models"]
    long_rows, tally, used_caveats = [], defaultdict(lambda: defaultdict(int)), []
    for (task, protocol), by_model in sorted(cells.items()):
        domain, metric = ctx.domain(task), ctx.primary(task)[2]
        direction = ctx.direction(metric)
        missing = [m for m in models if m not in by_model or by_model[m]["problem"]]
        if not any(m in by_model for m in candidate["members"]) and not any(m in by_model for m in references["members"]):
            continue
        differ = settings_differ(info["setting"] for info in by_model.values())
        if differ:
            for model in by_model:
                gid = table["candidate"] if model in candidate["members"] else table["references"]
                ctx.add_gap(table["id"], gid, model, task, protocol, differ)
            long_rows.append([table["id"], domain, task, protocol, metric, direction, "", "", "", "", "", "gap", "", ""])
            tally[domain]["GAP"] += 1
            continue
        if missing:
            for model in missing:
                gid = table["candidate"] if model in candidate["members"] else table["references"]
                ctx.add_gap(table["id"], gid, model, task, protocol, f"MISSING:cell for range rule ({by_model[model]['problem']})" if model in by_model else "MISSING:not-run (no cell for the range rule)")
            long_rows.append([table["id"], domain, task, protocol, metric, direction, "", "", "", "", "", "gap", "", ""])
            tally[domain]["GAP"] += 1
            continue
        ref_values = [by_model[m]["mean"] for m in references["members"]]
        cand_values = [by_model[m]["mean"] for m in candidate["members"]]
        cand_mean = statistics.fmean(cand_values)
        verdict = verdict_of(cand_mean, ref_values, direction)
        member_verdicts = "/".join(verdict_of(v, ref_values, direction) for v in cand_values)
        flagged = {m: ctx.flags(m, task, by_model[m]["caveats"]) for m in models}
        kinds = [k for k in CAVEAT_FLAGS if any(k in f for f in flagged.values())]
        for model, found in flagged.items():
            caveat_ids(ctx, task, by_model[model]["caveats"], found, used_caveats)
        long_rows.append([table["id"], domain, task, protocol, metric, direction, num(cand_mean), num(min(ref_values)), num(max(ref_values)),
                          verdict, member_verdicts, "ok", "+".join(kinds), " | ".join(f"{m}:{'+'.join(f)}" for m, f in flagged.items() if f)])
        tally[domain][verdict] += 1
        tally[domain]["CAV_LEDGER"] += "ledger" in kinds
        tally[domain]["CAV_EXPECTED"] += "expected-missing" in kinds
    wide_header = ["domain", "cells", "BETTER", "INSIDE", "WORSE", "gap", "cells_with_ledger_caveat", "cells_caveat_expected_annotation_missing"]
    wide_rows, tex_body = [], []
    total = defaultdict(int)
    for domain in DOMAIN_ORDER + ("all",):
        counts = tally[domain] if domain != "all" else {k: sum(tally[d][k] for d in DOMAIN_ORDER) for k in VERDICTS + ("GAP", "CAV_LEDGER", "CAV_EXPECTED")}
        if domain != "all" and not counts:
            continue
        n_cells = sum(counts.get(v, 0) for v in VERDICTS)
        extra = [counts.get("CAV_LEDGER", 0), counts.get("CAV_EXPECTED", 0)]
        wide_rows.append([domain, n_cells + counts.get("GAP", 0)] + [counts.get(v, 0) for v in VERDICTS] + [counts.get("GAP", 0)] + extra)
        tex_body.append([DOMAIN_LABEL.get(domain, "All"), str(n_cells + counts.get("GAP", 0))] + [str(counts.get(v, 0)) for v in VERDICTS]
                        + [str(counts.get("GAP", 0))] + [str(x) for x in extra])
    notes = [rf"{tex_escape(text)}\\" for text in (
        "BETTER = the candidate mean is better than every reference model; WORSE = worse than every reference model; INSIDE = between them "
        "(direction-adjusted; equality counts as INSIDE). Cells are the primary cells of every frozen-probe protocol of the catalog"
        + (f", restricted to those whose evaluation split is {table['eval_split_only']!r}." if table.get("eval_split_only") else "."),
        "This is an ordinal count, not a significance test: with no real difference about one third of the cells fall in each class by chance, "
        "and neighbouring cells of one task (linear and MLP head, split variants) are not independent.",
        "Pretraining-seed noise enters only through the spread of the reference models; the candidate group mean is used when it has several members.",
        "Caveat columns count the cells in which at least one model has a ledger caveat (pretraining overlap), or in which a caveat is expected "
        "for the task and the model's corpus but the ledger has no annotation (the flagged models are in the long CSV).")]
    notes += caveat_lines(used_caveats) + corpus_lines(ctx, [table["candidate"], table["references"]])
    return {"wide": [wide_header] + wide_rows, "long": [long_header] + long_rows,
            "tex": tex_table("lrrrrrrr", ["Domain", "Cells", "BETTER", "INSIDE", "WORSE", "Gap", "Caveat", r"Caveat expected, annotation missing"],
                             tex_body, notes, []),
            "n_cells": len(long_rows)}


# ---------------------------------------------------------------------------------------------------------
# Table kind: compare
# ---------------------------------------------------------------------------------------------------------

DECISIONS = ("B better", "B worse", "indistinguishable")
_COMPARE_HEADER = re.compile(r"Generated: (\S+) \| ledger: measurements\.jsonl \d+ rows, sha256 ([0-9a-f]{64}) \| catalog sha256 ([0-9a-f]{64}) "
                             r"\| code \S+ \| applied annotations: (\d+)")


def compare_staleness(ctx: Context, header_text: str, md_path: Path, reference: str, candidate: str) -> tuple:
    """(mode, problem): ``exact`` when the report was written for the current ledger file; ``model-scoped`` when the ledger grew
    only with rows of other models and annotations did not change since; otherwise the problem text."""
    match = _COMPARE_HEADER.search(header_text)
    _require(match is not None, f"{md_path}: header not recognised; regenerate with `make ds-compare`")
    generated, sha, catalog_sha, n_annotations = match.group(1), match.group(2), match.group(3), int(match.group(4))
    if sha == ctx.state["header"]["measurements_sha256"] and catalog_sha == ctx.catalog["sha256"]:
        return "exact", None
    if catalog_sha != ctx.catalog["sha256"]:
        return None, "the catalog changed since the report was written"
    if n_annotations != len(ctx.state["annotations"]):
        return None, "annotations were added since the report was written"
    newest = max((r["ingested_utc"] for r in ctx.state["rows"] if r["model_key"] in (reference, candidate)), default="")
    if newest and newest > generated:
        return None, f"rows of the pair were ingested ({newest}) after the report ({generated})"
    return "model-scoped", None


def read_compare(ctx: Context, reference: str, candidate: str) -> tuple:
    """(rows, problem): the rows of the ledger_compare CSV of the pair, or None and why they cannot be used."""
    stem = ledger_compare.compare_stem(reference, candidate)
    csv_path = ctx.root / "reports" / "compare" / f"{stem}.csv"
    md_path = csv_path.with_suffix(".md")
    if not csv_path.exists() or not md_path.exists():
        return None, "MISSING:not-run (no compare report; make ds-compare)"
    mode, problem = compare_staleness(ctx, md_path.read_text()[:4000], md_path, reference, candidate)
    if problem:
        return None, f"STALE compare report: {problem} (make ds-compare)"
    ctx.inputs[str(csv_path.relative_to(ctx.root))] = sha256_file(csv_path)
    ctx.inputs[str(md_path.relative_to(ctx.root))] = sha256_file(md_path)
    ctx.compare_modes[stem] = mode
    with open(csv_path, newline="") as handle:
        return list(csv.DictReader(handle)), None


def build_compare(ctx: Context, table: dict) -> dict:
    long_header = ["table", "reference_group", "reference_member", "candidate_group", "candidate_member", "domain", "task", "protocol_id",
                   "metric", "direction", "mean_reference", "mean_candidate", "diff_candidate_better", "ci_low", "ci_high", "n_boot",
                   "rng_seed", "common_seeds", "reference_caveat", "candidate_caveat", "decision", "ci_reason"]
    long_rows, counts, boot_info, flag_counts, used_caveats = [], defaultdict(lambda: defaultdict(int)), set(), defaultdict(lambda: defaultdict(int)), []
    table_models = sorted({m for pair in table["pairs"] for g in (pair["reference"], pair["candidate"]) for m in ctx.spec["groups"][g]["members"]})
    ledger_cells = primary_cells(ctx, table_models)
    gid_of = {m: g for pair in table["pairs"] for g in (pair["reference"], pair["candidate"]) for m in ctx.spec["groups"][g]["members"]}
    entries, settings_of = [], defaultdict(set)
    for (task, protocol), by_model in ledger_cells.items():
        settings_of[(task, protocol)] |= {info["setting"] for info in by_model.values()}
    for pair in table["pairs"]:
        for ref in ctx.spec["groups"][pair["reference"]]["members"]:
            for cand in ctx.spec["groups"][pair["candidate"]]["members"]:
                rows, problem = read_compare(ctx, ref, cand)
                if rows is None:
                    ctx.add_gap(table["id"], pair["candidate"], cand, "*", f"compare vs {ref}", problem)
                    continue
                for row in rows:
                    if row["is_primary"] != "True" or row["protocol_family"] != "frozen_probe":
                        continue
                    task = row["task"]
                    if task not in ctx.catalog["tasks"]:
                        continue
                    settings_of[(task, row["protocol_id"])].add(_norm_setting((row["data_revision"], row["protocol_settings_sha256"],
                                                                               row["data_fingerprint"], row["pooling"])))
                    entries.append((pair, ref, cand, row))
    differing = {cell: settings_differ(found) for cell, found in settings_of.items() if settings_differ(found)}
    for cell, why in sorted(differing.items()):   # one gap per model that has the cell; the cell is not compared
        for model in sorted(ledger_cells.get(cell, {})):
            ctx.add_gap(table["id"], gid_of[model], model, cell[0], cell[1], why)
    for pair, ref, cand, row in entries:
        task = row["task"]
        if (task, row["protocol_id"]) in differing:
            continue
        decision = row["decision"] if row["decision"] in DECISIONS else "no decision"
        domain = ctx.domain(task)
        boot_info.add((row["n_boot"], row["rng_seed"]))
        found = {}
        for role, model in (("reference", ref), ("candidate", cand)):
            info = ledger_cells.get((task, row["protocol_id"]), {}).get(model)
            found[role] = ctx.flags(model, task, info["caveats"]) if info else []
            if info:
                caveat_ids(ctx, task, info["caveats"], found[role], used_caveats)
        pair_key = (pair["reference"], ref, pair["candidate"], cand)
        counts[pair_key][(domain, decision)] += 1
        for kind in CAVEAT_FLAGS:
            flag_counts[pair_key][(domain, kind)] += any(kind in f for f in found.values())
        long_rows.append([table["id"], pair["reference"], ref, pair["candidate"], cand, domain, task, row["protocol_id"], row["metric"],
                          row["direction"], row["mean_a"], row["mean_b"], row["diff_b_better"], row["ci_low"], row["ci_high"],
                          row["n_boot"], row["rng_seed"], row["common_seeds"], "+".join(found["reference"]), "+".join(found["candidate"]),
                          decision, row["ci_reason"]])
    wide_header = ["reference_group", "reference_member", "candidate_group", "candidate_member", "domain", "cells"] + list(DECISIONS) + ["no decision"] + [
        "cells_with_ledger_caveat", "cells_caveat_expected_annotation_missing"]
    wide_rows, tex_body = [], []
    for (rg, rm, cg, cm), by in sorted(counts.items()):
        for domain in DOMAIN_ORDER + ("all",):
            sel = {d: sum(v for (dom, dec), v in by.items() if dec == d and (domain == "all" or dom == domain)) for d in DECISIONS + ("no decision",)}
            if not sum(sel.values()):
                continue
            flagged = [sum(v for (dom, kind_), v in flag_counts[(rg, rm, cg, cm)].items() if kind_ == kind and (domain == "all" or dom == domain))
                       for kind in CAVEAT_FLAGS]
            wide_rows.append([rg, rm, cg, cm, domain, sum(sel.values())] + [sel[d] for d in DECISIONS + ("no decision",)] + flagged)
            name = (f"{ctx.label(cg)} (seed {ctx.models.get(cm, {}).get('train_seed', '?')}) vs "
                    f"{ctx.label(rg)} (seed {ctx.models.get(rm, {}).get('train_seed', '?')})")
            tex_body.append([tex_escape(name), DOMAIN_LABEL.get(domain, "All"), str(sum(sel.values()))] + [str(sel[d]) for d in DECISIONS + ("no decision",)]
                            + [str(x) for x in flagged])
    boot = "; ".join(f"{n} resamples, RNG seed {s}" for n, s in sorted(boot_info))
    reasons = defaultdict(int)
    for row in long_rows:
        if row[-2] == "no decision":
            reasons[re.split(r"[:(]", row[-1])[0].strip()[:110]] += 1
    reason_note = ("; ".join(f"{count} x {reason}" for reason, count in sorted(reasons.items())) or "none")
    notes = [rf"{tex_escape(text)}\\" for text in (
        f"Decision of the paired bootstrap report of the ledger ({boot}): the candidate is better when the 95 percent interval of its signed difference excludes zero and the "
        "difference exceeds twice the larger probe-seed std; worse symmetrically; otherwise indistinguishable.",
        "The interval covers the sampling of the test set (and the probe seeds shared by both models). It does NOT cover the variation between pretraining runs "
        "of one configuration; each line compares two single pretraining runs.",
        "Metrics without a bootstrap definition (for example macro or coverage variants) are counted under no decision; many cells are tested, so some "
        "intervals exclude zero by chance.",
        f"Reasons for no decision, summed over the lines above: {reason_note}.",
        "Caveat columns count the cells in which at least one of the two models has a ledger caveat (pretraining overlap), or in which a caveat is expected "
        "for the task and the model's corpus but the ledger has no annotation.")]
    notes += caveat_lines(used_caveats) + corpus_lines(ctx, sorted({g for pair in table["pairs"] for g in (pair["reference"], pair["candidate"])}))
    return {"wide": [wide_header] + wide_rows, "long": [long_header] + long_rows,
            "tex": tex_table("llrrrrrrr", ["Comparison", "Domain", "Cells"] + [tex_escape(d) for d in DECISIONS + ("no decision",)]
                             + ["Caveat", "Caveat expected, annotation missing"], tex_body, notes, []),
            "n_cells": len(long_rows)}


# ---------------------------------------------------------------------------------------------------------
# Table kind: literature
# ---------------------------------------------------------------------------------------------------------

def build_literature(ctx: Context, table: dict) -> dict:
    literature = ctx.state["literature"]
    _require(literature is not None, "the results root has no literature/literature.csv")
    path = ctx.root / "literature" / "literature.csv"
    ctx.inputs["literature/literature.csv"] = sha256_file(path)
    gid = table["ours"]
    wide_header = ["domain", "task", "metric", "direction", "ours_unit", "ours_mean", "ours_std_pretrain", "ours_n_pretrain", "literature_model",
                   "literature_paper", "literature_value", "literature_unit", "literature_protocol", "literature_n_seeds", "literature_source", "unit_matches", "ours_caveat", "notes"]
    wide_rows, tex_body, notes, used_caveats = [], [], Notes(), []
    for task in ctx.tasks(table):
        key, domain = ctx.primary(task), ctx.domain(task)
        direction = ctx.direction(key[2])
        cell = group_cell(ctx, table, task, gid, key)
        candidates = [r for r in literature if (r["task"], r["eval_split"], r["subset"], r["metric"]) == (task, *key)
                      and not ledger_report._LITERATURE_SPLIT_TAG.match(r["split_note"])]
        best = (max if direction == "higher" else min)(candidates, key=lambda r: r["value_float"]) if candidates else None
        places = decimals_for([cell["mean"], best["value_float"] if best else None])
        unit_ok = "" if best is None or cell["unit"] is None else str(best["unit"] == cell["unit"])
        wide_rows.append([domain, task, key[2], direction, cell["unit"] or "", num(cell["mean"]), num(cell["std_pretrain"]), cell["n_pretrain"],
                          best["model"] if best else "", best["paper"] if best else "", best["value"] if best else "", best["unit"] if best else "",
                          best["protocol"] if best else "", best["n_seeds"] if best else "",
                          f"{best['pdf']} p.{best['page']} {best['table']}" if best else "", unit_ok, "+".join(cell["flags"]),
                          " / ".join(row_notes_of(ctx, task))])
        for member in cell["members"]:
            caveat_ids(ctx, task, member.get("caveats", []), member.get("flags", []), used_caveats)
        ours = tex_cell(ctx, table, task, gid, cell, places, notes, False)
        theirs = "none" if best is None else f"{fmt(best['value_float'], places)}" + (
            "" if unit_ok != "False" else f" ({tex_escape(best['unit'])}, unit differs)")
        source = "" if best is None else tex_escape(f"{best['model']}, {best['paper']}; {best['protocol']}")
        label = tex_escape(task) + "".join(f"\\textsuperscript{{{notes.mark(t)}}}" for t in row_notes_of(ctx, task))
        tex_body.append([label, tex_escape(key[2]), ours, theirs, source])
    notes_tex = [rf"{tex_escape(t)}\\" for t in (
        "The literature column is the best value reported for the same task, split and metric; its protocol (usually full fine-tuning or a "
        "different head) differs from the frozen probe, so it marks a position and is not a like-for-like comparison.",
        SEED_NOTE, f"{CAVEAT_MARK} a ledger caveat applies to the cell; {EXPECTED_MARK} a pretraining-overlap caveat is expected, the ledger has no annotation.")
                 ] + notes.tex() + caveat_lines(used_caveats) + corpus_lines(ctx, [gid])
    return {"wide": [wide_header] + wide_rows, "long": None,
            "tex": tex_table("llrrl", ["Task", "Metric", "Ours", "Literature best", "Literature source and protocol"], tex_body, notes_tex, []),
            "n_cells": len(wide_rows)}


# ---------------------------------------------------------------------------------------------------------
# Table kind: models
# ---------------------------------------------------------------------------------------------------------

def peak_lr(record: dict) -> str:
    args = record.get("train_args") or []
    return str(args[args.index("--lr") + 1]) if "--lr" in args and args.index("--lr") + 1 < len(args) else ""


def build_models(ctx: Context, table: dict) -> dict:
    header = ["group", "label", "init", "model_key", "pretrain_seed", "encoder_params", "epoch", "global_step", "peak_lr", "domains",
              "corpus", "selection_rule", "train_commit", "sha256"]
    rows, tex_body = [], []
    for gid in table["columns"]:
        group = ctx.spec["groups"][gid]
        for model in group["members"]:
            record = ctx.models.get(model) or ctx.models.get(model.removesuffix(ledger.RANDOM_INIT_ID_SUFFIX) if group["init"] == "random_init" else "")
            if record is None:
                ctx.add_gap(table["id"], gid, model, "*", "model card", "MISSING:model-not-in-ledger (no model card in models.jsonl)")
                rows.append([gid, ctx.label(gid), group["init"], model] + [""] * 10)
                continue
            counts = record.get("param_counts") or {}
            commits = record.get("train_git_commits") or []
            rows.append([gid, ctx.label(gid), group["init"], model, record.get("train_seed", ""), counts.get("downstream_encoder", ""),
                         record.get("epoch", ""), record.get("global_step", ""), peak_lr(record), "+".join(record.get("domains") or []),
                         ctx.corpus_of(model), record.get("selection_rule", ""), commits[0] if commits else "", record["sha256"]])
            params = counts.get("downstream_encoder")
            tex_body.append([tex_escape(ctx.label(gid)), tex_escape(group["init"]), str(record.get("train_seed", "")),
                             f"{params / 1e6:.1f}M" if params else "", str((record.get("epoch") or 0) + 1), tex_escape(peak_lr(record)),
                             tex_escape(CORPUS_SHORT[ctx.corpus_of(model)])])
    notes = [rf"{tex_escape(t)}\\" for t in (
        "Epochs = completed epochs of the evaluated checkpoint; peak learning rate as recorded in the training arguments of the model card. "
        "Configurations may differ in more than size (learning rate, width); this table lists what the cards record.",)]
    return {"wide": [header] + rows, "long": None,
            "tex": tex_table("llrrrrl", ["Model", "Init", "Seed", "Encoder params", "Epochs", "Peak LR", "Corpus"], tex_body, notes, []),
            "n_cells": len(rows)}


BUILDERS = {"cells": build_cells, "range_rule": build_range_rule, "compare": build_compare, "literature": build_literature, "models": build_models}


# ---------------------------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------------------------

def code_identity() -> dict:
    repo = Path(__file__).resolve().parents[1]
    tag = None
    try:
        tag = subprocess.check_output(["git", "describe", "--tags", "--exact-match"], cwd=repo, text=True, stderr=subprocess.DEVNULL).strip() or None
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"commit": ledger._code_git(), "tag": tag}


def ledger_identity(root: Path) -> dict:
    manifest = ledger._manifest(root)
    return {"files": {name: manifest[name] for name in sorted(manifest)}, "sha256": ledger.sha256_json(manifest)}


def build_all(ctx: Context, only: Optional[list] = None) -> dict:
    unknown = sorted(set(only or []) - set(ctx.spec["tables"]))
    _require(not unknown, f"--tables names {unknown}, which are not table ids of the spec ({sorted(ctx.spec['tables'])})")
    out = {}
    for table_id, table in ctx.spec["tables"].items():
        if only and table_id not in only:
            continue
        out[table_id] = BUILDERS[table["kind"]](ctx, table)
    _require(out, "no table selected")
    return out


def mark_draft(tex: str, n_undeclared: int) -> str:
    """Put a visible DRAFT row at the top of a tabular fragment (a TeX comment would not survive into the PDF)."""
    lines = tex.split("\n")
    top = lines.index(r"\toprule")
    columns = lines[top + 1].count(" & ") + 1
    banner = (rf"\multicolumn{{{columns}}}{{l}}{{\textbf{{DRAFT -- INCOMPLETE: {n_undeclared} undeclared gap(s) in these tables (gaps.csv); "
              r"not paper output}} \\")
    return "\n".join(lines[:top + 1] + [banner, r"\midrule"] + lines[top + 1:])


def prepare_out_dir(out_dir: Path) -> list:
    """Return the names of the files a previous run of this tool wrote (they are listed in its manifest) and refuse any other
    file, so a table that left the spec cannot survive in the folder and be included by mistake. Nothing is changed here."""
    if not out_dir.exists():
        return []
    previous = set()
    manifest = out_dir / "manifest.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text())
        except ValueError as exc:
            raise PaperTablesError(f"{manifest} is not readable ({exc}); use an empty output folder") from exc
        _require(data.get("tool") == "downstream.paper_tables", f"{manifest} was not written by downstream.paper_tables; use an empty output folder")
        outputs = data.get("outputs", {})
        _require(isinstance(outputs, dict), f"{manifest} lists its outputs in an unexpected form; use an empty output folder")
        bad = sorted(str(n) for n in outputs if not isinstance(n, str) or n in ("", ".", "..") or n != Path(n).name or "\\" in n)
        _require(not bad, f"{manifest} names files that are not plain file names of the output folder: {bad}; use an empty output folder")
        previous = set(outputs) | {"manifest.json"}
    foreign = sorted(p.name for p in out_dir.iterdir() if p.name not in previous)
    _require(not foreign, f"{out_dir} holds files this tool did not write in its last run: {foreign}; remove them or use an empty folder")
    return sorted(previous)


def publish_outputs(stage: Path, out_dir: Path, previous: list) -> None:
    """Replace the files of the previous run by the staged files; only this step touches the output folder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in previous:
        (out_dir / name).unlink(missing_ok=True)
    for path in sorted(stage.iterdir()):
        os.replace(path, out_dir / path.name)


def write_outputs(ctx: Context, built: dict, out_dir: Path, identity: dict) -> dict:
    footer = [f"code {identity['code']['commit']}", f"ledger {identity['ledger']['sha256']}"]
    hashes = {}
    n_undeclared = identity["n_undeclared"]

    def put(name: str, text: str) -> None:
        (out_dir / name).write_text(text)
        hashes[name] = hashlib.sha256(text.encode()).hexdigest()

    for table_id, result in built.items():
        put(f"{table_id}.csv", csv_text(result["wide"]))
        if result["long"] is not None:
            put(f"{table_id}_long.csv", csv_text(result["long"]))
        tex = mark_draft(result["tex"], n_undeclared) if identity["incomplete"] else result["tex"]
        put(f"{table_id}.tex", tex + "".join(f"% {line}\n" for line in footer) + ("% INCOMPLETE: see gaps.csv\n" if identity["incomplete"] else ""))
    gap_rows = [["table", "group", "member", "task", "protocol_id", "category", "declared", "reason"]]
    gap_rows += [[g["table"], g["group"], g["member"], g["task"], g["protocol_id"], g["category"], g["declared"], g["reason"]] for g in ctx.gaps]
    put("gaps.csv", csv_text(gap_rows))
    put("caveats.csv", csv_text([["caveat_id", "text"]] + [[k, v] for k, v in sorted(ctx.caveats.items())]))
    if identity["incomplete"]:
        put("DRAFT_INCOMPLETE.txt", f"DRAFT: {n_undeclared} undeclared gap(s); these tables are not paper output.\n"
            + "".join(f"{g['table']} {g['group']} {g['member']} {g['task']} {g['protocol_id']}: {g['category']}\n" for g in ctx.gaps if not g["declared"]))
    return hashes


def run(spec_path: Path, out_dir: Path, *, root: Optional[Path] = None, only: Optional[list] = None, allow_gaps: bool = False,
        require_clean_code: bool = False) -> dict:
    """Build the tables of a spec and write them; returns the manifest."""
    spec = load_spec(spec_path)
    code = code_identity()
    if require_clean_code and (code["commit"] is None or code["commit"].endswith("+dirty")):
        raise PaperTablesError(f"--require-clean-code: the checkout is {code['commit']}; commit (and tag) the generator before a paper run")
    if code["commit"] is None or code["commit"].endswith("+dirty"):
        print(f"WARNING: code identity is {code['commit']}; a paper run needs a clean, tagged commit", file=sys.stderr)
    root = ledger.results_root(root)
    state = ledger_report.load_state(root)
    ctx = Context(state, spec, root, allow_gaps)
    for group in spec["groups"].values():
        for model in group["members"]:
            if not any(r["model_key"] == model for r in state["rows"]) and model not in ctx.models:
                ctx.add_gap("*", group["id"], model, "*", "*", "MISSING:model-not-in-ledger")
    built = build_all(ctx, only)
    undeclared = [g for g in ctx.gaps if not g["declared"]]
    unused = [g for i, g in enumerate(spec["known_gaps"]) if i not in ctx.used_gaps and (not only or g.get("table") in (None, *only))]
    for gap in unused:
        print(f"WARNING: known gap not used (the cell is filled or the table was not built): {gap}", file=sys.stderr)
    if undeclared and not allow_gaps:
        shown = "\n".join(f"  {g['table']} {g['group']} {g['member']} {g['task']} {g['protocol_id']}: {g['category']}" for g in undeclared[:40])
        raise PaperTablesError(f"{len(undeclared)} cell(s) have no complete ledger result and are not declared in known_gaps (nothing written):\n"
                               f"{shown}{chr(10) + '  ...' if len(undeclared) > 40 else ''}\nDeclare the expected gaps in the spec, complete the ledger, or use --allow-gaps for a draft.")
    expected_missing = sorted(f"{model} | {task}" for model, task in ctx.expected_missing)
    for entry in expected_missing:
        print(f"WARNING: caveat expected but not annotated in the ledger: {entry}", file=sys.stderr)
    for name in (ledger_report.SCOPE_FILE, "comparisons.yaml"):   # files outside the ledger that decide the status of a cell or the model list
        if (root / name).exists():
            ctx.inputs[name] = sha256_file(root / name)
    identity = {"code": code, "ledger": ledger_identity(root), "incomplete": bool(undeclared), "n_undeclared": len(undeclared)}
    out_dir = Path(out_dir)
    previous = prepare_out_dir(out_dir)                    # refuses the folder before anything is written
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.", suffix=".partial", dir=out_dir.parent))
    try:
        hashes = write_outputs(ctx, built, stage, identity)
        manifest = {"tool": "downstream.paper_tables", "schema_version": SPEC_SCHEMA_VERSION, "code": code, "ledger": identity["ledger"],
                    "catalog_sha256": state["catalog"]["sha256"], "spec_sha256": sha256_file(spec_path),
                    "inputs": dict(sorted(ctx.inputs.items())), "compare_report_modes": dict(sorted(ctx.compare_modes.items())), "complete": not undeclared, "draft": bool(undeclared), "allow_gaps": allow_gaps,
                    "n_gaps": len(ctx.gaps), "n_undeclared_gaps": len(undeclared), "caveat_expected_annotation_missing": expected_missing,
                    "tables": {tid: {"kind": spec["tables"][tid]["kind"], "n_cells": built[tid]["n_cells"]} for tid in built},
                    "outputs": dict(sorted(hashes.items())), "results_root_literature_rows": len(state["literature"] or [])}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
        publish_outputs(stage, out_dir, previous)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    if undeclared:
        print(f"INCOMPLETE: {len(undeclared)} undeclared gap(s) written to {Path(out_dir) / 'gaps.csv'}; these tables are a draft, not paper output",
              file=sys.stderr)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="output directory (created; the files of this tool's previous run in it are replaced; any other file is refused)")
    parser.add_argument("--results-root", type=Path, help="results root (default: $MIND_RESULTS_ROOT)")
    parser.add_argument("--tables", help="comma-separated table ids (default: all)")
    parser.add_argument("--allow-gaps", action="store_true", help="write the tables even with undeclared gaps (marked incomplete)")
    parser.add_argument("--require-clean-code", action="store_true", help="refuse a dirty or non-git checkout")
    args = parser.parse_args(argv)
    try:
        manifest = run(args.spec, args.out, root=args.results_root, only=args.tables.split(",") if args.tables else None,
                       allow_gaps=args.allow_gaps, require_clean_code=args.require_clean_code)
    except (PaperTablesError, ledger.LedgerError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(manifest['tables'])} table(s) to {args.out}: complete={manifest['complete']}, gaps={manifest['n_gaps']} "
          f"(undeclared {manifest['n_undeclared_gaps']}); code {manifest['code']['commit']}; ledger {manifest['ledger']['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
