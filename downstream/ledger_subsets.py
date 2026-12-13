"""Rescore stored test predictions on the test targets that do not overlap the pretraining corpus; add them to the ledger.

    python -m downstream.ledger_subsets --task rsr --audit <screen.json> --level 0.8 --models A B C \\
        --output-dir DIR [--query-prefix "test|"] [--control MODEL] [--n-boot 2000] [--rng-seed 0] [--dry-run]

Nothing is re-run: the probe or fine-tune head of every seed stays as it was trained (on the full train split, selected
on the full validation split); only its saved test predictions (``predictions.npz`` next to the ingested
``metrics.json``) are scored again on a subset of the test targets.

Subset. The audit is an exhaustive sequence screen of the task's targets against the RNA pretraining chains of the
models (the JSON of ``downstream.common.sequence_leakage``: ``rows`` with ``query`` and ``splits_by_level``; a heuristic
screen is refused because it can miss hits). Queries whose id starts with the query prefix belong to the task; the target
is the next ``|``-separated field (RSR: the puzzle, ``test|<puzzle>|...``; RNA-ligand: the RNA, ``Robin|<rna>``). A target
is removed when any of its queries has a hit at identity >= ``level`` (coverage as screened) in ANY pretraining split
(train, val or test); the kept targets form the eval split ``test_nonoverlap_ge<100 x level>``. Every test target of the
predictions must have a query in the audit, otherwise nothing is written. A subset equal to the full test set is still
written (flagged ``equals_full_set``), so each split of a task has the same rows.

Rows. One ledger row per (source seed, block, metric), computed by the task's own evaluation function on the kept
samples and flattened by ``downstream.ledger`` exactly like an ingested block. Each row copies the seed's test row (same
model, protocol, settings, processed file) with two changes of origin: ``source_metrics_path`` / ``_sha256`` name the
``predictions.npz`` the numbers come from, and ``rescored_subset`` names the parent ``metrics.json`` and its hash, with the
rule, level, audit path and sha256, kept and removed targets, sample counts and bootstrap design. The report places the
rows in the parent's "Setting" section without changing that section's data fingerprint; a reader that does not know
``rescored_subset`` sees them as a separate setting, never inside a full-set cell. ``recomputed_from`` repeats the
predictions file, and ``context.bootstrap`` holds the per-seed 95 % intervals. Sources are the rows the report shows
(valid status, newest per seed). Before anything is written each parent must still have the hash recorded at ingestion
and its predictions must reproduce every recorded full-test value of the evaluated blocks (``REPRODUCE_TOLERANCE``).
Repeat: a parent whose rows of this eval split are all in the ledger and match the new ones (same audit, subset, bootstrap
design, values) is skipped, the others are appended; a parent with incomplete or different rows refuses the whole run before
the output directory or the ledger is touched.

Bootstrap (percentile 95 % interval; resample indices from ``numpy.random.default_rng(rng_seed)``, drawn afresh for every
(split tag, design, subset) and shared by all models and seeds of that split, so intervals are paired):
- RSR ``decoys``: the candidate structures are resampled with replacement within each kept puzzle (stratified); the
  puzzles themselves are fixed. With one kept puzzle the interval covers decoy sampling only, not target choice.
- RNA-ligand ``pairs``: test pairs resampled with replacement (ignores that pairs share RNAs and ligands; too narrow).
- RNA-ligand ``targets``: whole RNAs resampled with replacement, each with all its test pairs (the cluster bootstrap).
A resample whose metric is undefined (one class, constant predictions) is counted as failed and left out.

Output (``--output-dir``, never overwritten): ``summary.json`` / ``summary.md`` with the seed-mean of each (split tag,
protocol, model) on the full test set and on the subset, the interval of the seed-mean (same resamples for every seed),
and, with ``--control``, the paired interval of model minus control per protocol.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.stats import rankdata

from downstream import ledger, ledger_compare, ledger_report
from downstream.common import metrics as M
from downstream.common.sequence_leakage import SPLITS, level_key

REPRODUCE_TOLERANCE = 1e-6
# rescored_subset fields that only describe the rule (the rule text changed when the corpus record was added)
DESCRIPTIVE_FIELDS = ("rule", "description", "audit_corpus")
DEFAULT_N_BOOT = 2000
# task -> (kind, default query prefix of its targets in the audit)
TASKS = {"rsr": ("ranking_regression", "test|"), "rnalig_robin": ("pair_classification", "Robin|"),
         "rnalig_biosensor": ("pair_classification", "Biosensor|")}
BLOCKS = {"ranking_regression": ("mean_per_puzzle", "global"), "pair_classification": ("all",)}
# row fields that, with the protocol and its settings hash, name the report setting a source sits in
SETTING_FIELDS = ("data_revision", "pooling", "representation", "data_fingerprint")
BOOTSTRAP_METRICS = {"ranking_regression": ("spearman_rho", "pearson_r"), "pair_classification": ("roc_auc", "prc_auc")}
DESIGNS = {"ranking_regression": ("decoys",), "pair_classification": ("pairs", "targets")}
DESIGN_TEXT = {
    "decoys": "candidate structures resampled with replacement within each kept puzzle (stratified); puzzles fixed",
    "pairs": "test pairs resampled with replacement (pairs share RNAs and ligands: too narrow)",
    "targets": "whole RNAs resampled with replacement with all their test pairs (cluster bootstrap)"}


class SubsetError(RuntimeError):
    """The audit, the predictions or the ledger do not allow a rescoring that can be trusted."""


# ---------------------------------------------------------------------------------------------------------
# Audit and subset
# ---------------------------------------------------------------------------------------------------------

def _audit_field(data: dict, summary: dict, key: str, path: Path):
    """``key`` from the top level or the ``summary`` of the screen; a value present in both must agree."""
    if key in data and key in summary and data[key] != summary[key]:
        raise SubsetError(f"{path}: {key!r} is {data[key]!r} at the top level and {summary[key]!r} in 'summary'")
    return data[key] if key in data else summary.get(key)


def load_audit(path: Path) -> dict:
    """Rows, mode, coverage, levels, corpus and sha256 of a sequence-screen JSON; any missing or inconsistent field raises.

    The screen must say what it screened against: an exhaustive mode, a ``min_coverage`` in (0, 1], the levels of every
    row, the number of queries and the pretraining corpus (``plan`` path, ``chains`` and ``chains_by_split`` of
    ``reference_audit`` / ``reference``; the counts must add up, and a hit may name only a split of that corpus).
    """
    path = Path(path)
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise SubsetError(f"{path}: the screen is not a JSON object")
    summary = data.get("summary") or {}
    mode = _audit_field(data, summary, "mode", path)
    if mode != "exhaustive":
        raise SubsetError(f"{path}: screen mode is {mode!r}; only an exhaustive screen can show that a target has no hit")
    coverage = _audit_field(data, summary, "min_coverage", path)
    if isinstance(coverage, bool) or not isinstance(coverage, (int, float)) or not 0 < coverage <= 1:
        raise SubsetError(f"{path}: 'min_coverage' must be a number in (0, 1], got {coverage!r}")
    levels = _audit_field(data, summary, "levels", path)
    if not isinstance(levels, list) or not levels:
        raise SubsetError(f"{path}: 'levels' must be the non-empty list of screened identity levels, got {levels!r}")
    try:
        level_keys = {level_key(float(level)) for level in levels}
    except (TypeError, ValueError) as exc:
        raise SubsetError(f"{path}: 'levels' {levels!r} are not identity levels ({exc})") from exc
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        raise SubsetError(f"{path}: no 'rows' list of screened queries")
    queries_declared = _audit_field(data, summary, "queries", path)
    if queries_declared != len(rows):
        raise SubsetError(f"{path}: the screen declares {queries_declared!r} queries but has {len(rows)} rows")
    corpus = data.get("reference_audit", data.get("reference"))
    if not isinstance(corpus, dict):
        raise SubsetError(f"{path}: no 'reference_audit' / 'reference' record naming the pretraining corpus screened against")
    by_split = corpus.get("chains_by_split")
    if (not isinstance(corpus.get("plan"), str) or not corpus["plan"] or not isinstance(by_split, dict)
            or not by_split or set(by_split) - set(SPLITS)
            or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in by_split.values())
            or isinstance(corpus.get("chains"), bool) or corpus.get("chains") != sum(by_split.values())
            or corpus["chains"] <= 0):
        raise SubsetError(f"{path}: the corpus record needs a 'plan' path and 'chains' equal to the positive sum of "
                          f"'chains_by_split' over {SPLITS}, got {corpus!r}")
    for key, value in (("reference_chains", corpus["chains"]), ("reference_by_split", by_split)):
        if key in summary and summary[key] != value:
            raise SubsetError(f"{path}: summary {key} {summary[key]!r} differs from the corpus record {value!r}")
    present = {name for name, n in by_split.items() if n}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("query"), str) or not isinstance(row.get("splits_by_level"), dict):
            raise SubsetError(f"{path}: every row needs 'query' and 'splits_by_level', got "
                              f"{sorted(row) if isinstance(row, dict) else type(row).__name__}")
        hits = row["splits_by_level"]
        if set(hits) != level_keys:
            raise SubsetError(f"{path}: query {row['query']!r} has levels {sorted(hits)}, the screen declares {sorted(level_keys)}")
        for level, splits in hits.items():
            if not isinstance(splits, list) or set(splits) - present:
                raise SubsetError(f"{path}: query {row['query']!r} level {level}: hit splits {splits!r} are not a list of "
                                  f"splits of the screened corpus {sorted(present)}")
    queries = [row["query"] for row in rows]
    if len(set(queries)) != len(queries):
        raise SubsetError(f"{path}: repeated query ids")
    return {"path": str(path.resolve()), "sha256": ledger.sha256_path(path), "mode": mode, "min_coverage": coverage,
            "levels": sorted(level_keys), "corpus": {"plan": corpus["plan"], "chains": corpus["chains"],
                                                      "chains_by_split": dict(by_split)}, "rows": rows}


def subset_name(level: float) -> str:
    percent = round(level * 100)
    if not 0 < level <= 1 or abs(percent - level * 100) > 1e-9:
        raise SubsetError(f"level {level} must be a whole percentage in (0, 1]")
    return f"test_nonoverlap_ge{percent:02d}"


def overlapping_targets(audit: dict, prefix: str, level: float) -> tuple[set, dict]:
    """``(all targets of the prefix, {removed target: [(query, hit splits)]})``: a hit at any level >= ``level``."""
    key = level_key(level)
    targets, removed = set(), defaultdict(list)
    for row in audit["rows"]:
        if not row["query"].startswith(prefix):
            continue
        target = row["query"][len(prefix):].split("|")[0]
        if not target:
            raise SubsetError(f"audit query {row['query']!r}: no target after the prefix {prefix!r}")
        levels = row["splits_by_level"]
        if key not in levels:
            raise SubsetError(f"audit query {row['query']!r} has no level {key} (has {sorted(levels)})")
        targets.add(target)
        splits = sorted({s for name, hit in levels.items() if float(name) >= level - 1e-12 for s in hit})
        if splits:
            removed[target].append((row["query"], splits))
    if not targets:
        raise SubsetError(f"no audit query starts with {prefix!r}")
    return targets, dict(removed)


def sample_targets(task: str, chains) -> np.ndarray:
    """Target of each test sample: the RSR puzzle (``<puzzle>/<index>``) or the RNA of a pair (``<rna>|<ligand>``)."""
    if TASKS[task][0] == "ranking_regression":
        from downstream.tasks import load_task
        return load_task(task).group_labels(chains)
    out = []
    for chain in chains:
        rna, separator, ligand = str(chain).rpartition("|")
        if not separator or not rna or not ligand:
            raise SubsetError(f"pair id {chain!r} is not '<rna>|<ligand>'")
        out.append(rna)
    return np.asarray(out)


# ---------------------------------------------------------------------------------------------------------
# Metrics of a subset and their bootstrap
# ---------------------------------------------------------------------------------------------------------

def evaluate_blocks(kind: str, labels: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> dict:
    """The blocks the probe writes for the test split, computed by the same functions on the given samples."""
    if kind == "ranking_regression":
        return M.evaluate_ranking_regression(labels.reshape(-1), scores, groups)
    try:
        return {"all": M.evaluate_pair_classification(labels.reshape(-1), scores)}
    except ValueError as exc:
        return {"all": {"undefined": str(exc), "pairs": int(labels.size)}}


def _row_correlations(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson correlation of each row pair of (resamples, n) arrays; NaN where a row is constant."""
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    denominator = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, (x * y).sum(axis=1) / denominator, np.nan)


def ranking_resample_values(targets: np.ndarray, scores: np.ndarray, groups: np.ndarray, draws: dict) -> dict:
    """``{(block, metric): (resamples,) values}``; ``draws`` = {group: (resamples, n_group) sample indices}.

    Spearman is the Pearson correlation of average ranks (``scipy.stats.spearmanr`` with ties); the per-puzzle mean
    is NaN when any puzzle is undefined, like ``metrics.evaluate_ranking_regression``.
    """
    per_group, pooled_t, pooled_s = defaultdict(list), [], []
    for group in sorted(draws):
        idx = draws[group]
        t, s = targets[idx], scores[idx]
        per_group["pearson_r"].append(_row_correlations(t, s))
        per_group["spearman_rho"].append(_row_correlations(rankdata(t, axis=1), rankdata(s, axis=1)))
        pooled_t.append(t)
        pooled_s.append(s)
    t, s = np.concatenate(pooled_t, axis=1), np.concatenate(pooled_s, axis=1)
    return {("mean_per_puzzle", "pearson_r"): np.mean(per_group["pearson_r"], axis=0),
            ("mean_per_puzzle", "spearman_rho"): np.mean(per_group["spearman_rho"], axis=0),
            ("global", "pearson_r"): _row_correlations(t, s),
            ("global", "spearman_rho"): _row_correlations(rankdata(t, axis=1), rankdata(s, axis=1))}


def pair_resample_values(labels: np.ndarray, scores: np.ndarray, counts: np.ndarray) -> dict:
    """``{("all", metric): (resamples,) values}`` from integer resample weights ``counts`` (samples, resamples)."""
    out = {}
    for metric in BOOTSTRAP_METRICS["pair_classification"]:
        function = ledger_compare._MaskedBinaryMetric(metric, labels.reshape(-1, 1).astype(np.float64),
                                                      np.asarray(scores, dtype=np.float64).reshape(-1, 1))
        total, defined = function.partial_sum(counts, 0, 1)
        out[("all", metric)] = np.where(defined > 0, total, np.nan)
    return out


def draw_resamples(kind: str, design: str, targets: np.ndarray, n_boot: int, rng_seed: int):
    """Resample plan of one split and design (a fresh generator, so the plan does not depend on what ran before)."""
    rng = np.random.default_rng(rng_seed)
    if design == "decoys":
        return {group: np.stack([rng.choice(np.flatnonzero(targets == group), size=int((targets == group).sum()))
                                 for _ in range(n_boot)]) for group in sorted(set(targets.tolist()))}
    if design == "pairs":
        return ledger_compare._weights(rng.integers(0, len(targets), (n_boot, len(targets))))
    if design == "targets":
        names = sorted(set(targets.tolist()))
        index = np.searchsorted(names, targets)
        per_target = ledger_compare._weights(rng.integers(0, len(names), (n_boot, len(names))))
        return per_target[index]
    raise SubsetError(f"unknown bootstrap design {design!r} for {kind}")


def resample_values(kind: str, plan, labels: np.ndarray, scores: np.ndarray, targets: np.ndarray) -> dict:
    if kind == "ranking_regression":
        return ranking_resample_values(labels.reshape(-1).astype(np.float64), scores.astype(np.float64), targets, plan)
    return pair_resample_values(labels, scores, plan)


def interval(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return {"ci95_low": None, "ci95_high": None, "n_failed": int(values.size)}
    low, high = np.percentile(finite, [2.5, 97.5])
    return {"ci95_low": float(low), "ci95_high": float(high), "n_failed": int(values.size - finite.size)}


# ---------------------------------------------------------------------------------------------------------
# Sources: the ledger rows the report shows, and their predictions
# ---------------------------------------------------------------------------------------------------------

def setting_key(source: dict) -> tuple:
    """The report setting of a source: protocol, settings hash, data revision, pooling, representation, data fingerprint."""
    return (source["protocol"], source["settings"], *(source["setting"][f] for f in SETTING_FIELDS))


def report_sources(state: dict, task: str, models: list) -> list:
    """One entry per source metrics file of ``models``: the newest valid test rows the task report shows."""
    found = defaultdict(list)
    for section in ledger_report.sections(state, task):
        for row in section["rows"]:
            if row["model_key"] in models and row["eval_split"] == "test" and not row.get("rescored_subset"):
                found[row["source_metrics_path"], row["source_metrics_sha256"]].append(row)
    sources = []
    for (path, sha), rows in sorted(found.items()):
        identity = {(r["model_key"], r["run_seed"], r["protocol_id"], r["split_tag"]) + tuple(r[f] for f in SETTING_FIELDS)
                    for r in rows}
        if len(identity) != 1:
            raise SubsetError(f"{path}: test rows name several model/seed/setting values {sorted(identity, key=str)}")
        model, seed, protocol, tag, *setting = identity.pop()
        sources.append({"path": Path(path), "sha256": sha, "model": model, "seed": seed, "protocol": protocol,
                        "split_tag": tag, "settings": rows[0]["protocol_settings_sha256"],
                        "setting": dict(zip(SETTING_FIELDS, setting)),
                        "row_ids": {(r["subset"], r["metric"]): r["row_id"] for r in rows}})
    seen = {}
    for source in sources:  # one run per seed in a setting: two files would be averaged as two seeds
        key = (source["split_tag"], setting_key(source), source["model"], source["seed"])
        if key in seen:
            raise SubsetError(f"model {source['model']!r} seed {source['seed']} has two valid test sources in one setting "
                              f"(settings hash {source['settings']}, {source['setting']}): {seen[key]} and "
                              f"{source['path']}; mark the older one superseded")
        seen[key] = source["path"]
    missing = sorted(set(models) - {s["model"] for s in sources})
    if missing:
        raise SubsetError(f"no valid {task} test rows for model(s) {missing} in the ledger")
    return sources


def load_predictions(source: dict, task: str) -> dict:
    """Test chains, labels, scores and targets of a source; its metrics file must be the ingested one."""
    path = source["path"]
    if ledger.sha256_path(path) != source["sha256"]:
        raise SubsetError(f"{path} changed since it was ingested (sha256 differs); refusing to rescore it")
    npz = path.with_name("predictions.npz")
    if not npz.is_file():
        raise SubsetError(f"{npz} is missing: the per-sample test predictions of this seed were not saved")
    with np.load(npz) as data:
        for key in ("test_chains", "test_labels", "test_scores"):
            if key not in data:
                raise SubsetError(f"{npz} has no {key!r}")
        # a pair head's metrics ranked the float64 logits; older pair runs saved only the float32 probabilities
        field = "test_logits" if "test_logits" in data else "test_scores"
        scores, chains, labels = data[field], data["test_chains"].astype(str), data["test_labels"]
    if len(chains) != len(scores) or len(chains) != len(labels) or len(set(chains.tolist())) != len(chains):
        raise SubsetError(f"{npz}: chains, labels and scores differ in length or chain ids repeat")
    return {"npz": npz, "npz_sha256": ledger.sha256_path(npz), "chains": chains, "labels": labels,
            "scores": np.asarray(scores).reshape(-1), "targets": sample_targets(task, chains), "score_field": field}


def _same_number(value, recorded) -> bool:
    return (value is None) == (recorded is None) and (value is None or abs(value - recorded) <= REPRODUCE_TOLERANCE)


def check_puzzle_identity(blocks: dict, source: dict) -> None:
    """RSR: the per-puzzle record of the parent ``metrics.json`` must come back from the predictions.

    The scalar blocks do not change when two puzzle labels of ``test_chains`` are exchanged; the puzzle names, their
    sample counts and their own Spearman, Pearson and top-1 values do, so they bind each stored chain id to its puzzle.
    """
    where = f"{source['npz']} against {source['path']}"
    try:
        recorded = json.loads(Path(source["path"]).read_text())["test"]["mean_per_puzzle"]
    except (KeyError, TypeError) as exc:
        raise SubsetError(f"{source['path']}: no test/mean_per_puzzle block to check the puzzles against ({exc!r})")
    computed = blocks["mean_per_puzzle"]
    for key in ("num_samples", "num_puzzles"):
        if computed[key] != recorded.get(key):
            raise SubsetError(f"{where}: {key} is {computed[key]}, the metrics file has {recorded.get(key)}")
    names = recorded.get("puzzles")
    fields = ("per_puzzle_num_samples", "per_puzzle_spearman_rho", "per_puzzle_pearson_r", "per_puzzle_top1_loss")
    if not isinstance(names, list) or any(not isinstance(recorded.get(f), list) or len(recorded[f]) != len(names)
                                          for f in fields):
        raise SubsetError(f"{source['path']}: the per-puzzle lists of test/mean_per_puzzle are missing or malformed")
    if len(set(names)) != len(names) or sorted(names) != sorted(computed["puzzles"]):
        raise SubsetError(f"{where}: puzzles {sorted(computed['puzzles'])} differ from the recorded {sorted(names)}")
    position = {name: i for i, name in enumerate(names)}
    for i, name in enumerate(computed["puzzles"]):
        for field in fields:
            value, expected = computed[field][i], recorded[field][position[name]]
            if field == "per_puzzle_num_samples":
                same = value == expected
            else:
                same = _same_number(value, expected)
            if not same:
                raise SubsetError(f"{where}: puzzle {name} {field[11:]} is {value}, the metrics file has {expected}; "
                                  "the chain ids of the predictions do not belong to the recorded puzzles")


def check_reproduction(blocks: dict, raw_rows: dict, source: dict, kind: str) -> None:
    """Every recorded full-test value of the evaluated blocks must come back from the predictions."""
    for block_name in BLOCKS[kind]:
        values, _, _ = ledger._block_rows(blocks[block_name], kind, f"{source['path']} [test/{block_name}]")
        for metric, value, _ in values:
            row_id = source["row_ids"].get((block_name, metric))
            if row_id is None:
                raise SubsetError(f"{source['path']}: the ledger has no test/{block_name}/{metric} row to reproduce")
            recorded = raw_rows[row_id]["value"]
            if (recorded is None) != (value is None) or (value is not None and abs(value - recorded) > REPRODUCE_TOLERANCE):
                raise SubsetError(f"{source['npz']}: predictions give test/{block_name}/{metric} {value}, the ledger "
                                  f"has {recorded}")
    if kind == "ranking_regression":
        check_puzzle_identity(blocks, source)


# ---------------------------------------------------------------------------------------------------------
# Main computation
# ---------------------------------------------------------------------------------------------------------

def rescore(root: Path, *, task: str, audit_path: Path, level: float, models: list, query_prefix: Optional[str],
            n_boot: int, rng_seed: int, control: Optional[str]) -> dict:
    """Rows to append and the summary; reads only (the caller appends under the ledger lock)."""
    if task not in TASKS:
        raise SubsetError(f"task {task!r} has no target mapping; choose from {sorted(TASKS)}")
    if control is not None and control not in models:
        raise SubsetError(f"--control {control!r} must be one of the rescored models {models}")
    kind, default_prefix = TASKS[task]
    prefix = query_prefix or default_prefix
    name = subset_name(level)
    audit = load_audit(audit_path)
    audited, removed = overlapping_targets(audit, prefix, level)
    state = ledger_report.load_state(root)
    catalog = state["catalog"]
    if ledger.task_spec(catalog, task)["kind"] != kind:
        raise SubsetError(f"task {task!r} has kind {ledger.task_spec(catalog, task)['kind']!r}, expected {kind!r}")
    for record in state["models"]:  # the screen covers RNA pretraining chains: a model without the RNA domain has none
        if record["model_key"] in models and "rna" not in (record.get("domains") or []):
            raise SubsetError(f"model {record['model_key']!r} was pretrained on domains {record.get('domains')}, not RNA: "
                              f"the RNA corpus screen {audit['path']} does not describe its pretraining data")
    raw = {row["row_id"]: row for row in ledger.read_records(root, "measurements")}
    sources = report_sources(state, task, models)
    groups = defaultdict(list)  # split tag -> sources (one test set each)
    for source in sources:
        source.update(load_predictions(source, task))
        groups[source["split_tag"]].append(source)
    rows, summary = [], {"task": task, "eval_split": name, "level": level, "query_prefix": prefix, "audit": {
        k: audit[k] for k in ("path", "sha256", "mode", "min_coverage", "levels", "corpus")}, "removed_targets": {
        t: [{"query": q, "splits": s} for q, s in hits] for t, hits in sorted(removed.items())},
        "n_boot": n_boot, "rng_seed": rng_seed, "designs": {d: DESIGN_TEXT[d] for d in DESIGNS[kind]},
        "control": control, "splits": {}}
    for tag, members in sorted(groups.items(), key=lambda item: str(item[0])):
        reference = members[0]
        canonical = np.sort(reference["chains"])
        for source in members:  # one test set per split: same chains and labels in every source, aligned by id
            position = np.argsort(source["chains"])
            if not np.array_equal(source["chains"][position], canonical):
                raise SubsetError(f"{source['npz']}: test chains differ from {reference['npz']}")
            source["chains"], source["labels"] = source["chains"][position], source["labels"][position]
            source["scores"], source["targets"] = source["scores"][position], source["targets"][position]
            if not np.array_equal(source["labels"], members[0]["labels"]):
                raise SubsetError(f"{source['npz']}: test labels differ from {members[0]['npz']} for the same chains")
        targets = reference["targets"]
        present = sorted(set(targets.tolist()))
        unknown = sorted(set(present) - audited)
        if unknown:
            raise SubsetError(f"split {tag}: test targets {unknown} have no query {prefix}<target> in {audit['path']}; "
                              "the screen does not cover them")
        kept = [t for t in present if t not in removed]
        if not kept:
            raise SubsetError(f"split {tag}: every test target overlaps the pretraining corpus at >= {level}")
        mask = np.isin(targets, kept)
        definition = {
            "name": name, "level": level, "any_pretraining_split": True, "query_prefix": prefix,
            "rule": (f"test targets with no pretraining chain (train, val or test split) at sequence identity >= {level} "
                     f"(coverage >= {audit['min_coverage']}, {audit['mode']} screen of {audit['corpus']['chains']} chains, "
                     f"{audit['corpus']['chains_by_split']})"),
            "audit_path": audit["path"], "audit_sha256": audit["sha256"], "audit_mode": audit["mode"],
            "audit_min_coverage": audit["min_coverage"], "audit_corpus": audit["corpus"], "kept_targets": kept,
            "removed_targets": sorted(set(present) - set(kept)), "n_targets_full": len(present),
            "n_samples_full": int(mask.size), "n_samples_kept": int(mask.sum()), "equals_full_set": bool(mask.all()),
            "bootstrap": {"n_boot": n_boot, "rng_seed": rng_seed, "designs": {d: DESIGN_TEXT[d] for d in DESIGNS[kind]}},
            "description": (f"{name}: test targets without a pretraining chain at sequence identity >= {level} (any "
                            f"pretraining split); kept {len(kept)} of {len(present)} targets "
                            f"({', '.join(kept) if len(kept) <= 8 else str(len(kept)) + ' targets'}), "
                            f"{int(mask.sum())} of {mask.size} samples; stored predictions rescored, heads not retrained")}
        plans = {scope: {d: draw_resamples(kind, d, targets[scope_mask], n_boot, rng_seed) for d in DESIGNS[kind]}
                 for scope, scope_mask in (("subset", mask), ("full", np.ones_like(mask)))}
        entry = {"kept_targets": kept, "removed_targets": definition["removed_targets"],
                 "n_samples_full": definition["n_samples_full"], "n_samples_kept": definition["n_samples_kept"],
                 "equals_full_set": definition["equals_full_set"], "cells": []}
        boot = {}  # (scope, setting key, model, seed) -> {design: {(block, metric): values}}
        for source in members:
            full = evaluate_blocks(kind, source["labels"], source["scores"], source["targets"])
            check_reproduction(full, raw, source, kind)
            part = evaluate_blocks(kind, source["labels"][mask], source["scores"][mask], source["targets"][mask])
            for scope, scope_mask in (("subset", mask), ("full", np.ones_like(mask))):
                boot[scope, setting_key(source), source["model"], source["seed"]] = {
                    d: resample_values(kind, plans[scope][d], source["labels"][scope_mask], source["scores"][scope_mask],
                                       source["targets"][scope_mask]) for d in DESIGNS[kind]}
            stamp = {"npz": str(source["npz"]), "sha": source["npz_sha256"]}
            for block_name in BLOCKS[kind]:
                values, samples, context = ledger._block_rows(part[block_name], kind,
                                                              f"{source['npz']} [{name}/{block_name}]")
                for metric, value, reason in values:
                    row_id = source["row_ids"].get((block_name, metric))
                    if row_id is None:
                        raise SubsetError(f"{source['path']}: no test/{block_name}/{metric} row to copy")
                    template = raw[row_id]
                    intervals = {}
                    if metric in BOOTSTRAP_METRICS[kind]:
                        intervals = {d: {**interval(v[block_name, metric]), "n_boot": n_boot, "rng_seed": rng_seed}
                                     for d, v in boot["subset", setting_key(source), source["model"],
                                                      source["seed"]].items()}
                    row = dict(template)
                    # the numbers come from predictions.npz: it is the row's source file; the ingested metrics.json
                    # (whose test rows were reproduced) is the parent, so the parent's data fingerprint is untouched
                    row.update(source_metrics_path=str(Path(source["npz"]).resolve()),
                               source_metrics_sha256=source["npz_sha256"])
                    row.update(eval_split=name, subset=block_name, metric=metric, value=value, undefined_reason=reason,
                               n_samples=samples, context={**context, **({"bootstrap": intervals} if intervals else {})},
                               is_primary=False,
                               derived_from=f"eval_split test restricted to {name} (stored predictions rescored)",
                               recomputed_from=(f"{stamp['npz']} {source['score_field']} predictions_sha256={stamp['sha']} "
                                                "via downstream.ledger_subsets (probe or fine-tune not re-run)"),
                               rescored_subset={**definition, "parent_metrics_path": str(source["path"]),
                                                "parent_metrics_sha256": source["sha256"]},
                               **ledger.metric_info(catalog, task, metric))
                    for key in ("row_id", "ingest_id", "ingested_utc"):
                        row.pop(key, None)
                    rows.append(row)
        entry["cells"] = summarize(kind, members, boot, mask, control)
        summary["splits"][str(tag)] = entry
    return {"rows": rows, "summary": summary, "sources": [
        {k: str(s[k]) for k in ("path", "sha256", "model", "seed", "protocol", "split_tag", "npz", "npz_sha256")}
        for s in sources]}


def summarize(kind: str, members: list, boot: dict, mask: np.ndarray, control: Optional[str]) -> list:
    """Seed means on the full test set and the subset, the interval of the seed mean, and model minus control.

    A cell is one (setting, model); the setting is the full report setting (``setting_key``), so runs of two data
    revisions or poolings never share a cell. The control of a cell is the control model's cell with the same protocol,
    data revision, pooling, representation and data fingerprint; among several such cells, the one with the same settings
    hash. If none has it, a single control cell of other settings is used and flagged; several are refused.
    """
    cells = []
    for key in sorted({setting_key(s) for s in members}, key=str):
        protocol, settings, *rest = key
        setting = dict(zip(SETTING_FIELDS, rest))
        for model in sorted({s["model"] for s in members}):
            by_seed = {}
            for s in members:
                if s["model"] == model and setting_key(s) == key:
                    if s["seed"] in by_seed:
                        raise SubsetError(f"model {model!r} seed {s['seed']} appears twice in setting {key}")
                    by_seed[s["seed"]] = s
            seeds = sorted(by_seed)
            if not seeds:
                continue
            for block_name in BLOCKS[kind]:
                for metric in BOOTSTRAP_METRICS[kind]:
                    cell = {"protocol": protocol, "settings_sha256": settings, **setting, "model": model, "seeds": seeds,
                            "block": block_name, "metric": metric}
                    for scope, scope_mask in (("full", np.ones_like(mask)), ("subset", mask)):
                        point = [evaluate_blocks(kind, by_seed[k]["labels"][scope_mask], by_seed[k]["scores"][scope_mask],
                                                 by_seed[k]["targets"][scope_mask])[block_name].get(metric) for k in seeds]
                        cell[scope] = {"mean": None if None in point else float(np.mean(point)),
                                       "per_seed": point, "ci": {}}
                        for design in DESIGNS[kind]:
                            stacked = np.mean([boot[scope, key, model, k][design][block_name, metric] for k in seeds],
                                              axis=0)
                            cell[scope]["ci"][design] = interval(stacked)
                    cells.append(cell)
    if control is not None:
        match_fields = ("protocol", *SETTING_FIELDS, "block", "metric")
        for cell in [c for c in cells if c["model"] != control]:
            matches = [c for c in cells if c["model"] == control and
                       tuple(c[f] for f in match_fields) == tuple(cell[f] for f in match_fields)]
            exact = [c for c in matches if c["settings_sha256"] == cell["settings_sha256"]]
            if exact:  # the control cell of the very same probe or fine-tune settings is the one to compare with
                matches = exact
            if len(matches) > 1:
                raise SubsetError(f"control {control!r} has {len(matches)} cells for the setting of {cell['model']!r} "
                                  f"{tuple(cell[f] for f in match_fields)}")
            if not matches:
                continue
            other = matches[0]
            common = sorted(set(cell["seeds"]) & set(other["seeds"]))
            cell["minus_control"] = {"control": control, "control_settings_sha256": other["settings_sha256"],
                                     "same_settings": other["settings_sha256"] == cell["settings_sha256"],
                                     "common_seeds": common}
            for scope in ("full", "subset"):
                mine = [cell[scope]["per_seed"][cell["seeds"].index(k)] for k in common]
                theirs = [other[scope]["per_seed"][other["seeds"].index(k)] for k in common]
                entry = {"diff": None if None in mine + theirs or not common
                         else float(np.mean(mine) - np.mean(theirs)), "ci": {}}
                own_key = tuple(cell[f] for f in ("protocol", "settings_sha256", *SETTING_FIELDS))
                other_key = tuple(other[f] for f in ("protocol", "settings_sha256", *SETTING_FIELDS))
                for design in DESIGNS[kind]:
                    a = np.mean([boot[scope, own_key, cell["model"], k][design][cell["block"], cell["metric"]]
                                 for k in common], axis=0)
                    b = np.mean([boot[scope, other_key, control, k][design][cell["block"], cell["metric"]]
                                 for k in common], axis=0)
                    entry["ci"][design] = interval(a - b)
                cell["minus_control"][scope] = entry
    return cells


def summary_markdown(summary: dict) -> str:
    def fmt(value):
        return "undef" if value is None else f"{value:.3f}"

    def ci(block):
        return ", ".join(f"{d} [{fmt(v['ci95_low'])}, {fmt(v['ci95_high'])}]" + (f" ({v['n_failed']} failed)"
                                                                                  if v["n_failed"] else "")
                         for d, v in block.items())

    lines = [f"# Subset rescoring: {summary['task']} / {summary['eval_split']}", "",
             f"Audit {summary['audit']['path']} (sha256 {summary['audit']['sha256']}, {summary['audit']['mode']}, "
             f"min coverage {summary['audit']['min_coverage']}); level {summary['level']}; query prefix "
             f"`{summary['query_prefix']}`; bootstrap {summary['n_boot']} resamples, rng seed {summary['rng_seed']}: "
             + "; ".join(f"{d}: {t}" for d, t in summary["designs"].items()), "",
             "Removed targets (any hit at the level): " + (", ".join(summary["removed_targets"]) or "none"), ""]
    for tag, entry in summary["splits"].items():
        lines += [f"## split_tag={tag}", "",
                  f"Kept {len(entry['kept_targets'])} targets ({', '.join(entry['kept_targets'])}); removed "
                  f"{', '.join(entry['removed_targets']) or 'none'}; samples {entry['n_samples_kept']} of "
                  f"{entry['n_samples_full']}" + (" (equals the full set)" if entry["equals_full_set"] else ""), "",
                  "| protocol / data / pooling | model | block | metric | seeds | full mean | full CI | subset mean | subset CI | "
                  "subset minus control |", "|---|---|---|---|---|---|---|---|---|---|"]
        for c in entry["cells"]:
            control = c.get("minus_control")
            diff = ("-" if not control else f"{fmt(control['subset']['diff'])} {ci(control['subset']['ci'])}"
                    + ("" if control["same_settings"] else " (control settings differ)"))
            lines.append(f"| {c['protocol']} / {c['data_revision']} / {c['pooling']} | {c['model']} | {c['block']} | {c['metric']} | {len(c['seeds'])} | "
                         f"{fmt(c['full']['mean'])} | {ci(c['full']['ci'])} | {fmt(c['subset']['mean'])} | "
                         f"{ci(c['subset']['ci'])} | {diff} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def _parent_key(row: dict) -> tuple:
    return row["rescored_subset"]["parent_metrics_path"], row["rescored_subset"]["parent_metrics_sha256"]


def plan_append(existing: list, rows: list, name: str) -> tuple[list, list]:
    """``(rows to append, parents already rescored)``; raises if a parent has rows that do not match the new ones.

    A parent whose rows of this eval split are all in the ledger, with the same predictions file, audit, subset,
    bootstrap design and values, is skipped (a repeat is idempotent). A parent with only some of its rows, duplicated
    rows, or rows that differ from the new ones is a conflict: nothing is appended for any parent.
    """
    old, new = defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    for row in existing:
        if row["eval_split"] == name and row.get("rescored_subset"):
            old[_parent_key(row)][row["subset"], row["metric"]].append(row)
    for row in rows:
        new[_parent_key(row)][row["subset"], row["metric"]] = row
    problems, skipped = [], []
    for parent, wanted in new.items():
        if parent not in old:
            continue
        found = old[parent]
        reason = None
        if set(found) != set(wanted):
            reason = (f"incomplete: the ledger has {sorted(set(found))}, a rescoring gives {sorted(set(wanted))}")
        elif any(len(rows_) > 1 for rows_ in found.values()):
            reason = "the ledger has several rows for one (subset, metric)"
        else:
            for key, row in wanted.items():
                (have,) = found[key]
                if ({k: v for k, v in have["rescored_subset"].items() if k not in DESCRIPTIVE_FIELDS}
                        != {k: v for k, v in row["rescored_subset"].items() if k not in DESCRIPTIVE_FIELDS}
                        or have["source_metrics_sha256"] != row["source_metrics_sha256"]
                        or have["model_key"] != row["model_key"] or have["run_seed"] != row["run_seed"]
                        or not _same_number(row["value"], have["value"])):
                    reason = (f"{key} differs (stored value {have['value']}, new {row['value']}, or another audit, "
                              "subset, predictions file or bootstrap design)")
                    break
        if reason:
            problems.append(f"{parent[0]}: {reason}")
        else:
            skipped.append(parent)
    if problems:
        raise SubsetError(f"{len(problems)} source(s) already have {name} rows that do not match this rescoring, "
                          f"e.g. {problems[0]}; nothing is written")
    return [row for row in rows if _parent_key(row) not in skipped], skipped


def append_rows(root: Path, result: dict, *, command: str, catalog: dict) -> Optional[dict]:
    """Append the rows of the parents not yet rescored and one ingest record under the ledger lock.

    The plan is made again under the lock; ``None`` is returned (nothing appended) when every parent is already there.
    """
    name = result["summary"]["eval_split"]
    with ledger._locked(root):
        rows, _ = plan_append(ledger._read_locked(root, "measurements"), result["rows"], name)
        if not rows:
            return None
        ingest_id, stamp = str(uuid.uuid4()), ledger.now_utc()
        for row in rows:
            row.update(row_id=str(uuid.uuid4()), ingest_id=ingest_id, ingested_utc=stamp)
        parents = {_parent_key(row) for row in rows}
        record = {"ingest_id": ingest_id, "started_utc": stamp, "finished_utc": ledger.now_utc(), "command": command,
                  "code_git": ledger._code_git(), "outputs_root": None, "eval_dirs": [],
                  "files_seen": len(parents), "rows_added": len(rows), "models_added": [],
                  "files_skipped_same_sha": 0, "embedding_sets": [], "catalog_sha256": catalog["sha256"],
                  "note": (f"{result['summary']['task']} {name}: stored test predictions rescored on the targets without "
                           f"pretraining overlap (audit sha256 {result['summary']['audit']['sha256']})")}
        ledger._append_locked(root, "measurements", rows)
        ledger._append_locked(root, "ingests", [record])
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-root", type=Path, default=None, help=f"default: ${ledger.ENV_VAR}")
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--audit", type=Path, required=True, help="sequence-screen JSON (exhaustive mode)")
    parser.add_argument("--level", type=float, required=True, help="identity level; a hit at >= level removes a target")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="summary.json / summary.md (new directory)")
    parser.add_argument("--query-prefix", default=None, help="audit query prefix of the task's targets (task default)")
    parser.add_argument("--control", default=None, help="model whose seed mean is subtracted in the summary")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--rng-seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="write the summary only, append nothing")
    args = parser.parse_args(argv)
    if args.n_boot < 1:
        parser.error("--n-boot must be positive")
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} exists; choose a new output directory")
    root = ledger.results_root(args.results_root)
    ledger.verify(root)
    result = rescore(root, task=args.task, audit_path=args.audit, level=args.level, models=list(args.models),
                     query_prefix=args.query_prefix, n_boot=args.n_boot, rng_seed=args.rng_seed, control=args.control)
    command = " ".join(["python", "-m", "downstream.ledger_subsets", *(sys.argv[1:] if argv is None else argv)])
    name = result["summary"]["eval_split"]
    # a conflict with rows already in the ledger is found here, before any output exists
    new_rows, skipped = plan_append(ledger.read_records(root, "measurements"), result["rows"], name)
    result["summary"].update(command=command, code_git=ledger._code_git(), dry_run=args.dry_run,
                             rows=len(result["rows"]), rows_new=len(new_rows), parents_already_rescored=len(skipped),
                             sources=result["sources"])
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "summary.json").write_text(json.dumps(result["summary"], indent=1))
    (args.output_dir / "summary.md").write_text(summary_markdown(result["summary"]))
    counts = (f"{len(result['rows'])} rows from {len(result['sources'])} sources computed, {len(new_rows)} new, "
              f"{len(skipped)} source(s) already in the ledger")
    if args.dry_run:
        print(f"DRY-RUN: {counts}, nothing appended; summary in {args.output_dir}")
        return 0
    record = append_rows(root, result, command=command, catalog=ledger.load_catalog())
    if record is None:
        print(f"nothing to append: {counts}; summary in {args.output_dir}")
        return 0
    print(f"appended {record['rows_added']} rows from {record['files_seen']} sources (ingest {record['ingest_id']}); "
          f"{counts}; summary in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
