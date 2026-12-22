"""Collect downstream ``metrics.json`` files into one table (markdown + json).

    python -m downstream.report --task ec  [--outputs-root DIR]
    python -m downstream.report --task lba [--outputs-root DIR]

Rows are (model_id, protocol.pooling) with mean +- std over seeds. Literature
numbers are appended and labelled; they come from fine-tuned models under
their authors' protocols and are not directly comparable to frozen probes.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from downstream.common.registry import outputs_root

LITERATURE = {
    "ec": [  # test Fmax at 95 % identity (GearNet / SaProt papers)
        ("GearNet-Edge (scratch)", 0.810),
        ("GearNet-Edge Multiview Contrast", 0.874),
        ("ESM-1b", 0.864),
        ("ESM-2 650M", 0.868),
        ("SaProt", 0.882),
    ],
    # GO test Fmax at 95 % identity; numbers transcribed by hand from the SaProt paper table; check them against the paper before citing
    "go_mf": [("ESM-2 650M", 0.670), ("SaProt", 0.682)],
    "go_bp": [("ESM-2 650M", 0.473), ("SaProt", 0.486)],
    "go_cc": [("ESM-2 650M", 0.470), ("SaProt", 0.479)],
    "lba": [  # ATOM3D LBA, 30 % sequence-identity split, test RMSE (lower is better)
        ("ATOM3D 3DCNN", 1.416),
        ("ATOM3D ENN", 1.568),
        ("ATOM3D GNN", 1.601),
        ("ProNet", 1.463),
    ],
    # Thermostability, FLIP Human-cell, test Spearman rho (higher is better). The `unchecked` rows take their value from
    # the table of the SaProt paper and it is not in the SaProt repository README; the label concerns the origin of the
    # number only, not the split or the protocol behind it. The other rows are listed in the README.
    "thermostability": [
        ("ESM-2 650M", 0.680),
        ("ESM-1b", 0.708),  # unchecked
        ("MIF-ST", 0.694),  # unchecked
        ("GearNet", 0.571),  # unchecked
        ("SaProt 650M", 0.724),
        ("ESM-GearNet", 0.651),  # unchecked
        ("SaProt-GearNet", 0.660),  # unchecked
        ("ESM-2 35M", 0.669),
        ("SaProt 35M", 0.692),
    ],
}
# Single-label accuracy tasks: {task: [(model, {test split: accuracy %})]}; GearNet paper Table 2 (transcribed by
# hand; check against the paper before citing), fine-tuned end-to-end, not comparable to frozen probes.
MULTICLASS_LITERATURE = {
    "fold": [
        ("GearNet-Edge-IEConv", {"test_fold": 48.3, "test_superfamily": 70.3, "test_family": 99.5}),
        ("GearNet-Edge Multiview Contrast", {"test_fold": 54.1, "test_superfamily": 80.5, "test_family": 99.9}),
        ("ESM-1b", {"test_fold": 26.8, "test_superfamily": 60.1, "test_family": 97.8}),
    ],
    "reaction": [
        ("GearNet-Edge-IEConv", {"test": 85.3}),
        ("GearNet-Edge Multiview Contrast", {"test": 87.5}),
        ("ESM-1b", {"test": 83.1}),
    ],
}
MULTICLASS_TASKS = tuple(MULTICLASS_LITERATURE)
LITERATURE_NOTE = "literature, fine-tuned, different protocol"
LBA_LITERATURE_NOTE = (
    "ATOM3D LBA 30 % split, test RMSE from the authors' own training protocols; "
    "GET and EPT report the current state of the art on this task. Not comparable "
    "to a frozen-encoder probe."
)
THERMOSTABILITY_LITERATURE_NOTE = (
    "FLIP Human-cell thermostability (melting temperature in degrees Celsius), test Spearman rho of fine-tuned models on "
    "AlphaFold DB structures, from the SaProt paper and repository README; the fine-tuning protocol differs from a "
    "frozen-encoder probe. The paper uses the FLIP Human-cell split restricted to proteins with a structure (5,056 / 639 / "
    "1,336 proteins as train / valid / test, per the paper's appendix; not re-checked here); the later Hugging Face "
    "dataset release of SaProt is a separate set of 6,722 proteins re-split 5,310 / 706 / 706 at 70 % structure "
    "similarity. Which of the two sets produced a README row is not established here. MIND scores the FLIP split "
    "(5,149 / 643 / 1,366 rows before structure filtering), so the rows are not directly comparable.")
# task -> (column of the literature value in the regression table, key of it in results.json, note under the table)
REGRESSION_LITERATURE = {"lba": ("test RMSE", "test_rmse", LBA_LITERATURE_NOTE),
                         "thermostability": ("Spearman rho", "test_spearman_rho", THERMOSTABILITY_LITERATURE_NOTE)}
REGRESSION_TASKS = tuple(REGRESSION_LITERATURE)
# task -> protocol sentence under the table, where the headline metric and the selection metric differ
REGRESSION_PROTOCOL_NOTES = {
    "thermostability": (
        "Protocol: the headline is the test Spearman rho, but the epoch of every head and fine-tune is chosen by the "
        "validation RMSE (degrees Celsius; the target is fitted standardized with the train mean and std), not by "
        "Spearman rho. LBA, whose headline is its RMSE, is fitted on raw pK without standardisation."),
}
# ATOM3D RSR, test split, Table 8 of arXiv 2012.04035v4 (transcribed by hand from the PDF; check before citing):
# (model, Spearman mean per puzzle, Spearman global, Pearson mean per puzzle, Pearson global). 3DCNN and GNN are trained
# from scratch on RSR; Rosetta is a scoring function. Top-1 loss is not reported by ATOM3D.
RANKING_LITERATURE = {
    "rsr": [("ATOM3D 3DCNN", 0.264, 0.372, 0.286, 0.360), ("ATOM3D GNN", 0.234, 0.512, 0.275, 0.519),
            ("Rosetta scoring function", 0.173, 0.304, 0.129, 0.161)],
}
RANKING_TASKS = tuple(RANKING_LITERATURE)
RANKING_NOTE = (
    "ATOM3D RSR (FARFAR2-Puzzles, 1000 models per puzzle, temporal split by puzzle), target = RMSD to the native "
    "structure. mean = average of the per-puzzle correlations, global = all test models pooled; higher is better. "
    "top-1 loss (Angstrom, lower is better) is the true RMSD of the model ranked first minus the best true RMSD of its "
    "puzzle, averaged over puzzles; ATOM3D does not report it. Literature rows are end-to-end models trained from "
    "scratch on RSR (and an unlearned scoring function), not frozen probes, so they are not directly comparable.")
MASKED_KINDS = ("multilabel_masked", "multitarget_regression")
MOLNET_NOTE = (
    "MoleculeNet (Uni-Mol LMDB scaffold split, first conformer, H dropped). Frozen-encoder probes; no literature rows: "
    "Uni-Mol's published numbers are fully fine-tuned, conformer-averaged and 3-seed, so they are not comparable and "
    "are not entered here. Classification: mean over targets, per-target masking of missing labels; targets with a "
    "single class in the split are skipped and counted. Regression: errors in original units, averaged over targets. "
    "Subset rows (flat conformers, rare elements, ...) are reported in addition to, never instead of, the full test set."
)
NPASS_NOTE = (
    "NPASS (NaFM benchmark; random 80/10/10 split of the NaFM reference code, redrawn for every seed, and the model "
    "initialization uses the same seed, so the spread over seeds includes the split-to-split variance; RDKit "
    "ETKDGv3 + MMFF94 conformer, H dropped). The reference paper's Table 2 reports RMSE mean +- std over three runs "
    "of fine-tuned models, with an unstated seed list and an activity unit that is not documented; its numbers are "
    "not entered here and are not strictly comparable. Errors in the units of the "
    "activity_value column, which the data release does not define. Subset rows (embedding-failed molecules with flat "
    "2-D coordinates, rare elements, ...) are reported in addition to, never instead of, the full test set."
)
# Fold has three test sets; GearNet's table adds an "Avg." column over them.
FOLD_TEST_SPLITS = ("test_fold", "test_superfamily", "test_family")


def _stat(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"mean": float(np.mean(values)), "std": float(np.std(values)), "n": len(values)}


PAIR_NOTE = (
    "RNA-ligand binding (GerNA-Bind release; one 0/1 label per (RNA, ligand) pair; the four shipped splits are separate "
    "rows, tagged in the protocol). Frozen-encoder probes on [r, l, r*l]. Test ROC-AUC and PRC-AUC are pooled over all pairs "
    "(higher is better); PRC-AUC depends on the class balance, which differs between splits. Read every value against the "
    "prior baselines in the same row: the train positive rate of the pair's RNA and of its ligand (no structure, no model; an "
    "entity absent from train gets the global rate, `unseen` counts those test pairs) and the probe head on the ligand vector "
    "or the RNA vector alone. A model that does not clear them shows no pair-specific signal. No confidence interval: pairs "
    "share RNAs and ligands, so a pair bootstrap is invalid; the spread is over probe seeds only.")
PAIR_BASELINES = (("baseline_rna_rate", "RNA rate"), ("baseline_ligand_rate", "ligand rate"),
                  ("baseline_ligand_only", "ligand-only head"), ("baseline_rna_only", "RNA-only head"))


def _pair_row(model_id: str, protocol: str, runs: list) -> dict:
    """Row of a pair-classification probe over its seeds: pooled ROC-AUC / PRC-AUC and the prior baselines of the test split."""
    row = {"kind": "pair_classification", "model_id": model_id, "protocol": protocol,
           "seeds": sorted(run["seed"] for run in runs), "split_tag": sorted({run.get("split_tag") for run in runs}),
           "val_roc_auc": _stat([run["val"]["roc_auc"] for run in runs]),
           "test_roc_auc": _stat([run["test"]["all"]["roc_auc"] for run in runs]),
           "test_prc_auc": _stat([run["test"]["all"]["prc_auc"] for run in runs]),
           "test_pairs": sorted({run["test"]["all"]["pairs"] for run in runs}),
           "test_positives": sorted({run["test"]["all"]["positives"] for run in runs}), "baselines": {}}
    for name, _ in PAIR_BASELINES:
        blocks = [run["test"].get("subsets", {}).get(name) for run in runs]
        if any(block is None for block in blocks):
            raise ValueError(f"{model_id}/{protocol}: a run lacks the prior baseline {name!r}; rerun the probe with the "
                             "current code (the baselines are part of every pair-classification result)")
        row["baselines"][name] = {
            "roc_auc": _stat([block.get("roc_auc") for block in blocks]),
            "prc_auc": _stat([block.get("prc_auc") for block in blocks]),
            "unseen_pairs": sorted({block["unseen_pairs"] for block in blocks if "unseen_pairs" in block}),
            "undefined": sorted({block["undefined"] for block in blocks if "undefined" in block})}
    return row


def pair_markdown(rows: list) -> str:
    header = (["model_id", "protocol", "val ROC-AUC", "test ROC-AUC", "test PRC-AUC", "test pairs / positives"]
              + [f"{label} ROC-AUC (unseen pairs)" for _, label in PAIR_BASELINES])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = [row["model_id"], row["protocol"], _fmt(row["val_roc_auc"]), _fmt(row["test_roc_auc"]),
                 _fmt(row["test_prc_auc"]), f"{'/'.join(map(str, row['test_pairs']))} / {'/'.join(map(str, row['test_positives']))}"]
        for name, _ in PAIR_BASELINES:
            entry = row["baselines"][name]
            text = _fmt(entry["roc_auc"]) if entry["roc_auc"] is not None else "undefined: " + "; ".join(entry["undefined"])
            unseen = f" (unseen {'/'.join(map(str, entry['unseen_pairs']))})" if entry["unseen_pairs"] else ""
            cells.append(text + unseen)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\n" + PAIR_NOTE + "\n"


class ProbeOverrideResult(ValueError):
    """A collected result was produced with probe overrides (a sweep setting), not with the default protocol."""


def collect(task: str, root=None) -> list:
    base = outputs_root(root) / "downstream" / task
    groups = defaultdict(list)
    overridden = []
    for path in sorted(base.glob("*/*/seed*/metrics.json")):
        config_path = path.with_name("config.json")
        if config_path.is_file() and "probe_overrides" in json.loads(config_path.read_text()):
            overridden.append(config_path)
        metrics = json.loads(path.read_text())
        groups[(path.parents[2].name, path.parents[1].name)].append(metrics)
    if overridden:
        # the protocol id (mlp_probe) does not name the overrides, so such a result would read as a default-protocol
        # row; the ledger refuses the same files (downstream.ledger), and no standard table is written from them
        shown = ", ".join(str(path) for path in overridden[:3]) + (" ..." if len(overridden) > 3 else "")
        raise ProbeOverrideResult(
            f"{len(overridden)} result(s) under {base} were produced with overrides of the task.yaml probe settings "
            f"(a sweep result; {shown}): the standard report holds the default protocol only, so none is written; "
            "report a sweep from its own root with the sweep tool (SELECTION.md), or point --outputs-root at default "
            "results only")
    rows = []
    for (model_id, protocol), runs in sorted(groups.items()):
        if all(run.get("kind") in MASKED_KINDS for run in runs):
            rows.append(_masked_row(model_id, protocol, runs))
            continue
        if all(run.get("kind") == "pair_classification" for run in runs):
            rows.append(_pair_row(model_id, protocol, runs))
            continue
        if any(run.get("kind") == "pair_classification" for run in runs):
            raise ValueError(f"{model_id}/{protocol}: runs of different kinds under one protocol")
        if all(run.get("kind") == "multiclass" for run in runs):
            test_splits = sorted({k for run in runs for k in run["test"]})
            row = {
                "model_id": model_id, "protocol": protocol, "seeds": sorted(run["seed"] for run in runs),
                "val_accuracy": _stat([run["val"]["accuracy"] for run in runs]),
                **{f"test_accuracy_{name}": _stat([run["test"][name]["accuracy"] for run in runs]) for name in test_splits},
                **{f"test_balanced_accuracy_{name}": _stat([run["test"][name].get("balanced_accuracy") for run in runs])
                   for name in test_splits},
            }
            if task == "fold":
                row.update(_fold_average_stats(model_id, protocol, runs))
            rows.append(row)
            continue
        if all(run.get("kind") == "ranking_regression" for run in runs):
            rows.append(_ranking_row(model_id, protocol, runs))
            continue
        if all(run.get("kind") == "regression" for run in runs):
            undefined = defaultdict(int)
            for run in runs:
                reason = run["test"]["all"].get("correlation_undefined_reason")
                if reason is not None:
                    undefined[reason] += 1
            rows.append({
                "model_id": model_id, "protocol": protocol,
                "seeds": sorted(run["seed"] for run in runs),
                "val_rmse": _stat([run["val"]["rmse"] for run in runs]),
                "test_rmse": _stat([run["test"]["all"]["rmse"] for run in runs]),
                "test_pearson_r": _stat([run["test"]["all"]["pearson_r"] for run in runs]),
                "test_spearman_rho": _stat([run["test"]["all"]["spearman_rho"] for run in runs]),
                "test_mae": _stat([run["test"]["all"]["mae"] for run in runs]),
                "test_correlation_undefined": dict(undefined),
            })
            continue
        cutoffs = sorted({k for run in runs for k in run["test"] if k.startswith("cutoff_")},
                         key=lambda k: int(k.split("_")[1]))
        rows.append({
            "model_id": model_id, "protocol": protocol, "seeds": sorted(run["seed"] for run in runs),
            "val_fmax": _stat([run["val"]["fmax"] for run in runs]),
            "test_fmax": _stat([run["test"]["all"]["fmax"] for run in runs]),
            "test_pair_aupr": _stat([run["test"]["all"]["pair_aupr"] for run in runs]),
            "test_top1_accuracy": _stat([run["test"]["all"]["top1_accuracy"] for run in runs]),
            **{f"test_fmax_{c}": _stat([(run["test"].get(c) or {}).get("fmax") for run in runs]) for c in cutoffs},
            "test_macro_aupr": _stat([run["test"]["all"].get("macro_aupr") for run in runs]),
            "test_macro_aupr_num_terms_skipped": _stat(
                [run["test"]["all"].get("macro_aupr_num_terms_skipped") for run in runs]),
        })
    return rows


def _masked_row(model_id: str, protocol: str, runs: list) -> dict:
    """Row of a MoleculeNet probe (``multilabel_masked`` or ``multitarget_regression``) over its seeds."""
    kinds = {run["kind"] for run in runs}
    if len(kinds) != 1:
        raise ValueError(f"{model_id}/{protocol}: runs mix the kinds {sorted(kinds)}")
    kind = kinds.pop()
    fields = ("roc_auc", "prc_auc") if kind == "multilabel_masked" else ("rmse", "mae")
    row = {"model_id": model_id, "protocol": protocol, "kind": kind, "seeds": sorted(run["seed"] for run in runs),
           **{f"val_{f}": _stat([run["val"][f] for run in runs]) for f in fields},
           **{f"test_{f}": _stat([run["test"]["all"][f] for run in runs]) for f in fields}}
    if kind == "multilabel_masked":
        row["test_num_tasks_evaluated"] = _stat([run["test"]["all"]["num_tasks_evaluated"] for run in runs])
        row["test_num_tasks_skipped"] = _stat([run["test"]["all"]["num_tasks_skipped"] for run in runs])
    names = sorted({name for run in runs for name in run["test"].get("subsets", {})})
    row["test_subsets"] = {}
    for name in names:
        entries = [run["test"]["subsets"][name] for run in runs if name in run["test"]["subsets"]]
        row["test_subsets"][name] = {
            "molecules": entries[0]["molecules"],
            "undefined_seeds": sum("undefined" in entry for entry in entries),
            **{f: _stat([entry.get(f) for entry in entries]) for f in fields},
        }
    return row


def _ranking_row(model_id: str, protocol: str, runs: list) -> dict:
    """Row of an RSR probe or fine-tune over its seeds: the two correlation blocks of val and test."""
    row = {"model_id": model_id, "protocol": protocol, "kind": "ranking_regression",
           "seeds": sorted(run["seed"] for run in runs), "test_correlation_undefined": defaultdict(int)}
    for split in ("val", "test"):
        for block in ("mean_per_puzzle", "global"):
            for metric in ("spearman_rho", "pearson_r"):
                row[f"{split}_{block}_{metric}"] = _stat([run[split][block][metric] for run in runs])
    row["test_mean_per_puzzle_top1_loss"] = _stat([run["test"]["mean_per_puzzle"]["top1_loss"] for run in runs])
    row["test_global_rmse"] = _stat([run["test"]["global"]["rmse"] for run in runs])
    for run in runs:
        for block in ("mean_per_puzzle", "global"):
            reason = run["test"][block].get("correlation_undefined_reason")
            if reason is not None:
                row["test_correlation_undefined"][f"{block}: {reason}"] += 1
    row["test_correlation_undefined"] = dict(row["test_correlation_undefined"])
    return row


def ranking_markdown(task: str, rows: list) -> str:
    header = ["model_id", "protocol", "val Spearman (mean)", "test Spearman (mean)", "test Spearman (global)",
              "test Pearson (mean)", "test Pearson (global)", "test top-1 loss", "test RMSE (global)"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join([
            row["model_id"], row["protocol"], _fmt(row["val_mean_per_puzzle_spearman_rho"]),
            _fmt(row["test_mean_per_puzzle_spearman_rho"]), _fmt(row["test_global_spearman_rho"]),
            _fmt(row["test_mean_per_puzzle_pearson_r"]), _fmt(row["test_global_pearson_r"]),
            _fmt(row["test_mean_per_puzzle_top1_loss"]), _fmt(row["test_global_rmse"])]) + " |")
    for name, mean_s, global_s, mean_p, global_p in RANKING_LITERATURE.get(task, []):
        lines.append("| " + " | ".join([name, "literature", "-", f"{mean_s:.3f}", f"{global_s:.3f}", f"{mean_p:.3f}",
                                        f"{global_p:.3f}", "-", "-"]) + " |")
    notes = []
    for row in rows:
        for reason, count in sorted(row["test_correlation_undefined"].items()):
            notes.append(f"Correlation undefined ({reason}) in {count} of {len(row['seeds'])} seeds for "
                         f"{row['model_id']} / {row['protocol']}.")
    return "\n".join(lines) + "\n\n" + RANKING_NOTE + "\n" + "".join(f"\n{note}\n" for note in notes)


def masked_markdown(rows: list, task: str = "") -> str:
    classification = rows[0]["kind"] == "multilabel_masked"
    header = (["model_id", "protocol", "val ROC-AUC", "test ROC-AUC", "test PRC-AUC", "tasks evaluated", "tasks skipped"]
              if classification else ["model_id", "protocol", "val RMSE", "val MAE", "test RMSE", "test MAE"])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = ([row["model_id"], row["protocol"], _fmt(row["val_roc_auc"]), _fmt(row["test_roc_auc"]),
                  _fmt(row["test_prc_auc"]), _fmt(row["test_num_tasks_evaluated"]), _fmt(row["test_num_tasks_skipped"])]
                 if classification else
                 [row["model_id"], row["protocol"], _fmt(row["val_rmse"]), _fmt(row["val_mae"]),
                  _fmt(row["test_rmse"]), _fmt(row["test_mae"])])
        lines.append("| " + " | ".join(cells) + " |")
    subset_lines = []
    for row in rows:
        for name, entry in sorted(row["test_subsets"].items()):
            values = ", ".join(f"{f} {_fmt(entry[f])}" for f in (("roc_auc", "prc_auc") if classification else ("rmse", "mae")))
            subset_lines.append(f"- {row['model_id']} / {row['protocol']} / {name} ({entry['molecules']} test molecules): "
                                f"{values}; undefined in {entry['undefined_seeds']} of {len(row['seeds'])} seeds")
    note = NPASS_NOTE if task.startswith("npass_") else MOLNET_NOTE
    return "\n".join(lines) + "\n\n" + note + "\n" + ("\nFlagged test subsets:\n" + "\n".join(subset_lines) + "\n"
                                                           if subset_lines else "")


def _fold_average_stats(model_id: str, protocol: str, runs: list) -> dict:
    """Per-seed mean over the three Fold test sets (GearNet's Avg. column); old runs without balanced accuracy give None."""
    accuracy_means, balanced_means = [], []
    for run in runs:
        missing = [name for name in FOLD_TEST_SPLITS if name not in run["test"]]
        if missing:
            raise ValueError(f"{model_id}/{protocol} seed {run['seed']}: Fold run lacks test splits {missing}; "
                             "the Avg. over the three test sets is undefined")
        accuracy_means.append(float(np.mean([run["test"][n]["accuracy"] for n in FOLD_TEST_SPLITS])))
        balanced = [run["test"][n].get("balanced_accuracy") for n in FOLD_TEST_SPLITS]
        balanced_means.append(None if any(b is None for b in balanced) else float(np.mean(balanced)))
    return {"test_accuracy_avg": _stat(accuracy_means), "test_balanced_accuracy_avg": _stat(balanced_means)}


def _fmt(stat):
    return "-" if stat is None else f"{stat['mean']:.3f} ± {stat['std']:.3f} (n={stat['n']})"


def regression_markdown(task: str, rows: list) -> str:
    header = ["model_id", "protocol", "val RMSE", "test RMSE", "Pearson r", "Spearman rho", "test MAE"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join([
            row["model_id"], row["protocol"], _fmt(row.get("val_rmse")), _fmt(row.get("test_rmse")),
            _fmt(row.get("test_pearson_r")), _fmt(row.get("test_spearman_rho")), _fmt(row.get("test_mae")),
        ]) + " |")
    column, _, task_note = REGRESSION_LITERATURE[task]
    for name, value in LITERATURE.get(task, []):
        cells = ["-"] * 5
        cells[header.index(column) - 2] = f"{value:.3f}"
        lines.append("| " + " | ".join([name, "literature", *cells]) + " |")
    notes = []
    for row in rows:
        for reason, count in sorted(row.get("test_correlation_undefined", {}).items()):
            notes.append(f"Correlation undefined ({reason}) in {count} of {len(row['seeds'])} seeds for "
                         f"{row['model_id']} / {row['protocol']}; RMSE and MAE are still reported.")
    protocol = REGRESSION_PROTOCOL_NOTES.get(task)
    return ("\n".join(lines) + "\n\n" + task_note + "\n" + (f"\n{protocol}\n" if protocol else "")
            + "".join(f"\n{note}\n" for note in notes))


def multiclass_markdown(task: str, rows: list) -> str:
    splits = sorted({k[len("test_accuracy_"):] for row in rows for k in row
                     if k.startswith("test_accuracy_") and k != "test_accuracy_avg"})
    literature = MULTICLASS_LITERATURE.get(task, [])
    splits = sorted(set(splits) | {k for _, values in literature for k in values})
    with_average = task == "fold"
    header = (["model_id", "protocol", "val accuracy"] + [f"test accuracy {name}" for name in splits]
              + [f"test balanced accuracy {name}" for name in splits])
    if with_average:
        header += ["test accuracy avg", "test balanced accuracy avg"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = ([row["model_id"], row["protocol"], _fmt(row.get("val_accuracy"))]
                 + [_fmt(row.get(f"test_accuracy_{name}")) for name in splits]
                 + [_fmt(row.get(f"test_balanced_accuracy_{name}")) for name in splits])
        if with_average:
            cells += [_fmt(row.get("test_accuracy_avg")), _fmt(row.get("test_balanced_accuracy_avg"))]
        lines.append("| " + " | ".join(cells) + " |")
    for name, values in literature:
        cells = ([name, LITERATURE_NOTE, "-"] + [(f"{values[s]:.1f} %" if s in values else "-") for s in splits]
                 + ["-"] * len(splits))
        if with_average:
            cells += [f"{np.mean(list(values.values())):.1f} %" if set(values) == set(FOLD_TEST_SPLITS) else "-", "-"]
        lines.append("| " + " | ".join(cells) + " |")
    notes = ("Accuracies of probes are fractions (0-1); literature rows are percent. Accuracy is the share of correctly "
             "classified proteins; balanced accuracy is the mean per-class recall over the classes present in that test "
             "split.")
    if with_average:
        notes += (" Avg. is the plain mean of the three test-set values per seed (the literature Avg. is derived the same "
                  "way). GearNet's 'mean accuracy' is not shown to be either the plain or the balanced accuracy, so both "
                  "are reported.")
    return "\n".join(lines) + "\n\n" + notes + "\n"


def to_markdown(task: str, rows: list) -> str:
    if rows and rows[0].get("kind") in MASKED_KINDS:
        return masked_markdown(rows, task)
    if rows and rows[0].get("kind") == "pair_classification":
        return pair_markdown(rows)
    if task in RANKING_TASKS:
        return ranking_markdown(task, rows)
    if task in REGRESSION_TASKS:
        return regression_markdown(task, rows)
    if task in MULTICLASS_TASKS:
        return multiclass_markdown(task, rows)
    columns = sorted({k for row in rows for k in row if k.startswith("test_fmax_cutoff")},
                     key=lambda k: int(k.rsplit("_", 1)[1]))
    header = ["model_id", "protocol", "val Fmax", "test Fmax", "pair AUPR", "top-1 acc"] + [
        f"Fmax <{c.rsplit('_', 1)[1]}%" for c in columns] + ["macro AUPR", "macro AUPR skipped terms"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = [row["model_id"], row["protocol"], _fmt(row["val_fmax"]), _fmt(row["test_fmax"]),
                 _fmt(row["test_pair_aupr"]), _fmt(row["test_top1_accuracy"])] + [_fmt(row.get(c)) for c in columns] + [
                     _fmt(row.get("test_macro_aupr")), _fmt(row.get("test_macro_aupr_num_terms_skipped"))]
        lines.append("| " + " | ".join(cells) + " |")
    for name, value in LITERATURE.get(task, []):
        lines.append("| " + " | ".join([name, LITERATURE_NOTE, "-", f"{value:.3f}"] + ["-"] * (len(header) - 4)) + " |")
    return ("\n".join(lines) + "\n\npair AUPR: one curve over all (protein, term) pairs (GearNet). macro AUPR: one curve per "
            "term, averaged over terms (DeepFRI); terms without a true protein are skipped and counted.\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--outputs-root", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        rows = collect(args.task, args.outputs_root)
    except ProbeOverrideResult as exc:
        raise SystemExit(f"no report written: {exc}")
    if not rows:
        raise SystemExit(f"no metrics.json under {outputs_root(args.outputs_root) / 'downstream' / args.task}")
    base = outputs_root(args.outputs_root) / "downstream" / args.task
    markdown = to_markdown(args.task, rows)
    (base / "results.md").write_text(markdown)
    (base / "results.json").write_text(json.dumps({
        "rows": rows,
        "literature": [
            {"model": n, (REGRESSION_LITERATURE[args.task][1] if args.task in REGRESSION_TASKS else "test_fmax"): v,
             "note": REGRESSION_LITERATURE[args.task][2] if args.task in REGRESSION_TASKS else LITERATURE_NOTE}
            for n, v in LITERATURE.get(args.task, [])
        ] + [{"model": n, "test_accuracy_percent": v, "note": LITERATURE_NOTE}
             for n, v in MULTICLASS_LITERATURE.get(args.task, [])]
        + [{"model": n, "test_spearman_mean_per_puzzle": a, "test_spearman_global": b, "test_pearson_mean_per_puzzle": c,
            "test_pearson_global": d, "note": RANKING_NOTE} for n, a, b, c, d in RANKING_LITERATURE.get(args.task, [])],
    }, indent=1))
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
