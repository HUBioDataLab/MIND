"""Summarise a layer-wise probe run (CPU only; reads results, never writes the ledger).

    python -m downstream.layerwise_summary --root <outputs root> --out <summary dir> \\
        --model r10:<model id>:short --model r100:<model id>:long --model rand:<model id>.random_init:untrained \\
        --tasks ec,fold --heads linear,mlp --noise-units noise.json [--reference r100=<original outputs root>]

``--root`` holds the probes ``downstream.probe --pooling mean_atoms_d<k>`` wrote for every depth ``k`` of every model
(``<task>/<model id>/<head>_probe.mean_atoms_d<k>/seed<s>/metrics.json``). Each ``--model`` is ``label:model_id:role`` with
role ``short`` / ``long`` (trained for fewer / more epochs), ``untrained`` (random-init control) or ``other``.
The value of a cell is the task's primary metric of the results ledger catalog (``downstream/ledger_catalog.yaml``),
averaged over the probe seeds present; ``--seeds`` names the seeds of a task (default ``0``).

Writes ``results_long.csv`` (model, task, head, depth, metric, probe_seed, value), ``verdicts.csv`` and ``summary.md``
(per-task depth tables, a sanity check against earlier results, the decision rule in plain words and its outcome).
``--noise-units`` is a JSON file ``{"<task>/<head>": {"s_t": <noise unit>, "probe_sd": <probe seed sd>}}``.
Cells that are missing are listed, never filled. Exit code 0 whenever the summary was written.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from downstream import ledger
from downstream.common.registry import results_dir

ROLES = ("short", "long", "untrained", "other")
TRAINED_ROLES = ("short", "long")
GAIN_UNITS_FOR_READOUT = 2.0   # a middle depth must beat the last depth by this many noise units
RANDOM_SHARE_LIMIT = 0.5       # the random-init gain must stay below this share of the weakest trained gain


@dataclass(frozen=True)
class ModelSpec:
    label: str
    model_id: str
    role: str


def parse_model(text: str) -> ModelSpec:
    parts = text.split(":")
    if len(parts) != 3 or not all(parts) or parts[2] not in ROLES:
        raise ValueError(f"--model must be label:model_id:role with role in {ROLES}, got {text!r}")
    return ModelSpec(*parts)


def primary_cell(metrics_path: Path, catalog: dict) -> dict:
    """``{metric, value, direction}`` of the task's primary ledger cell in one probe ``metrics.json``."""
    path = Path(metrics_path)
    metrics = json.loads(path.read_text())
    task = metrics["task"]
    spec = ledger.task_spec(catalog, task)
    kind = metrics.get("kind", spec["kind"])
    rows = []
    for eval_split, subset, block in ledger._eval_blocks(metrics, kind, str(path)):
        values, _, _ = ledger._block_rows(block, kind, f"{path} [{eval_split}/{subset}]")
        rows += [{"eval_split": eval_split, "subset": subset, "metric": m, "value": v} for m, v, _ in values]
    for average in spec.get("derived_averages") or []:
        for metric in average["metrics"]:
            parts = [next((r for r in rows if r["eval_split"] == name and r["subset"] == "all" and r["metric"] == metric),
                          None) for name in average["of"]]
            if all(part is not None and part["value"] is not None for part in parts):
                rows.append({"eval_split": average["eval_split"], "subset": "all", "metric": metric,
                             "value": float(sum(p["value"] for p in parts) / len(parts))})
    primary = spec["primary"]
    hits = [r for r in rows if (r["eval_split"], r["subset"], r["metric"]) ==
            (primary["eval_split"], primary["subset"], primary["metric"])]
    if len(hits) != 1 or hits[0]["value"] is None:
        raise ValueError(f"{path}: primary cell {primary} found {len(hits)} time(s) or undefined")
    return {"metric": primary["metric"], "value": float(hits[0]["value"]),
            "direction": ledger.metric_info(catalog, task, primary["metric"])["direction"]}


def collect(root: Path, models: Sequence[ModelSpec], tasks: Sequence[str], heads: Sequence[str], depths: Sequence[int],
            seeds: Dict[str, List[int]], catalog: dict, *, pooling_prefix: str = "mean_atoms_d"):
    """``(rows, missing)``: one row per existing (model, task, head, depth, probe seed); ``missing`` lists the absent cells."""
    rows, missing = [], []
    for model in models:
        for task in tasks:
            for head in heads:
                for depth in depths:
                    for seed in seeds.get(task, [0]):
                        path = results_dir(task, model.model_id, f"{head}_probe", seed, pooling=f"{pooling_prefix}{depth}",
                                           root=root) / "metrics.json"
                        label = f"{model.label} {task} {head} depth {depth} seed {seed}"
                        if not path.is_file():
                            missing.append(label)
                            continue
                        try:
                            cell = primary_cell(path, catalog)
                        except (ValueError, KeyError, OSError) as exc:
                            missing.append(f"{label} (unreadable: {exc})")
                            continue
                        rows.append({"model": model.label, "model_id": model.model_id, "role": model.role, "task": task,
                                     "head": head, "depth": depth, "metric": cell["metric"], "probe_seed": seed,
                                     "value": cell["value"], "direction": cell["direction"], "metrics_path": str(path)})
    return rows, missing


def cell_means(rows: Sequence[dict]) -> Dict[tuple, dict]:
    """``{(model, task, head, depth): {value (mean over seeds), n, metric, direction}}``."""
    grouped: Dict[tuple, list] = {}
    for row in rows:
        grouped.setdefault((row["model"], row["task"], row["head"], row["depth"]), []).append(row)
    return {key: {"value": sum(r["value"] for r in group) / len(group), "n": len(group), "metric": group[0]["metric"],
                  "direction": group[0]["direction"]} for key, group in grouped.items()}


def _sign(direction: str) -> float:
    return 1.0 if direction == "higher" else -1.0


def decide(cells: Dict[tuple, dict], models: Sequence[ModelSpec], task: str, head: str, last_depth: int,
           s_t: float) -> dict:
    """Decision rule for one task and head (gains = improvement over the last depth, in noise units ``s_t``)."""
    trained = [m for m in models if m.role in TRAINED_ROLES]
    untrained = [m for m in models if m.role == "untrained"]

    def value(model, depth):
        cell = cells.get((model.label, task, head, depth))
        return None if cell is None else cell

    needed = [(m, d) for m in trained + untrained for d in range(last_depth + 1)]
    absent = [f"{m.label} depth {d}" for m, d in needed if value(m, d) is None]
    if not trained or not untrained or absent:
        return {"task": task, "head": head, "verdict": "INCOMPLETE",
                "detail": "needs a trained and an untrained model at every depth; missing: "
                          + (", ".join(absent[:6]) + (" ..." if len(absent) > 6 else "") if absent else
                             "a trained or an untrained model role")}

    def gain(model, depth) -> float:
        a, b = value(model, depth), value(model, last_depth)
        return _sign(a["direction"]) * (a["value"] - b["value"]) / s_t

    middle = range(last_depth)
    best_depth = max(middle, key=lambda d: sum(gain(m, d) for m in trained) / len(trained))
    trained_gain = {m.label: gain(m, best_depth) for m in trained}
    random_gain = {m.label: gain(m, best_depth) for m in untrained}
    weakest = min(trained_gain.values())
    random_max = max(random_gain.values())
    strong = [label for label, g in trained_gain.items() if g >= GAIN_UNITS_FOR_READOUT]
    if len(strong) == len(trained_gain):
        verdict = ("READOUT PROBLEM" if random_max < RANDOM_SHARE_LIMIT * weakest
                   else "NOT SPECIFIC TO TRAINING (the random-init model gains as much)")
    elif strong:
        verdict = "MIXED (only some trained models gain >= 2 noise units)"
    else:
        verdict = "NO READOUT PROBLEM"
    return {"task": task, "head": head, "verdict": verdict, "best_middle_depth": best_depth, "s_t": s_t,
            "trained_gain": trained_gain, "random_gain": random_gain, "detail": ""}


def best_depth(cells: Dict[tuple, dict], model: ModelSpec, task: str, head: str, last_depth: int) -> Optional[tuple]:
    """``(depth, value)`` of the best depth of a model (by the task's direction), or ``None`` without data."""
    found = [(d, cells[(model.label, task, head, d)]) for d in range(last_depth + 1) if (model.label, task, head, d) in cells]
    if not found:
        return None
    sign = _sign(found[0][1]["direction"])
    depth, cell = max(found, key=lambda item: sign * item[1]["value"])
    return depth, cell["value"]


def sanity_checks(root: Path, references: Dict[str, Path], models: Sequence[ModelSpec], tasks: Sequence[str],
                  heads: Sequence[str], seeds: Dict[str, List[int]], rows: Sequence[dict], last_depth: int,
                  noise: dict, catalog: dict) -> List[dict]:
    """Last-depth probe value against the earlier result of the same model, task, head and probe seed.

    The earlier result is the ``mean_atoms`` probe under the reference outputs root (the ledger cell's source file).
    ``ok`` = the gap is within one probe-seed sd of the task and head; a gap beyond it is a WARNING, never an abort."""
    out = []
    by_key = {(r["model"], r["task"], r["head"], r["depth"], r["probe_seed"]): r for r in rows}
    for model in models:
        if model.label not in references:
            continue
        for task in tasks:
            for head in heads:
                for seed in seeds.get(task, [0]):
                    new = by_key.get((model.label, task, head, last_depth, seed))
                    ref_path = results_dir(task, model.model_id, f"{head}_probe", seed, pooling="mean_atoms",
                                           root=references[model.label]) / "metrics.json"
                    entry = {"model": model.label, "task": task, "head": head, "probe_seed": seed, "new": None,
                             "reference": None, "gap": None, "tolerance": noise.get(f"{task}/{head}", {}).get("probe_sd"),
                             "status": "SKIPPED", "reference_path": str(ref_path)}
                    if new is None:
                        entry["status"] = "SKIPPED (no layer-wise value at the last depth)"
                    elif not ref_path.is_file():
                        entry["status"] = "SKIPPED (no earlier result file)"
                    else:
                        reference = primary_cell(ref_path, catalog)["value"]
                        gap = new["value"] - reference
                        entry.update(new=new["value"], reference=reference, gap=gap)
                        tol = entry["tolerance"]
                        if tol is None:
                            entry["status"] = "SKIPPED (no tolerance for this task and head)"
                        else:
                            entry["status"] = ("EXACT" if abs(gap) < 1e-6 else "OK") if abs(gap) <= tol else "WARNING"
                    out.append(entry)
    return out


def _fmt(value, digits=4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def render_markdown(*, rows, missing, cells, models, tasks, heads, last_depth, seeds, noise, verdicts, sanity,
                    pairs) -> str:
    lines = ["# Layer-wise probe summary", "",
             "Depth 0 = input rows of the first ESA block; depth k = state after block k (+ the model's input skip, the same "
             f"read-out as the pretraining heads); depth {last_depth} is the existing embedding. Value = primary ledger metric "
             "of the task, test split, mean over the probe seeds listed per task. Higher is better except RMSE.", ""]
    lines += ["Seeds per task: " + ", ".join(f"{t}={seeds.get(t, [0])}" for t in tasks), ""]
    lines += ["## Decision rule (plain words)", "",
              f"For every task and head the noise unit s_t comes from the probe-sensitivity study (pretraining-seed gap and probe-seed "
              f"spread). A middle depth (0..{last_depth - 1}) \"beats\" the last depth by g noise units: g = (value at that depth - value at "
              f"depth {last_depth}) / s_t, with the sign flipped for RMSE. The middle depth is the one with the best mean gain over the trained models.",
              f"- READOUT PROBLEM: every trained model gains g >= {GAIN_UNITS_FOR_READOUT:g} at that depth, and the random-init model gains "
              f"less than {RANDOM_SHARE_LIMIT:g} x the weakest trained gain (the read-out, not the training, is what is wrong).",
              f"- NOT SPECIFIC TO TRAINING: the trained models gain >= {GAIN_UNITS_FOR_READOUT:g} but the random-init model gains about as much.",
              f"- MIXED: only some of the trained models gain >= {GAIN_UNITS_FOR_READOUT:g}.",
              f"- NO READOUT PROBLEM: depth {last_depth} is best or every middle depth is within {GAIN_UNITS_FOR_READOUT:g} noise units.",
              "- Separately, short vs long training is compared at each model's best depth and at the last depth.", ""]
    lines += ["## Outcome per task and head", "",
              "| task | head | s_t | best middle depth | trained gains (s_t units) | random-init gain | verdict |", "|---|---|---|---|---|---|---|"]
    tally: Dict[str, int] = {}
    for v in verdicts:
        tally[v["verdict"].split(" (")[0]] = tally.get(v["verdict"].split(" (")[0], 0) + 1
        if v["verdict"] == "INCOMPLETE":
            lines.append(f"| {v['task']} | {v['head']} | - | - | - | - | INCOMPLETE: {v['detail']} |")
            continue
        tg = ", ".join(f"{k} {g:+.2f}" for k, g in v["trained_gain"].items())
        rg = ", ".join(f"{k} {g:+.2f}" for k, g in v["random_gain"].items())
        lines.append(f"| {v['task']} | {v['head']} | {v['s_t']:.4f} | {v['best_middle_depth']} | {tg} | {rg} | {v['verdict']} |")
    lines += ["", "Tally: " + ", ".join(f"{k} x{n}" for k, n in sorted(tally.items())), ""]
    lines += ["## Short vs long training", "",
              "| task | head | best depth short (value) | best depth long (value) | long - short at each best depth (s_t) | long - short at last depth (s_t) |",
              "|---|---|---|---|---|---|"]
    for short, long in pairs:
        for task in tasks:
            for head in heads:
                s_t = noise.get(f"{task}/{head}", {}).get("s_t")
                bs, bl = (best_depth(cells, m, task, head, last_depth) for m in (short, long))
                cs, cl = cells.get((short.label, task, head, last_depth)), cells.get((long.label, task, head, last_depth))
                if bs is None or bl is None or s_t is None:
                    lines.append(f"| {task} | {head} | - | - | - | - |")
                    continue
                sign = _sign(cells[(long.label, task, head, bl[0])]["direction"])
                at_best = sign * (bl[1] - bs[1]) / s_t
                at_last = None if cs is None or cl is None else sign * (cl["value"] - cs["value"]) / s_t
                lines.append(f"| {task} | {head} | {bs[0]} ({bs[1]:.4f}) | {bl[0]} ({bl[1]:.4f}) | {at_best:+.2f} | "
                             f"{'-' if at_last is None else f'{at_last:+.2f}'} |")
    lines += [""]
    lines += ["## Sanity check: last depth against the earlier result of the same model, task, head and probe seed", ""]
    if not sanity:
        lines += ["No reference was given.", ""]
    else:
        lines += ["| model | task | head | seed | layer-wise depth " + str(last_depth) + " | earlier | gap | tolerance (1 probe-seed sd) | status |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for s in sanity:
            lines.append(f"| {s['model']} | {s['task']} | {s['head']} | {s['probe_seed']} | {_fmt(s['new'])} | {_fmt(s['reference'])} | "
                         f"{_fmt(s['gap'], 6)} | {_fmt(s['tolerance'])} | {s['status']} |")
        lines += [""]
    lines += ["## Values by depth", ""]
    depth_header = " | ".join(f"d{d}" for d in range(last_depth + 1))
    for task in tasks:
        for head in heads:
            lines += [f"### {task} / {head}", "", f"| model | {depth_header} |", "|---|" + "---|" * (last_depth + 1)]
            for model in models:
                values = [cells.get((model.label, task, head, d)) for d in range(last_depth + 1)]
                lines.append(f"| {model.label} ({model.role}) | " + " | ".join(_fmt(None if c is None else c["value"]) for c in values) + " |")
            lines += [""]
    lines += ["## Missing cells", ""]
    lines += [f"- {m}" for m in missing] if missing else ["None."]
    lines += [""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, required=True, help="outputs root holding the layer-wise probes")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="label:model_id:role (repeat)")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--heads", default="linear,mlp")
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--seeds", action="append", default=[], help="task=0,1,2 (default 0 for a task not listed)")
    parser.add_argument("--noise-units", type=Path, required=True)
    parser.add_argument("--reference", action="append", default=[], help="label=<original outputs root> (sanity check)")
    args = parser.parse_args(argv)
    models = [parse_model(text) for text in args.model]
    if len({m.label for m in models}) != len(models):
        parser.error("model labels must be unique")
    tasks, heads = args.tasks.split(","), args.heads.split(",")
    seeds = {}
    for item in args.seeds:
        task, _, values = item.partition("=")
        seeds[task] = [int(v) for v in values.split(",")]
    references = {}
    for item in args.reference:
        label, _, path = item.partition("=")
        references[label] = Path(path)
    noise = json.loads(args.noise_units.read_text())
    catalog = ledger.load_catalog()
    depths = list(range(args.max_depth + 1))
    rows, missing = collect(args.root, models, tasks, heads, depths, seeds, catalog)
    cells = cell_means(rows)
    verdicts = []
    for task in tasks:
        for head in heads:
            unit = noise.get(f"{task}/{head}", {}).get("s_t")
            if unit is None:
                verdicts.append({"task": task, "head": head, "verdict": "INCOMPLETE", "detail": "no noise unit s_t for this task and head"})
            else:
                verdicts.append(decide(cells, models, task, head, args.max_depth, float(unit)))
    sanity = sanity_checks(args.root, references, models, tasks, heads, seeds, rows, args.max_depth, noise, catalog)
    shorts = [m for m in models if m.role == "short"]
    longs = [m for m in models if m.role == "long"]
    pairs = [(s, l) for s in shorts for l in longs]
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "results_long.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "task", "head", "depth", "metric", "probe_seed", "value"])
        for r in sorted(rows, key=lambda r: (r["task"], r["head"], r["model"], r["depth"], r["probe_seed"])):
            writer.writerow([r["model"], r["task"], r["head"], r["depth"], r["metric"], r["probe_seed"], f"{r['value']:.6f}"])
    with open(args.out / "verdicts.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "head", "verdict", "best_middle_depth", "s_t", "trained_gains", "random_init_gains"])
        for v in verdicts:
            writer.writerow([v["task"], v["head"], v["verdict"], v.get("best_middle_depth", ""), v.get("s_t", ""),
                             json.dumps(v.get("trained_gain", "")), json.dumps(v.get("random_gain", ""))])
    text = render_markdown(rows=rows, missing=missing, cells=cells, models=models, tasks=tasks, heads=heads,
                           last_depth=args.max_depth, seeds=seeds, noise=noise, verdicts=verdicts, sanity=sanity, pairs=pairs)
    (args.out / "summary.md").write_text(text)
    warnings = [s for s in sanity if s["status"] == "WARNING"]
    for s in warnings:
        print(f"WARNING sanity check: {s['model']} {s['task']} {s['head']} seed {s['probe_seed']}: layer-wise depth "
              f"{args.max_depth} {s['new']:.4f} vs earlier {s['reference']:.4f} (gap {s['gap']:+.5f}, tolerance {s['tolerance']})")
    print(f"summary: {len(rows)} cells read, {len(missing)} missing, sanity checks {len(sanity)} "
          f"({sum(s['status'] in ('OK', 'EXACT') for s in sanity)} ok, {len(warnings)} WARNING) -> {args.out}")
    for v in verdicts:
        print(f"VERDICT {v['task']}/{v['head']}: {v['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
