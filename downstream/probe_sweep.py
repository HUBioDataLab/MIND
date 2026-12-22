"""Pooling and probe-hyperparameter sweeps on cached embeddings (CPU only; results never reach the shared outputs).

    python -m downstream.probe_sweep --model-id <snapshot> --embeddings-root <outputs root with the embeddings> \\
        --outputs-root <new sweep directory> [--experiment pooling|sweep|both] [--tasks ec,go_mf,fold,lba,mn_esol] \\
        [--seeds 0] [--jobs 1] [--plan]

Two experiments, each a set of ``downstream.probe`` runs (one setting = one probe run per task and seed):

``pooling``  every pooling the task caches (``mean_atoms``, ``ca``, ``mean_residues`` and the task's own default) for
             the heads of ``--pooling-heads`` (default linear, mlp), task.yaml probe settings otherwise.
``sweep``    the mlp head (``--sweep-heads``) at the task's default pooling: the task.yaml baseline, then one factor at a
             time (hidden width 32 and ``in_dim``, dropout 0 and 0.5, lr 3e-4 and 3e-3, weight decay 1e-2) and two head
             variants (``peer``: hidden = input width, no dropout; ``hf_tanh``: Dropout-Linear(in,in)-Tanh-Dropout-
             Linear with dropout 0.1). A linear head only takes the lr / weight-decay settings.

Embeddings are read from ``--embeddings-root`` (read-only) and every setting writes its own outputs root
``<outputs-root>/<experiment>/<setting id>/``; the sweep directory must not be the embeddings root, the default outputs
root or a directory that already holds ``downstream/`` or ``models/``. Nothing here touches the results ledger, and
``downstream.ledger`` refuses probe results that carry overrides.

Selection uses the validation metric only (the probe's own: Fmax, accuracy, ROC-AUC higher, RMSE / MAE lower), per task and
head, as the mean over the seeds; ``SELECTION.md`` reports the test metrics of the selected setting only. A group with a
missing setting is reported as incomplete and nothing is selected in it. Jobs run ``--jobs`` at a time, a setting whose
``metrics.json`` exist for every seed is skipped.

``--plan`` prints the exact job list and writes nothing; ``--report-only`` rewrites ``SELECTION.md`` from the results on disk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from downstream.common import registry, split_replicates
from downstream.probe import PROBE_OVERRIDES, check_override_roots
from downstream.run_all import Job, Runner, Unit, _stamp, _thread_env
from downstream.tasks import TASKS, load_task
from downstream.tasks.multiclass import split_roles

EXPERIMENTS = ("pooling", "sweep")
DEFAULT_TASKS = "ec,go_mf,fold,lba,mn_esol"
POOLINGS = ("mean_atoms", "ca", "mean_residues")  # compared by the pooling experiment (plus the task's own default)
OVERRIDE_FLAGS = {"lr": "--lr", "weight_decay": "--weight-decay", "mlp_hidden": "--mlp-hidden",
                  "mlp_dropout": "--mlp-dropout", "head_variant": "--head-variant"}
# (setting id, overrides, applies to the linear head too); the first entry is the task.yaml baseline.
SWEEP_SETTINGS = (
    ("base", {}, True),
    ("hidden32", {"mlp_hidden": 32}, False), ("hidden_in_dim", {"mlp_hidden": "in_dim"}, False),
    ("dropout0", {"mlp_dropout": 0.0}, False), ("dropout0.5", {"mlp_dropout": 0.5}, False),
    ("lr0.0003", {"lr": 0.0003}, True), ("lr0.003", {"lr": 0.003}, True),
    ("wd0.01", {"weight_decay": 0.01}, True),
    ("peer", {"mlp_hidden": "in_dim", "mlp_dropout": 0.0}, False),
    ("hf_tanh", {"head_variant": "hf_tanh", "mlp_hidden": "in_dim", "mlp_dropout": 0.1}, False),
)
# Validation metric per task kind: (key of metrics["val"], higher is better); multitarget regression reads its task's
# primary metric. Test metrics shown for the selected setting: (block, key).
SELECTABLE = {
    "multilabel": ("fmax", True, (("all", "fmax"), ("all", "macro_aupr"), ("all", "pair_aupr"))),
    "multiclass": ("accuracy", True, None),  # every test split's accuracy
    "regression": ("rmse", False, (("all", "rmse"), ("all", "pearson_r"), ("all", "spearman_rho"))),
    "multitarget_regression": (None, False, (("all", "rmse"), ("all", "mae"))),
    "multilabel_masked": ("roc_auc", True, (("all", "roc_auc"), ("all", "prc_auc"))),
}
# Rough planning heuristic: seconds of one seed-0 probe at one job at a time (linear, mlp). It is not a measurement and
# depends on the machine and the model, so measure locally; it only feeds the plan text, and tasks that are not listed
# are counted with DEFAULT_SECONDS.
SECONDS = {"ec": (50, 60), "go_mf": (70, 90), "fold": (25, 35), "lba": (10, 15), "mn_esol": (10, 10)}
DEFAULT_SECONDS = (60, 60)


class SweepError(RuntimeError):
    """The sweep cannot be planned or reported (bad arguments, missing embeddings, inconsistent results)."""


@dataclass(frozen=True)
class Setting:
    experiment: str
    id: str
    head: str
    pooling: Optional[str]  # None: the task's default pooling
    overrides: tuple  # sorted (name, typed value) pairs

    @property
    def group(self) -> str:
        return self.head


@dataclass
class Planned:
    task: str
    kind: str
    setting: Setting
    seeds: list
    unit: Unit
    protocol: str
    pooling: str  # the pooling the results are filed under
    root: Path  # outputs root of this setting
    argv: list = field(default_factory=list)

    def metrics_path(self, model_id: str, seed: int) -> Path:
        return registry.results_dir(self.task, model_id, self.protocol, seed, pooling=self.pooling,
                                    root=self.root) / "metrics.json"

    def missing_seeds(self, model_id: str) -> list:
        return [seed for seed in self.seeds if not self.metrics_path(model_id, seed).is_file()]

    def argv_for(self, seeds: list) -> list:
        """``argv`` with its ``--seeds`` list replaced by ``seeds``: a rerun trains only the seeds that have no
        result yet, because the probe refuses to overwrite the result of a finished seed."""
        start = self.argv.index("--seeds")
        stop = start + 1
        while stop < len(self.argv) and not self.argv[stop].startswith("--"):
            stop += 1
        return self.argv[:start + 1] + [str(seed) for seed in seeds] + self.argv[stop:]


def parse_list(text: str) -> list:
    return [item.strip() for item in text.split(",") if item.strip()]


def settings_for(experiment: str, heads: list, poolings: list) -> list:
    """The settings of one experiment for one task (``poolings``: the poolings this task may be compared at)."""
    if experiment == "pooling":
        return [Setting("pooling", f"{head}.{pooling}", head, pooling, ()) for head in heads for pooling in poolings]
    return [Setting("sweep", f"{head}.{name}", head, None, tuple(sorted(overrides.items())))
            for head in heads for name, overrides, linear_ok in SWEEP_SETTINGS if head == "mlp" or linear_ok]


_CONTEXTS: dict = {}


def task_context(name: str) -> dict:
    if name not in _CONTEXTS:
        _CONTEXTS[name] = _load_context(name)
    return _CONTEXTS[name]


def _load_context(name: str) -> dict:
    task = load_task(name)
    kind = task.KIND
    config = task.load_task_config(task.TASK_YAML, data_root=None)
    if kind not in SELECTABLE:
        raise SweepError(f"task {name!r} has kind {kind!r}; the sweep supports {sorted(SELECTABLE)}")
    if split_replicates.is_replicated(config) or getattr(task, "SPLIT_TAGGED", False):
        raise SweepError(f"task {name!r} has one split per seed or fixed split tags; the sweep does not support it")
    unit, prefix, suffix = Unit(name), "", ""
    if name == "lba":
        tag, representation = config["primary_split_tag"], config["representation"]
        unit, prefix, suffix = Unit(name, tag, representation), f"{tag}.{representation}.", f".{tag}.{representation}"
    train, val, tests = split_roles(config)
    return {"kind": kind, "config": config, "unit": unit, "prefix": prefix, "suffix": suffix,
            "splits": (train, val, *tests), "default_pooling": config["probe"]["pooling"],
            "poolings": list(config["embedding"]["poolings"])}


def check_embeddings(context: dict, task: str, model_id: str, embeddings_root: Path, poolings: list) -> None:
    for split in context["splits"]:
        path = registry.embeddings_path(task, model_id, context["prefix"] + split, root=embeddings_root)
        if not (path.is_file() and path.with_suffix(".json").is_file()):
            raise SweepError(f"embeddings of {task} / {model_id} are missing: {path} (and its .json record)")
        with np.load(path) as data:
            absent = [p for p in poolings if f"emb_{p}" not in data.files]
        if absent:
            raise SweepError(f"{path} has no pooling {absent} (has {[k for k in data.files if k.startswith('emb_')]})")


def check_sweep_root(sweep_root: Path, embeddings_root: Path) -> None:
    try:
        check_override_roots(sweep_root, embeddings_root)
    except ValueError as exc:
        raise SweepError(str(exc)) from exc
    resolved = sweep_root.resolve()
    ledger = os.environ.get("MIND_RESULTS_ROOT")
    if ledger and (resolved == Path(ledger).resolve() or Path(ledger).resolve() in resolved.parents):
        raise SweepError(f"--outputs-root {resolved} is the results ledger root or inside it")
    held = [name for name in ("downstream", "models") if (resolved / name).exists()]
    if held:
        raise SweepError(f"--outputs-root {resolved} holds {held}: it looks like an outputs root; give a new directory")


def build_plan(args) -> list:
    sweep_root, embeddings_root = args.outputs_root, args.embeddings_root
    experiments = EXPERIMENTS if args.experiment == "both" else (args.experiment,)
    planned = []
    for name in parse_list(args.tasks):
        if name not in TASKS:
            raise SweepError(f"unknown task {name!r}; choose from {', '.join(TASKS)}")
        context = task_context(name)
        for experiment in experiments:
            heads = args.pooling_heads if experiment == "pooling" else args.sweep_heads
            poolings = list(dict.fromkeys(p for p in (*POOLINGS, context["default_pooling"]) if p in context["poolings"]))
            settings = settings_for(experiment, heads, poolings)
            if experiment == "pooling" and len(poolings) < 2:
                print(f"note: {name} caches only {poolings}; no pooling comparison")
                continue
            check_embeddings(context, name, args.model_id, embeddings_root,
                             poolings if experiment == "pooling" else [context["default_pooling"]])
            for setting in settings:
                pooling = setting.pooling or context["default_pooling"]
                root = sweep_root / experiment / setting.id
                job = Planned(name, context["kind"], setting, list(args.seeds), context["unit"],
                              f"{setting.head}_probe{context['suffix']}", pooling, root)
                job.argv = ([sys.executable, "-u", "-m", "downstream.probe", "--threads", str(args.threads),
                             "--task", name, "--model-id", args.model_id, "--head", setting.head,
                             "--seeds", *map(str, args.seeds)]
                            + (["--pooling", setting.pooling] if setting.pooling else [])
                            + [item for key, value in setting.overrides for item in (OVERRIDE_FLAGS[key], str(value))]
                            + ["--outputs-root", str(root), "--embeddings-root", str(embeddings_root)]
                            + context["unit"].cli())
                planned.append(job)
    if not planned:
        raise SweepError("nothing to plan")
    # longest first (largest train embeddings), so the small jobs fill the gaps
    size = {}
    for job in planned:
        if job.task not in size:
            path = registry.embeddings_path(job.task, args.model_id, task_context(job.task)["prefix"] + "train",
                                            root=embeddings_root)
            size[job.task] = path.stat().st_size
    planned.sort(key=lambda job: -size[job.task])
    return planned


def estimate_seconds(job: Planned) -> int:
    linear, mlp = SECONDS.get(job.task, DEFAULT_SECONDS)
    return (linear if job.setting.head == "linear" else mlp) * len(job.seeds)


def plan_text(planned: list, args) -> str:
    todo = [job for job in planned if job.missing_seeds(args.model_id)]
    lines = [f"Model: {args.model_id}", f"Embeddings root (read only): {args.embeddings_root.resolve()}",
             f"Sweep root (all writes): {args.outputs_root.resolve()}", "Results ledger: not touched",
             f"Experiment: {args.experiment}; tasks {args.tasks}; seeds {args.seeds}; {args.jobs} job(s) at a time on the "
             f"CPU, {args.threads} thread(s) each", ""]
    for job in planned:
        missing = job.missing_seeds(args.model_id)
        lines.append(f"   {'WILL RUN ' if missing else 'WILL SKIP'}  {job.setting.experiment:<7} {job.task:<8} "
                     f"{job.setting.id:<20}" + (f" seeds {' '.join(map(str, missing))}" if missing else " already complete"))
        if missing and args.verbose:
            lines.append("      " + " ".join(job.argv))
    seconds = sum(estimate_seconds(job) for job in todo)
    lines += ["", f"{len(planned)} setting runs planned, {len(todo)} to run, {len(planned) - len(todo)} already complete.",
              f"ESTIMATE (not measured here): {seconds / 60:.0f} min of probe time in total, about "
              f"{seconds / 60 / args.jobs:.0f} min wall with {args.jobs} job(s) at a time; a rough planning heuristic "
              f"(per seed-0 probe, mlp: {', '.join(f'{t} {SECONDS[t][1]} s' for t in SECONDS)}), so measure locally."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------
# Report: selection on the validation metric only
# ---------------------------------------------------------------------------------------------------------

def read_seed(job: Planned, model_id: str, seed: int) -> dict:
    path = job.metrics_path(model_id, seed)
    metrics = json.loads(path.read_text())
    config = json.loads(path.with_name("config.json").read_text())
    recorded = config.get("probe_overrides", {})
    if recorded != dict(job.setting.overrides):
        raise SweepError(f"{path}: config.json records overrides {recorded}, the setting {job.setting.id!r} expects "
                         f"{dict(job.setting.overrides)}")
    if metrics["pooling"] != job.pooling or metrics["protocol"] != job.protocol or metrics["seed"] != seed:
        raise SweepError(f"{path}: result is for protocol {metrics['protocol']} / pooling {metrics['pooling']} / seed "
                         f"{metrics['seed']}, the plan expects {job.protocol} / {job.pooling} / {seed}")
    return metrics


def validation_value(kind: str, metrics: dict) -> float:
    key, _, _ = SELECTABLE[kind]
    if key is None:
        key = metrics["target_standardization"]["primary_metric"]
    return float(metrics["val"][key])


def test_values(kind: str, metrics_list: list) -> dict:
    """``{label: (mean, std over seeds)}`` of the test metrics of one setting."""
    _, _, shown = SELECTABLE[kind]
    labels = ([(block, "accuracy") for block in metrics_list[0]["test"]] if shown is None else list(shown))
    values = {}
    for block, key in labels:
        found = [m["test"][block].get(key) for m in metrics_list if m["test"].get(block)]
        if found and all(isinstance(v, (int, float)) for v in found):
            values[f"{block}.{key}"] = (float(np.mean(found)), float(np.std(found)))
    return values


def selection(planned: list, model_id: str) -> list:
    """One entry per (experiment, task, head): the settings with their validation values and the selected one."""
    groups = {}
    for job in planned:
        groups.setdefault((job.setting.experiment, job.task, job.setting.group), []).append(job)
    entries = []
    for (experiment, task, head), jobs in groups.items():
        kind = jobs[0].kind
        _, higher, _ = SELECTABLE[kind]
        rows, incomplete = [], []
        for job in jobs:
            if job.missing_seeds(model_id):
                incomplete.append(job.setting.id)
                continue
            seeds = [read_seed(job, model_id, seed) for seed in job.seeds]
            values = [validation_value(kind, m) for m in seeds]
            rows.append({"setting": job.setting.id, "val_mean": float(np.mean(values)), "val_std": float(np.std(values)),
                         "best_epochs": [m["best_epoch"] for m in seeds], "metrics": seeds})
        chosen = None
        if rows and not incomplete:
            chosen = (max if higher else min)(rows, key=lambda row: row["val_mean"])  # first of equal values
        entries.append({"experiment": experiment, "task": task, "head": head, "kind": kind, "higher_is_better": higher,
                        "rows": rows, "incomplete": incomplete, "selected": chosen["setting"] if chosen else None,
                        "test": test_values(kind, chosen["metrics"]) if chosen else None,
                        "val_metric": SELECTABLE[kind][0] or "primary_metric of the task"})
    return entries


def selection_markdown(entries: list, args) -> str:
    lines = [f"# Probe sweep: {args.model_id}", "",
             f"Embeddings: {args.embeddings_root.resolve()}; seeds {args.seeds}. Selection by the validation metric only "
             "(mean over the seeds; the first setting wins a tie). Test metrics are shown for the selected setting only "
             "(mean +- std over the seeds); the result files of the other settings hold theirs, and they must not be used "
             "to choose.", ""]
    for entry in entries:
        direction = "higher is better" if entry["higher_is_better"] else "lower is better"
        lines += [f"## {entry['experiment']} / {entry['task']} / {entry['head']} head", "",
                  f"Validation {entry['val_metric']} ({direction}):", "", "| setting | val mean | val std | best epochs |",
                  "|---|---|---|---|"]
        lines += [f"| {row['setting']}{' (selected)' if row['setting'] == entry['selected'] else ''} | "
                  f"{row['val_mean']:.4f} | {row['val_std']:.4f} | {row['best_epochs']} |" for row in entry["rows"]]
        if entry["incomplete"]:
            lines += ["", f"INCOMPLETE, nothing selected: no result yet for {', '.join(entry['incomplete'])}."]
        elif entry["selected"]:
            lines += ["", f"Selected: **{entry['selected']}**. Test: " + "; ".join(
                f"{name} {mean:.4f} +- {std:.4f}" for name, (mean, std) in entry["test"].items())]
        lines.append("")
    return "\n".join(lines)


def write_report(planned: list, args) -> str:
    entries = selection(planned, args.model_id)
    text = selection_markdown(entries, args)
    args.outputs_root.mkdir(parents=True, exist_ok=True)
    registry.write_text_atomic(args.outputs_root / "SELECTION.md", text)
    registry.write_text_atomic(args.outputs_root / "selection.json", json.dumps(
        [{k: v for k, v in entry.items() if k != "rows"} | {"rows": [{k: v for k, v in row.items() if k != "metrics"}
                                                                    for row in entry["rows"]]} for entry in entries],
        indent=1))
    return text


# ---------------------------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------------------------

def run(planned: list, args) -> int:
    todo = [job for job in planned if job.missing_seeds(args.model_id)]
    run_dir = args.log_root / f"ds_probe_sweep_{args.model_id}_{_stamp()}_{os.getpid()}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "plan.txt").write_text(plan_text(planned, args))
    print(f"Run directory: {run_dir.resolve()}", flush=True)
    jobs = []
    launched = {}  # id(planned job) -> the seeds its probe was started for; the check afterwards asks for the same

    def launch_argv(job):
        launched[id(job)] = job.missing_seeds(args.model_id)
        return job.argv_for(launched[id(job)])

    def check(job):
        absent = [seed for seed in launched.get(id(job), job.seeds) if not job.metrics_path(args.model_id, seed).is_file()]
        return f"metrics.json missing for seeds {absent}" if absent else None

    for job in todo:
        jobs.append(Job(f"probe_{job.setting.experiment}_{job.setting.id}", job.unit,
                        lambda slot, job=job: launch_argv(job),
                        lambda slot: {"CUDA_VISIBLE_DEVICES": "", **_thread_env(args.threads)},
                        lambda job=job: check(job)))
    runner = Runner(run_dir, args.model_id, status_every=args.status_every, poll=5.0, out=lambda m: print(m, flush=True))
    failures = []
    for index, (ok, reason, _) in runner.run(jobs, [f"cpu{i}" for i in range(args.jobs)]).items():
        if not ok:
            failures.append(f"{jobs[index].label} {todo[index].setting.id}: {reason}")
    text = write_report(planned, args)
    print("\n" + text + f"\n(report: {args.outputs_root.resolve() / 'SELECTION.md'})", flush=True)
    if failures:
        print(f"\nMISSING: {len(failures)} job(s) failed", flush=True)
        print("\n".join(f"- {line}" for line in failures), flush=True)
    return 1 if failures else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--embeddings-root", type=Path, required=True,
                        help="outputs root holding downstream/<task>/<model>/embeddings (read only)")
    parser.add_argument("--outputs-root", type=Path, required=True,
                        help="NEW directory for every result and the report; never the embeddings root")
    parser.add_argument("--experiment", choices=(*EXPERIMENTS, "both"), default="both")
    parser.add_argument("--tasks", default=DEFAULT_TASKS)
    parser.add_argument("--pooling-heads", type=parse_list, default=["linear", "mlp"])
    parser.add_argument("--sweep-heads", type=parse_list, default=["mlp"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--jobs", type=int, default=1, help="probe processes at a time (CPU)")
    parser.add_argument("--threads", type=int, default=8, help="CPU threads of each probe process")
    parser.add_argument("--log-root", type=Path, default=Path("logs") / datetime.now().strftime("%B%Y"))
    parser.add_argument("--status-every", type=float, default=300.0)
    parser.add_argument("--plan", action="store_true", help="print the job list and stop (writes nothing)")
    parser.add_argument("--verbose", action="store_true", help="with --plan: also print each command")
    parser.add_argument("--report-only", action="store_true", help="write SELECTION.md from the results on disk")
    args = parser.parse_args(argv)
    if min(args.jobs, args.threads) < 1 or min(args.seeds) < 0:
        parser.error("--jobs and --threads must be at least 1 and the seeds non-negative")
    for name in ("pooling_heads", "sweep_heads"):
        if not getattr(args, name) or any(h not in ("linear", "mlp") for h in getattr(args, name)):
            parser.error(f"--{name.replace('_', '-')} must be a comma list of linear, mlp")
    if registry.RANDOM_INIT_SUFFIX in args.model_id:
        parser.error("random-init controls are not supported by the sweep")
    try:
        check_sweep_root(args.outputs_root, args.embeddings_root)
        planned = build_plan(args)
        text = plan_text(planned, args)
        print(text, flush=True)
        if args.plan:
            print("PLAN: nothing was run, no file was written.")
            return 0
        if args.report_only:
            print(write_report(planned, args))
            return 0
        return run(planned, args)
    except SweepError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
