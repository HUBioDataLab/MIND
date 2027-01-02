"""PLAN=1 on a Makefile target prints the plan and starts, creates, writes and kills nothing.

Every target that launches work, writes data or records, or signals a process is either listed in CASES (checked below with
launchers replaced by stubs that only record their calls) or in READ_ONLY with the reason it needs no plan mode. A new target
that is in neither fails ``test_every_target_is_classified``, so a future launcher cannot forget PLAN=1.

``MIND_TEST_MAKEFILE=<file>`` runs the same checks against another Makefile, for example the one of main.
"""
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MAKEFILE = Path(os.environ.get("MIND_TEST_MAKEFILE") or REPO / "Makefile")

STUB = """#!/bin/sh
printf '%s|%s|' "$(basename "$0")" "$CUDA_VISIBLE_DEVICES" >> "$STUB_RECORD"
printf '%s ' "$@" >> "$STUB_RECORD"
printf '\\n' >> "$STUB_RECORD"
exit 0
"""
PS_STUB = """#!/bin/sh
printf 'user 4242 0.0 0.1 1 1 ? S 00:00 0:00 env CUDA_VISIBLE_DEVICES=3 python -m core.train_pretrain --x\\n'
"""
LAUNCHERS = ("python", "nohup", "setsid", "kill")  # the commands replaced by recording stubs

# Targets that neither launch, write nor kill (or only run the plan themselves): no plan mode needed.
READ_ONLY = {
    "help": "prints text",
    "status": "ps and nvidia-smi listing",
    "logs": "lists log files",
    "ds-status": "lists ds-* logs with their EXIT_CODE",
    "env-check": "compares the active environment with the lock file (CPU, read-only)",
    "check-epoch-plan": "the CPU batch-plan check that make train PLAN=1 runs; writes only its own log",
    "verify-data": "CPU metadata check against an expected inventory; writes only its own log (or a report the user names)",
    "test-unit": "runs the CPU unit tests",
    "test-downstream": "runs the downstream CPU unit tests",
    "pilot-summary": "table from CSV metrics (CPU, read-only)",
    "scale-eta": "arithmetic on a bench report (CPU, read-only)",
    "scale-status": "verified state of a scaling run (read-only)",
    "scale-pilot-pick": "ranks finished pilot runs and prints the chosen learning rate (read-only)",
    "ds-validate": "re-checks downloaded labels and splits without writing",
    "ds-ledger-verify": "verifies the ledger against its manifest (read-only)",
}

W = "{w}"  # placeholder for the sandbox directory in argument templates


def _touch(*names):
    def setup(work):
        for name in names:
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x\n")
    return setup


def _mkdirs(*names):
    def setup(work):
        for name in names:
            (work / name).mkdir(parents=True, exist_ok=True)
    return setup


def _both(*setups):
    def setup(work):
        for item in setups:
            item(work)
    return setup


def case(args, setup=None, plan_markers=("--plan",), plan_output=None, launcher="any"):
    return {"args": args, "setup": setup, "plan_markers": plan_markers, "plan_output": plan_output, "launcher": launcher}


CASES = {
    "train": case(["GPU=3", "CONFIG=f", "LOG=t", "OUTPUT_DIR={w}/out_train", "EPOCHS=2", "SEED=7", "RUN_NAME=n1"],
                  plan_markers=("launch_guard.py", "core.check_epoch_plan"), plan_output="run name: n1"),
    "bench-steps": case(["GPU=3", "CONFIG=f", "REPORT={w}/rep.json", "OUT={w}/bench_out"]),
    "stop": case(["GPU=3"], launcher="python"),  # launch_guard.py stop --plan (stubbed here; its real output is tested in test_make_stop.py)
    "scale-stop": case(["RUN=r1"]),
    "scale-run": case(["SIZE=30m", "SEED=42", "LR=0.001", "EPOCHS=2", "TRAIN_GPU=3", "EVAL_GPUS=4"]),
    "scale-pilot": case(["SIZE=30m", "SEED=42", "EPOCHS=2", "LRS=0.001 0.002", "GPUS=3 4"]),
    "build-edge-free": case(["DOMAIN=protein", "MANIFEST={w}/m.csv", "RAW_DIR={w}/raw", "DEST_PREFIX={w}/dest/pre", "CHUNK_SIZE=10"],
                            setup=_both(_touch("m.csv"), _mkdirs("raw")), plan_output="existing entries under"),
    "build-coconut": case(["INPUT={w}/c.sdf", "DEST_PREFIX={w}/dest/coco"], setup=_touch("c.sdf")),
    "build-unimol": case(["INPUT={w}/a.lmdb", "DEST_PREFIX={w}/dest/uni"], setup=_touch("a.lmdb")),
    "compare-unimol": case(["INPUT={w}/a.lmdb", "CHUNKS={w}/chunks", "REPORT={w}/cmp.json"],
                           setup=_both(_touch("a.lmdb"), _mkdirs("chunks"))),
    "rna-prepare": case(["RELEASE=2025-10", "DEST={w}/rna_new"]),
    "seen-counts": case(["CONFIG=f", "OUT={w}/seen_out"]),
    "eval-pretrain": case(["GPU=3", "CKPT={w}/m.ckpt", "SPLIT=test", "OUT={w}/eval_out"], setup=_touch("m.ckpt")),
    "eval-counterfactual": case(["GPU=3", "CKPT={w}/m.ckpt", "SPLIT=test", "OUT_ROOT={w}/cf_root", "CF_MODES=none masked_pos_noise"],
                                setup=_touch("m.ckpt")),
    "eval-counterfactual-coconut": case(["GPU=3", "CKPT={w}/m.ckpt", "SPLIT=test", "OUT_ROOT={w}/cfc_root", "CF_MODES_COCONUT=none"],
                                        setup=_touch("m.ckpt")),
    "ds-snapshot": case(["CKPT={w}/m.ckpt", "NAME=snap1", "ALIAS=al1"], setup=_touch("m.ckpt")),
    "ds-prepare": case(["TASKS=ec"]),
    "ds-download": case(["TASK=ec"]),
    "ds-process": case(["TASK=ec"]),
    "ds-fetch-models": case(["BASELINES=esm2_t6_8M_UR50D"]),
    "ds-leakage": case(["LEAK_TASK=go", "REFERENCE=protein_1m", "NAMESPACE=pdb_chain", "PROVENANCE={w}/prov.json",
                        "QUERIES=valid={w}/v.txt test={w}/t.txt"]),
    "ds-embed": case(["GPU=3", "TASK=ec", "MODEL=snap1"]),
    "ds-probe": case(["TASK=ec", "MODEL_ID=snap1", "HEAD=linear"]),
    "ds-finetune": case(["GPU=3", "TASK=ec", "MODEL=snap1", "SEEDS=0 1"]),
    "ds-report": case(["TASK=ec"]),
    "ds-ledger-add": case(["OUTPUTS_ROOT={w}/outs"], setup=_mkdirs("outs")),
    "ds-ledger-annotate": case(["SELECT=task=ec", "STATUS=superseded", "REASON=test"]),
    "ds-ledger-report": case([]),
    "ds-summary": case([]),
    "ds-missing": case([]),
    "ds-compare": case(["A=m1", "B=m2"]),
    "ds-ledger-recompute": case(["MODEL=m1", "CONTROL=m2", "DATA_REVISION=r1"], plan_markers=("--dry-run",)),
    "ds-run": case(["GPU=0", "MODEL=snap1"]),
    "ds-ecfp": case([]),
    "ds-probe-sweep": case(["MODEL_ID=snap1", "EMBEDDINGS_ROOT={w}/emb", "SWEEP_ROOT={w}/sweep"]),
}

# A bad argument still fails loudly in plan mode: (target, extra arguments, text of the error).
REFUSALS = [
    ("train", ["RESUME=2"], "RESUME=1 only"),
    ("train", ["CONFIG=no_such_config"], "config file not found"),
    ("bench-steps", ["REPORT={w}"], "must be new paths"),
    ("ds-embed", ["MODEL="], "set MODEL"),
    ("ds-finetune", ["GPU=2,3"], "one GPU"),
    ("eval-counterfactual", ["OUT_ROOT={w}"], "OUT_ROOT exists"),
    ("compare-unimol", ["REPORT={w}/m.ckpt"], "REPORT exists"),
    ("build-coconut", ["INPUT={w}/absent.sdf"], "INPUT is not a file"),
    ("seen-counts", ["OUT={w}"], "OUT is not empty"),
    ("ds-snapshot", ["CKPT={w}/absent.ckpt"], "CKPT is not a file"),
    ("ds-ledger-annotate", ["STATUS="], "set SELECT"),
]


def _rule_targets(text):
    """Every target that has a rule in the Makefile."""
    found = []
    for line in text.splitlines():
        match = re.match(r"^([A-Za-z][A-Za-z0-9_-]*(?: [A-Za-z][A-Za-z0-9_-]*)*):(?!=)(?:\s|$)", line)
        if match:
            found += match.group(1).split()
    return found


def _recipe(text, target):
    """The text of the rule lines of ``target`` (its recipe and the conditionals around it)."""
    out, inside = [], False
    for line in text.splitlines():
        if re.match(r"^([A-Za-z][A-Za-z0-9_-]* )*%s( [A-Za-z][A-Za-z0-9_-]*)*:(?!=)(?:\s|$)" % re.escape(target), line):
            inside = True
            continue
        if inside:
            if line.startswith("\t") or not line.strip() or re.match(r"^(ifeq|ifneq|else|endif)\b", line):
                out.append(line)
            else:
                break
    return "\n".join(out)


def test_every_target_is_classified():
    text = MAKEFILE.read_text()
    targets = {t for t in _rule_targets(text) if not t.startswith(".")}
    classified = set(CASES) | set(READ_ONLY)
    assert not targets - classified, (
        f"targets with neither a PLAN=1 case in CASES nor an entry in READ_ONLY: {sorted(targets - classified)}; a target "
        "that launches work, writes data or records, or signals a process must honor PLAN=1 and get a case")
    assert not classified - targets, f"CASES or READ_ONLY name targets that no longer exist: {sorted(classified - targets)}"
    assert not set(CASES) & set(READ_ONLY)


def test_read_only_targets_launch_nothing():
    text = MAKEFILE.read_text()
    for target in READ_ONLY:
        recipe = "\n".join(line for line in _recipe(text, target).splitlines() if not line.lstrip().startswith("@echo"))
        for token in ("nohup", "setsid", "kill", "DS_DETACH", "DS_LAUNCH", "xargs"):
            assert token not in recipe, f"{target} is listed as read-only but its recipe contains {token!r}"


@pytest.fixture
def sandbox(request):
    if shutil.which("make") is None:
        pytest.skip("make is not installed")
    tmp = tempfile.TemporaryDirectory()
    request.addfinalizer(tmp.cleanup)
    root = Path(tmp.name)
    bin_dir = root / "bin"
    bin_dir.mkdir()
    for name in LAUNCHERS:
        (bin_dir / name).write_text(STUB)
    (bin_dir / "ps").write_text(PS_STUB)
    for item in bin_dir.iterdir():
        item.chmod(0o755)
    work = root / "work"
    for name in ("home", "xdg", "locks"):
        (work / name).mkdir(parents=True)
    (work / "tmp").mkdir()
    record = root / "calls.txt"
    env = {"PATH": f"{bin_dir}:/usr/local/bin:/usr/bin:/bin", "HOME": str(work / "home"), "XDG_CONFIG_HOME": str(work / "xdg"),
           "XDG_STATE_HOME": str(work / "xdg"), "MIND_LAUNCH_LOCK_DIR": str(work / "locks"), "TMPDIR": str(work / "tmp"),
           "STUB_RECORD": str(record), "MIND_CONDA_ENV": "", "MIND_HF_HOME": "", "CUDA_VISIBLE_DEVICES": "", "LANG": "C"}
    return work, env, record


def _tree(path):
    return sorted((str(p.relative_to(path)), p.stat().st_size if p.is_file() else -1) for p in path.rglob("*"))


def _repo_state():
    if not (REPO / ".git").exists() or shutil.which("git") is None:
        return None
    return subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--ignored"], capture_output=True, text=True).stdout


def _run(target, case_, sandbox, plan, extra=()):
    work, env, record = sandbox
    if case_["setup"]:
        case_["setup"](work)
    args = [a.replace(W, str(work)) for a in case_["args"]]
    extra = [a.replace(W, str(work)) for a in extra]
    # a later assignment wins: a refusal case replaces one argument of the base case
    result = subprocess.run(["make", "-f", str(MAKEFILE), target, *args, *extra, f"LOG_MONTH_DIR={work / 'logs'}",
                             *(["PLAN=1"] if plan else [])], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    return result, _read_calls(record, case_["plan_markers"], wait_for_launch=not plan)


def _descendants_running(record):
    """True while a process that make started for this sandbox still exists: every such process carries STUB_RECORD=<record>."""
    needle = f"STUB_RECORD={record}".encode()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if needle in (entry / "environ").read_bytes().split(b"\0"):
                return True
        except OSError:                     # the process ended or belongs to another user
            continue
    return False


def _read_calls(record, markers, wait_for_launch, timeout=10.0):
    """The recorded stub calls. A backgrounded stub records a moment after make returns. Without PLAN=1 poll (up to
    ``timeout``) until a complete launcher call is on disk; the caller's assertion fails loudly if none ever came. With PLAN=1
    no launch is expected: wait (up to ``timeout``) until no process of this sandbox exists any more, so that a launch
    started in the background would have written its record, and only then read the record."""
    def read():
        text = record.read_text() if record.exists() else ""
        return [tuple(c.split("|", 2)) for c in text.splitlines()], text.endswith("\n")

    deadline = time.monotonic() + timeout
    if not wait_for_launch:
        while _descendants_running(record) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not _descendants_running(record), "a process started by make for the sandbox is still running after the wait"
        return read()[0]
    while True:
        calls, complete = read()
        if (complete and any(_is_launch(c, markers) for c in calls)) or time.monotonic() >= deadline:
            return calls
        time.sleep(0.05)


def _is_launch(call, markers):
    name, _, argv = call
    return name != "python" or not any(m in argv for m in markers)


@pytest.mark.parametrize("target", sorted(CASES))
def test_plan_prints_and_launches_nothing(target, sandbox):
    work, _, record = sandbox
    case_ = CASES[target]
    if case_["setup"]:
        case_["setup"](work)
    before_tree, before_repo = _tree(work), _repo_state()
    result, calls = _run(target, {**case_, "setup": None}, sandbox, plan=True)
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    launched = [c for c in calls if _is_launch(c, case_["plan_markers"])]
    assert not launched, f"PLAN=1 {target} made launcher calls: {launched}\n{out}"
    assert _tree(work) == before_tree, f"PLAN=1 {target} created or changed files in the sandbox"
    if before_repo is not None:
        assert _repo_state() == before_repo, f"PLAN=1 {target} created or changed files in the checkout"
    delegated = any(c[0] == "python" and any(m in c[2] for m in case_["plan_markers"]) for c in calls)  # the stubbed plan step prints nothing
    assert "PLAN" in out or delegated, f"PLAN=1 {target} printed no plan:\n{out}"
    if case_["plan_output"]:
        assert case_["plan_output"] in out, out


@pytest.mark.parametrize("target", sorted(CASES))
def test_without_plan_the_launcher_is_called(target, sandbox):
    case_ = CASES[target]
    result, calls = _run(target, case_, sandbox, plan=False)
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    launched = [c for c in calls if _is_launch(c, case_["plan_markers"])]
    assert launched, f"{target} without PLAN=1 called no launcher (calls: {calls})\n{out}"
    if case_["launcher"] != "any":
        assert case_["launcher"] in {c[0] for c in launched}, calls


@pytest.mark.parametrize("target,extra,message", REFUSALS, ids=[f"{t}-{m}" for t, _, m in REFUSALS])
def test_a_bad_argument_still_fails_in_plan_mode(target, extra, message, sandbox):
    work, _, _ = sandbox
    (work / "m.ckpt").write_text("x\n")
    case_ = {**CASES[target], "setup": CASES[target]["setup"]}
    result, calls = _run(target, case_, sandbox, plan=True, extra=extra)
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert message in out, out
    assert not [c for c in calls if _is_launch(c, case_["plan_markers"])]
