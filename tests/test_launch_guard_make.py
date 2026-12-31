"""`make train` and the launch guard: the pre-check refuses before any worker starts, RESUME=1 resumes, the paths survive spaces.

The python on PATH is a stub: the guard commands run for real, the worker command line is only recorded.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUB = """#!/bin/sh
case "$*" in
  *core.train_pretrain*) printf '%s\\n' "$@" > "$STUB_RECORD.part"; mv "$STUB_RECORD.part" "$STUB_RECORD"; exit 0;;
esac
exec "$REAL_PYTHON" "$@"
"""


class MakeTrainGuardTest(unittest.TestCase):
    def setUp(self):
        if shutil.which("make") is None:
            self.skipTest("make is not installed")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "bin").mkdir()
        stub = self.root / "bin" / "python"
        stub.write_text(STUB)
        stub.chmod(0o755)
        self.record = self.root / "worker_argv.txt"
        self.out = self.root / "out dir"
        self.env = {**os.environ, "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}", "REAL_PYTHON": sys.executable,
                    "STUB_RECORD": str(self.record), "MIND_LAUNCH_LOCK_DIR": str(self.root / "locks"),
                    "MIND_CONDA_ENV": "", "MIND_HF_HOME": "", "CUDA_VISIBLE_DEVICES": ""}
        self.env.pop("RESUME", None)

    def train(self, *extra):
        return subprocess.run(["make", "train", "GPU=3", "CONFIG=f", "LOG=guard_test", f"LOG_MONTH_DIR={self.root / 'logs'}",
                               f"OUTPUT_DIR={self.out}", *extra], cwd=REPO, env=self.env, capture_output=True, text=True)

    def worker_argv(self):
        """The worker command line recorded so far, or None; for the tests that expect NO worker."""
        return self.record.read_text().splitlines() if self.record.exists() else None

    def started_worker_argv(self, seconds=10.0):
        """The recorded worker command line; make returns before its background worker has written it.

        Polls until a complete record is on disk and fails loudly if none appears."""
        deadline = time.monotonic() + seconds
        while True:
            text = self.record.read_text() if self.record.exists() else ""
            if text.endswith("\n"):
                return text.splitlines()
            if time.monotonic() >= deadline:
                self.fail(f"no complete worker record in {self.record} within {seconds:g} s (content so far: {text!r}); "
                          "make did not start the worker or it is very slow")
            time.sleep(0.02)

    def add_pair(self, epochs, payload=b"state"):
        ckpt = self.out / f"resume-epoch-{epochs:03d}.ckpt"
        ckpt.write_bytes(payload)
        (self.out / f"resume-epoch-{epochs:03d}.ready.json").write_text(json.dumps({
            "checkpoint": ckpt.name, "completed_epochs": epochs, "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest()}))

    def test_fresh_directory_starts_the_worker_with_the_directory_as_one_argument(self):
        result = self.train()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        argv = self.started_worker_argv()
        self.assertEqual(argv[argv.index("--output-dir") + 1], str(self.out))   # a space in the path stays one argument
        self.assertNotIn("--resume-latest", argv)

    def test_make_prints_the_pid_of_the_background_worker(self):
        result = self.train()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        pids = [line.split(":", 1)[1].strip() for line in result.stdout.splitlines() if line.startswith("PID:")]
        self.assertEqual(len(pids), 1, result.stdout)
        self.assertTrue(pids[0].isdigit(), f"PID line is empty or not a number: {result.stdout!r}")
        self.started_worker_argv()

    def test_failed_conda_activation_of_the_worker_command_fails_make_and_starts_nothing(self):
        conda_root = self.root / "conda"
        (conda_root / "etc" / "profile.d").mkdir(parents=True)
        counter = self.root / "activations"
        # the first activation (the guard check) works, the second one (the worker command) fails
        (conda_root / "etc" / "profile.d" / "conda.sh").write_text(
            'conda() { [ "$1" = activate ] || return 0; n=$(cat "$ACTIVATIONS" 2>/dev/null || echo 0); n=$((n+1)); '
            'echo $n > "$ACTIVATIONS"; if [ $n -ge 2 ]; then echo "fake conda: activation failed" >&2; return 1; fi; }\n')
        self.env.update({"MIND_CONDA_ENV": str(self.root / "env"), "CONDA_ROOT": str(conda_root), "ACTIVATIONS": str(counter)})
        result = self.train()
        self.assertEqual(counter.read_text().strip(), "2", result.stdout + result.stderr)   # both commands tried to activate
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("fake conda: activation failed", result.stderr)
        self.assertFalse([line for line in result.stdout.splitlines() if line.startswith("PID:")], result.stdout)
        self.assertIsNone(self.worker_argv())

    def test_directory_with_checkpoints_is_refused_before_any_worker_starts(self):
        self.out.mkdir()
        (self.out / "epoch-005.ckpt").write_bytes(b"x")
        result = self.train()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already holds 1 checkpoint", result.stdout + result.stderr)
        self.assertIsNone(self.worker_argv())

    def test_resume_continues_the_newest_intact_checkpoint(self):
        self.out.mkdir()
        self.add_pair(5)
        result = self.train("RESUME=1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("resume-epoch-005.ckpt", result.stderr + result.stdout)
        self.assertIn("--resume-latest", self.started_worker_argv())

    def test_resume_without_an_intact_checkpoint_is_refused(self):
        self.out.mkdir()
        (self.out / "last.ckpt").write_bytes(b"mid-epoch")
        result = self.train("RESUME=1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RESUME=1 but", result.stdout + result.stderr)
        self.assertIsNone(self.worker_argv())

    def test_conflicting_or_unknown_resume_options_are_errors(self):
        self.out.mkdir()
        self.add_pair(5)
        for extra in (("RESUME=1", f"CKPT={self.out / 'resume-epoch-005.ckpt'}"), ("RESUME=1", "ALLOW_EXISTING_OUTPUT=1"), ("RESUME=auto",)):
            result = self.train(*extra)
            self.assertNotEqual(result.returncode, 0, extra)
            self.assertIsNone(self.worker_argv(), extra)

    def test_override_name_is_explicit_and_passed_to_the_worker(self):
        self.out.mkdir()
        (self.out / "epoch-005.ckpt").write_bytes(b"x")
        self.assertNotEqual(self.train("RESUME=0").returncode, 0)   # RESUME=0 is no licence
        result = self.train("ALLOW_EXISTING_OUTPUT=1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--allow-existing-output", self.started_worker_argv())

    def test_a_live_holder_of_the_run_lock_refuses_the_launch(self):
        holder = subprocess.Popen([sys.executable, "-c",
                                   "import sys; sys.path.insert(0, sys.argv[1]); from core import launch_guard; import time; "
                                   "launch_guard.acquire_run_lock(sys.argv[2]); print('locked', flush=True); time.sleep(60)",
                                   str(REPO), str(self.out)], env=self.env, stdout=subprocess.PIPE, text=True)
        self.addCleanup(holder.wait)
        self.addCleanup(holder.kill)
        self.assertEqual(holder.stdout.readline().strip(), "locked")
        result = self.train()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("HELD", result.stdout + result.stderr)
        self.assertIsNone(self.worker_argv())


if __name__ == "__main__":
    unittest.main()
