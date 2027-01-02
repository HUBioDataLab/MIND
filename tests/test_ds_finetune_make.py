"""`make ds-finetune PLAN=1` prints the plan and launches nothing; without PLAN=1 it starts the worker.

The python on PATH is a stub that records every call (arguments and CUDA_VISIBLE_DEVICES) and does nothing else.
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUB = """#!/bin/sh
printf '%s|' "$CUDA_VISIBLE_DEVICES" >> "$STUB_RECORD"
printf '%s ' "$@" >> "$STUB_RECORD"
printf '\\n' >> "$STUB_RECORD"
exit 0
"""


class DsFinetunePlanTest(unittest.TestCase):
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
        self.record = self.root / "calls.txt"
        self.logs = self.root / "logs"
        self.env = {**os.environ, "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}", "STUB_RECORD": str(self.record),
                    "MIND_CONDA_ENV": "", "MIND_HF_HOME": "", "CUDA_VISIBLE_DEVICES": ""}

    def make(self, *extra):
        return subprocess.run(["make", "ds-finetune", "TASK=ec", "MODEL=snap", "GPU=3", "SEEDS=0 1",
                               f"LOG_MONTH_DIR={self.logs}", *extra],
                              cwd=REPO, env=self.env, capture_output=True, text=True)

    def calls(self):
        return self.record.read_text().splitlines() if self.record.exists() else []

    def test_plan_prints_the_plan_runs_only_the_cpu_plan_step_and_creates_nothing(self):
        result = self.make("PLAN=1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ds-finetune PLAN=1: GPU=3 seeds=0 1", result.stdout)
        self.assertIn("command: ", result.stdout)
        self.assertIn("CUDA_VISIBLE_DEVICES=3", result.stdout)  # the command a real run would use is shown
        calls = self.calls()
        self.assertEqual(len(calls), 1, calls)  # the plan step only, no worker
        self.assertTrue(calls[0].startswith("|"), calls[0])  # CUDA_VISIBLE_DEVICES empty: no GPU is visible
        self.assertIn("-m downstream.finetune", calls[0])
        self.assertTrue(calls[0].rstrip().endswith("--plan"), calls[0])
        self.assertFalse(self.logs.exists(), "PLAN=1 must not create the log directory")
        self.assertNotIn("EXIT_CODE", result.stdout)

    def test_plan_shows_a_value_with_single_quotes_as_it_would_run(self):
        result = self.make("PLAN=1", "FT_ARGS=--tag 'a b'")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--tag 'a b'", result.stdout.split("command: ", 1)[1].splitlines()[0])
        self.assertEqual(len(self.calls()), 1)

    def test_plan_also_wins_over_foreground(self):
        result = self.make("PLAN=1", "FOREGROUND=1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 1, calls)
        self.assertTrue(calls[0].rstrip().endswith("--plan"), calls[0])
        self.assertFalse(self.logs.exists())

    def test_plan_still_refuses_a_missing_model_or_two_gpus(self):
        missing = subprocess.run(["make", "ds-finetune", "PLAN=1", "GPU=3", f"LOG_MONTH_DIR={self.logs}"],
                                 cwd=REPO, env=self.env, capture_output=True, text=True)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("set MODEL", missing.stdout + missing.stderr)
        two = self.make("PLAN=1", "GPU=2,3")
        self.assertNotEqual(two.returncode, 0)
        self.assertIn("one GPU", two.stdout + two.stderr)
        self.assertEqual(self.calls(), [])
        self.assertFalse(self.logs.exists())

    def test_without_plan_the_worker_starts_on_the_named_gpu_and_the_log_directory_is_made(self):
        result = self.make("FOREGROUND=1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 1, calls)
        self.assertTrue(calls[0].startswith("3|"), calls[0])
        self.assertIn("--device cuda:0", calls[0])
        self.assertNotIn("--plan", calls[0])
        self.assertTrue(self.logs.is_dir())


if __name__ == "__main__":
    unittest.main()
