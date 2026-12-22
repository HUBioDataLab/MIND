"""The shared shell library of the pretraining command scripts (launch_train / wait_train / train_pids) against a stub make.

The library is not part of the repository; point MIND_CHAIN_LIB at it to run these tests (they are skipped otherwise).
The stub `make train` records its arguments and starts a fake worker whose command line the guard recognises.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LIB = os.environ.get("MIND_CHAIN_LIB")
STUB_MAKEFILE = """train:
	@echo "$(CKPT)|$(RESUME)|$(EPOCHS)|$(OUTPUT_DIR)" >> "$(CURDIR)/make_calls.txt"
	@echo "  Log: logs/fake.log"
	@setsid nohup "$(PYEXE)" -c "$(WORKER_CODE)" core.train_pretrain --output-dir "$(OUTPUT_DIR)" > /dev/null 2>&1 < /dev/null &
"""


@unittest.skipUnless(LIB and Path(LIB).is_file() and shutil.which("flock") and shutil.which("make"),
                     "set MIND_CHAIN_LIB to the shared chain library (and have flock and make installed)")
class ChainLibTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wt = self.root / "wt"
        self.wt.mkdir()
        for name in ("core", "esa", "data_loading"):   # core/__init__ imports the training stack
            (self.wt / name).symlink_to(REPO / name)
        (self.wt / "Makefile").write_text(STUB_MAKEFILE)
        self.out = self.root / "out"
        self.env = {**os.environ, "MIND_LAUNCH_LOCK_DIR": str(self.root / "locks"), "PYEXE": sys.executable,
                    "LAUNCH_GUARD_TOOL": str(REPO / "core" / "launch_guard.py"), "LAUNCH_GUARD_PYTHON": sys.executable,
                    "WORKER_CODE": "import time; time.sleep(6)", "CUDA_VISIBLE_DEVICES": "",
                    "START_GRACE": "1", "GONE_GRACE": "1", "POLL": "1", "GUARD_ADOPT_WAIT": "20"}

    def bash(self, body, env=None, timeout=120):
        script = (f'set -u\nWT={self.wt}\nCODE_PATHS=(core)\nPY="{sys.executable}"\n. "{LIB}"\n' + body)
        return subprocess.run(["bash", "-c", script], env={**self.env, **(env or {})}, capture_output=True, text=True, timeout=timeout)

    def calls(self):
        path = self.wt / "make_calls.txt"
        return path.read_text().splitlines() if path.exists() else []

    def add_pair(self, epochs):
        self.out.mkdir(exist_ok=True)
        ckpt = self.out / f"resume-epoch-{epochs:03d}.ckpt"
        ckpt.write_bytes(b"state")
        (self.out / f"resume-epoch-{epochs:03d}.ready.json").write_text(json.dumps({
            "checkpoint": ckpt.name, "completed_epochs": epochs, "bytes": 5, "sha256": hashlib.sha256(b"state").hexdigest()}))
        return ckpt

    def launch(self, *args, tail="", env=None):
        return self.bash(f'launch_train a EPOCHS=10 OUTPUT_DIR="{self.out}" {" ".join(args)}; echo "RC=$? SKIP=${{ARM_SKIP[a]:-none}}"\n{tail}',
                         env=env)

    def test_resume_picks_the_newest_intact_checkpoint_and_passes_it_as_ckpt(self):
        self.add_pair(5)
        newest = self.add_pair(10)
        result = self.launch("RESUME=1")
        self.assertIn("RC=0 SKIP=none", result.stdout, result.stdout + result.stderr)
        self.assertEqual(self.calls(), [f"{newest}||10|{self.out}"])   # CKPT set, RESUME not passed on

    def test_resume_without_an_intact_checkpoint_refuses_and_starts_nothing(self):
        self.out.mkdir()
        (self.out / "last.ckpt").write_bytes(b"mid-epoch")
        result = self.launch("RESUME=1")
        self.assertIn("RC=1", result.stdout)
        self.assertIn("no intact epoch-boundary checkpoint", result.stdout)
        self.assertEqual(self.calls(), [])

    def test_resume_on_a_fresh_directory_starts_fresh_and_a_plain_launch_of_a_partial_directory_is_refused(self):
        self.assertIn("RC=0", self.launch("RESUME=1", env={"WORKER_CODE": "pass"}).stdout)
        self.assertEqual(self.calls(), [f"||10|{self.out}"])
        self.out.mkdir(exist_ok=True)
        (self.out / "epoch-005.ckpt").write_bytes(b"x")
        refused = self.launch()
        self.assertIn("RC=1", refused.stdout)
        self.assertIn("ARM PARTIAL", refused.stdout)
        self.assertEqual(len(self.calls()), 1)

    def test_finished_arm_is_skipped_even_with_resume_so_a_crash_cannot_report_done(self):
        self.out.mkdir()
        (self.out / "epoch-010.ckpt").write_bytes(b"final")
        result = self.launch("RESUME=1", tail=f'wait_train a "{self.out}" "{self.out}/epoch-010.ckpt" /dev/null; echo "WAIT=$?"')
        self.assertIn("RC=0 SKIP=DONE", result.stdout, result.stdout + result.stderr)
        self.assertIn("WAIT=0", result.stdout)
        self.assertEqual(self.calls(), [])

    def test_a_worker_that_crashes_at_once_is_a_failure_not_a_success(self):
        self.add_pair(5)
        env = {"WORKER_CODE": "raise SystemExit(3)"}
        result = self.bash(f'launch_train a EPOCHS=10 OUTPUT_DIR="{self.out}" RESUME=1; echo "RC=$?"\n'
                           f'wait_train a "{self.out}" "{self.out}/epoch-010.ckpt" /dev/null; echo "WAIT=$?"', env=env)
        self.assertIn("RC=0", result.stdout, result.stdout + result.stderr)
        self.assertIn("WAIT=1", result.stdout)
        self.assertIn("FAILED a", result.stdout)

    def test_leading_zero_epochs_are_decimal(self):
        self.out.mkdir()
        (self.out / "epoch-010.ckpt").write_bytes(b"final")
        result = self.bash(f'launch_train a EPOCHS=010 OUTPUT_DIR="{self.out}"; echo "RC=$? SKIP=${{ARM_SKIP[a]:-none}}"')
        self.assertIn("RC=0 SKIP=DONE", result.stdout, result.stdout + result.stderr)

    def test_a_launcher_that_is_about_to_start_a_worker_is_adopted_not_failed(self):
        lock = subprocess.run([sys.executable, "-I", str(REPO / "core" / "launch_guard.py"), "lockpath", "--output-dir", str(self.out),
                               "--kind", "launch"], env=self.env, capture_output=True, text=True).stdout.strip()
        Path(lock).parent.mkdir(parents=True, exist_ok=True)
        # another launcher holds the launch lock for 6 s; its worker shows up after 3 s (and the lock stays with the worker)
        body = (f'( flock "{lock}" -c "sleep 6" ) &\nsleep 0.5\n'
                f'( sleep 3; setsid nohup "{sys.executable}" -c "import time; time.sleep(6)" core.train_pretrain --output-dir "{self.out}" '
                f'> /dev/null 2>&1 < /dev/null & ) &\n'
                f'launch_train a EPOCHS=10 OUTPUT_DIR="{self.out}"; echo "RC=$? SKIP=${{ARM_SKIP[a]:-none}}"')
        result = self.bash(body)
        self.assertIn("RC=0 SKIP=RUNNING", result.stdout, result.stdout + result.stderr)
        self.assertIn("ARM RUNNING: a live run already writes", result.stdout)
        self.assertIn("pid:", result.stdout.split("ARM RUNNING")[1])   # it adopted a worker, not just a lock
        self.assertEqual(self.calls(), [])

    def test_three_simultaneous_chains_start_one_worker_and_the_others_adopt_it(self):
        body = f'launch_train a EPOCHS=10 OUTPUT_DIR="{self.out}"; echo "RC=$? SKIP=${{ARM_SKIP[a]:-none}}"'
        procs = [subprocess.Popen(["bash", "-c", f'set -u\nWT={self.wt}\nCODE_PATHS=(core)\nPY="{sys.executable}"\n. "{LIB}"\n{body}'],
                                  env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(3)]
        outputs = [p.communicate(timeout=120)[0] for p in procs]
        self.assertTrue(all("RC=0" in o for o in outputs), outputs)
        self.assertEqual(len(self.calls()), 1, outputs)
        self.assertEqual(sum("SKIP=RUNNING" in o for o in outputs), 2, outputs)

    def test_a_broken_guard_tool_is_loud_and_never_reads_as_worker_gone(self):
        broken = self.root / "broken_tool.py"
        broken.write_text("import sys; sys.exit(3)\n")
        result = self.bash(f'x=$(train_pids "{self.out}"); echo "PIDS=$x"', env={"LAUNCH_GUARD_TOOL": str(broken)})
        self.assertIn("PIDS=pid:unknown", result.stdout)
        self.assertIn("the launch guard tool failed", result.stderr)

    def test_a_silent_tool_does_not_end_a_set_e_script_without_a_word(self):
        silent = self.root / "silent_tool.py"
        silent.write_text("pass\n")
        result = self.bash(f'set -e\nlaunch_train a EPOCHS=10 OUTPUT_DIR="{self.out}"',
                           env={"LAUNCH_GUARD_TOOL": str(silent)})
        self.assertIn("did not answer", result.stdout)   # the old library read EOF under set -e and left without a word
        self.assertEqual(result.returncode, 1)


if __name__ == "__main__":
    unittest.main()
