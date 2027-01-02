"""`make stop`: exact GPU match through the process environment, verified exit, loud failures.

Every stand-in worker carries a CUDA_VISIBLE_DEVICES value unique to this test process, so no other process can match.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from core import launch_guard

REPO = Path(__file__).resolve().parents[1]
WORKER = """import signal, sys, time
if "--ignore-term" in sys.argv:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print("ready", flush=True)
time.sleep(60)
"""
# A run with a data-loader-like child: same command line and environment, ended by its parent.
PARENT = """import os, signal, sys, time
child = os.fork()
if child == 0:
    time.sleep(60)
    os._exit(0)
def end(*_):
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
    os._exit(0)
signal.signal(signal.SIGTERM, end)
print("ready", child, flush=True)
time.sleep(60)
"""


@unittest.skipUnless(shutil.which("make") and Path("/proc/self/environ").exists(), "needs make and /proc")
class MakeStopTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gpu = f"standin{os.getpid()}"
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "python").symlink_to(sys.executable)
        self.env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "MIND_CONDA_ENV": "", "MIND_HF_HOME": "",
                    "CUDA_VISIBLE_DEVICES": ""}
        self.env.pop("PLAN", None)

    def worker(self, visible, *args, source=WORKER, name="core/train_pretrain.py", launch=None):
        """A stand-in process: ``name`` run as a script, or ``launch`` (interpreter arguments) run next to it."""
        script = self.root / name
        script.parent.mkdir(exist_ok=True)
        (script.parent / "__init__.py").touch()   # a regular package: -m can never fall through to the real trainer
        script.write_text(source)
        process = subprocess.Popen([sys.executable, *(launch or [str(script)]), *args], cwd=self.root,
                                   env={**self.env, "CUDA_VISIBLE_DEVICES": visible}, stdout=subprocess.PIPE, text=True)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        self.first_line = process.stdout.readline().split()
        self.assertEqual(self.first_line[0], "ready")
        return process

    def stop(self, *args):
        return subprocess.run(["make", "-s", "stop", *args], cwd=REPO, env=self.env, capture_output=True, text=True)

    def test_only_the_exact_gpu_value_of_a_training_is_stopped(self):
        target = self.worker(self.gpu)
        others = [self.worker(self.gpu + "0"), self.worker(self.gpu + ",2"), self.worker("1" + self.gpu),
                  self.worker(self.gpu, name="other_job.py")]
        result = self.stop(f"GPU={self.gpu}")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f"Sent SIGTERM to pid {target.pid} ", result.stdout)
        self.assertIn("Done", result.stdout)
        self.assertEqual(target.wait(5), -15)
        for other in others:
            self.assertIsNone(other.poll())
            self.assertNotIn(str(other.pid), result.stdout)

    def test_every_way_to_run_the_trainer_is_stopped(self):
        for launch in (["-m", "core.train_pretrain"], ["-u", "-m", "core.train_pretrain"], ["-W", "ignore", "-um", "core.train_pretrain"],
                       [str(self.root / "core/train_pretrain.py")], ["-u", "core/train_pretrain.py"]):
            with self.subTest(launch=launch):
                target = self.worker(self.gpu, "--output-dir", "run", launch=launch)
                result = self.stop(f"GPU={self.gpu}")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(f"Sent SIGTERM to pid {target.pid} ", result.stdout)
                self.assertEqual(target.wait(5), -15)

    def test_a_job_that_only_names_the_trainer_in_its_arguments_is_never_signalled(self):
        jobs = [self.worker(self.gpu, "--source", text, name="report.py")
                for text in ("core.train_pretrain", "core/train_pretrain.py", "test_train_pretrain.py")]
        jobs.append(self.worker(self.gpu, "-m", "core.train_pretrain", name="report.py"))
        jobs.append(self.worker(self.gpu, name="test_train_pretrain.py"))
        jobs.append(self.worker(self.gpu, "core.train_pretrain", launch=["-c", WORKER]))
        for args in (("PLAN=1",), ()):
            result = self.stop(f"GPU={self.gpu}", *args)
            self.assertEqual(result.returncode, 2, result.stdout)    # make reports 2 when the guard script exits 1
            self.assertIn("nothing was signalled", result.stderr)
            self.assertNotIn("SIGTERM", result.stdout)
        time.sleep(0.3)
        self.assertEqual([job.poll() for job in jobs], [None] * len(jobs))
        target = self.worker(self.gpu)   # next to a real training only the training is stopped
        result = self.stop(f"GPU={self.gpu}")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("Sent SIGTERM"), 1, result.stdout)
        self.assertEqual(target.wait(5), -15)
        self.assertEqual([job.poll() for job in jobs], [None] * len(jobs))

    def test_plan_lists_without_signalling(self):
        target = self.worker(self.gpu)
        result = self.stop(f"GPU={self.gpu}", "PLAN=1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Would send SIGTERM to pid {target.pid} ", result.stdout)
        self.assertNotIn("Done", result.stdout)
        time.sleep(0.3)
        self.assertIsNone(target.poll())

    def test_no_match_and_no_gpu_fail_and_name_the_running_trainings(self):
        other = self.worker(self.gpu + ",2")
        for args, text in (((f"GPU={self.gpu}",), "no training of this user runs with"), ((), "name the GPU"), (("GPU=",), "name the GPU")):
            result = self.stop(*args)
            self.assertEqual(result.returncode, 2, args)             # the guard script exits 1, make reports 2
            self.assertIn(text, result.stderr)
            self.assertNotIn("Done", result.stdout)
        self.assertIn(f"pid {other.pid} CUDA_VISIBLE_DEVICES={self.gpu},2", self.stop(f"GPU={self.gpu}").stderr)
        self.assertIsNone(other.poll())

    def test_a_training_that_survives_the_signal_is_a_failure(self):
        target = self.worker(self.gpu, "--ignore-term")
        result = subprocess.run([sys.executable, "-I", str(REPO / "core/launch_guard.py"), "stop", "--gpu", self.gpu, "--wait", "0.5"],
                                env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn(f"still running 0.5 s after SIGTERM: pid {target.pid}", result.stderr)
        self.assertNotIn("Done", result.stdout)
        self.assertIsNone(target.poll())

    def test_only_the_main_process_of_a_run_is_signalled(self):
        target = self.worker(self.gpu, source=PARENT)
        child = self.first_line[1]
        result = self.stop(f"GPU={self.gpu}")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("Sent SIGTERM"), 1, result.stdout)
        self.assertIn(f"pid {target.pid} ", result.stdout)
        self.assertFalse(Path(f"/proc/{child}").exists())


class PythonEntryTest(unittest.TestCase):
    def test_the_entry_is_read_after_the_interpreter_options(self):
        module, script = ("-m", "core.train_pretrain"), ("script", "core/train_pretrain.py")
        for line, entry in (("python -m core.train_pretrain --lr 1", module), ("/env/bin/python3.11 -u -m core.train_pretrain", module),
                            ("python -mcore.train_pretrain", module), ("python -X dev -Werror -Bum core.train_pretrain", module),
                            ("python --check-hash-based-pycs always core/train_pretrain.py", script), ("python -- core/train_pretrain.py", script),
                            ("python -W core.train_pretrain report.py", ("script", "report.py")),
                            ("python report.py -m core.train_pretrain", ("script", "report.py")),
                            ("python -m pytest core/train_pretrain.py", ("-m", "pytest")),
                            ("python -c pass core.train_pretrain", None), ("python -uc pass -m core.train_pretrain", None),
                            ("python - core/train_pretrain.py", None), ("python --unknown core/train_pretrain.py", None),
                            ("python -m", ("-m", "")), ("python", None), ("bash -c python -m core.train_pretrain", None), ("", None)):
            self.assertEqual(launch_guard._python_entry(line.split()), entry, line)

    def test_a_script_must_be_the_trainer_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            for argument, cwd, expected in (("core/train_pretrain.py", tmp, True), ("train_pretrain.py", f"{tmp}/core", True),
                                            (f"{tmp}/core/train_pretrain.py", "", True), ("core/train_pretrain.py", "", False),
                                            ("train_pretrain.py", tmp, False), ("core/test_train_pretrain.py", tmp, False),
                                            ("score/train_pretrain.py", tmp, False)):
                self.assertIs(launch_guard._runs_trainer(["python", argument], cwd), expected, (argument, cwd))


if __name__ == "__main__":
    unittest.main()
