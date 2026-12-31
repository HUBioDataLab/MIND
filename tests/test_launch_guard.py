"""Launch guard: a second training into a used output directory must be refused; the arm state names what is there."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from core import launch_guard, train_pretrain

TOOL = Path(launch_guard.__file__).resolve()
HOLD_LOCK = (
    "import sys, time; sys.path.insert(0, sys.argv[1]); from core import launch_guard; "
    "launch_guard.acquire_run_lock(sys.argv[2]); print('locked', flush=True); time.sleep(60)"
)
FAKE_WORKER = "import time; time.sleep(60)"


class GuardCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        patch = mock.patch.dict(os.environ, {launch_guard.LOCK_DIR_ENV: str(self.root / "locks")})
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self._tmp.cleanup)
        self.procs = []
        self.addCleanup(self._kill)
        self.out = self.root / "run"

    def _kill(self):
        for proc in self.procs:
            proc.kill()
            proc.wait()

    def spawn(self, *args):
        proc = subprocess.Popen([sys.executable, *args], stdout=subprocess.PIPE, text=True)
        self.procs.append(proc)
        return proc

    def hold_run_lock(self, out):
        proc = self.spawn("-c", HOLD_LOCK, str(TOOL.parents[1]), str(out))
        self.assertEqual(proc.stdout.readline().strip(), "locked")
        return proc

    def cli(self, *args):
        return subprocess.run([sys.executable, "-I", str(TOOL), *args], capture_output=True, text=True)


class RunLockTest(GuardCase):
    def test_second_run_is_refused_while_the_first_lives_and_named(self):
        holder = self.hold_run_lock(self.out)
        with self.assertRaises(launch_guard.LaunchRefused) as raised:
            launch_guard.acquire_run_lock(self.out)
        message = str(raised.exception)
        self.assertIn(str(self.out), message)
        self.assertIn(f"pid {holder.pid}", message)
        self.assertIn("HELD", message)

    def test_killed_holder_frees_the_lock_and_the_old_note_is_reported_stale(self):
        holder = self.hold_run_lock(self.out)
        holder.kill()
        holder.wait()
        problems, notes = launch_guard.check_launch(self.out)
        self.assertEqual(problems, [])
        self.assertTrue(any("stale run lock note ignored" in n and str(holder.pid) in n for n in notes), notes)
        launch_guard.acquire_run_lock(self.out)   # a fresh holder takes it over

    def test_cli_check_exits_2_with_the_holder_while_it_lives(self):
        holder = self.hold_run_lock(self.out)
        result = self.cli("check", "--output-dir", str(self.out))
        self.assertEqual(result.returncode, launch_guard.REFUSED_EXIT_CODE)
        self.assertIn("LAUNCH GUARD REFUSED", result.stderr)
        self.assertIn(f"pid {holder.pid}", result.stderr)

    def test_launch_lock_held_by_the_caller_is_accepted_only_for_its_own_directory(self):
        import fcntl
        path = launch_guard.lock_path(self.out, "launch")
        path.parent.mkdir(parents=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT)
        fcntl.flock(fd, fcntl.LOCK_EX)
        self.addCleanup(os.close, fd)
        self.assertTrue(launch_guard.check_launch(self.out)[0])
        other = self.root / "other"
        other_path = launch_guard.lock_path(other, "launch")
        other_fd = os.open(other_path, os.O_RDWR | os.O_CREAT)
        fcntl.flock(other_fd, fcntl.LOCK_EX)   # the other directory's launch lock is held too, by somebody else
        self.addCleanup(os.close, other_fd)
        with mock.patch.dict(os.environ, {launch_guard.HELD_ENV: str(path)}):
            self.assertEqual(launch_guard.check_launch(self.out)[0], [])
            self.assertTrue(launch_guard.check_launch(other)[0])   # the held-lock licence names one directory only


class ProcessTableTest(GuardCase):
    def test_live_worker_without_any_lock_is_found_by_its_output_dir(self):
        self.out.mkdir()
        self.spawn("-c", FAKE_WORKER, "core.train_pretrain", "--output-dir", str(self.out))
        time.sleep(0.3)
        problems, _ = launch_guard.check_launch(self.out)
        self.assertEqual(len(problems), 1)
        self.assertIn("live training worker", problems[0])

    def test_relative_output_dir_is_read_against_the_workers_cwd(self):
        self.out.mkdir()
        proc = subprocess.Popen([sys.executable, "-c", FAKE_WORKER, "core.train_pretrain", f"--output-dir=run"],
                                cwd=self.root)
        self.procs.append(proc)
        time.sleep(0.3)
        self.assertEqual(len(launch_guard.check_launch(self.out)[0]), 1)

    def test_other_directory_and_other_commands_are_not_matched(self):
        self.spawn("-c", FAKE_WORKER, "core.train_pretrain", "--output-dir", str(self.root / "elsewhere"))
        self.spawn("-c", FAKE_WORKER, "something_else", "--output-dir", str(self.out))
        time.sleep(0.3)
        self.assertEqual(launch_guard.check_launch(self.out)[0], [])


class CheckpointRuleTest(GuardCase):
    def make_run(self):
        self.out.mkdir()
        (self.out / "epoch-005.ckpt").write_bytes(b"x")

    def test_existing_checkpoints_refuse_a_fresh_launch(self):
        self.make_run()
        problems, _ = launch_guard.check_launch(self.out)
        self.assertEqual(len(problems), 1)
        self.assertIn("1 checkpoint", problems[0])
        self.assertIn("RESUME=1", problems[0])

    def test_resume_from_a_checkpoint_inside_the_directory_or_an_explicit_flag_is_accepted(self):
        self.make_run()
        self.assertEqual(launch_guard.check_launch(self.out, ckpt_path=self.out / "epoch-005.ckpt")[0], [])
        self.assertEqual(launch_guard.check_launch(self.out, allow_existing=True)[0], [])

    def test_checkpoint_from_another_directory_does_not_license_an_existing_one(self):
        self.make_run()
        other = self.root / "src" / "epoch-100.ckpt"
        other.parent.mkdir()
        other.write_bytes(b"x")
        self.assertEqual(len(launch_guard.check_launch(self.out, ckpt_path=other)[0]), 1)

    def test_fresh_or_empty_directory_is_free(self):
        self.assertEqual(launch_guard.check_launch(self.out)[0], [])
        self.out.mkdir()
        (self.out / "csv_logs").mkdir()
        self.assertEqual(launch_guard.check_launch(self.out)[0], [])


class ReadOnlyCheckTest(GuardCase):
    def test_a_read_only_check_creates_no_lock_file_or_directory_and_still_refuses(self):
        self.assertEqual(launch_guard.check_launch(self.out, read_only=True)[0], [])
        self.assertFalse((self.root / "locks").exists())
        result = self.cli("check", "--output-dir", str(self.out), "--read-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.root / "locks").exists())
        self.out.mkdir()
        (self.out / "epoch-005.ckpt").write_bytes(b"x")
        refused = self.cli("check", "--output-dir", str(self.out), "--read-only")
        self.assertEqual(refused.returncode, launch_guard.REFUSED_EXIT_CODE)
        self.assertFalse((self.root / "locks").exists())

    def test_a_read_only_check_sees_a_live_holder(self):
        self.hold_run_lock(self.out)
        problems, _ = launch_guard.check_launch(self.out, read_only=True)
        self.assertEqual(len(problems), 1)


class ArmStateTest(GuardCase):
    def final(self):
        return self.out / "epoch-010.ckpt"

    def test_four_answers(self):
        self.assertEqual(launch_guard.arm_state(self.out, self.final())[0], "EMPTY")
        self.out.mkdir()
        (self.out / "epoch-005.ckpt").write_bytes(b"x")
        self.assertEqual(launch_guard.arm_state(self.out, self.final())[0], "PARTIAL")
        self.final().write_bytes(b"x")
        self.assertEqual(launch_guard.arm_state(self.out, self.final())[0], "DONE")
        holder = self.hold_run_lock(self.out)   # a live writer wins over the final checkpoint
        state, busy = launch_guard.arm_state(self.out, self.final())
        self.assertEqual(state, "RUNNING")
        self.assertIn("lock:run", busy)
        holder.kill()
        holder.wait()
        self.assertEqual(launch_guard.arm_state(self.out, self.final())[0], "DONE")

    def test_empty_final_file_is_not_done(self):
        self.out.mkdir()
        self.final().write_bytes(b"")
        self.assertEqual(launch_guard.arm_state(self.out, self.final())[0], "PARTIAL")

    def test_running_by_process_table_only(self):
        self.out.mkdir()
        proc = self.spawn("-c", FAKE_WORKER, "core.train_pretrain", "--output-dir", str(self.out))
        time.sleep(0.3)
        state, busy = launch_guard.arm_state(self.out, self.final())
        self.assertEqual((state, busy), ("RUNNING", [f"pid:{proc.pid}"]))

    def test_cli_prints_state_and_busy_exit_code(self):
        self.assertEqual(self.cli("arm-state", "--output-dir", str(self.out)).stdout.split()[0], "EMPTY")
        self.assertEqual(self.cli("busy", "--output-dir", str(self.out)).returncode, 1)
        self.hold_run_lock(self.out)
        self.assertEqual(self.cli("busy", "--output-dir", str(self.out)).returncode, 0)


class TrainMainTest(GuardCase):
    def run_main(self, *extra, with_default_output=True):
        argv = ["train_pretrain", "--config-yaml-path", "core/pretraining_config_fast.yaml", "--output-dir", str(self.out), *extra]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(train_pretrain, "train_universal_pretraining") as training, \
                mock.patch.object(train_pretrain, "check_resume_identity"):     # the checkpoint is a placeholder file
            training.return_value = (mock.sentinel.model, mock.sentinel.trainer)
            train_pretrain.main()
        return training

    def test_main_refuses_before_training_when_checkpoints_exist(self):
        self.out.mkdir()
        (self.out / "last.ckpt").write_bytes(b"x")
        with mock.patch.object(train_pretrain, "train_universal_pretraining") as training, \
                mock.patch.object(sys, "argv", ["train_pretrain", "--config-yaml-path", "core/pretraining_config_fast.yaml",
                                                "--output-dir", str(self.out)]):
            with self.assertRaises(SystemExit) as raised:
                train_pretrain.main()
        self.assertIn("LAUNCH GUARD REFUSED", str(raised.exception.code))
        training.assert_not_called()

    def test_main_refuses_while_another_process_holds_the_run_lock(self):
        self.hold_run_lock(self.out)
        with mock.patch.object(train_pretrain, "train_universal_pretraining") as training, \
                mock.patch.object(sys, "argv", ["train_pretrain", "--config-yaml-path", "core/pretraining_config_fast.yaml",
                                                "--output-dir", str(self.out)]):
            with self.assertRaises(SystemExit) as raised:
                train_pretrain.main()
        self.assertIn("HELD", str(raised.exception.code))
        training.assert_not_called()

    def test_main_accepts_a_resume_inside_the_directory(self):
        self.out.mkdir()
        ckpt = self.out / "resume-epoch-005.ckpt"
        ckpt.write_bytes(b"x")
        self.run_main("--ckpt-path", str(ckpt)).assert_called_once()

    def test_main_accepts_existing_checkpoints_only_with_the_explicit_flag(self):
        self.out.mkdir()
        (self.out / "epoch-005.ckpt").write_bytes(b"x")
        with self.assertRaises(SystemExit) as raised:   # without the flag: refused for the checkpoints, not for a lock
            self.run_main()
        self.assertIn("already holds 1 checkpoint", str(raised.exception.code))
        self.run_main("--allow-existing-output").assert_called_once()   # the flag alone licenses it (no lock is held yet)

    def test_spawned_ddp_rank_skips_the_guard(self):
        self.out.mkdir()
        (self.out / "last.ckpt").write_bytes(b"x")
        with mock.patch.dict(os.environ, {"LOCAL_RANK": "1"}):
            self.run_main().assert_called_once()


class CliPlumbingTest(GuardCase):
    def test_note_lockpath_and_clear(self):
        lock = self.cli("lockpath", "--output-dir", str(self.out), "--kind", "launch").stdout.strip()
        self.assertEqual(lock, str(launch_guard.lock_path(self.out, "launch")))
        self.assertEqual(self.cli("note", "--output-dir", str(self.out), "--kind", "launch", "--pid", str(os.getpid())).returncode, 0)
        note = json.loads(Path(lock).read_text())
        self.assertEqual(note["pid"], os.getpid())
        self.assertEqual(self.cli("clear", "--output-dir", str(self.out), "--kind", "launch").returncode, 0)
        self.assertEqual(json.loads(Path(lock).read_text()), {})


FORK_HOLDER = (
    "import os, sys, time; sys.path.insert(0, sys.argv[1]); from core import launch_guard; "
    "launch_guard.acquire_run_lock(sys.argv[2]); pid = os.fork()\n"
    "if pid == 0:\n    time.sleep(60); os._exit(0)\n"
    "print(pid, flush=True); time.sleep(60)"
)
CHILD_GUARD = (
    "import sys; sys.path.insert(0, sys.argv[1]); from core import launch_guard; "
    "launch_guard.guard_worker_start(sys.argv[2]); print('accepted', flush=True)"
)


def write_ready_pair(directory: Path, epochs: int, payload=b"state", corrupt=False):
    """A resume-epoch-NNN.ckpt with its ready marker (the way core.resume_checkpoint writes them)."""
    import hashlib
    ckpt = directory / f"resume-epoch-{epochs:03d}.ckpt"
    ckpt.write_bytes(payload)
    marker = {"checkpoint": ckpt.name, "completed_epochs": epochs, "bytes": len(payload),
              "sha256": hashlib.sha256(b"other" if corrupt else payload).hexdigest()}
    (directory / f"resume-epoch-{epochs:03d}.ready.json").write_text(json.dumps(marker))
    return ckpt


class LockMechanicsTest(GuardCase):
    def test_probes_never_look_like_holders_to_each_other_or_to_a_real_acquirer(self):
        import fcntl
        path = launch_guard.lock_path(self.out, "run")
        path.parent.mkdir(parents=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT)
        fcntl.flock(fd, fcntl.LOCK_SH)   # another check is probing right now
        self.addCleanup(os.close, fd)
        self.assertTrue(launch_guard.lock_is_free(path))   # a probe is not a holder (an exclusive probe would be refused)
        threading_release = lambda: (time.sleep(0.3), fcntl.flock(fd, fcntl.LOCK_UN))
        import threading
        thread = threading.Thread(target=threading_release)
        thread.start()
        launch_guard.acquire_run_lock(self.out)   # waits out the probe (retry), it does not refuse
        thread.join()

    def test_a_real_holder_is_still_refused_after_the_retry_window(self):
        self.hold_run_lock(self.out)
        started = time.monotonic()
        with self.assertRaises(launch_guard.LaunchRefused):
            launch_guard.acquire_run_lock(self.out)
        self.assertGreaterEqual(time.monotonic() - started, launch_guard.PROBE_RETRY_SECONDS * 0.9)

    def test_symlinked_and_relative_paths_share_one_lock(self):
        self.out.mkdir()
        link = self.root / "link"
        link.symlink_to(self.out)
        self.assertEqual(launch_guard.lock_path(link, "run"), launch_guard.lock_path(self.out, "run"))
        self.hold_run_lock(self.out)
        with self.assertRaises(launch_guard.LaunchRefused):
            launch_guard.acquire_run_lock(link)

    def test_a_forked_child_does_not_keep_the_lock_after_the_holder_is_killed(self):
        proc = self.spawn("-c", FORK_HOLDER, str(TOOL.parents[1]), str(self.out))
        child = int(proc.stdout.readline())
        self.addCleanup(lambda: os.kill(child, 9))
        proc.kill()
        proc.wait()
        os.kill(child, 0)   # the child lives on
        self.assertTrue(launch_guard.lock_is_free(launch_guard.lock_path(self.out, "run")))

    def test_held_launch_lock_counts_as_busy(self):
        import fcntl
        path = launch_guard.lock_path(self.out, "launch")
        path.parent.mkdir(parents=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT)
        fcntl.flock(fd, fcntl.LOCK_EX)
        self.addCleanup(os.close, fd)
        self.assertEqual(launch_guard.busy_tokens(self.out), ["lock:launch"])

    def test_note_of_a_reused_pid_is_not_alive(self):
        proc = self.spawn("-c", FAKE_WORKER)
        real = launch_guard.holder_note(proc.pid, "run", self.out)
        self.assertEqual(launch_guard.note_state(real), "alive")
        self.assertEqual(launch_guard.note_state({**real, "start_ticks": real["start_ticks"] + 1}), "reused")
        self.assertEqual(launch_guard.note_state({**real, "pid": 2 ** 22 + 12345}), "dead")

    def test_a_zombie_is_not_a_live_process(self):
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        self.procs.append(proc)
        for _ in range(50):   # exited, not yet waited for
            stat = Path(f"/proc/{proc.pid}/stat").read_text()
            if stat[stat.rindex(")") + 2] == "Z":
                break
            time.sleep(0.05)
        self.assertIsNone(launch_guard.read_proc(proc.pid))

    def test_unusable_lock_directory_is_a_refusal_not_a_traceback(self):
        blocker = self.root / "file"
        blocker.write_text("x")
        with mock.patch.dict(os.environ, {launch_guard.LOCK_DIR_ENV: str(blocker / "sub")}):
            with self.assertRaises(launch_guard.LaunchRefused):
                launch_guard.check_launch(self.out)
            with self.assertRaises(launch_guard.LaunchRefused):
                launch_guard.acquire_run_lock(self.out)
            result = self.cli("check", "--output-dir", str(self.out))
        self.assertEqual(result.returncode, launch_guard.REFUSED_EXIT_CODE)
        self.assertIn("LAUNCH GUARD REFUSED", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_a_failing_tool_exits_3_and_never_reads_as_free(self):
        result = self.cli("pick-resume", "--output-dir", str(self.out), "--repo", str(self.root / "no_such_checkout"))
        self.assertEqual(result.returncode, 3)
        self.assertIn("LAUNCH GUARD ERROR", result.stderr)


class LockLocationTest(GuardCase):
    def test_default_lock_directory_is_a_state_directory_not_a_cache(self):
        env = {k: v for k, v in os.environ.items() if k != launch_guard.LOCK_DIR_ENV}
        env["XDG_STATE_HOME"] = str(self.root / "state")
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(launch_guard.lock_dir(), self.root / "state" / "mind" / "launch_locks")
            env.pop("XDG_STATE_HOME")
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(launch_guard.lock_dir(), Path.home() / ".local" / "state" / "mind" / "launch_locks")
            self.assertNotIn(".cache", str(launch_guard.lock_dir()))

    def test_a_holder_of_a_legacy_lock_file_is_still_seen(self):
        import fcntl
        legacy_dir = self.root / "legacy"
        env = {k: v for k, v in os.environ.items() if k != launch_guard.LOCK_DIR_ENV}
        env["XDG_STATE_HOME"] = str(self.root / "state")
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(launch_guard, "LEGACY_LOCK_DIR", legacy_dir):
            legacy = launch_guard.legacy_lock_path(self.out, "run")
            legacy.parent.mkdir(parents=True)
            fd = os.open(legacy, os.O_RDWR | os.O_CREAT)
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.addCleanup(os.close, fd)
            self.assertEqual(len(launch_guard.check_launch(self.out)[0]), 1)
            self.assertEqual(launch_guard.busy_tokens(self.out), ["lock:run"])
            with self.assertRaises(launch_guard.LaunchRefused):
                launch_guard.guard_worker_start(self.out)   # a worker started by old code is respected by the new one
        self.assertIsNone(launch_guard.legacy_lock_path(self.out, "run"))   # the env override replaces every default


class WorkerCheckTest(GuardCase):
    def test_live_worker_without_a_lock_refuses_a_worker_start(self):
        self.out.mkdir()
        self.spawn("-c", FAKE_WORKER, "core.train_pretrain", "--output-dir", str(self.out))
        time.sleep(0.3)
        with self.assertRaises(launch_guard.LaunchRefused) as raised:
            launch_guard.guard_worker_start(self.out)
        self.assertIn("live training worker", str(raised.exception))
        self.assertTrue(launch_guard.lock_is_free(launch_guard.lock_path(self.out, "run")))   # the refused start released the lock

    def test_the_worker_ignores_its_own_parents_in_the_process_table(self):
        self.out.mkdir()
        script = f"import subprocess, sys; sys.exit(subprocess.run([sys.executable, '-c', {CHILD_GUARD!r}, {str(TOOL.parents[1])!r}, {str(self.out)!r}]).returncode)"
        proc = subprocess.run([sys.executable, "-c", script, "core.train_pretrain", "--output-dir", str(self.out)],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)   # the parent has the worker argv but is an ancestor
        self.assertIn("accepted", proc.stdout)

    def test_run_lock_is_taken_before_the_checkpoint_check(self):
        self.out.mkdir()
        seen = []

        def spy(output_dir, ckpt_path=None, allow_existing=False):
            seen.append(launch_guard.lock_is_free(launch_guard.lock_path(output_dir, "run")))
            return None
        with mock.patch.object(launch_guard, "checkpoint_problem", spy):
            launch_guard.guard_worker_start(self.out)
        self.assertEqual(seen, [False])   # the lock was already held when the checkpoints were looked at

    def test_refused_start_leaves_no_holder_note(self):
        self.out.mkdir()
        (self.out / "epoch-005.ckpt").write_bytes(b"x")
        with self.assertRaises(launch_guard.LaunchRefused):
            launch_guard.guard_worker_start(self.out)
        self.assertIsNone(launch_guard.read_note(launch_guard.lock_path(self.out, "run")))

    def test_launch_lock_of_another_launcher_refuses_a_worker_unless_handed_over(self):
        import fcntl
        path = launch_guard.lock_path(self.out, "launch")
        path.parent.mkdir(parents=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT)
        fcntl.flock(fd, fcntl.LOCK_EX)
        self.addCleanup(os.close, fd)
        with self.assertRaises(launch_guard.LaunchRefused):
            launch_guard.guard_worker_start(self.out)
        with mock.patch.dict(os.environ, {launch_guard.HELD_ENV: str(path)}):
            launch_guard.guard_worker_start(self.out)


GUARDED_STUB = """import sys, time
sys.path.insert(0, sys.argv[1])
from core import launch_guard
out = sys.argv[3]
if len(sys.argv) > 4:   # wait for the common start signal, then ask the guard like core.train_pretrain.main does
    while not __import__("os").path.exists(sys.argv[4]):
        time.sleep(0.005)
try:
    launch_guard.guard_worker_start(out)
except launch_guard.LaunchRefused:
    print("refused", flush=True)
    sys.exit(3)
print("accepted", flush=True)
time.sleep(60)
"""
IDLE_STUB = "import time\ntime.sleep(60)\n"


class ConcurrentWorkerStartTest(GuardCase):
    """Two workers started for one directory at the same moment: exactly one is accepted."""

    def stub_tree(self, name, body):
        tree = self.root / name
        (tree / "core").mkdir(parents=True)
        script = tree / "core" / "train_pretrain.py"
        script.write_text(body)
        return tree, script

    def start_stub(self, tree, *extra):
        proc = subprocess.Popen([sys.executable, "core/train_pretrain.py", str(TOOL.parents[1]), "--output-dir", str(self.out), *extra],
                                cwd=tree, stdout=subprocess.PIPE, text=True)
        self.procs.append(proc)
        return proc

    def test_a_guard_aware_worker_that_has_not_taken_the_lock_does_not_refuse_the_lock_holder(self):
        self.out.mkdir()
        tree, _ = self.stub_tree("peer", IDLE_STUB + "# launch_guard.guard_worker_start is called by this worker\n")
        self.start_stub(tree)
        time.sleep(0.3)
        launch_guard.guard_worker_start(self.out)   # the peer will meet the held lock itself

    def test_a_worker_without_the_guard_still_refuses_the_lock_holder(self):
        self.out.mkdir()
        tree, _ = self.stub_tree("legacy", IDLE_STUB)
        self.start_stub(tree)
        time.sleep(0.3)
        with self.assertRaises(launch_guard.LaunchRefused) as raised:
            launch_guard.guard_worker_start(self.out)
        self.assertIn("live training worker", str(raised.exception))

    def test_two_workers_starting_together_accept_exactly_one(self):
        self.out.mkdir()
        tree, _ = self.stub_tree("pair", GUARDED_STUB)
        go = self.root / "go"
        procs = [self.start_stub(tree, str(go)) for _ in range(2)]
        time.sleep(0.5)   # both are past their imports and wait for the signal
        go.touch()
        verdicts = sorted(proc.stdout.readline().strip() for proc in procs)   # the loser exits, the winner reports and stays
        self.assertEqual(verdicts, ["accepted", "refused"])


class ProcessIdentityTest(GuardCase):
    def test_worker_with_default_output_dir_is_found(self):
        proc = subprocess.Popen([sys.executable, "-c", FAKE_WORKER, "core.train_pretrain"], cwd=self.root)
        self.procs.append(proc)
        time.sleep(0.3)
        default = self.root / "outputs" / "universal_pretrain"
        self.assertEqual(len(launch_guard.check_launch(default)[0]), 1)

    def test_relative_value_of_an_unreadable_cwd_is_not_guessed(self):
        self.assertIsNone(launch_guard._worker_output_dir(["python", "-m", "core.train_pretrain", "--output-dir", "run"], ""))
        self.assertEqual(launch_guard._worker_output_dir(["python", "-m", "core.train_pretrain", "--output-dir", str(self.out)], ""),
                         launch_guard.canonical(self.out))

    def test_train_parser_refuses_abbreviated_output_dir(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            train_pretrain.build_arg_parser().parse_args(["--config-yaml-path", "x.yaml", "--output", str(self.out)])


class CheckpointListingTest(GuardCase):
    def test_dangling_symlink_is_listed_not_a_crash(self):
        self.out.mkdir()
        (self.out / "epoch-005.ckpt").symlink_to(self.root / "gone.ckpt")
        self.assertEqual(len(launch_guard.existing_checkpoints(self.out)), 1)
        problems, _ = launch_guard.check_launch(self.out)
        self.assertEqual(len(problems), 1)
        self.assertEqual(launch_guard.arm_state(self.out)[0], "PARTIAL")

    def test_checkpoints_in_a_subdirectory_count(self):
        (self.out / "sub").mkdir(parents=True)
        (self.out / "sub" / "best.ckpt").write_bytes(b"x")
        self.assertEqual(len(launch_guard.existing_checkpoints(self.out)), 1)
        self.assertEqual(launch_guard.arm_state(self.out)[0], "PARTIAL")


class ResumePickTest(GuardCase):
    def pick(self):
        return launch_guard.newest_resume_checkpoint(self.out)

    def test_newest_intact_boundary_checkpoint_wins_over_newer_damaged_and_mid_epoch_files(self):
        self.out.mkdir()
        write_ready_pair(self.out, 5)
        write_ready_pair(self.out, 10, corrupt=True)         # newest ready pair, but its file does not match its marker
        (self.out / "last.ckpt").write_bytes(b"mid-epoch")     # never an exact resume point
        (self.out / "resume-epoch-015.ckpt").write_bytes(b"no ready marker: may be incomplete")
        epochs, path = self.pick()
        self.assertEqual((epochs, path.name), (5, "resume-epoch-005.ckpt"))
        (self.out / "epoch-005.ckpt").write_bytes(b"milestone")
        write_ready_pair(self.out, 10)                         # an intact newer pair replaces the damaged one
        self.assertEqual(self.pick()[1].name, "resume-epoch-010.ckpt")

    def test_milestone_counts_and_nothing_intact_is_none(self):
        self.out.mkdir()
        (self.out / "last.ckpt").write_bytes(b"x")
        self.assertIsNone(self.pick())
        (self.out / "epoch-010.ckpt").write_bytes(b"milestone")
        self.assertEqual(self.pick()[0], 10)

    def test_cli_pick_and_check_resume(self):
        self.out.mkdir()
        (self.out / "last.ckpt").write_bytes(b"x")
        none = self.cli("pick-resume", "--output-dir", str(self.out))
        self.assertEqual(none.returncode, 1)
        refused = self.cli("check", "--output-dir", str(self.out), "--resume")
        self.assertEqual(refused.returncode, launch_guard.REFUSED_EXIT_CODE)
        self.assertIn("RESUME=1 but", refused.stderr)
        write_ready_pair(self.out, 5)
        self.assertEqual(self.cli("pick-resume", "--output-dir", str(self.out)).stdout.split()[0], "5")
        accepted = self.cli("check", "--output-dir", str(self.out), "--resume")
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertIn("resume-epoch-005.ckpt", accepted.stderr)


class ResumeLatestMainTest(GuardCase):
    argv = ["train_pretrain", "--config-yaml-path", "core/pretraining_config_fast.yaml"]

    def run_main(self, *extra):
        with mock.patch.object(sys, "argv", [*self.argv, "--output-dir", str(self.out), *extra]), \
                mock.patch.object(train_pretrain, "train_universal_pretraining") as training, \
                mock.patch.object(train_pretrain, "check_resume_identity", create=True):   # placeholder checkpoints; the gate exists only where the identity check is merged
            training.return_value = (mock.sentinel.model, mock.sentinel.trainer)
            train_pretrain.main()
        return training

    def test_resume_latest_passes_the_newest_intact_checkpoint_as_the_resume_path(self):
        self.out.mkdir()
        write_ready_pair(self.out, 5)
        newest = write_ready_pair(self.out, 10)
        training = self.run_main("--resume-latest")
        self.assertEqual(training.call_args.kwargs["ckpt_path"], str(newest.resolve()))

    def test_a_newer_checkpoint_that_appears_before_the_lock_is_not_silently_skipped(self):
        self.out.mkdir()
        write_ready_pair(self.out, 5)
        calls = []

        def identity_check(ckpt_path, config, output_dir):   # runs between the pick and the lock; another run ends here
            calls.append(ckpt_path)
            write_ready_pair(self.out, 10)
        with mock.patch.object(sys, "argv", [*self.argv, "--output-dir", str(self.out), "--resume-latest"]), \
                mock.patch.object(train_pretrain, "train_universal_pretraining") as training, \
                mock.patch.object(train_pretrain, "check_resume_identity", identity_check):
            training.return_value = (mock.sentinel.model, mock.sentinel.trainer)
            with self.assertRaises(SystemExit) as raised:
                train_pretrain.main()
        self.assertEqual(len(calls), 1)
        self.assertIn("newest intact epoch-boundary checkpoint is now", str(raised.exception.code))
        self.assertIn("resume-epoch-010.ckpt", str(raised.exception.code))
        training.assert_not_called()   # it did not train from epoch 5 although epoch 10 exists

    def test_resume_latest_without_a_checkpoint_fails_loud_and_starts_nothing(self):
        self.out.mkdir()
        (self.out / "last.ckpt").write_bytes(b"x")
        with self.assertRaises(SystemExit) as raised:
            training = self.run_main("--resume-latest")
        self.assertIn("no intact epoch-boundary checkpoint", str(raised.exception.code))

    def test_resume_latest_in_a_fresh_directory_fails_loud(self):
        with self.assertRaises(SystemExit) as raised:
            self.run_main("--resume-latest")
        self.assertIn("no intact epoch-boundary checkpoint", str(raised.exception.code))
        self.assertFalse(self.out.exists())

    def test_resume_latest_excludes_the_other_ways_to_name_a_checkpoint(self):
        self.out.mkdir()
        ckpt = write_ready_pair(self.out, 5)
        for extra in (("--ckpt-path", str(ckpt)), ("--allow-existing-output",)):
            with self.assertRaises(SystemExit) as raised, mock.patch("sys.stderr"):
                self.run_main("--resume-latest", *extra)
            self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
