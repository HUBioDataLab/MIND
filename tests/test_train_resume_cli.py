import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import train_pretrain


class TrainResumeCliTest(unittest.TestCase):
    def setUp(self):
        locks = tempfile.TemporaryDirectory()   # main() takes a run lock; keep it out of the real lock directory
        self.addCleanup(locks.cleanup)
        patch = mock.patch.dict("os.environ", {"MIND_LAUNCH_LOCK_DIR": locks.name})
        patch.start()
        self.addCleanup(patch.stop)

    def test_main_forwards_resolved_checkpoint_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "epoch99.ckpt"
            checkpoint.write_bytes(b"checkpoint-placeholder")
            output_dir = root / "output"

            argv = [
                "train_pretrain",
                "--config-yaml-path",
                "core/pretraining_config_fast.yaml",
                "--ckpt-path",
                str(checkpoint),
                "--max-atoms-per-batch",
                "18000",
                "--output-dir",
                str(output_dir),
            ]
            # The placeholder file is no checkpoint; the resume identity gate has its own tests.
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                train_pretrain, "check_resume_identity"
            ) as gate, mock.patch.object(train_pretrain, "train_universal_pretraining") as training:
                training.return_value = (mock.sentinel.model, mock.sentinel.trainer)
                train_pretrain.main()
            gate.assert_called_once()
            self.assertEqual(gate.call_args.args[0], str(checkpoint.resolve()))

            self.assertEqual(
                training.call_args.kwargs["ckpt_path"], str(checkpoint.resolve())
            )
            self.assertEqual(
                training.call_args.kwargs["config"].max_atoms_per_batch, 18000
            )


    def test_main_rejects_nonpositive_atom_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "train_pretrain",
                "--config-yaml-path",
                "core/pretraining_config_fast.yaml",
                "--max-atoms-per-batch",
                "0",
                "--output-dir",
                str(Path(tmp) / "output"),
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                train_pretrain, "train_universal_pretraining"
            ) as training, self.assertRaises(SystemExit) as raised:
                train_pretrain.main()

            self.assertEqual(raised.exception.code, 2)
            training.assert_not_called()

    def test_main_rejects_missing_checkpoint_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.ckpt"
            argv = [
                "train_pretrain",
                "--config-yaml-path",
                "core/pretraining_config_fast.yaml",
                "--ckpt-path",
                str(missing),
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                train_pretrain, "train_universal_pretraining"
            ) as training, self.assertRaises(SystemExit) as raised:
                train_pretrain.main()

            self.assertEqual(raised.exception.code, 2)
            training.assert_not_called()

    def test_main_rejects_a_peak_lr_other_than_the_checkpoints_before_any_data_is_opened(self):
        import torch

        from core.pretraining_config import create_pretraining_config, load_config_yaml

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            values = load_config_yaml("core/pretraining_config_fast.yaml")
            config = create_pretraining_config(**values)
            checkpoint = root / "epoch.ckpt"
            torch.save({"hyper_parameters": {"config": vars(config)},
                        "lr_schedulers": [{"base_lrs": [config.lr]}]}, checkpoint)

            def run(*extra):
                argv = ["train_pretrain", "--config-yaml-path", "core/pretraining_config_fast.yaml",
                        "--ckpt-path", str(checkpoint), "--output-dir", str(root / "output"), *extra]
                with mock.patch.object(sys, "argv", argv), mock.patch.object(
                    train_pretrain, "train_universal_pretraining"
                ) as training:
                    training.return_value = (mock.sentinel.model, mock.sentinel.trainer)
                    try:
                        train_pretrain.main()
                    except SystemExit as exit_:
                        return exit_.code, training
                    return None, training

            code, training = run("--lr", str(config.lr * 2))
            self.assertEqual(code, 2)
            training.assert_not_called()
            self.assertFalse((root / "output").exists())          # refused before the output directory was made
            code, training = run("--lr", str(config.lr))           # the stored peak: accepted
            self.assertIsNone(code)
            training.assert_called_once()

    def _resume(self, saved, *extra, inside=True, latest=True):
        """Exit code (None: accepted), the trainer mock and the printed text of a resume from a run saved with ``saved``."""
        import torch

        from core.pretraining_config import create_pretraining_config, load_config_yaml

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "output"
            source = out if inside else Path(tmp) / "earlier_run"
            source.mkdir()
            values = load_config_yaml("core/pretraining_config_fast.yaml")
            config = create_pretraining_config(**{**values, **saved})
            checkpoint = source / "epoch-008.ckpt"
            torch.save({"hyper_parameters": {"config": vars(config)},
                        "lr_schedulers": [{"base_lrs": [config.lr]}]}, checkpoint)
            argv = ["train_pretrain", "--config-yaml-path", "core/pretraining_config_fast.yaml", "--output-dir", str(out),
                    *(["--resume-latest"] if latest else ["--ckpt-path", str(checkpoint)]), *extra]
            text = io.StringIO()
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                train_pretrain, "train_universal_pretraining"
            ) as training, contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
                training.return_value = (mock.sentinel.model, mock.sentinel.trainer)
                try:
                    train_pretrain.main()
                    code = None
                except SystemExit as exit_:
                    code = exit_.code
            return code, training, text.getvalue()

    def test_a_run_resumes_only_with_its_own_seed_and_epoch_count(self):
        saved = {"seed": 43, "max_epochs": 10}
        same = ("--max-epochs", "10", "--seed", "43")
        for latest in (True, False):                               # RESUME=1, and CKPT inside the output directory
            code, training, text = self._resume(saved, *same, latest=latest)
            self.assertIsNone(code, text)
            training.assert_called_once()
            for extra, expected in (((), ("seed 43, the requested seed is 42", "spans 10 epochs, the requested max_epochs is 3")),
                                    (("--max-epochs", "10", "--seed", "44"), ("seed 43, the requested seed is 44",)),
                                    (("--max-epochs", "20", "--seed", "43"), ("spans 10 epochs, the requested max_epochs is 20",))):
                code, training, text = self._resume(saved, *extra, latest=latest)
                self.assertEqual(code, 2, text)
                training.assert_not_called()
                for part in expected:
                    self.assertIn(part, text)

    def test_continuing_another_runs_checkpoint_warns_about_seed_and_epoch_count(self):
        code, training, text = self._resume({"seed": 43, "max_epochs": 10}, "--max-epochs", "20", "--seed", "44",
                                            inside=False, latest=False)
        self.assertIsNone(code, text)                              # a forced scaling continuation takes this path too
        training.assert_called_once()
        self.assertRegex(text, r"WARNING: .*seed 43, the requested seed is 44.*spans 10 epochs, the requested max_epochs is 20")


if __name__ == "__main__":
    unittest.main()
