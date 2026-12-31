import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from core import train_pretrain

GOOD_NAME = "261221_cleanctl_baseline_30m_s42_ep100_clean"
REPO = Path(__file__).resolve().parents[1]


def _args(*extra):
    return train_pretrain.build_arg_parser().parse_args(
        ["--config-yaml-path", "core/pretraining_config_fast.yaml", *extra]
    )


class WandbRunNameCliTest(unittest.TestCase):
    def test_flag_defaults_to_none_and_strips(self):
        self.assertIsNone(_args().wandb_run_name)
        self.assertEqual(_args("--wandb-run-name", f"  {GOOD_NAME} ").wandb_run_name, GOOD_NAME)

    def test_empty_name_is_refused(self):
        for text in ("", "   "):
            with redirect_stdout(io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit):
                    _args("--wandb-run-name", text)

    def test_override_replaces_yaml_name_only_when_given(self):
        config = {"wandb_run_name": "scale-30m"}
        out = train_pretrain.apply_cli_overrides(dict(config), _args(), None)
        self.assertEqual(out["wandb_run_name"], "scale-30m")
        out = train_pretrain.apply_cli_overrides(dict(config), _args("--wandb-run-name", GOOD_NAME), None)
        self.assertEqual(out["wandb_run_name"], GOOD_NAME)

    def _run_main(self, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["train_pretrain", "--config-yaml-path", "core/pretraining_config_fast.yaml",
                    "--output-dir", str(Path(tmp) / "out"), *extra]
            out = io.StringIO()
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                train_pretrain, "train_universal_pretraining"
            ) as training, redirect_stdout(out):
                training.return_value = (mock.sentinel.model, mock.sentinel.trainer)
                train_pretrain.main()
        return training.call_args.kwargs, out.getvalue()

    def test_main_forwards_cli_name_without_warning(self):
        kwargs, text = self._run_main("--wandb-run-name", GOOD_NAME)
        self.assertEqual(kwargs["wandb_run_name"], GOOD_NAME)
        self.assertEqual(kwargs["config"].wandb_run_name, GOOD_NAME)
        self.assertNotIn("WARNING: no --wandb-run-name", text)

    def test_main_without_flag_keeps_yaml_name_and_warns(self):
        kwargs, text = self._run_main()
        self.assertTrue(kwargs["wandb_run_name"])
        self.assertNotEqual(kwargs["wandb_run_name"], GOOD_NAME)
        self.assertIn("WARNING: no --wandb-run-name", text)
        self.assertIn(repr(kwargs["wandb_run_name"]), text)

    def test_warning_lines(self):
        on = SimpleNamespace(use_wandb=True, wandb_run_name="scale-30m")
        off = SimpleNamespace(use_wandb=False, wandb_run_name="scale-30m")
        self.assertEqual(train_pretrain.wandb_naming_warnings(off, None, {}), [])
        self.assertEqual(train_pretrain.wandb_naming_warnings(on, GOOD_NAME, {}), [])
        self.assertEqual(
            train_pretrain.wandb_naming_warnings(on, "261221_exp_arm_30m_s42_ep10_cur_aborted", {}), [])
        self.assertIn("does not match", train_pretrain.wandb_naming_warnings(on, "my_run", {})[0])
        self.assertIn("scale-30m", train_pretrain.wandb_naming_warnings(on, None, {})[0])
        lines = train_pretrain.wandb_naming_warnings(on, GOOD_NAME, {"WANDB_NAME": "x"})
        self.assertEqual(len(lines), 1)
        self.assertIn("WANDB_NAME is ignored", lines[0])

    def test_logger_gets_the_name_and_reports_group_and_tags(self):
        config = SimpleNamespace(use_wandb=True)
        env = {"WANDB_RUN_GROUP": "cleanctl", "WANDB_TAGS": "30m,s42"}
        out = io.StringIO()
        with mock.patch("core.train_pretrain.WandbLogger", return_value="wandb") as factory, \
                mock.patch.dict("os.environ", env), redirect_stdout(out):
            train_pretrain.create_experiment_logger(
                config, project="p", run_name=GOOD_NAME, output_dir="/tmp/out")
        self.assertEqual(factory.call_args.kwargs["name"], GOOD_NAME)
        self.assertIn("group=cleanctl", out.getvalue())
        self.assertIn("tags=30m,s42", out.getvalue())


@unittest.skipUnless(shutil.which("make"), "make is not installed")
class MakeRunNameTest(unittest.TestCase):
    def _plan(self, *variables):
        result = subprocess.run(
            ["make", "-n", "train", "GPU=0", "CONFIG=f", *variables],
            cwd=REPO, capture_output=True, text=True, check=True,
        )
        return result.stdout

    def test_run_name_is_passed_only_when_set(self):
        self.assertIn(f'--wandb-run-name "{GOOD_NAME}"', self._plan(f"RUN_NAME={GOOD_NAME}"))
        self.assertNotIn("--wandb-run-name", self._plan())
        self.assertNotIn("--wandb-run-name", self._plan("RUN_NAME="))

    def test_scale_run_passes_the_run_name_only_when_set(self):
        def plan(*variables):
            return subprocess.run(
                ["make", "-n", "scale-run", "SIZE=30m", "SEED=42", "LR=0.00025", "EPOCHS=2", "PLAN=1", *variables],
                cwd=REPO, capture_output=True, text=True, check=True,
            ).stdout
        self.assertIn(f'--wandb-run-name "{GOOD_NAME}"', plan(f"RUN_NAME={GOOD_NAME}"))
        self.assertNotIn("--wandb-run-name", plan())
        self.assertNotIn("--wandb-run-name", plan("RUN_NAME="))


if __name__ == "__main__":
    unittest.main()
