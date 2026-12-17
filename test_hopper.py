"""Offline regression checks for GPU selection, compiler identity and calibration."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cohort import measured_budget
from protocol import H200_PADDED_TOKENS, LOSS_VERSION, compile_mode
import sweep
from train import default_budget


class HopperTest(unittest.TestCase):
    def test_device_policy(self):
        for gpu in ("NVIDIA H200", "NVIDIA H100 80GB HBM3"):
            self.assertEqual(compile_mode(gpu, True), "blocks")
            self.assertEqual(compile_mode(gpu, False), "eager")
        self.assertEqual(compile_mode("NVIDIA A100", True), "encoder")
        self.assertEqual(default_budget("NVIDIA H200", 1, False), 147_456)
        self.assertEqual(default_budget("NVIDIA H200", 4, True), 147_456)
        self.assertEqual(default_budget("NVIDIA H100", 1, True), 32_768)
        self.assertEqual(default_budget("NVIDIA A100", 1, False), 98_304)

    def test_preference_is_conditional_on_measured_joint_results(self):
        self.assertIn(H200_PADDED_TOKENS, sweep.GRID)
        small = dict(
            status="ok",
            gpu="NVIDIA H200",
            compile=False,
            per_gpu_s=100,
            per_gpu=32_768,
            batch=32_768,
        )
        large = dict(small, compile=True, per_gpu_s=95, per_gpu=147_456, batch=147_456)
        self.assertIs(sweep.choose([small, large]), large)
        for override in (
            dict(status="oom"),
            dict(status="low_headroom"),
            dict(per_gpu_s=94),
            dict(compile=False),
            dict(gpu="NVIDIA H100"),
        ):
            self.assertIs(sweep.choose([small, dict(large, **override)]), small)

    def test_explicit_control_modes(self):
        with tempfile.TemporaryDirectory() as tmp, patch("sweep.subprocess.Popen") as popen:
            popen.return_value.wait.return_value = 0
            for compiled in (True, False):
                row = dict(gpus=1, arm="joint", batch=147_456, compile=compiled)
                sweep.launch(Path(tmp), "pack", "geo", row, 14)
                self.assertEqual(
                    popen.call_args.args[0][-1], "--compile" if compiled else "--no-compile"
                )

    def test_both_arms_require_identical_compiler_path(self):
        with tempfile.TemporaryDirectory() as tmp, patch("cohort.steady_rate", return_value=100):
            root = Path(tmp)
            for arm in ("mlm", "joint"):
                (root / arm).mkdir()
                record = dict(
                    arm=arm,
                    device="cuda",
                    gpu="NVIDIA H200",
                    gpus=1,
                    tiny=False,
                    cohort_source={},
                    loss_version=LOSS_VERSION,
                    distance_mode="full",
                    batch=147_456,
                    compile=True,
                    compile_mode="blocks",
                    pack="p",
                    geo="g",
                )
                sweep.write(root / arm / "calibration.json", record)
            args = root, {}, 400, 0.9, 400, LOSS_VERSION, 48
            self.assertEqual(measured_budget(*args)[1]["settings"]["compile_mode"], "blocks")
            record.pop("compile_mode")
            sweep.write(root / "joint/calibration.json", record)
            with self.assertRaisesRegex(ValueError, "compiler"):
                measured_budget(*args)


if __name__ == "__main__":
    unittest.main()
