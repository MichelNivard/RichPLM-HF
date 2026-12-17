"""Offline checks for serial benchmark plans and the H200 budget guard."""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import launch_speed as launcher
import speed


class SpeedPlanTest(unittest.TestCase):
    def plan(self, ngc, trials=""):
        image = launcher.NGC_IMAGE if ngc else launcher.PYTORCH_IMAGE
        env = {
            "OUTPUT_REPO": launcher.REPO,
            "CODE_REV": "fixture",
            "BENCH_IMAGE": image,
            "TOTAL_MINUTES": "48",
            "RICHPLM_START_EPOCH": str(int(speed.time.time())),
            "TRIALS": trials,
        }
        names = []

        def worker(cmd, timeout, check):
            self.assertFalse(check)
            self.assertLessEqual(timeout, 560)
            name = cmd[-1]
            names.append(name)
            kind, _, budget = speed.split_trial(name)
            row = {
                "name": name,
                "precision": speed.precision(kind),
                "budget": budget,
                "batch_hash": "fixture",
                "stable": True,
                "residues_s": 100,
                "end_loss": 2.6,
                "final_nll": 2.6,
                "warmup_seconds": 1,
            }
            speed.store(speed.ROOT / "speed" / (name + ".json"), row)
            return SimpleNamespace(returncode=0)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(speed, "ROOT", Path(tmp)),
            patch.dict(os.environ, env),
            patch.object(speed.torch.cuda, "device_count", return_value=1),
            patch.object(speed.torch.cuda, "get_device_name", return_value="H200"),
            patch.object(
                speed.importlib.util, "find_spec", return_value=True if ngc else None
            ),
            patch.object(speed, "prepare"),
            patch.object(speed, "upload"),
            patch.object(speed.subprocess, "run", side_effect=worker),
            redirect_stdout(io.StringIO()),
        ):
            speed.run()
        return names

    def test_both_bf16_controls_first(self):
        for ngc in (True, False):
            with self.subTest(ngc=ngc):
                names = self.plan(ngc)
                self.assertEqual(names[:2], ["native", "bf16"])
                self.assertEqual(len(names), 10)
                self.assertEqual(len(set(names)), 10)
                self.assertEqual(any(s.startswith("te_") for s in names), ngc)
                for name in names[:2]:
                    self.assertEqual(speed.split_trial(name), (name, False, 98_304))

    def test_requested_order_without_extra_trials(self):
        self.assertEqual(self.plan(False, "torchao,bf16"), ["torchao", "bf16"])

    def test_paired_precision_and_budget(self):
        for block in ("te_fused", "te_flash", "te_fast", "te_slim"):
            for suffix, budget in (("", 98_304), ("_large", 147_456)):
                for mode, precision in (("", "fp8"), ("_bf16", "bf16")):
                    kind, compiled, tokens = speed.split_trial(block + mode + suffix)
                    self.assertEqual(speed.precision(kind), precision)
                    self.assertFalse(compiled)
                    self.assertEqual(tokens, budget)

    def test_invalid_trials_rejected_before_authentication(self):
        for trials in ("native,native", "native,,bf16", "../bf16", "native;other"):
            with (
                self.subTest(trials=trials),
                patch.object(sys, "argv", ["launch_speed.py", "--trials", trials]),
                patch.object(launcher, "HfApi") as api,
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                launcher.main()
            api.assert_not_called()


class SpeedBudgetTest(unittest.TestCase):
    def test_failed_job_reduces_next_timeout(self):
        job = SimpleNamespace(
            status=SimpleNamespace(stage="ERROR", message=""),
            started_at=True,
            durations=SimpleNamespace(running_secs=1800),
            environment={"OUTPUT_REPO": launcher.REPO, "PHASE": "speed"},
            flavor="h200",
        )
        with (
            patch.object(sys, "argv", ["launch_speed.py", "--retry", "--execute"]),
            patch.object(launcher, "HfApi") as client,
            patch.object(launcher, "get_token", return_value="fixture"),
            patch.object(launcher, "build", return_value="fixture"),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            api = client.return_value
            api.whoami.return_value = {"name": launcher.REPO.split("/")[0]}
            api.list_jobs.return_value = [job]
            api.list_jobs_hardware.return_value = [
                SimpleNamespace(
                    name="h200",
                    unit_label="minute",
                    unit_cost_micro_usd=83_333,
                    availability="fixture",
                )
            ]
            api.get_credits.return_value.balance_usd = 10
            api.repo_exists.return_value = True
            api.model_info.return_value.private = True
            api.model_info.return_value.siblings = [
                SimpleNamespace(rfilename="source/speed.tar.gz")
            ]
            launcher.main()
            self.assertEqual(api.run_job.call_args.kwargs["timeout"], "38m")
            job.durations.running_secs = 70 * 60
            with self.assertRaises(SystemExit):
                launcher.main()
            api.run_job.assert_called_once()

    def test_retry_budget(self):
        job = SimpleNamespace(
            status=SimpleNamespace(stage="ERROR", message=""),
            started_at=True,
            durations=SimpleNamespace(running_secs=61),
            environment={"PHASE": "speed", "TIME_LIMIT_MIN": "48"},
            flavor="h200",
        )
        self.assertLessEqual(
            (launcher.MAX_MINUTES + launcher.RESERVE) * launcher.PRICE, 6_000_000
        )
        self.assertEqual(launcher.prior_cost([job]), 4 * launcher.PRICE)
        job.durations = None
        self.assertEqual(launcher.prior_cost([job]), 50 * launcher.PRICE)
        job.started_at = False
        job.status.message = "Job image specification error: test"
        self.assertEqual(launcher.prior_cost([job]), 0)
        for stage in ("RUNNING", "SCHEDULING", "COMPLETED"):
            job.status.stage = stage
            with self.assertRaises(ValueError):
                launcher.prior_cost([job])


if __name__ == "__main__":
    unittest.main()
