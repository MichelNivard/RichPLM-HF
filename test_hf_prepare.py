"""Offline checks for the five-loss default and explicit seven-loss preparation."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import hf_prepare as prep
import hf_stage
import launch


class PreparationTest(unittest.TestCase):
    def prepare(self, requested, produced):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("catalog", "pool", "screen"):
                (root / name).mkdir()
                (root / name / "manifest.json").write_text("{}")
            (root / "screen" / "blocked.npy").touch()
            catalog = root / "catalog"
            manifest = {
                "cs219_states": 219,
                "joint_loss_version": prep.PROFILE_VERSION if produced else prep.LOSS_VERSION,
                "splits": {"train": {"rows": prep.N}},
            }
            if produced:
                manifest["profiles"] = {"coverage": {}}

            def run(script, *args):
                if script == "cohort.py":
                    args[2].mkdir(parents=True)
                    (args[2] / "manifest.json").write_text(json.dumps(manifest))

            argv = ["hf_prepare.py", str(root), str(catalog)]
            if requested:
                argv.append("--profiles")
            with (
                patch.object(sys, "argv", argv),
                patch.object(prep, "run", side_effect=run) as commands,
                patch.object(prep, "sha256", return_value=prep.HOLDOUT),
                patch.object(prep.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)),
                patch.object(prep.subprocess, "check_output", return_value="fixture"),
                redirect_stdout(io.StringIO()),
            ):
                prep.main()
            calls = {call.args[0]: call.args[1:] for call in commands.call_args_list}
            self.assertIn("screen.py", calls)
            cohort = calls["cohort.py"]
            if requested:
                self.assertEqual(
                    calls["profiles.py"], (root / "profiles", "--revision", prep.PROFILE_REVISION)
                )
                self.assertEqual(cohort[cohort.index("--profiles") + 1], root / "profiles")
            else:
                self.assertNotIn("profiles.py", calls)
                self.assertNotIn("--profiles", cohort)

    def test_profiles_opt_in(self):
        for requested in (False, True):
            with self.subTest(profiles=requested):
                self.prepare(requested, requested)
                with self.assertRaisesRegex(ValueError, "joint protocol"):
                    self.prepare(requested, not requested)

    def test_launcher_passes_profiles_only_on_request(self):
        for requested in (False, True):
            argv = ["launch.py", "cpu", "--repo", "me/out", "--mmseqs", __file__, "--execute"]
            if requested:
                argv.append("--profiles")
            with (
                self.subTest(profiles=requested),
                patch.object(sys, "argv", argv),
                patch.object(launch, "HfApi") as client,
                patch.object(hf_stage, "HfApi", client),
                patch.object(hf_stage, "get_token", return_value="fixture"),
                patch.object(launch, "stage", return_value=("rev", "digest")),
                patch.object(launch, "sha256", return_value=prep.HOLDOUT),
                redirect_stdout(io.StringIO()),
            ):
                api = client.return_value
                api.whoami.return_value = {"name": "me"}
                api.list_jobs.return_value = []
                api.get_credits.return_value.balance_usd = 24
                api.list_jobs_hardware.return_value = [
                    SimpleNamespace(
                        name="cpu-xl",
                        unit_label="minute",
                        unit_cost_micro_usd=16667,
                        unit_cost_usd=0.016667,
                    )
                ]
                launch.main()
                env = api.run_job.call_args.kwargs["env"]
                self.assertEqual(env["RICHPLM_PROFILES"], "1" if requested else "0")

    def test_no_override_of_frozen_pack(self):
        with (
            patch.object(sys, "argv", ["launch.py", "gpu", "--repo", "me/out", "--profiles"]),
            patch.object(launch, "HfApi") as client,
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            launch.main()
        client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
