"""Offline checks for the matched H200 launcher and paired validation analysis."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import compare_matched as analysis
import launch_matched as launch


class MatchedLauncherTest(unittest.TestCase):
    def test_build_without_gpu_dependencies(self):
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys; sys.modules.update(torch=None, transformer_engine=None); "
                        "import launch_matched; launch_matched.build(sys.argv[1])"
                    ),
                    str(Path(td) / "matched.tar.gz"),
                ],
                cwd=launch.HERE,
                check=True,
            )

    def test_dry_run_and_cost_limit(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(
                sys, "argv", ["launch_matched.py", "--repo", "me/new", "--out", td]
            ),
            patch.object(launch, "HfApi") as client,
            patch.object(launch, "build", return_value="fixture"),
            redirect_stdout(io.StringIO()),
        ):
            api = client.return_value
            api.whoami.return_value = {"name": "me"}
            api.repo_exists.return_value = False
            api.list_jobs.return_value = []
            api.list_jobs_hardware.return_value = [
                SimpleNamespace(
                    name="h200",
                    unit_label="minute",
                    unit_cost_micro_usd=83_333,
                    availability="fixture",
                )
            ]
            api.model_info.return_value.siblings = [
                SimpleNamespace(rfilename="prepared/pack/train/aa.bin")
            ]
            api.get_credits.return_value.balance_usd = 10
            launch.main()
            self.assertEqual(api.model_info.call_count, 2)
            sys.argv.append("--execute")
            api.get_credits.return_value.balance_usd = 9
            with self.assertRaisesRegex(ValueError, "cap"):
                launch.main()
            api.create_repo.assert_not_called()
            api.run_job.assert_not_called()


class MatchedComparisonTest(unittest.TestCase):
    def test_site_weighting_pairing_and_intervals(self):
        # Protein lengths differ. All three paired draws have known site weights.
        counts = np.array([1, 3])
        draws = np.array([[0, 0], [0, 1], [1, 1]])
        row = {}
        sums = np.array([[1.0, 6.0], [2.0, 6.0]])
        analysis._metrics(row, sums, counts, draws, counts[draws].sum(1))
        self.assertAlmostEqual(row["bf16_nll"], 1.75)
        self.assertAlmostEqual(row["fp8_minus_bf16"], 0.25)
        self.assertAlmostEqual(row["fp8_minus_bf16_ci_low"], 0.0125)
        self.assertAlmostEqual(row["fp8_minus_bf16_ci_high"], 0.9625)

    def test_two_stages_and_mismatches(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(analysis, "RESAMPLES", 12),
        ):
            root = Path(td)
            counts = np.array([28] * 982 + [27] * 320)
            for i, stage in enumerate(("first", "second")):
                low, high = analysis.ENDPOINTS[i : i + 2]
                offset = 1499 if i else 0
                for arm, recipe in analysis.RECIPES.items():
                    sig = {
                        "stage": stage,
                        "arm": "mlm",
                        "precision": arm,
                        "recipe": recipe,
                        "seed": 7,
                        "batch": 147456,
                        "parent_step": offset,
                        "tokens": high[0],
                        "preset": {},
                        "batch_hash": "b" * 64,
                        "init_hash": "a" * 64,
                        "group_length": 16,
                        "pack": stage,
                        "source": stage,
                        "schedule": "fixture",
                        "loss_version": 10,
                    }
                    points = []
                    for pct in analysis.PERCENT:
                        loss = 3.0 - (i + pct / 100) * (0.20 if arm == "bf16" else 0.19)
                        points.append(
                            {
                                "tokens": low[0]
                                + ((high[0] - low[0]) * pct + 99) // 100,
                                "proteins": low[1] + (high[1] - low[1]) * pct // 100,
                                "step": offset + (5984 if i else 1499) * pct // 100,
                                "masked_nll": loss,
                                "nll_by_protein": (counts * loss).tolist(),
                            }
                        )
                    curve = {
                        "protocol": 1,
                        "split": "valid",
                        "seed": 91,
                        "signature": sig,
                        "points": points,
                        "mask_hash": "c" * 64,
                        "masked_by_protein": counts.tolist(),
                    }
                    path = root / arm / stage / "validation_curve.json"
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps(curve))
            result = analysis.compare(root)
            self.assertEqual(result["points"], 45)
            self.assertEqual(result["final"]["fp8_step"], 7483)
            self.assertAlmostEqual(result["at_one_million"]["fp8_minus_bf16"], 0.01)
            self.assertAlmostEqual(result["final"]["fp8_minus_bf16"], 0.02)

            path = root / "fp8/second/validation_curve.json"
            original = path.read_text()
            for key in ("batch_hash", "init_hash", "mask_hash", "step"):
                with self.subTest(key=key):
                    curve = json.loads(original)
                    if key == "step":
                        curve["points"][-1][key] += 1
                    elif key == "mask_hash":
                        curve[key] = "d" * 64
                    else:
                        curve["signature"][key] = "d" * 64
                    path.write_text(json.dumps(curve))
                    with self.assertRaises(ValueError):
                        analysis.compare(root)


if __name__ == "__main__":
    unittest.main()
