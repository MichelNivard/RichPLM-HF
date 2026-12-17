"""CPU tests for the matched HF batch choice using simulated trial files."""

import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import hf_calibrate as hf
import sweep


class CalibrationTest(unittest.TestCase):
    def calibrate(self, outcomes=(), *, deadline=None):
        decisions = iter(outcomes)
        self.calls = []

        def launch(folder, pack, geo, row, minutes):
            batch = row["batch"]
            self.calls.append((batch, row["arm"]))
            result = next(decisions, "safe")
            if result in ("oom", "timeout", "failed"):
                return result
            fraction = 0.91 if result == "low_headroom" else 0.90
            start = 2 * batch
            interval = 100 if result == "short" else 3000
            sweep.write(
                folder / "calibration.json",
                {
                    "device": "cuda",
                    "gpu": "fixture",
                    "tiny": False,
                    "compile": False,
                    "arm": row["arm"],
                    "batch": batch,
                    "gpus": 1,
                    "distance_mode": "full",
                    "stress_tokens": start,
                    "steps": 30,
                    "tokens": start + 6 * interval,
                    "peak_fraction": fraction,
                    "peak_allocated_gib": 60,
                    "peak_reserved_gib": fraction * 80,
                    "elapsed_seconds": 183,
                },
            )
            (folder / "steps.jsonl").write_text(
                "".join(
                    json.dumps({"tokens": start + i * interval, "tokens_s": 100}) + "\n"
                    for i in range(1, 7)
                )
            )
            return "completed"

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sweep, "launch", launch),
            redirect_stdout(io.StringIO()),
        ):
            return hf.calibrate(None, None, Path(tmp), {}, deadline=deadline)

    def test_default_and_generic_grid(self):
        confirmed = self.calibrate()
        self.assertIn(98_304, sweep.GRID)
        self.assertEqual(
            self.calls, [(98_304, "joint"), (98_304, "joint"), (98_304, "mlm")]
        )
        self.assertEqual(
            {arm: r["batch"] for arm, r in confirmed.items()},
            {"mlm": 98_304, "joint": 98_304},
        )

    def test_both_arms_reconfirmed_after_memory_failure(self):
        confirmed = self.calibrate(
            ["oom", "safe", "low_headroom", "safe", "safe", "oom"]
        )
        self.assertEqual(
            [x[0] for x in self.calls],
            [98_304] + [65_536] * 2 + [32_768] * 3 + [16_384] * 3,
        )
        self.assertEqual({r["batch"] for r in confirmed.values()}, {16_384})

    def test_no_unsafe_or_unmeasured_promotion(self):
        with self.assertRaisesRegex(RuntimeError, "no batch"):
            self.calibrate(["oom"] * len(hf.GRID))
        for error in ("timeout", "failed", "short"):
            with (
                self.subTest(error=error),
                self.assertRaises((RuntimeError, ValueError)),
            ):
                self.calibrate([error])
            self.assertEqual(len(self.calls), 1)
        with self.assertRaisesRegex(RuntimeError, "too little time"):
            self.calibrate(deadline=time.monotonic())
        self.assertFalse(self.calls)


if __name__ == "__main__":
    unittest.main()
