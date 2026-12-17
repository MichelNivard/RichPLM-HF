"""CPU tests for the matched HF batch choice using simulated trial files."""

import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import hf_calibrate as hf
import hf_compare
import hf_stage
import hf_train
import sweep
from protocol import CS219_STATES, LOSS_VERSION, PROFILE_NAMES, PROFILE_VERSION


class CalibrationTest(unittest.TestCase):
    def calibrate(self, outcomes=(), *, deadline=None, gpu="fixture"):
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
                    "gpu": gpu,
                    "tiny": False,
                    "compile": row["compile"],
                    **({"compile_mode": row["compile_mode"]} if "compile_mode" in row else {}),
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
            return hf.calibrate(None, None, Path(tmp), {}, gpu_name=gpu, deadline=deadline)

    def test_h200_compiles_both_arms_even_after_memory_fallback(self):
        for outcomes, batch in (((), 147_456), (("safe", "safe", "oom"), 98_304)):
            confirmed = self.calibrate(outcomes, gpu="NVIDIA H200")
            self.assertEqual(self.calls[0], (147_456, "joint"))
            self.assertEqual(self.calls[-3:], [(batch, "joint"), (batch, "joint"), (batch, "mlm")])
            for row in confirmed.values():
                self.assertTrue(row["compile"])
                self.assertEqual(row["compile_mode"], "blocks")
        self.assertEqual(hf.batch_grid("NVIDIA A100-SXM4-80GB"), hf.GRID)

    def test_h200_promoted_plan_and_validation_require_matching_compilation(self):
        confirmed = self.calibrate(gpu="NVIDIA H200")
        identity = {"pack": "a", "geo": "b", "loss_version": LOSS_VERSION}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sweep, "identify", return_value=identity),
            patch.object(hf, "Corpus"),
        ):
            pack = Path(tmp)
            geo = pack / "geometry"
            geo.mkdir()
            manifest = {
                "cs219_states": CS219_STATES,
                "selection": {},
                "splits": {"train": {"tokens": 512}},
            }
            for folder in (pack, geo):
                sweep.write(folder / "manifest.json", {})
            plan = hf.promote(pack, geo, pack, identity, manifest, {}, np.array([512]), confirmed)
            self.assertEqual(plan["loss_version"], LOSS_VERSION)
            self.assertEqual(manifest["selection"]["settings"]["loss_version"], LOSS_VERSION)
            self.assertEqual(plan["compile_mode"], "blocks")
            self.assertTrue(plan["compile"])
            self.assertEqual(manifest["selection"]["settings"]["compile_mode"], "blocks")
            self.assertEqual(manifest["selection"]["batch_sweep"]["grid"][0], 147_456)
        shared = {
            "protocol": 1,
            "split": "valid",
            "seed": 91,
            "masked_by_protein": [1],
            "mask_hash": "a" * 64,
            "points": [{}] * 23,
        }
        sig = dict(plan, preset={"layers": 16}, seed=7, pairs=256)
        mlm = dict(shared, signature=dict(sig, arm="mlm"))
        joint = dict(shared, signature=dict(sig, arm="joint", distance_mode="full"))
        hf_compare.check_inputs(plan, mlm, joint)
        hf_train.check_signature(joint["signature"], "joint", plan)
        joint["signature"]["compile_mode"] = "encoder"
        with self.assertRaisesRegex(ValueError, "training settings"):
            hf_compare.check_inputs(plan, mlm, joint)
        with self.assertRaisesRegex(ValueError, "production plan"):
            hf_train.check_signature(joint["signature"], "joint", plan)

    def test_comparison_and_resume_require_the_calibrated_loss_version(self):
        for version, count in ((LOSS_VERSION, 5), (PROFILE_VERSION, 7)):
            plan = {
                "loss_version": version,
                "gpu": "fixture",
                "gpus": 1,
                "compile": False,
                "batch": 512,
                "rows": 100,
                "tokens": 51_200,
                "optimizer_updates": 100,
                "pack": "a" * 64,
                "geo": "b" * 64,
            }
            shared = {
                "protocol": 1,
                "split": "valid",
                "seed": 91,
                "masked_by_protein": [1],
                "mask_hash": "f" * 64,
                "points": [
                    {
                        "step": n,
                        "tokens": n * 512,
                        "proteins": n,
                        "nll_by_protein": [2.5],
                        "masked_nll": 2.5,
                    }
                    for n in hf_compare.PERCENT
                ],
            }
            sig = dict(plan, preset={"layers": 16}, seed=7, pairs=256)
            mlm = dict(shared, signature=dict(sig, arm="mlm"))
            joint = dict(shared, signature=dict(sig, arm="joint", distance_mode="full"))
            summary, _ = hf_compare.compare(plan, mlm, joint)
            self.assertEqual(len(summary["joint_terms"]), count)
            hf_train.check_signature(joint["signature"], "joint", plan)
            joint["signature"]["loss_version"] = LOSS_VERSION if count == 7 else PROFILE_VERSION
            with self.assertRaisesRegex(ValueError, "loss_version"):
                hf_compare.check_inputs(plan, mlm, joint)
            with self.assertRaisesRegex(ValueError, "production plan"):
                hf_train.check_signature(joint["signature"], "joint", plan)

    def test_preflight_reads_profiles_only_for_opted_in_packs(self):
        for mode in ("plain", "dormant", "active"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                pack = root / "pack"
                geo = pack / "geometry"
                geo.mkdir(parents=True)
                source = {"seed": 7}
                for name in ("pool", "catalog", "screen"):
                    path = root / (name + ".json")
                    sweep.write(path, {})
                    source[name] = hf.sha256(path)
                np.array([0], dtype="<i4").tofile(pack / "source_rows.bin")
                manifest = {
                    "selection": {"kind": "calibration", "source": source},
                    "rows_sha256": hf.sha256(pack / "source_rows.bin"),
                    "cs219_states": CS219_STATES,
                    "splits": {},
                }
                coverage, checksums = {}, {}
                if mode != "plain":
                    source["profiles"] = {"revision": "fixture"}
                    manifest["profiles"] = {**source["profiles"], "coverage": coverage}
                if mode == "active":
                    manifest["joint_loss_version"] = PROFILE_VERSION
                for split in ("train", "valid", "test"):
                    folder = pack / split
                    folder.mkdir()
                    manifest["splits"][split] = {"tokens": 512, "rows": 1}
                    np.array([0, 512], dtype="<i8").tofile(folder / "offsets.bin")
                    for track in ("aa", "cs219", "ss"):
                        (folder / (track + ".bin")).write_bytes(bytes(512))
                    (geo / (split + ".ptr")).write_bytes(bytes(8))
                    (geo / (split + ".xyz")).write_bytes(bytes(512 * 3 * 2))
                    checksums[split] = [hf.sha256(geo / f"{split}.{ext}") for ext in ("ptr", "xyz")]
                    # The dormant case deliberately has metadata but no payloads.
                    if mode == "active":
                        coverage[split] = {}
                        for name in PROFILE_NAMES:
                            coverage[split][name] = {"stored": 512, "eligible": 512}
                            stem = folder / (name + "_profile")
                            stem.with_suffix(".ptr").write_bytes(bytes(8))
                            np.full(512, 2, dtype="<i4").tofile(stem.with_suffix(".i32"))
                            stem.with_suffix(".u8").write_bytes((b"\xff" + bytes(19)) * 512)
                sweep.write(pack / "manifest.json", manifest)
                digest = hf.sha256(pack / "manifest.json")
                sweep.write(geo / "manifest.json", {"pack_sha256": digest, "sha256": checksums})
                inventory = {
                    str(p.relative_to(root)): {"bytes": p.stat().st_size, "sha256": hf.sha256(p)}
                    for p in root.rglob("*")
                    if p.is_file()
                }
                sweep.write(root / "inventory.json", inventory)
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(hf_train.verify_pack(root), pack)
                identity = sweep.identify(pack, geo)
                version = PROFILE_VERSION if mode == "active" else LOSS_VERSION
                self.assertEqual(identity["loss_version"], version)
                m, geom, lengths = hf.preflight(pack, geo, identity)
                confirmed = self.calibrate()
                plan = hf.promote(pack, geo, root, identity, m, geom, lengths, confirmed)
                self.assertEqual(plan["loss_version"], version)
                frozen = sweep.read(pack / "manifest.json")
                self.assertEqual(hf.pack_loss_version(frozen), version)
                if mode == "active":
                    # Previously promoted v10 manifests predate the opt-in key.
                    del frozen["joint_loss_version"]
                    self.assertEqual(hf.pack_loss_version(frozen), PROFILE_VERSION)

    def test_h200_image_and_price_guard(self):
        with (
            patch.object(hf_stage, "HfApi") as cls,
            patch.object(hf_stage, "get_token", return_value="fixture"),
            redirect_stdout(io.StringIO()),
        ):
            api = cls.return_value
            hw = SimpleNamespace(
                name="h200", unit_label="minute", unit_cost_micro_usd=83_333, unit_cost_usd=0.083333
            )
            api.list_jobs_hardware.return_value = [hw]
            api.whoami.return_value = {"name": "fixture"}
            api.get_credits.return_value.balance_usd = 10
            args = ("fixture/out", "gpu", "rev", "sha", 58)
            hf_stage.submit(*args, pack_rev="pack", gpu_flavor="h200")
            job = api.run_job.call_args.kwargs
            self.assertEqual(job["image"], "nvcr.io/nvidia/pytorch:25.06-py3")
            self.assertIn("unset PIP_CONSTRAINT", job["command"][-1])
            hw.unit_cost_micro_usd += 1
            with self.assertRaisesRegex(ValueError, "hardware pricing"):
                hf_stage.submit(*args, pack_rev="pack", gpu_flavor="h200")
            api.run_job.assert_called_once()

    def test_default_and_generic_grid(self):
        confirmed = self.calibrate()
        self.assertNotIn("compile_mode", confirmed["mlm"])
        self.assertIn(98_304, sweep.GRID)
        self.assertEqual(self.calls, [(98_304, "joint"), (98_304, "joint"), (98_304, "mlm")])
        self.assertEqual(
            {arm: r["batch"] for arm, r in confirmed.items()},
            {"mlm": 98_304, "joint": 98_304},
        )

    def test_both_arms_reconfirmed_after_memory_failure(self):
        confirmed = self.calibrate(["oom", "safe", "low_headroom", "safe", "safe", "oom"])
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
