"""Offline launcher checks. Never authenticate or submit GPU work."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time
import unittest
from types import SimpleNamespace as Record
from unittest.mock import patch

import hf_stage
import hf90
import launch


class LauncherTest(unittest.TestCase):
    def setUp(self):
        client = self.enterContext(patch.object(launch, "HfApi"))
        self.enterContext(patch.object(hf_stage, "HfApi", client))
        self.enterContext(patch.object(hf_stage, "get_token", return_value="fixture"))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.api = client.return_value
        self.api.whoami.return_value = {"name": "me"}
        self.api.list_jobs.return_value = []
        self.api.repo_exists.return_value = False
        self.api.get_credits.return_value.balance_usd = 5
        self.api.model_info.return_value = Record(private=True, siblings=[], sha="initial")
        self.api.list_jobs_hardware.return_value = [
            Record(name="h200", unit_label="minute", unit_cost_micro_usd=83333, unit_cost_usd=0.083333)
        ]

    def launch(self, *args):
        with patch.object(sys, "argv", ["launch.py", "gpu", "--repo", "me/out", *args]):
            launch.main()

    def test_dry_run_and_budget(self):
        self.launch()
        for args in (("--max-usd", "0.5"), ("--losses", "1", "1"), ("--proteins", "0")):
            with self.assertRaises(SystemExit):
                self.launch("--execute", *args)
        self.api.create_repo.assert_not_called()
        self.api.run_job.assert_not_called()

    def test_stage_and_defaults(self):
        def inspect_bundle(**kwargs):
            with tarfile.open(kwargs["path_or_fileobj"]) as bundle:
                self.assertTrue({"hf_u90.sh", "hf90.py", "train.py", "uniref90.py",
                                 "hf_train.py", "protocol.py", "muon.py", "packed.py"} <= set(bundle.getnames()))
                for name in bundle.getnames():
                    if name.endswith(".py"):
                        compile(bundle.extractfile(name).read(), name, "exec")
            return Record(oid="code")

        self.api.upload_file.side_effect = inspect_bundle
        self.launch("--execute")
        self.api.create_repo.assert_called_once_with("me/out", private=True, repo_type="model", exist_ok=False)
        opts = self.api.run_job.call_args.kwargs
        self.assertEqual(opts["flavor"], "h200")
        self.assertEqual(opts["timeout"], "55m")
        self.assertEqual(opts["env"]["MODEL_SIZE"], "100m")
        self.assertEqual(opts["env"]["TRAIN_ROWS"], "100000")
        self.assertEqual(opts["env"]["LOSS_COUNTS"], "1 5 8")
        self.assertEqual(opts["env"]["CODE_REV"], "code")

    def test_resume_reuses_source_and_subtracts_spent_credit(self):
        env = dict(OUTPUT_REPO="me/out", PHASE="u90", CODE_REV="code", CODE_SHA="digest",
                   TRAIN_ROWS="20000", LOSS_COUNTS="5 8", TIME_LIMIT_MIN="55")
        self.api.list_jobs.return_value = [
            Record(flavor="h200", status=Record(stage="ERROR"), started_at=True,
                   durations=Record(running_secs=1200), url="fixture", environment=env)
        ]
        with self.assertRaises(SystemExit):
            self.launch("--resume", "--execute")
        with self.assertRaises(SystemExit):
            self.launch("--resume", "--execute", "--size", "600m", "--proteins", "20000", "--losses", "5", "8")
        self.launch("--resume", "--execute", "--proteins", "20000", "--losses", "5", "8")
        self.api.create_repo.assert_not_called()
        self.api.upload_file.assert_not_called()
        opts = self.api.run_job.call_args.kwargs
        self.assertEqual(opts["env"]["RESUME_REV"], "initial")
        self.assertEqual(opts["env"]["CODE_REV"], "code")
        self.assertEqual(opts["timeout"], "36m")

    def test_finished_model_must_match_peak_rates_and_batch(self):
        from model import Preset
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        preset = Preset.for_size("1b", 1024).to_dict()
        plan = dict(size="1b", context=1024, batch=23040, rows=100, tokens=22000,
                    peak_lr=8e-5, recipe=hf90.speedrun_settings("1b", "mixed"), pack="p", geo="g")
        sig = dict(preset=preset, losses=8, peak_lr=8e-5, batch=23040,
                   pack="p", geo="g", **plan["recipe"])
        last = dict(step=1, tokens=22000, proteins=100, masked_nll=2.7)
        with patch("torch.load") as load, patch("model.checkpoint_engram_width", return_value=128):
            for change in ({}, {"peak_lr": 1e-4}, {"muon_peak": .0032}, {"batch": 15360}):
                signature = sig | change
                load.return_value = dict(position=(1, 22000, 0, 1, 100), signature=signature,
                                         architecture=preset, model_state_dict={})
                curve = dict(points=[last], mask_hash="m", signature=signature)
                (root / "validation_curve.json").write_text(json.dumps(curve))
                if change:
                    with self.assertRaises(ValueError):
                        hf90.verify(root, plan, 8)
                else:
                    self.assertEqual(hf90.verify(root, plan, 8)["steps"], 1)

    def test_mixed_worker(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = root / "8"
        folder.mkdir()
        (folder / "final.pt").touch()
        with patch.object(hf90, "upload"), patch.object(hf90.subprocess, "Popen") as start:
            start.return_value.returncode = 0
            hf90.train("me/out", root / "pack", folder, 8, time.time() + 1800)
            cmd = start.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--backend") + 1], "mixed")
            self.assertNotIn("--compile", cmd)

    def test_hopper_presets_reach_worker_and_plan(self):
        for size, ctx, batch, adam, muon in (("400m", 768, 46080, 3e-4, .012),
                                            ("600m", 1024, 36864, 2.4e-4, .012),
                                            ("1b", 1024, 23040, 8e-5, .004)):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.api.upload_file.return_value = Record(oid="code")
                self.launch("--size", size, "--losses", "8", "--execute")
                env = self.api.run_job.call_args.kwargs["env"]
                self.assertEqual(env["MODEL_SIZE"], size)
                pack = root / "pack"
                (pack / "geometry").mkdir(parents=True)
                (pack / "geometry/manifest.json").write_text("{}")
                splits = dict(train=dict(proteins=100000, tokens=25_000_000), valid=dict(proteins=5000))
                (pack / "manifest.json").write_text(json.dumps(dict(max_length=ctx, splits=splits)))

                def start_worker(cmd):
                    folder = Path(cmd[4])
                    folder.mkdir()
                    (folder / "final.pt").touch()
                    return Record(poll=lambda: 0, returncode=0)

                with (patch.dict(os.environ, env, RICHPLM_START_EPOCH=str(time.time())),
                      patch("huggingface_hub.HfApi", return_value=self.api),
                      patch.object(hf90, "run") as build, patch.object(hf90, "upload"),
                      patch.object(hf90, "verify", return_value=dict(steps=1, mask_hash="m")),
                      patch.object(hf90.subprocess, "Popen", side_effect=start_worker) as start):
                    hf90.main(root)
                self.assertEqual(build.call_args.args[-1], ctx)
                cmd = start.call_args.args[0]
                self.assertEqual(cmd[cmd.index("--model-size") + 1], size)
                self.assertEqual(cmd[cmd.index("--padded-tokens") + 1], str(batch))
                plan = json.loads((root / "runs/plan.json").read_text())
                self.assertEqual((plan["size"], plan["context"], plan["batch"]), (size, ctx, batch))
                self.assertEqual((plan["peak_lr"], plan["recipe"]["muon_peak"]), (adam, muon))

    def test_worker_reuses_pack_and_skips_uploaded_model(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = dict(RICHPLM_START_EPOCH=str(time.time()), TIME_LIMIT_MIN="55",
                   OUTPUT_REPO="me/out", TRAIN_ROWS="100000", LOSS_COUNTS="1 5 8",
                   CODE_REV="code", RESUME_REV="")
        self.enterContext(patch.dict(os.environ, env))
        client = self.enterContext(patch("huggingface_hub.HfApi"))
        self.enterContext(patch("huggingface_hub.snapshot_download"))
        self.enterContext(patch.object(hf90, "upload"))
        self.enterContext(patch.object(hf90, "verify", return_value={"steps": 400, "mask_hash": "m"}))
        pack = root / "pack"
        (pack / "geometry").mkdir(parents=True)
        (pack / "geometry/manifest.json").write_text("{}")
        splits = dict(train=dict(proteins=100000, tokens=25_000_000), valid=dict(proteins=5000))
        (pack / "manifest.json").write_text(json.dumps(dict(max_length=512, splits=splits)))
        build = self.enterContext(patch.object(hf90, "run"))
        train = self.enterContext(patch.object(hf90, "train"))
        hf90.main(root)
        build.assert_called_once_with("uniref90.py", pack, "--limit", 105000,
                                      "--valid", 5000, "--context", 512)
        self.assertEqual([call.args[3] for call in train.call_args_list], [1, 5, 8])
        self.assertEqual(client.return_value.upload_file.call_args.kwargs["path_in_repo"],
                         "runs/summary.json")
        train.reset_mock()
        (root / "runs/1").mkdir()
        (root / "runs/1/final.pt").touch()
        os.environ["RESUME_REV"] = "resume"
        hf90.main(root)
        self.assertEqual([call.args[3] for call in train.call_args_list], [5, 8])
        (pack / "geometry/manifest.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "pack or plan changed"):
            hf90.main(root)


if __name__ == "__main__":
    unittest.main()
