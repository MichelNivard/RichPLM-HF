"""End-to-end CPU regression for matched objectives, masks and exact resume."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from evaluate import heldout_probes
from batches import Corpus
from protocol import LOSS_COUNTS, FOLDCOMP_WIDTHS, RUN_CONTEXT, model_batch, model_peak_lr, speedrun_settings
from test_uniref90 import fixture
import train
from uniref90 import build


class RecipesTest(unittest.TestCase):
    def test_calibrated_defaults(self):
        for size, batch, adam, muon in (
            ("100m", 98_304, 3e-4, 0.012),
            ("200m", 49_152, 3e-4, 0.012),
            ("400m", 46_080, 3e-4, 0.012),
            ("600m", 36_864, 2.4e-4, 0.012),
            ("1b", 23_040, 8e-5, 0.004),
        ):
            with self.subTest(size=size):
                self.assertEqual(model_batch(size), batch)
                self.assertEqual(model_peak_lr(size), adam)
                for backend in ("native", "packed", "mixed"):
                    self.assertEqual(speedrun_settings(size, backend)["muon_peak"], muon)

    def test_eight_loss_trainer_uses_new_batches_and_independent_peaks(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        fixture(root / "1.parquet", [41, 52, 33, 37, 46, 60])
        for size, batch, adam, muon in (
            ("400m", 46_080, 3e-4, 0.012),
            ("600m", 36_864, 2.4e-4, 0.012),
            ("1b", 23_040, 8e-5, 0.004),
        ):
            context = RUN_CONTEXT[size]
            pack = root / f"pack-{context}"
            if not pack.exists():
                build(pack, source=root, valid=2, context=context)
            folder = root / size
            with self.subTest(size=size), patch.object(sys, "argv", [
                "train.py", str(pack), str(folder), "--losses", "8", "--model-size", size,
                "--tiny", "--device", "cpu", "--log-every", "1",
            ]):
                train.main()
                state = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
                sig = state["signature"]
                self.assertEqual((sig["batch"], sig["peak_lr"], sig["muon_peak"]), (batch, adam, muon))
                self.assertEqual(state["optimizer"]["base_lr"], adam)
                self.assertEqual(state["optimizer"]["peak"], muon)
                for group in state["optimizer"]["adam"]["param_groups"]:
                    self.assertAlmostEqual(group["lr"], 0.1 * adam * group["lr_scale"])

    def test_one_pass(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        fixture(root / "1.parquet", [41, 52, 33, 37, 46, 60])
        pack = root / "data"
        build(pack, source=root, valid=2)
        a, b = heldout_probes(Corpus(pack, "valid", pack / "geometry"), 91)
        self.assertFalse(set(a.rows) & set(b.rows))

        def run(count, name, *extra):
            folder = root / str(name)
            with patch.object(sys, "argv", [
                "train.py", str(pack), str(folder), "--losses", str(count),
                "--tiny", "--device", "cpu", "--padded-tokens", "64", "--log-every", "1", *extra,
            ]):
                train.main()
            return folder

        masks = []
        for count in LOSS_COUNTS:
            folder = run(count, count)
            curve = json.loads((folder / "validation_curve.json").read_text())
            masks.append(curve["mask_hash"])
            self.assertEqual(curve["signature"]["losses"], count)
            self.assertEqual(curve["signature"]["engram_width"], 64)
            self.assertEqual(curve["signature"]["optimizer"], "muon-grouped-adamw-v1")
            self.assertEqual(curve["signature"]["muon_peak"], 0.012)
            self.assertEqual(curve["points"][-1]["proteins"], 4)
            self.assertEqual(curve["points"][-1]["tokens"], 176)
            for record in (folder / "steps.jsonl").read_text().splitlines():
                log = json.loads(record)
                expected = log["mlm"]
                if count != 1:
                    keys = ["3di", "cs219", "distance_global", "distance_long"]
                    if count == 8:
                        keys.extend(FOLDCOMP_WIDTHS)
                    expected = expected * 0.2 + sum(log[k] for k in keys) * 0.8 / len(keys)
                    if log["cs219_labels"] == 0:
                        self.assertEqual(log["cs219"], 0)
                self.assertAlmostEqual(log["total_loss"], expected, places=5)
        self.assertEqual(len(set(masks)), 1)
        resume = run(8, "resumed", "--chunk-steps", "2")
        self.assertFalse((resume / "final.pt").exists())
        with self.assertRaisesRegex(ValueError, "configuration"):
            run(5, "resumed")
        with (resume / "steps.jsonl").open("a") as log:
            log.write('{"step":3}\n{"step":')
        run(8, "resumed")
        log = (resume / "steps.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["step"] for line in log], [1, 2, 3, 4])
        ck = torch.load(resume / "final.pt", map_location="cpu", weights_only=True)
        full = torch.load(root / "8/final.pt", map_location="cpu", weights_only=True)
        self.assertEqual(ck["position"], (4, 176, 0, 4, 4))
        for key, tensor in ck["model_state_dict"].items():
            self.assertTrue(torch.equal(tensor, full["model_state_dict"][key]))
