"""Offline architecture, packing, compatibility and update checks."""

import copy
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from model import FlankMemory, Preset, ProteinTransformer, load_checkpoint_model
from muon import Hybrid
from objectives import step_loss
from packed import Flash, Packed, precision_ranges
from protocol import FOLDCOMP_WIDTHS, MODEL_SPECS, speedrun_settings


def segmented(q, k, v, cu, length):
    assert max(torch.diff(cu)) <= length
    result = []
    for lo, hi in zip(cu[:-1], cu[1:]):
        args = [x[lo:hi].transpose(0, 1) for x in (q, k, v)]
        result.append(F.scaled_dot_product_attention(*args, dropout_p=0.0).transpose(0, 1))
    return torch.cat(result)


class SpeedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = Packed(
            Preset(32, 2, 4, 128, 8),
            foldcomp_heads=tuple(FOLDCOMP_WIDTHS),
            bond_mean=[1, 2, 3],
            bond_std=[2, 3, 4],
            engram_width=4,
        )
        self.aa = torch.randint(0, 20, (4, 40))
        self.valid = torch.arange(40) < torch.tensor([40, 35, 18, 30])[:, None]
        self.aa[~self.valid] = 21
        self.model.layout = (
            self.valid.flatten().nonzero().flatten(),
            F.pad(self.valid.sum(1).cumsum(0), (1, 0)).int(),
        )

    def test_packed_matches_reference(self):
        reference = copy.deepcopy(self.model)
        reference.dense_pairs = False
        reference.encode = ProteinTransformer.encode.__get__(reference)
        xyz = torch.randn(4, 40, 3)
        xyz[1] = torch.nan
        xyz[2, 1:] = torch.nan
        ss = self.aa.masked_fill(~self.valid, -100)
        angles = {k: torch.randn(4, 40, n) for k, n in FOLDCOMP_WIDTHS.items()}
        angles["bond_angle"][:, 0] = torch.nan
        batch = self.aa, self.valid, ss, xyz, torch.full_like(ss, -100), None, angles
        with patch.object(Flash, "apply", segmented):
            a, p = step_loss(self.model, batch, "joint", 7, 42, 256, mlm_weight=0.2)
            b, q = step_loss(reference, batch, "joint", 7, 42, 256, mlm_weight=0.2)
            torch.testing.assert_close(p, q, atol=1e-5, rtol=1e-5)
            a.backward()
            b.backward()
            for table in (self.model.engram.near, self.model.engram.wide):
                self.assertGreater(torch.count_nonzero(table.weight.grad).item(), 0)
            for u, v in zip(self.model.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(u.grad, v.grad, atol=2e-6, rtol=2e-5)

    def test_no_cross_chain_attention(self):
        with patch.object(Flash, "apply", segmented):
            a = self.model.encode(self.aa, self.valid)
            self.aa[0] = 5
            b = self.model.encode(self.aa, self.valid)
        torch.testing.assert_close(a[1:], b[1:], atol=0, rtol=0)

    def test_long_context_keeps_chain_positions(self):
        for length in (768, 1024):
            net = Packed(Preset(16, 1, 2, 32, 4, length), engram_width=4)
            ids = torch.randint(0, 20, (2, length))
            valid = torch.arange(length) < torch.tensor([length, 19])[:, None]
            net.layout = (
                valid.flatten().nonzero().flatten(),
                torch.tensor([0, length, length + 19], dtype=torch.int32),
            )
            with torch.no_grad(), patch.object(Flash, "apply", segmented):
                packed = net.encode(ids, valid)
                native = net.eval().encode(ids, valid)
            torch.testing.assert_close(packed[valid], native[valid], rtol=1e-5, atol=1e-5)

    def test_flank_keys(self):
        ids = torch.tensor([[1, 2, 22, 3, 4], [5, 6, 21, 21, 21]])
        valid = ids != 21
        near, wide = FlankMemory.keys(ids, valid)
        self.assertEqual(near[0, 2], 2 * 22 + 3)
        self.assertEqual(wide[0, 2], ((1 * 22 + 2) * 22 + 3) * 22 + 4)
        self.assertEqual(near[0, 1], 1 * 22 + 21)
        self.assertEqual(near[1, 0], 20 * 22 + 6)
        ids[0, 2] = 9
        ids[1, 2:] = 7
        for a, b in zip((near, wide), FlankMemory.keys(ids, valid)):
            self.assertEqual(a[0, 2], b[0, 2])
            self.assertTrue(torch.equal(a[1], b[1]))
        ids[0, 3] = 8
        self.assertNotEqual(FlankMemory.keys(ids, valid)[1][0, 2], wide[0, 2])

    def test_flank_roundtrip(self):
        self.model.engram = FlankMemory(32, 64)
        self.aa[0, 1] = 22
        with patch.object(Flash, "apply", segmented):
            y = self.model.encode(self.aa, self.valid)
        with tempfile.TemporaryFile() as f:
            torch.save(
                dict(
                    architecture=self.model.preset.to_dict(),
                    signature={"engram": True},  # Original Speedrun format.
                    model_state_dict=self.model.state_dict(),
                ),
                f,
            )
            f.seek(0)
            loaded, _ = load_checkpoint_model(f, "cpu")
        torch.testing.assert_close(
            y[self.valid],
            loaded.encode(self.aa, self.valid)[self.valid],
            atol=1e-5,
            rtol=1e-5,
        )

    def test_all_presets(self):
        expected = {"100m": 64, "200m": 64, "400m": 64, "600m": 128, "1b": 128}
        self.assertEqual(MODEL_SPECS.keys(), expected.keys())
        with torch.device("meta"):
            for name, width in expected.items():
                settings = speedrun_settings(name, "packed")
                self.assertEqual(settings["engram_width"], width)
                preset = Preset.for_size(name, 512 if name == "600m" else 1024)
                net = ProteinTransformer(preset, engram_width=settings["engram_width"])
                self.assertEqual(len(net.encoder.layers), MODEL_SPECS[name].layers)
                self.assertEqual(net.encoder.layers[0].self_attn.dropout, 0)
                self.assertEqual(net.encoder.layers[0].dropout.p, 0)
                self.assertEqual(net.engram.near.weight.shape, (22**2, width))
                self.assertEqual(net.engram.wide.weight.shape, (22**4, width))
                self.assertEqual(net.engram.proj.weight.shape, (preset.width, 2 * width))
                self.assertIsNone(net.engram.proj.bias)

    def test_matching_initialization(self):
        for count in (1, 5, 8):
            torch.manual_seed(7)
            net = ProteinTransformer(
                self.model.preset,
                engram_width=4,
                foldcomp_heads=tuple(FOLDCOMP_WIDTHS) if count == 8 else (),
                bond_mean=[1, 2, 3],
                bond_std=[2, 3, 4],
            )
            for attr in ("engram", "encoder"):
                torch.testing.assert_close(
                    getattr(self.model, attr).state_dict(), getattr(net, attr).state_dict()
                )

    def test_old_checkpoint_and_wrong_width(self):
        net = ProteinTransformer(self.model.preset)
        self.assertIsNone(net.engram)
        state = dict(architecture=net.preset.to_dict(), model_state_dict=net.state_dict())
        with tempfile.TemporaryFile() as f:
            torch.save(state, f)
            f.seek(0)
            old, _ = load_checkpoint_model(f, "cpu")
            self.assertIsNone(old.engram)
            torch.testing.assert_close(
                net.eval().encode(self.aa, self.valid), old.encode(self.aa, self.valid)
            )
        state.update(
            signature=dict(engram=True, engram_width=128), model_state_dict=self.model.state_dict()
        )
        with tempfile.TemporaryFile() as f:
            torch.save(state, f)
            f.seek(0)
            with self.assertRaisesRegex(ValueError, "engram width"):
                load_checkpoint_model(f, "cpu")

    def test_rates_and_precision(self):
        opt = Hybrid(self.model, 0.0003, 0.012)
        scales = {id(p): g["lr_scale"] for g in opt.param_groups for p in g["params"]}
        self.assertEqual(scales[id(self.model.engram.near.weight)], 10)
        self.assertEqual(scales[id(self.model.engram.wide.weight)], 10)
        self.assertEqual(scales[id(self.model.engram.proj.weight)], 1)
        self.assertEqual(scales[id(self.model.aa.weight)], 3)
        self.assertNotIn(id(self.model.encoder.layers[0].linear1.weight), scales)
        for layers in (16, 32, 36):
            for progress in (0, 0.029, 0.80, 1):
                self.assertEqual(precision_ranges(progress, layers), [(0, layers, False)])
            self.assertEqual(
                precision_ranges(0.03, layers),
                [(0, 2, False), (2, layers - 2, True), (layers - 2, layers, False)],
            )
