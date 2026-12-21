"""Small offline regression tests for optional residue-level angle supervision."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from model import Preset, ProteinTransformer, load_checkpoint_model
from objectives import angle_loss, step_loss
from protocol import FOLDCOMP_WIDTHS, foldcomp_heads


NAMES = tuple(FOLDCOMP_WIDTHS)


def network(names=NAMES):
    torch.manual_seed(7)
    return ProteinTransformer(
        Preset(16, 1, 2, 32, 4), foldcomp_heads=names,
        bond_mean=[110, 117, 123], bond_std=[2, 1, 1.5],
    )


class FoldcompTest(unittest.TestCase):
    def test_torsion_wrap_nulls_and_padding(self):
        model = network()
        # A two-degree error across the wrap, one undefined slot, one padded residue.
        truth = torch.tensor([[[179., torch.nan], [41., 60.]]])
        valid = torch.tensor([[True, False]])
        rad = torch.full_like(truth, -179.).deg2rad()
        pred = torch.stack([rad.sin(), rad.cos()], -1).requires_grad_()
        for name in ("backbone_torsion", "sidechain_torsion"):
            loss, count = angle_loss(model, name, pred, truth, valid)
            self.assertEqual(int(count), 1)
            torch.testing.assert_close(loss, 1 - torch.tensor(2.).deg2rad().cos())
            torch.testing.assert_close(model.angle_degrees(name, pred), rad.rad2deg())
            grad, = torch.autograd.grad(loss, pred)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(grad.flatten()[2:].abs().sum(), 0)
            empty, n = angle_loss(model, name, pred, truth, torch.zeros_like(valid))
            self.assertEqual(float(empty.detach()), 0)
            self.assertEqual(int(n), 0)
            self.assertEqual(torch.autograd.grad(empty, pred)[0].abs().sum(), 0)

    def test_standardized_bonds_and_checkpoint(self):
        net = network()
        truth = torch.tensor([[[112., 119., torch.nan]]])
        prediction = torch.zeros_like(truth, requires_grad=True)
        loss, count = angle_loss(net, "bond_angle", prediction, truth, torch.ones((1, 1), dtype=bool))
        self.assertEqual(count, 2)
        torch.testing.assert_close(loss, torch.tensor(2.5))
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([[[-1., -2., 0.]]]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            for names in ((), ("bond_angle",), NAMES):
                net = network(names)
                ck = dict(architecture=net.preset.to_dict(), model_state_dict=net.state_dict())
                if names:
                    ck["signature"] = {"foldcomp_heads": list(names)}
                torch.save(ck, path)
                loaded, _ = load_checkpoint_model(path, "cpu")
                self.assertEqual(tuple(loaded.foldcomp_heads), names)
                if "bond_angle" in names:
                    pred = loaded.angle_degrees("bond_angle", torch.tensor([1., 2., -2.]))
                    torch.testing.assert_close(pred, torch.tensor([112., 119., 120.]))

    def test_matched_ablation_and_validation(self):
        self.assertEqual(foldcomp_heads(reversed(NAMES)), NAMES)
        with self.assertRaises(ValueError):
            foldcomp_heads(["bond_angle"] * 2)
        with self.assertRaises(ValueError):
            network(("typo",))
        aa = torch.arange(16).unsqueeze(0)
        valid = torch.ones_like(aa, dtype=torch.bool)
        control = network(())(aa, valid)["aa_logits"]
        for names in (("sidechain_torsion",), NAMES):
            model = network(names)
            out = model(aa, valid, objectives=names)
            torch.testing.assert_close(control, out["aa_logits"], atol=0, rtol=0)
            self.assertEqual(out["sidechain_torsion"].shape, (1, 16, 11, 2))
            with self.assertRaisesRegex(ValueError, "Foldcomp targets"):
                step_loss(model, (aa, valid, None, None), "mlm", 7, 0, 64)

    def test_rank_with_no_protein_has_zero_weight(self):
        model = network().eval()
        aa = torch.randint(0, 20, (1, 32))
        valid = torch.ones_like(aa, dtype=torch.bool)
        angles = {k: torch.rand(1, 32, w) * 10 + 110 for k, w in FOLDCOMP_WIDTHS.items()}
        batch = (aa, valid, aa, torch.randn(1, 32, 3), aa, None, angles)
        loss, reference = step_loss(model, batch, "joint", 7, 0, 64)
        grads = torch.autograd.grad(loss, tuple(model.parameters()))
        stats = []
        with torch.no_grad(), patch("objectives.dist.all_reduce", side_effect=lambda t: stats.append(t)):
            for rank in range(2):
                step_loss(model, batch, "joint", 7, 0, 64, shard=(rank, 2))
        with patch("objectives.dist.all_reduce", side_effect=lambda x: x.copy_(sum(stats))):
            for rank in range(2):
                local, metrics = step_loss(model, batch, "joint", 7, 0, 64, shard=(rank, 2))
                (local / 2).backward()
                for key in reference:
                    torch.testing.assert_close(metrics[key].float(), reference[key].float())
        for param, expected in zip(model.parameters(), grads):
            torch.testing.assert_close(param.grad, expected)


if __name__ == "__main__":
    unittest.main()
