"""Regression checks for the default joint loss and frozen profile experiments."""

import unittest

import torch

from model import Preset, ProteinTransformer
from objectives import step_loss
from protocol import CS219_STATES, LOSS_VERSION, PROFILE_VERSION, pack_loss_version


class JointProtocolTest(unittest.TestCase):
    def test_default_joint_is_the_average_of_five_terms(self):
        torch.manual_seed(7)
        model = ProteinTransformer(Preset(16, 1, 2, 32, 4))
        self.assertFalse(any("profile" in k for k in model.state_dict()))
        aa = torch.randint(20, (2, 48))
        valid = torch.ones_like(aa, dtype=torch.bool)
        batch = (aa, valid, aa, torch.randn(2, 48, 3), aa)
        loss, metrics = step_loss(model, batch, "joint", 7, 0, 64)
        terms = ("mlm", "3di", "cs219", "distance_global", "distance_long")
        torch.testing.assert_close(loss, sum(metrics[k] for k in terms) / 5)
        self.assertFalse(any("profile" in k for k in metrics))
        loss.backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in model.parameters()
            )
        )
        mlm, control = step_loss(model, batch[:2] + (None, None), "mlm", 7, 0, 64)
        self.assertEqual(set(control), {"mlm", "total_loss"})
        torch.testing.assert_close(mlm, control["mlm"])

    def test_profiles_require_opt_in_or_a_frozen_plan(self):
        pack = dict(cs219_states=CS219_STATES)
        self.assertEqual(pack_loss_version(pack), LOSS_VERSION)
        with self.assertRaisesRegex(ValueError, "require"):
            pack_loss_version(dict(pack, joint_loss_version=PROFILE_VERSION))
        pack["profiles"] = {"revision": "fixture"}
        self.assertEqual(pack_loss_version(pack), LOSS_VERSION)
        opted_in = dict(pack, joint_loss_version=PROFILE_VERSION)
        self.assertEqual(pack_loss_version(opted_in), PROFILE_VERSION)
        for version in (LOSS_VERSION, PROFILE_VERSION):
            plan = dict(kind="production", settings=dict(loss_version=version))
            self.assertEqual(pack_loss_version(dict(pack, selection=plan)), version)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            pack_loss_version(
                dict(pack, selection=plan, joint_loss_version=LOSS_VERSION)
            )


if __name__ == "__main__":
    unittest.main()
