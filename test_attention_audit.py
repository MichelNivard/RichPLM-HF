"""CPU tests for the isolated, non-mutating attention diagnostic."""

import json
import unittest
from unittest.mock import patch

import torch

from attention_audit import audit_attention
from model import Preset


class TestAttentionAudit(unittest.TestCase):
    def run_probe(self):
        before = torch.random.get_rng_state()
        report = audit_attention(
            64, length=16, device="cpu", preset=Preset(32, 2, 4, 128, 8)
        )
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        return json.loads(json.dumps(report))

    def test_padded_training(self):
        report = self.run_probe()
        self.assertEqual(report["status"], "observed", report)
        self.assertEqual(report["batch"], 4)
        self.assertEqual(report["head_dimension"], 8)
        self.assertEqual(report["dropout"], 0.1)
        self.assertIn("aten::scaled_dot_product_attention", report["operators"])
        self.assertIn(report["backend"], ("math", "flash_cpu"))

    def test_profiler_unavailable(self):
        with patch("torch.profiler.profile", side_effect=RuntimeError("restricted")):
            report = self.run_probe()
        self.assertEqual(report["status"], "unavailable")
        self.assertEqual(report["backend"], "unknown")


if __name__ == "__main__":
    unittest.main()
