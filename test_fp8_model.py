import importlib.util
import unittest

import torch

from fp8_model import MLMView, fp8_view
from model import Preset, ProteinTransformer


class TestFP8(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.net = ProteinTransformer(Preset(32, 2, 4, 128, 8), profiles=True)
        self.ids = torch.randint(20, (4, 48))
        self.valid = torch.arange(48)[None, :] < torch.tensor([48, 39, 25, 47])[:, None]

    def test_ordinary_projection_parity(self):
        net = self.net
        view = MLMView(net, lambda m: m)
        with torch.no_grad():
            net.eval()
            view.eval()
            x = net(self.ids, self.valid, return_hidden=False)["aa_logits"]
            y = view(self.ids, self.valid)["aa_logits"]
            torch.testing.assert_close(x, y, atol=2e-6, rtol=1e-5)
        for train in (False, True):
            view.train(train)
            net.train(train)
            torch.manual_seed(123)
            pred = net(self.ids, self.valid, return_hidden=False)["aa_logits"]
            torch.manual_seed(123)
            got = view(self.ids, self.valid)["aa_logits"]
            torch.testing.assert_close(got, pred, rtol=1e-5, atol=2e-6)
            pred.sum().backward()
            grad = net.encoder.layers[0].self_attn.in_proj_weight.grad.clone()
            net.zero_grad(set_to_none=True)
            got.sum().backward()
            torch.testing.assert_close(
                net.encoder.layers[0].self_attn.in_proj_weight.grad,
                grad,
                rtol=1e-4,
                atol=3e-5,
            )
            net.zero_grad(set_to_none=True)

    @unittest.skipUnless(
        importlib.util.find_spec("torchao"), "FP8 dependencies are optional"
    )
    def test_fp8_emulation(self):
        view = fp8_view(self.net, emulate=True)
        out = view(self.ids, self.valid)["aa_logits"]
        out.square().mean().backward()
        for p in view.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertIsNone(self.net.aa_profile.weight.grad)


if __name__ == "__main__":
    unittest.main()
