"""Offline tests of TE wiring and masks. The stand-ins use ordinary CPU arithmetic."""

import itertools
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from model import Preset, ProteinTransformer
from te_bench import build, fp8_count, sync_base


class Linear(nn.Linear):
    enabled = False
    fp8 = False

    def __init__(self, width, out, *, device, params_dtype):
        super().__init__(width, out, device=device, dtype=params_dtype)

    def forward(self, x):
        self.fp8 = self.enabled
        return super().forward(x)


class LayerNormLinear(Linear):
    def __init__(self, width, out, *, eps, **kwargs):
        super().__init__(width, out, **kwargs)
        self.eps = eps
        self.layer_norm_weight = nn.Parameter(torch.ones(width))
        self.layer_norm_bias = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        weight, bias = self.layer_norm_weight, self.layer_norm_bias
        norm = F.layer_norm(x, (self.in_features,), weight, bias, self.eps)
        return super().forward(norm)


def packed_attention(qkv, offsets, length, *, dropout_p, causal):
    # Apply attention independently to each protein in the packed buffer.
    outputs = []
    for i, j in itertools.pairwise(offsets):
        q, k, v = qkv[i:j].permute(1, 2, 0, 3).unbind(0)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=dropout_p, is_causal=causal
        )
        outputs.append(out.transpose(0, 1))
    return torch.cat(outputs)


def offline_build(model, kind):
    te = SimpleNamespace(
        Linear=Linear,
        LayerNormLinear=LayerNormLinear,
        fp8_autocast=lambda enabled, fp8_recipe=None: patch.object(
            Linear, "enabled", enabled
        ),
    )
    recipe = SimpleNamespace(
        DelayedScaling=lambda fp8_format: "delayed",
        Float8CurrentScaling=lambda fp8_format: "current",
        Format=SimpleNamespace(HYBRID="hybrid"),
    )
    modules = {
        "transformer_engine": SimpleNamespace(pytorch=te),
        "transformer_engine.pytorch": te,
        "transformer_engine.common": SimpleNamespace(recipe=recipe),
        "flash_attn": SimpleNamespace(
            flash_attn_varlen_qkvpacked_func=packed_attention
        ),
    }
    with patch.dict(sys.modules, modules):
        return build(model, kind)


class TestTEBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)
        self.net = ProteinTransformer(Preset(32, 2, 4, 128, 8), profiles=True).eval()
        self.ids = torch.randint(20, (4, 48))
        self.valid = torch.arange(48)[None, :] < torch.tensor([48, 39, 25, 47])[:, None]

    def logits(self, model, ids):
        return model(ids, self.valid, return_hidden=False)["aa_logits"][self.valid]

    @torch.no_grad()
    def test_dispatch_and_valid_outputs(self):
        reference = self.logits(self.net, self.ids)
        modes = ["te_delayed", "te_current"]
        for mode in ("te_fused", "te_flash", "te_fast", "te_slim"):
            modes.extend((mode, mode + "_bf16"))
        for kind in modes:
            with self.subTest(kind=kind):
                rng = torch.get_rng_state()
                view, ctx = offline_build(self.net, kind)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                self.assertEqual(fp8_count(view), 0)
                self.assertEqual(view.packed, kind.startswith("te_flash"))
                self.assertEqual(view.slim, kind.startswith("te_slim"))
                self.assertEqual(
                    view.layers[0].fast, kind.startswith(("te_fast", "te_slim"))
                )
                fp8 = not kind.endswith("_bf16")
                if fp8:
                    expected = "current" if kind == "te_current" else "delayed"
                    self.assertEqual(ctx.keywords["fp8_recipe"], expected)
                with ctx():
                    actual = self.logits(view, self.ids)
                    changed = self.logits(view, self.ids.masked_fill(~self.valid, 19))
                self.assertEqual(fp8_count(view), 4 * len(view.layers) if fp8 else 0)
                torch.testing.assert_close(actual, reference, atol=2e-6, rtol=1e-5)
                torch.testing.assert_close(actual, changed)

    def test_update_and_sync(self):
        for kind in ("te_current", "te_flash", "te_slim_bf16"):
            with self.subTest(kind=kind):
                view, ctx = offline_build(self.net, kind)
                opt = torch.optim.AdamW(view.parameters(), lr=0.003)
                projection = view.layers[0].qkv.weight
                initial = projection.detach().clone()
                with ctx():
                    loss = self.logits(view.train(), self.ids).square().mean()
                loss.backward()
                self.assertTrue(
                    all(torch.isfinite(p.grad).all() for p in view.parameters())
                )
                opt.step()
                self.assertFalse(torch.equal(projection, initial))
                sync_base(view, self.net)
                synced = self.net.encoder.layers[0].self_attn.in_proj_weight
                self.assertTrue(torch.equal(synced, projection))
                with torch.no_grad():
                    torch.testing.assert_close(
                        self.logits(view.eval(), self.ids),
                        self.logits(self.net, self.ids),
                        atol=2e-6,
                        rtol=1e-5,
                    )


if __name__ == "__main__":
    unittest.main()
