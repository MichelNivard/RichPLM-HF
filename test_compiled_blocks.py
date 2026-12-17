"""CPU checks for dynamic BF16 block compilation and native checkpoint compatibility."""

import unittest
from unittest.mock import patch

import torch

from model import Preset, ProteinTransformer
from objectives import step_loss
from protocol import PROFILE_VERSION


class CompiledBlocksTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = ProteinTransformer(Preset(32, 2, 4, 128, 8), profiles=True)

    def test_training_and_native_evaluation(self):
        net = self.model
        original = {k: id(p) for k, p in net.named_parameters()}
        native = ProteinTransformer(net.preset, profiles=True)
        native.load_state_dict(net.state_dict())
        compile_fn = torch.compile
        compiled = []

        def capture(fn, *, backend, dynamic):
            self.assertEqual(backend, "inductor")
            self.assertTrue(dynamic)

            # Exercise Dynamo on CPU without building platform-specific kernels.
            def backend_for_test(graph, inputs):
                compiled.append(graph)
                return graph.forward

            return compile_fn(fn, backend=backend_for_test, dynamic=dynamic, fullgraph=True)

        with patch("torch.compile", side_effect=capture):
            net.compile_encoder(mode="blocks")
        self.assertEqual(original, {k: id(p) for k, p in net.named_parameters()})
        for arm, shape in (("mlm", (4, 48)), ("joint", (3, 32))):
            ids = torch.randint(20, shape)
            valid = (
                torch.arange(shape[1])[None, :] < torch.tensor([31, 28, 32, 43])[: shape[0], None]
            )
            prob = torch.nn.functional.one_hot(ids, 20) * 255
            depth = torch.full_like(ids, 5)
            batch = (ids, valid, ids, torch.randn(*shape, 3), ids, (prob, depth, prob, depth))
            results = []
            for model in (native, net):
                model.zero_grad(set_to_none=True)
                torch.manual_seed(115)
                loss, parts = step_loss(model, batch, arm, 7, 0, 25, loss_version=PROFILE_VERSION)
                loss.backward()
                results.append(parts)
            torch.testing.assert_close(*results, atol=1e-5, rtol=1e-5)
            for p, q in zip(native.parameters(), net.parameters(), strict=True):
                if arm == "joint":
                    self.assertIsNotNone(q.grad)
                torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)
        self.assertTrue(compiled)
        native.load_state_dict(net.state_dict(), strict=True)
        native.eval()
        net.eval()
        with torch.no_grad(), patch.object(net, "_compiled_block", side_effect=AssertionError):
            torch.testing.assert_close(native(ids, valid), net(ids, valid))

    def test_legacy_compile_default(self):
        with patch("torch.compile", return_value=self.model.encode) as compile_fn:
            self.model.compile_encoder()
        compile_fn.assert_called_once_with(self.model.encode, backend="inductor")
        with self.assertRaises(ValueError):
            self.model.compile_encoder(mode="unknown")


if __name__ == "__main__":
    unittest.main()
