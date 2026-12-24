"""Variable-length, bidirectional attention for RichPLM on Hopper."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from model import ProteinTransformer


class Flash(torch.autograd.Function):
    """Use the FlashAttention kernels bundled with the pinned PyTorch image."""

    @staticmethod
    def forward(ctx, q, k, v, cu, length):
        out, lse, seed, offset, _ = torch.ops.aten._flash_attention_forward.default(
            q, k, v, cu, cu, length, length, 0.0, False, False
        )
        ctx.save_for_backward(q, k, v, out, lse, cu, seed, offset)
        ctx.length = length
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, lse, cu, seed, offset = ctx.saved_tensors
        dq, dk, dv = torch.ops.aten._flash_attention_backward.default(
            grad.contiguous(),
            q,
            k,
            v,
            out,
            lse,
            cu,
            cu,
            ctx.length,
            ctx.length,
            0.0,
            False,
            seed,
            offset,
        )
        return dq, dk, dv, None, None


def packed_block(layer, x, cu, length):
    attn = layer.self_attn
    qkv = F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = qkv.view(-1, 3, attn.num_heads, attn.head_dim).unbind(1)
    h = Flash.apply(q, k, v, cu, length)
    x = x + layer.dropout1(attn.out_proj(h.flatten(1)))
    h = layer.dropout(layer.activation(layer.linear1(layer.norm2(x))))
    return x + layer.dropout2(layer.linear2(h))


class Packed(ProteinTransformer):
    """Pack only after constructing the two flank keys on separate chain rows."""

    dense_pairs = True

    def compile_encoder(self, mode="blocks"):
        self._compiled_block = torch.compile(packed_block, dynamic=True)

    def packed_layers(self, h, cu, length):
        block = self._compiled_block or packed_block
        for layer in self.encoder.layers:
            h = block(layer, h, cu, length)
        return h

    def encode(self, ids, valid):
        if not self.training:
            return super().encode(ids, valid)
        indices, cu = self.layout
        pos = indices % ids.shape[1]
        h = self.token_emb(ids.flatten().index_select(0, indices)) + self.pos_emb(pos)
        h = h + self.engram(ids, valid, indices)
        h = self.norm(self.packed_layers(h, cu, ids.shape[1]))
        output = h.new_zeros((ids.numel(), h.shape[1]))
        return output.index_copy_(0, indices, h).view(*ids.shape, h.shape[1])


def bind_norm(module, norm):
    module.layer_norm_weight = norm.weight
    module.layer_norm_bias = norm.bias


def projections(layer, te):
    """Alias the native master parameters, including every bias and layer norm."""
    attn = layer.self_attn
    dim = attn.embed_dim
    opts = dict(device=attn.in_proj_weight.device, params_dtype=torch.float32)
    qkv = te.LayerNormLinear(dim, dim * 3, eps=layer.norm1.eps, **opts)
    out = te.Linear(dim, dim, **opts)
    mlp = te.LayerNormMLP(
        dim, layer.linear1.out_features, eps=layer.norm2.eps, activation="gelu", **opts
    )
    bind_norm(qkv, layer.norm1)
    bind_norm(mlp, layer.norm2)
    qkv.weight, qkv.bias = attn.in_proj_weight, attn.in_proj_bias
    out.weight, out.bias = attn.out_proj.weight, attn.out_proj.bias
    mlp.fc1_weight, mlp.fc1_bias = layer.linear1.weight, layer.linear1.bias
    mlp.fc2_weight, mlp.fc2_bias = layer.linear2.weight, layer.linear2.bias
    blocks = (qkv, out, mlp)
    if {id(p) for m in blocks for p in m.parameters()} != {id(p) for p in layer.parameters()}:
        raise RuntimeError("TE parameter layout changed")
    return blocks


def precision_ranges(progress, layers):
    """Only inner projections can use FP8, after warmup and before the last 20%."""
    if layers > 4 and 0.03 <= progress < 0.80:
        return [(0, 2, False), (2, layers - 2, True), (layers - 2, layers, False)]
    return [(0, layers, False)]


class Fused(Packed):
    def setup(self):
        import transformer_engine.pytorch as te
        from transformer_engine.common import recipe

        self.progress = 0.0
        self.ctx = partial(
            te.fp8_autocast,
            fp8_recipe=recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID),
        )
        # Deliberately keep TE wrappers outside the state dict. The forward
        # and validation paths see the very same trainable nn.Parameters.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            self.wrappers = [projections(layer, te) for layer in self.encoder.layers]
        self.checked = None

    def precision_state(self):
        # TE delayed-scaling histories belong in latest.pt only. Master
        # parameters and final inference checkpoints stay in native format.
        return [module.get_extra_state() for block in self.wrappers for module in block]

    def restore_precision(self, states):
        modules = (module for block in self.wrappers for module in block)
        for module, state in zip(modules, states, strict=True):
            module.set_extra_state(state)

    def packed_layers(self, h, cu, length):
        count = len(h)
        # One isolated dummy segment for aligned GEMMs. Exclude it from every head.
        pad = (-count) % 16
        if pad:
            h = F.pad(h, (0, 0, 0, pad))
            cu = torch.cat((cu, cu[-1:] + pad))
        h = h.bfloat16()
        ranges = precision_ranges(self.progress, len(self.wrappers))
        for lo, hi, enabled in ranges:
            with self.ctx(enabled=enabled):
                for qkv, out, mlp in self.wrappers[lo:hi]:
                    q, k, v = qkv(h).view(-1, 3, self.preset.heads, 64).unbind(1)
                    attention = Flash.apply(q, k, v, cu, max(length, pad))
                    h = h + out(attention.flatten(1))
                    h = h + mlp(h)
        if self.checked != ranges:
            active = [bool(m.fp8) for block in self.wrappers for m in block]
            expected = [enabled for lo, hi, enabled in ranges for _ in range(3 * (hi - lo))]
            print("FP8 active modules", sum(active), "progress", self.progress, flush=True)
            if active != expected:
                raise ValueError("Unexpected projection precision")
            self.checked = ranges
        return h[:count].float()


def map_tensors(x, func):
    if isinstance(x, torch.Tensor):
        return func(x)
    if isinstance(x, dict):
        return {k: map_tensors(v, func) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(map_tensors(v, func) for v in x)
    return x


def prepare(data, rows, options, pin=True):
    batch = data.get(rows, device="cpu", **options)
    flat = np.flatnonzero(batch[1].numpy())
    cu = np.empty(len(rows) + 1, dtype=np.int32)
    cu[0] = 0
    np.cumsum(data.length[rows], out=cu[1:])
    if cu[-1] != len(flat):
        raise ValueError("Invalid attention offsets")
    item = (batch, (torch.from_numpy(flat), torch.from_numpy(cu)))
    return map_tensors(item, lambda x: x.pin_memory()) if pin else item


def prefetch(data, batches, device, options, depth=3):
    """One ordered CPU producer. Bound outstanding allocations and GPU work."""
    queue = deque()
    outstanding = deque()
    with ThreadPoolExecutor(1) as pool:

        def consume():
            rows, future = queue.popleft()
            if len(outstanding) >= depth:
                outstanding.popleft().synchronize()
            batch, layout = map_tensors(future.result(), lambda x: x.to(device, non_blocking=True))
            return rows, batch, layout

        for rows in batches:
            queue.append((rows, pool.submit(prepare, data, rows, options)))
            if len(queue) >= depth:
                yield consume()
                outstanding.append(torch.cuda.current_stream().record_event())
        while queue:
            yield consume()
