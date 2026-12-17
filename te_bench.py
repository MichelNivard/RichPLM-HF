"""Optional Transformer Engine MLM benchmarks. Only build() imports NVIDIA code."""

from copy import deepcopy
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, layer, te, fuse, flash, fast=False):
        super().__init__()
        attn = layer.self_attn
        if not (layer.norm_first and attn.batch_first and attn._qkv_same_embed_dim):
            raise ValueError("Expected RichPLM pre-norm self-attention")
        self.heads = attn.num_heads
        self.dim = attn.head_dim
        self.dropout_p = attn.dropout
        self.flash = flash
        self.dropout1 = deepcopy(layer.dropout1)
        self.dropout2 = deepcopy(layer.dropout2)
        self.inner_dropout = deepcopy(layer.dropout)
        self.activation = layer.activation
        self.fused = fuse
        self.fast = fast

        def project(weight, bias, norm=None):
            options = {"device": weight.device, "params_dtype": weight.dtype}
            shape = (weight.shape[1], weight.shape[0])
            if fuse and norm is not None:
                mod = te.LayerNormLinear(*shape, eps=norm.eps, **options)
                mod.layer_norm_weight.copy_(norm.weight)
                mod.layer_norm_bias.copy_(norm.bias)
            else:
                mod = te.Linear(*shape, **options)
            mod.weight.copy_(weight)
            mod.bias.copy_(bias)
            return mod

        self.qkv = project(attn.in_proj_weight, attn.in_proj_bias, layer.norm1)
        self.out = project(attn.out_proj.weight, attn.out_proj.bias)
        self.up = project(layer.linear1.weight, layer.linear1.bias, layer.norm2)
        self.down = project(layer.linear2.weight, layer.linear2.bias)
        self.norm1 = nn.Identity() if fuse else deepcopy(layer.norm1)
        self.norm2 = nn.Identity() if fuse else deepcopy(layer.norm2)

    def forward(self, x, mask):
        batch, length, width = x.shape
        p = self.dropout_p if self.training else 0.0
        qkv = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, self.dim)
        if self.flash is None:
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            hidden = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=p
            )
            hidden = hidden.transpose(1, 2).contiguous().view(batch, length, width)
        else:
            # Only attention is ragged. Both TE GEMMs keep their aligned row count.
            idx, offsets = mask
            packed = qkv.flatten(0, 1).index_select(0, idx)
            values = self.flash(packed, offsets, length, dropout_p=p, causal=False)
            hidden = values.new_zeros((batch * length, width))
            hidden.index_copy_(0, idx, values.reshape(-1, width))
            hidden = hidden.view(batch, length, width)
        projected = self.out(hidden)
        # The native layout visits dropout elements in sequence-major order.
        # A contiguous batch-major stream keeps p fixed but can change the mask.
        if self.fast:
            projected = projected.contiguous()
        else:
            projected = projected.transpose(0, 1).contiguous().transpose(0, 1)
        x = x + self.dropout1(projected)
        y = self.inner_dropout(self.activation(self.up(self.norm2(x))))
        return x + self.dropout2(self.down(y))


class _View(nn.Module):
    def __init__(self, base, te, fuse, flash, *, fast=False, slim=False):
        super().__init__()
        self.token_emb = deepcopy(base.token_emb)
        self.pos_emb = deepcopy(base.pos_emb)
        self.norm = deepcopy(base.norm)
        self.aa = deepcopy(base.aa)
        self.packed = flash is not None
        self.slim = slim
        self.layers = nn.ModuleList(
            _Block(layer, te, fuse, flash, fast) for layer in base.encoder.layers
        )

    def forward(self, ids, valid, *, objectives=(), return_hidden=False):
        if objectives or return_hidden:
            raise ValueError("This view is for MLM only")
        if ids.numel() % 16:
            raise ValueError("Pad the batch to a multiple of 16 token positions")
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.token_emb(ids.masked_fill(~valid, 21)) + self.pos_emb(positions)
        if self.slim and x.is_cuda:
            # Only the residual stream changes precision. Keep FP32 master weights.
            x = x.to(torch.bfloat16)
        if self.packed:
            # Build segment boundaries once. Packed sequences cannot attend across proteins.
            idx = valid.flatten().nonzero().flatten()
            lengths = valid.sum(1, dtype=torch.int32)
            mask = (idx, F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0)))
        else:
            mask = valid[:, None, None, :]
        for layer in self.layers:
            x = layer(x, mask)
        return {"aa_logits": self.aa(self.norm(x))}


@torch.no_grad()
def build(base, kind):
    """Return a benchmark view and TE context factory for use inside BF16 autocast."""
    mode = kind.removesuffix("_bf16")
    fp8 = mode == kind
    fused = mode in {"te_fused", "te_flash", "te_fast", "te_slim"}
    if not fused and kind not in {"te_delayed", "te_current"}:
        raise ValueError(f"Unknown Transformer Engine variant {kind}")
    import transformer_engine.pytorch as te

    flash = None
    if mode == "te_flash":
        from flash_attn import flash_attn_varlen_qkvpacked_func

        flash = flash_attn_varlen_qkvpacked_func
    if fp8:
        from transformer_engine.common import recipe

        scaling = (
            recipe.Float8CurrentScaling
            if mode == "te_current"
            else recipe.DelayedScaling
        )
        config = scaling(fp8_format=recipe.Format.HYBRID)
        ctx = partial(te.fp8_autocast, enabled=True, fp8_recipe=config)
    else:
        ctx = partial(te.fp8_autocast, enabled=False)
    device = base.token_emb.weight.device
    # Discard any random initialization done by TE when constructing the projections.
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        view = _View(
            base,
            te,
            fused,
            flash,
            fast=mode in {"te_fast", "te_slim"},
            slim=mode == "te_slim",
        )
    view.train(base.training)
    return view, ctx


def fp8_count(view):
    """Count projections whose latest forward had TE FP8 mode active."""
    return sum(
        bool(mod.fp8)
        for block in view.layers
        for mod in (block.qkv, block.out, block.up, block.down)
    )


@torch.no_grad()
def sync_base(view, base):
    """Copy updated master parameters back to native RichPLM for evaluation."""
    for name in ("token_emb", "pos_emb", "norm", "aa"):
        getattr(base, name).load_state_dict(getattr(view, name).state_dict())
    for block, layer in zip(view.layers, base.encoder.layers, strict=True):
        attn = layer.self_attn
        attn.in_proj_weight.copy_(block.qkv.weight)
        attn.in_proj_bias.copy_(block.qkv.bias)
        for src, dst in (
            (block.out, attn.out_proj),
            (block.up, layer.linear1),
            (block.down, layer.linear2),
        ):
            dst.weight.copy_(src.weight)
            dst.bias.copy_(src.bias)
        if block.fused:
            for src, dst in ((block.qkv, layer.norm1), (block.up, layer.norm2)):
                dst.weight.copy_(src.layer_norm_weight)
                dst.bias.copy_(src.layer_norm_bias)
        else:
            layer.norm1.load_state_dict(block.norm1.state_dict())
            layer.norm2.load_state_dict(block.norm2.state_dict())
