"""RichPLM pilot encoder. Only amino-acid IDs and a padding mask enter the network."""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from protocol import (
    CS219_STATES, DEFAULT_CONTEXT, DEFAULT_MODEL_SIZE, FOLDCOMP_WIDTHS, MODEL_SPECS,
    context_buckets, foldcomp_heads as canonical_heads,
)


@dataclass(frozen=True)
class Preset:
    width: int = 768
    layers: int = 16
    heads: int = 12
    feedforward: int = 3072
    rank: int = 128
    context: int = DEFAULT_CONTEXT

    @classmethod
    def for_size(cls, size=DEFAULT_MODEL_SIZE, context=DEFAULT_CONTEXT):
        context_buckets(context)
        spec = MODEL_SPECS[size]
        width = spec.width
        return cls(width, spec.layers, width // 64, width * 4, context=context)

    def to_dict(self):
        fields = asdict(self)
        # Keep signatures of existing 512-position checkpoints byte-compatible.
        if self.context == DEFAULT_CONTEXT:
            fields.pop("context")
        return fields


def _training_block(layer, x, mask):
    """Pre-norm encoder block using the H200 pilot's explicit QKV and SDPA layout."""
    attn = layer.self_attn
    batch, length, width = x.shape
    packed = F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
    packed = packed.view(batch, length, 3, attn.num_heads, attn.head_dim)
    q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
    h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=attn.dropout)
    h = attn.out_proj(h.transpose(1, 2).contiguous().view(batch, length, width))
    # Match the sequence-major dropout layout in the measured BF16 implementation.
    x = x + layer.dropout1(h.transpose(0, 1).contiguous().transpose(0, 1))
    h = layer.dropout(layer.activation(layer.linear1(layer.norm2(x))))
    return x + layer.dropout2(layer.linear2(h))


class FlankMemory(nn.Module):
    """Exact bidirectional n-grams over the MLM-corrupted sequence.

    IDs 0..19 are residues, 20 is a boundary and 21 is the mask symbol in
    the lookup alphabet. Neither lookup includes the centre position.
    """

    def __init__(self, width, engram_width):
        super().__init__()
        self.near = nn.Embedding(22**2, engram_width)
        self.wide = nn.Embedding(22**4, engram_width)
        self.proj = nn.Linear(2 * engram_width, width, bias=False)
        self.gain = nn.Parameter(torch.full((width,), 0.25))

    @staticmethod
    def keys(ids, valid):
        # Work in the padded per-chain grid before any packing. Unknown
        # and padded positions are boundaries, never adjacent proteins.
        x = torch.where(ids == 22, 21, ids.clamp_max(20)).masked_fill(~valid, 20)
        x = F.pad(x, (2, 2), value=20)
        near = x[:, 1:-3] * 22 + x[:, 3:-1]
        wide = (x[:, :-4] * (22**2) + near) * 22 + x[:, 4:]
        return near, wide

    def forward(self, ids, valid, indices=None):
        near, wide = self.keys(ids, valid)
        if indices is not None:
            near = near.flatten().index_select(0, indices)
            wide = wide.flatten().index_select(0, indices)
        features = torch.cat((self.near(near), self.wide(wide)), dim=-1)
        return self.gain * self.proj(features)


class ProteinTransformer(nn.Module):
    def __init__(
        self, preset, *, cs219=True, profiles=False, foldcomp_heads=(),
        bond_mean=None, bond_std=None, engram_width=0,
    ):
        super().__init__()
        self.preset = preset
        d = preset.width
        self.pair_rank = preset.rank
        self.token_emb = nn.Embedding(23, d)
        self.pos_emb = nn.Embedding(preset.context, d)
        layer = nn.TransformerEncoderLayer(
            d,
            preset.heads,
            preset.feedforward,
            dropout=0.0 if engram_width else 0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, preset.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.aa = nn.Linear(d, 20)
        self.three_di = nn.Linear(d, 20)
        self.distance_left_head = nn.Linear(d, preset.rank)
        self.distance_right_head = nn.Linear(d, preset.rank)
        self.distance_relpos_bias = nn.Embedding(preset.context, 1)
        nn.init.zeros_(self.distance_relpos_bias.weight)
        if cs219:
            self.cs219 = nn.Linear(d, CS219_STATES)
        if profiles:
            self.aa_profile = nn.Linear(d, 20)
            self.three_di_profile = nn.Linear(d, 20)
        # No angle targets, masks or per-chain scales are encoder inputs.
        self.foldcomp_heads = nn.ModuleDict()
        for name in canonical_heads(foldcomp_heads):
            width = FOLDCOMP_WIDTHS[name]
            if name == "bond_angle":
                if bond_mean is None or bond_std is None:
                    raise ValueError("bond_angle requires training-set means and standard deviations")
                for key, values in (("bond_mean", bond_mean), ("bond_std", bond_std)):
                    values = torch.as_tensor(values, dtype=torch.float32, device="cpu")
                    if values.shape != (width,) or not torch.isfinite(values).all():
                        raise ValueError(f"invalid {key}")
                    self.register_buffer(key, values)
                if (self.bond_std <= 0).any():
                    raise ValueError("bond standard deviations must be positive")
            else:
                width *= 2  # one sine and one cosine for each torsion
            # Training constructs on CPU. Keep each head and subsequent dropout
            # draws reproducible regardless of which other heads are selected.
            with torch.random.fork_rng(devices=[]):
                offset = 1 + tuple(FOLDCOMP_WIDTHS).index(name)
                torch.random.default_generator.manual_seed((torch.initial_seed() + offset) % 2**64)
                self.foldcomp_heads[name] = nn.Linear(d, width)
        # Zero is the original encoder for historical --arm runs and checkpoints.
        self.engram = FlankMemory(d, engram_width) if engram_width else None
        self._compiled_encode = None
        self._compiled_block = None

    def compile_encoder(self, mode="encoder"):
        """Compile training functions only. Keep native parameters for DDP and checkpoints."""
        if mode == "blocks":
            # Share the compiled function between layers and allow different batch shapes.
            self._compiled_block = torch.compile(_training_block, backend="inductor", dynamic=True)
            self._compiled_encode = None
        elif mode == "encoder":
            self._compiled_encode = torch.compile(self.encode, backend="inductor")
            self._compiled_block = None
        else:
            raise ValueError(f"Unknown encoder compilation mode: {mode}")

    def encode(self, ids, valid):
        pos = torch.arange(ids.size(1), device=ids.device)
        h = self.token_emb(ids) + self.pos_emb(pos)
        if self.engram is not None:
            h = h + self.engram(ids, valid)
        if self.training and self._compiled_block is not None:
            # Unlike src_key_padding_mask, True in the SDPA mask denotes a valid key.
            mask = valid[:, None, None, :]
            for layer in self.encoder.layers:
                h = self._compiled_block(layer, h, mask)
            return self.norm(h)
        return self.norm(self.encoder(h, src_key_padding_mask=~valid))

    def forward(self, ids, valid, *, objectives=(), return_hidden=True):
        encode = self._compiled_encode if self.training else None
        h = (encode or self.encode)(ids, valid)
        out = {"aa_logits": self.aa(h)}
        if return_hidden:
            out["hidden"] = h
        if "3di" in objectives:
            out["three_di_logits"] = self.three_di(h)
        if "cs219" in objectives:
            out["cs219_logits"] = self.cs219(h)
        if "profiles" in objectives:
            out["aa_profile"] = self.aa_profile(h)
            out["three_di_profile"] = self.three_di_profile(h)
        for name, head in self.foldcomp_heads.items():
            if name in objectives:
                pred = head(h)
                out[name] = pred if name == "bond_angle" else pred.unflatten(-1, (-1, 2))
        return out

    def angle_degrees(self, name, prediction):
        """Inverse transform for inference. No Foldcomp metadata is needed."""
        if name not in self.foldcomp_heads:
            raise ValueError(f"head {name} is not enabled")
        if name == "bond_angle":
            return prediction.float() * self.bond_std + self.bond_mean
        sine, cosine = prediction.float().unbind(-1)
        return torch.rad2deg(torch.atan2(sine, cosine))


def checkpoint_engram_width(state, signature):
    """Read native and original Speedrun weights. Old checkpoints have no tables."""
    table = state.get("engram.near.weight")
    width = 0 if table is None else table.shape[1]
    if (signature.get("engram", bool(width)) != bool(width)
            or signature.get("engram_width", width) != width):
        raise ValueError("engram width does not match checkpoint signature")
    if width and (table.shape != (22**2, width) or "engram.wide.weight" not in state
                  or state["engram.wide.weight"].shape != (22**4, width)):
        raise ValueError("inconsistent engram tables")
    return width


def load_checkpoint_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    preset = Preset(**ck["architecture"])
    saved = ck.get("signature", {}).get("preset")
    if saved is not None and Preset(**saved) != preset:
        raise ValueError("checkpoint architecture does not match training signature")
    state = ck["model_state_dict"]
    names = [name for name in FOLDCOMP_WIDTHS if f"foldcomp_heads.{name}.weight" in state]
    if ck.get("signature", {}).get("foldcomp_heads", names) != names:
        raise ValueError("Foldcomp heads do not match checkpoint signature")
    model = ProteinTransformer(
        preset,
        engram_width=checkpoint_engram_width(state, ck.get("signature", {})),
        cs219="cs219.weight" in state,
        profiles="aa_profile.weight" in state,
        foldcomp_heads=names,
        bond_mean=state.get("bond_mean"),
        bond_std=state.get("bond_std"),
    )
    model.load_state_dict(state)
    return model.to(device).eval(), ck
