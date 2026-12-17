"""RichPLM pilot encoder. Only amino-acid IDs and a padding mask enter the network."""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from protocol import CS219_STATES


@dataclass(frozen=True)
class Preset:
    width: int = 768
    layers: int = 16
    heads: int = 12
    feedforward: int = 3072
    rank: int = 128

    def to_dict(self):
        return asdict(self)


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


class ProteinTransformer(nn.Module):
    def __init__(self, preset, *, cs219=True, profiles=False):
        super().__init__()
        self.preset = preset
        d = preset.width
        self.pair_rank = preset.rank
        self.token_emb = nn.Embedding(23, d)
        self.pos_emb = nn.Embedding(512, d)
        layer = nn.TransformerEncoderLayer(
            d,
            preset.heads,
            preset.feedforward,
            dropout=0.1,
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
        self.distance_relpos_bias = nn.Embedding(512, 1)
        nn.init.zeros_(self.distance_relpos_bias.weight)
        if cs219:
            self.cs219 = nn.Linear(d, CS219_STATES)
        if profiles:
            self.aa_profile = nn.Linear(d, 20)
            self.three_di_profile = nn.Linear(d, 20)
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
        return out


def load_checkpoint_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ProteinTransformer(
        Preset(**ck["architecture"]),
        cs219="cs219.weight" in ck["model_state_dict"],
        profiles="aa_profile.weight" in ck["model_state_dict"],
    )
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device).eval(), ck
