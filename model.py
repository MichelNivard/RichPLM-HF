"""RichPLM pilot encoder. Only amino-acid IDs and a padding mask enter the network."""

from dataclasses import asdict, dataclass

import torch
from torch import nn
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

    def compile_encoder(self):
        # Compile a bound function so the checkpoint still contains the original
        # module names. Leave validation, task heads, losses and DDP eager.
        self._compiled_encode = torch.compile(self.encode, backend="inductor")

    def encode(self, ids, valid):
        pos = torch.arange(ids.size(1), device=ids.device)
        h = self.token_emb(ids) + self.pos_emb(pos)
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
