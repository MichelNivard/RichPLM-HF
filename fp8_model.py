"""FP8 training view for an ordinary RichPLM MLM checkpoint.

The four large linear projections in each encoder block share the master
parameters of the PyTorch model. Only the training view requires torchao.
Validation and exported checkpoints use the unchanged native module.
"""

import torch
from torch import nn
from torch.nn import functional as F


class ProjectionBlock(nn.Module):
    def __init__(self, layer, convert):
        super().__init__()
        attn = layer.self_attn
        self.heads = attn.num_heads
        self.dim = attn.head_dim
        self.dropout_p = attn.dropout
        if not (layer.norm_first and attn.batch_first and attn._qkv_same_embed_dim):
            raise ValueError("Expected the pilot pre-norm self-attention architecture")
        # Expose the packed input projection explicitly. MultiheadAttention
        # otherwise reads the underlying weights without calling Linear.forward.
        qkv = nn.Linear(attn.embed_dim, 3 * attn.embed_dim, device="meta")
        qkv.weight = attn.in_proj_weight
        qkv.bias = attn.in_proj_bias
        self.qkv = convert(qkv)
        self.out = convert(attn.out_proj)
        self.up = convert(layer.linear1)
        self.down = convert(layer.linear2)
        self.norm1 = layer.norm1
        self.norm2 = layer.norm2
        self.dropout1 = layer.dropout1
        self.dropout2 = layer.dropout2
        self.inner_dropout = layer.dropout
        self.activation = layer.activation

    def forward(self, x, mask):
        batch, length, width = x.shape
        packed = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, self.dim)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        hidden = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout_p if self.training else 0.0
        )
        hidden = hidden.transpose(1, 2).contiguous().view(batch, length, width)
        x = x + self.dropout1(
            self.out(hidden).transpose(0, 1).contiguous().transpose(0, 1)
        )
        y = self.inner_dropout(self.activation(self.up(self.norm2(x))))
        return x + self.dropout2(self.down(y))


class MLMView(nn.Module):
    def __init__(self, base, convert):
        super().__init__()
        self.token_emb = base.token_emb
        self.pos_emb = base.pos_emb
        self.layers = nn.ModuleList(
            ProjectionBlock(layer, convert) for layer in base.encoder.layers
        )
        self.norm = base.norm
        self.aa = base.aa
        master = {id(p) for p in base.parameters()}
        if any(id(p) not in master for p in self.parameters()):
            raise RuntimeError("Unshared parameters in training view")

    def forward(self, ids, valid, *, objectives=(), return_hidden=False):
        if objectives or return_hidden:
            raise ValueError("This training view is for MLM only")
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.token_emb(ids) + self.pos_emb(positions)
        # In scaled_dot_product_attention a True element denotes a valid key.
        mask = valid[:, None, None, :]
        for layer in self.layers:
            x = layer(x, mask)
        return {"aa_logits": self.aa(self.norm(x))}


def fp8_view(base, *, emulate=False):
    from torchao.float8 import Float8LinearConfig
    from torchao.float8.float8_linear import Float8Linear

    config = Float8LinearConfig(emulate=emulate, pad_inner_dim=True)
    return MLMView(base, lambda mod: Float8Linear.from_float(mod, config=config))
