"""Batched Muon for encoder matrices. AdamW on all other parameters.

Based on the Muon algorithm by Keller Jordan et al. (github.com/KellerJordan/Muon).
"""

import math

import torch


def polar(x):
    """Five Newton-Schulz steps per matrix, as in the standard Speedrun Muon."""
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x.to(torch.bfloat16)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(5):
        g = x @ x.mT
        p = torch.baddbmm(g, g, g, beta=-4.775, alpha=2.0315)
        x = torch.baddbmm(x, p, x, beta=3.4445)
    return x.mT if transposed else x


class Hybrid:
    """Muon for the encoder matrices, grouped AdamW everywhere else."""

    def __init__(self, model, base_lr, muon_peak):
        self.base_lr = base_lr
        self.peak = muon_peak
        self.groups = []
        self.buffers = []
        for key in (
            "self_attn.in_proj_weight",
            "self_attn.out_proj.weight",
            "linear1.weight",
            "linear2.weight",
        ):
            params = [layer.get_parameter(key) for layer in model.encoder.layers]
            self.groups.append(params)
            self.buffers.append(
                torch.zeros(
                    (len(params), *params[0].shape),
                    device=params[0].device,
                    dtype=torch.bfloat16,
                )
            )
        matrices = {id(p) for group in self.groups for p in group}
        adam_groups = {1: [], 3: [], 10: []}
        for name, p in model.named_parameters():
            if id(p) in matrices:
                continue
            scale = 1
            if name.startswith(("token_emb.", "pos_emb.", "engram.near.", "engram.wide.")):
                scale = 10
            elif not name.startswith(("encoder.", "norm.", "engram.")):
                scale = 3
            adam_groups[scale].append(p)
        self.adam = torch.optim.AdamW(
            [
                dict(params=params, lr_scale=scale, lr=scale * base_lr)
                for scale, params in adam_groups.items()
                if params
            ],
            lr=base_lr,
            weight_decay=0.01,
            fused=next(model.parameters()).is_cuda,
        )
        self.param_groups = self.adam.param_groups
        self.iteration = 0

    def zero_grad(self, set_to_none=True):
        self.adam.zero_grad(set_to_none=set_to_none)
        for group in self.groups:
            for p in group:
                p.grad = None

    @torch.no_grad()
    def step(self):
        lr = self.peak * self.param_groups[0]["lr"] / self.base_lr
        momentum = 0.85 + 0.10 * min(1.0, self.iteration / 300.0)
        self.adam.step()
        for i, (params, buf) in enumerate(zip(self.groups, self.buffers)):
            grad = torch.stack([p.grad for p in params]).to(buf.dtype)
            buf.lerp_(grad, 1 - momentum)
            update = grad.lerp_(buf, momentum)
            if i == 0:
                update = update.view(-1, update.size(-1), update.size(-1))
            height, width = update.shape[-2:]
            scale = math.sqrt(max(1.0, height / width))
            update = polar(update).reshape_as(buf)
            torch._foreach_mul_(params, 1 - lr * 0.01)
            torch._foreach_add_(params, list(update.unbind()), alpha=-lr * scale)
        self.iteration += 1

    def state_dict(self):
        return dict(
            adam=self.adam.state_dict(),
            momentum=self.buffers,
            iteration=self.iteration,
            peak=self.peak,
            base_lr=self.base_lr,
        )

    def load_state_dict(self, state):
        if (state["peak"], state["base_lr"]) != (self.peak, self.base_lr):
            raise ValueError("Muon rates changed")
        self.adam.load_state_dict(state["adam"])
        self.param_groups = self.adam.param_groups
        for buf, value in zip(self.buffers, state["momentum"], strict=True):
            buf.copy_(value)
        self.iteration = state["iteration"]
