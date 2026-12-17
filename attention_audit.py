"""Observe PyTorch's attention dispatch for a single padded training shape.

Run python attention_audit.py --padded-tokens 98304 --length 256 on the GPU.
A different shape, mask, dtype or training mode may select a different backend.
"""

import argparse
import json
from dataclasses import replace

import torch

from model import Preset, ProteinTransformer

_BACKENDS = {
    "aten::_scaled_dot_product_flash_attention": "flash",
    "aten::_scaled_dot_product_efficient_attention": "efficient",
    "aten::_scaled_dot_product_cudnn_attention": "cudnn",
    "aten::_scaled_dot_product_attention_math": "math",
    "aten::_scaled_dot_product_flash_attention_for_cpu": "flash_cpu",
}


def _probe(batch, length, device, preset):
    # One real encoder block exercises the same attention implementation,
    # head geometry, dropout and mask as training without retaining 16 layers.
    model = ProteinTransformer(replace(preset, layers=1)).to(device).train()
    ids = torch.randint(20, (batch, length), device=device)
    lengths = length - torch.arange(batch, device=device) % min(16, length)
    valid = torch.arange(length, device=device)[None, :] < lengths[:, None]
    ids.masked_fill_(~valid, 21)
    # CPU events record the ATen dispatch even when tensors are on CUDA.
    # This does not depend on GPU tracing permissions or time CUDA kernels.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as prof:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            hidden = model.encode(ids, valid)
            loss = hidden[..., 0].float().square().mean()
        loss.backward()
    operators = sorted(
        event.key for event in prof.key_averages() if "scaled_dot_product" in event.key
    )
    matches = [_BACKENDS[op] for op in operators if op in _BACKENDS]
    return {
        "dropout": model.encoder.layers[0].self_attn.dropout,
        "operators": operators,
        "backend": matches[0] if len(matches) == 1 else "unknown",
        "status": "observed" if len(matches) == 1 else "unknown",
    }


def audit_attention(padded_tokens, *, length=256, device="cuda", preset=Preset()):
    """Report observed training dispatch without changing backend policy or RNGs."""
    if not 2 <= length <= 512 or padded_tokens < 2 * length:
        raise ValueError("Choose length 2..512 and a budget for at least two sequences")
    device = torch.device(device)
    batch = padded_tokens // length
    result = {
        "torch": str(torch.__version__),
        "device": str(device),
        "batch": batch,
        "length": length,
        "heads": preset.heads,
        "head_dimension": preset.width // preset.heads,
        "key_padding_mask": True,
        "autocast": "bfloat16",
        "training": True,
    }
    try:
        devices = []
        if device.type == "cuda":
            index = (
                torch.cuda.current_device() if device.index is None else device.index
            )
            devices = [index]
            result["gpu"] = torch.cuda.get_device_name(index)
        with torch.random.fork_rng(devices=devices):
            result.update(_probe(batch, length, device, preset))
    except Exception as exc:
        # A restricted profiler or unavailable GPU must not block training.
        result.update(status="unavailable", backend="unknown", error=type(exc).__name__)
    if device.type == "cuda" and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    from protocol import DEFAULT_PADDED_TOKENS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--padded-tokens", type=int, default=DEFAULT_PADDED_TOKENS)
    parser.add_argument("--length", type=int, default=256)
    args = parser.parse_args()
    print(json.dumps(audit_attention(args.padded_tokens, length=args.length), indent=2))
