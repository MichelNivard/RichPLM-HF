"""Time one MLM training configuration locally. Does not submit jobs or save weights."""

import argparse
import hashlib
import json
import time
from itertools import islice
from pathlib import Path

import torch

from batches import Corpus
from model import Preset, ProteinTransformer
from objectives import step_loss
from protocol import DEFAULT_PADDED_TOKENS
from speed import make_view, precision

VARIANTS = (
    "native",
    "bf16",
    "fp8",
    "te_fused_bf16",
    "te_fused",
    "te_flash_bf16",
    "te_flash",
    "te_fast_bf16",
    "te_fast",
    "te_slim_bf16",
    "te_slim",
)


def benchmark(args):
    device = torch.device("cuda")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("A BF16-capable GPU is required")
    kind = "torchao" if args.precision == "fp8" else args.precision
    if precision(kind) == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        raise ValueError("Select a GPU with native FP8")
    data = Corpus(args.pack, "train")
    n = args.warmup + args.steps
    batches = list(islice(data.batches(7, 0, args.padded_tokens), n))
    if len(batches) != n:
        raise ValueError("Too few batches for this trial")
    # The identical set of masks, lengths and input IDs is measured in each process.
    digest = hashlib.sha256()
    for batch in batches:
        digest.update(len(batch).to_bytes(8, "little"))
        digest.update(batch.tobytes())
    torch.manual_seed(7)
    torch.set_float32_matmul_precision("high")
    base = ProteinTransformer(Preset(), profiles=True).to(device).train()
    model, ctx = make_view(base, kind)
    if args.compile:
        for block in base.encoder.layers if kind == "native" else model.layers:
            block.compile(dynamic=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True, weight_decay=0.01)
    torch.manual_seed(7)
    losses = []
    torch.cuda.synchronize()
    start = time.monotonic()
    residues = padded = 0
    for step, rows in enumerate(batches):
        if step == args.warmup:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            mark = time.monotonic()
        batch = data.get(rows, False, False, device)
        if batch[0].numel() % 16:
            batch = (
                torch.nn.functional.pad(batch[0], (0, 8), value=21),
                torch.nn.functional.pad(batch[1], (0, 8), value=False),
                None,
                None,
            )
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16), ctx():
            loss, _ = step_loss(model, batch, "mlm", 7, step, 256)
        loss.backward()
        if step == 0 and kind.startswith("te_"):
            from te_bench import fp8_count

            expected = 4 * len(model.layers) if precision(kind) == "fp8" else 0
            if fp8_count(model) != expected:
                raise RuntimeError(f"Expected {expected} active TE FP8 projections")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
        if step >= args.warmup:
            residues += int(data.length[rows].sum())
            padded += batch[0].numel()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - mark
    return {
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "precision": precision(kind),
        "variant": kind,
        "first_loss": float(losses[0]),
        "last_loss": float(losses[-1]),
        "compiled": args.compile,
        "padded_tokens": args.padded_tokens,
        "batch_hash": digest.hexdigest(),
        "warmup": args.warmup,
        "warmup_seconds": mark - start,
        "steps": args.steps,
        "seconds": elapsed,
        "residues": residues,
        "padded": padded,
        "residues_s": residues / elapsed,
        "peak_GiB": torch.cuda.max_memory_allocated() / 2**30,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    p.add_argument(
        "--precision",
        choices=VARIANTS,
        required=True,
        help="native uses the stock BF16 encoder. bf16 and fp8 share the same explicit attention layout",
    )
    p.add_argument("--compile", action="store_true")
    p.add_argument("--padded-tokens", type=int, default=DEFAULT_PADDED_TOKENS)
    p.add_argument("--warmup", type=int, default=24)
    p.add_argument("--steps", type=int, default=100)
    args = p.parse_args()
    if args.compile and args.precision.startswith("te_"):
        p.error("The Transformer Engine trials use eager execution")
    if min(args.warmup, args.steps) <= 0 or args.padded_tokens < 512:
        p.error("Use positive step counts and a token budget of at least 512")
    print(json.dumps(benchmark(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
