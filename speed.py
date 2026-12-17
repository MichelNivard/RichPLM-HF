"""Short, matched, one-GPU MLM speed trials. No weights are retained."""

import argparse
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from batches import Corpus
from fetch import sha256
from fp8_model import MLMView, fp8_view
from hf_train import read, upload
from model import Preset, ProteinTransformer
from objectives import step_loss
from protocol import DEFAULT_PADDED_TOKENS
from validation import MaskedPanel

BASE = "MichelNivard/RichPLM-Pilot-1M-v8"
REV = "7fe7b149240c2e084c209ec093073b9727cf7b7b"
DEFAULT = (
    "native",
    "bf16",
    "torchao",
    "te_delayed",
    "te_current",
    "te_fused",
    "te_flash",
    "torchao_compiled",
    "bf16_compiled",
    "winner_large",
)
ALTERNATES = (
    "rowwise",
    "rowwise_hp",
    "torchao_ffn",
    "native_compiled",
    "native_small",
    "torchao_small",
    "bf16_large",
    "native_large",
    "torchao_large",
    "bf16_small",
    "rowwise_small",
    "torchao_ffn_small",
)
WARMUP = 24
MEASURED = 104
ROOT = Path("/work")
BATCHES = {"small": 65536, "large": 147456}
FILES = ["pack/manifest.json", "pack/geometry/train.ptr"] + [
    f"pack/{s}/{f}.bin"
    for s in ("train", "valid")
    for f in ("aa", "ss", "cs219", "offsets")
]


def store(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def split_trial(name):
    budget = DEFAULT_PADDED_TOKENS
    for suffix, value in BATCHES.items():
        if name.endswith("_" + suffix):
            name = name.removesuffix("_" + suffix)
            budget = value
    return name.removesuffix("_compiled"), name.endswith("_compiled"), budget


def precision(kind):
    if kind in ("native", "bf16") or kind.endswith("_bf16"):
        return "bf16"
    return "fp8"


def make_view(base, kind):
    ctx = contextlib.nullcontext
    if kind.startswith("te_"):
        from te_bench import build

        return build(base, kind)
    if kind == "native":
        return base, ctx
    if kind == "bf16":
        return MLMView(base, lambda layer: layer), ctx
    if kind == "torchao":
        return fp8_view(base), ctx
    from torchao.float8 import Float8LinearConfig
    from torchao.float8.float8_linear import Float8Linear

    if kind == "torchao_ffn":
        config = Float8LinearConfig(pad_inner_dim=True)

        def convert(m):
            return (
                Float8Linear.from_float(m, config=config)
                if max(m.weight.shape) == base.preset.feedforward
                else m
            )
    else:
        config = Float8LinearConfig.from_recipe_name(
            {"rowwise": "rowwise", "rowwise_hp": "rowwise_with_gw_hp"}[kind]
        )

        def convert(m):
            return Float8Linear.from_float(m, config=config)

    return MLMView(base, convert), ctx


def trial(name, root):
    kind, compiled, budget = split_trial(name)
    device = torch.device("cuda")
    data = Corpus(root / "prepared/pack", "train")
    data.ptr = np.memmap(
        root / "prepared/pack/geometry/train.ptr", mode="r", dtype="<i8"
    )
    panel = MaskedPanel(Corpus(root / "prepared/pack", "valid"), device)
    ref = read(root / "runs/mlm/validation_curve.json")
    if (
        panel.mask_hash != ref["mask_hash"]
        or panel.counts.tolist() != ref["masked_by_protein"]
    ):
        raise ValueError("Changed validation panel")
    batches = list(islice(data.batches(7, 0, budget), WARMUP + MEASURED))
    if len(batches) != WARMUP + MEASURED:
        raise ValueError("Insufficient batches")
    digest = hashlib.sha256()
    for b in batches:
        digest.update(len(b).to_bytes(8, "little"))
        digest.update(b.tobytes())
    torch.manual_seed(7)
    torch.set_float32_matmul_precision("high")
    base = ProteinTransformer(Preset(), profiles=True).to(device)
    model, ctx = make_view(base, kind)
    model.train()
    # The optimizer must own the actual weights, including fused TE modules.
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True, weight_decay=0.01)
    te = kind.startswith("te_")
    if te:
        from te_bench import fp8_count, sync_base

        sync_base(model, base)
    initial = float(panel.score(base).sum() / panel.counts.sum())
    if abs(initial - ref["points"][0]["masked_nll"]) > 1e-4:
        raise ValueError(f"Different initial validation score {initial}")
    model.train()
    if compiled:
        # Compile one repeated block. Reuse this across sequence lengths and depth.
        if kind == "native":
            for block in base.encoder.layers:
                block.compile(dynamic=True)
        else:
            for block in model.layers:
                block.compile(dynamic=True)
    torch.manual_seed(7)
    torch.cuda.synchronize()
    total = seen = padding = 0
    trace = []
    stats = {}
    blocks = []
    t0 = time.monotonic()
    for j, idx in enumerate(batches):
        if j == WARMUP:
            torch.cuda.synchronize()
            mark = last = time.monotonic()
            last_n = 0
            torch.cuda.reset_peak_memory_stats()
        batch = data.get(idx, False, False, device)
        if batch[0].numel() % 16:
            batch = (
                torch.nn.functional.pad(batch[0], (0, 8), value=21),
                torch.nn.functional.pad(batch[1], (0, 8), value=False),
                None,
                None,
            )
        n = int(data.length[idx].sum())
        total += n
        if j >= WARMUP:
            seen += n
            padding += batch[0].numel() - n
        p = total / 185117567
        lr = 3e-4 * (
            p / 0.03
            if p < 0.03
            else 0.1 + 0.45 * (1 + math.cos(math.pi * (p - 0.03) / 0.97))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)

        def step(batch=batch, j=j):
            with torch.autocast("cuda", dtype=torch.bfloat16), ctx():
                loss, _ = step_loss(model, batch, "mlm", 7, j, 256)
            loss.backward()
            return loss

        if j == 0 and not compiled:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as prof:
                loss = step()
            stats = {
                ev.key: ev.count
                for ev in prof.key_averages()
                if "scaled_mm" in ev.key or "scaled_dot_product" in ev.key
            }
            if te:
                stats["active_te_projections"] = fp8_count(model)
                expected = 4 * len(model.layers) if precision(kind) == "fp8" else 0
                if stats["active_te_projections"] != expected:
                    raise ValueError(f"Expected {expected} active TE FP8 projections")
            elif kind not in ("native", "bf16") and not stats.get(
                "aten::_scaled_mm", 0
            ):
                raise ValueError("Missing hardware FP8 operations")
        else:
            loss = step()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        trace.append(loss.detach())
        if j == 0 or j + 1 == WARMUP:
            print("CHECK", name, j + 1, round(float(loss.detach()), 5), flush=True)
        if j >= WARMUP and (j + 1 - WARMUP) % 26 == 0:
            torch.cuda.synchronize()
            now = time.monotonic()
            blocks.append((seen - last_n) / (now - last))
            last, last_n = now, seen
    torch.cuda.synchronize()
    elapsed = time.monotonic() - mark
    peak = torch.cuda.max_memory_allocated() / 2**30
    losses = torch.stack(trace).float().cpu().tolist()
    if te:
        sync_base(model, base)
    final = float(panel.score(base).sum() / panel.counts.sum())
    if not np.isfinite(losses).all() or not math.isfinite(final):
        raise ValueError("Nonfinite loss")
    return {
        "name": name,
        "precision": precision(kind),
        "compiled": compiled,
        "budget": budget,
        "mask_hash": panel.mask_hash,
        "batch_hash": digest.hexdigest(),
        "steps": len(batches),
        "warmup_steps": WARMUP,
        "warmup_seconds": mark - t0,
        "measured_seconds": elapsed,
        "total_residues": total,
        "measured_residues": seen,
        "padding_residues": padding,
        "residues_s": seen / elapsed,
        "blocks_s": blocks,
        "peak_GiB": peak,
        "start_nll": initial,
        "final_nll": final,
        "start_loss": np.mean(losses[:10]).item(),
        "end_loss": np.mean(losses[-10:]).item(),
        "max_loss": max(losses),
        "stable": bool(max(losses) < 5 and final < initial),
        "operators": stats,
        "losses": losses,
    }


def prepare(root):
    from huggingface_hub import snapshot_download

    for attempt in range(3):
        try:
            snapshot_download(
                BASE,
                revision=REV,
                local_dir=root,
                max_workers=5,
                allow_patterns=["prepared/" + n for n in FILES]
                + ["prepared/inventory.json", "runs/mlm/validation_curve.json"],
            )
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5)
    inventory = read(root / "prepared/inventory.json")
    for name in FILES:
        if sha256(root / "prepared" / name) != inventory[name]["sha256"]:
            raise ValueError("Training data changed")


def run():
    env = os.environ
    repo = env["OUTPUT_REPO"]
    deadline = int(env["RICHPLM_START_EPOCH"]) + 60 * int(env["TOTAL_MINUTES"])
    root = ROOT
    dest = root / "speed"
    dest.mkdir(exist_ok=True)
    if torch.cuda.device_count() != 1 or "H200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected one H200")
    versions = {}
    for dist in (
        "torch",
        "numpy",
        "torchao",
        "flash-attn",
        "transformer-engine",
        "transformer-engine-torch",
    ):
        try:
            versions[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            pass
    print("ENVIRONMENT", versions, flush=True)
    prepare(root)
    explicit = env.get("TRIALS", "")
    todo = explicit.split(",") if explicit else list(DEFAULT + ALTERNATES)
    goal = len(todo) if explicit else len(DEFAULT)
    have_te = importlib.util.find_spec("transformer_engine") is not None
    have_flash = importlib.util.find_spec("flash_attn") is not None
    successes = []
    failures = []
    attempted = set()

    def persist():
        store(
            dest / "results.json",
            {
                "gpu": torch.cuda.get_device_name(0),
                "dataset": BASE,
                "revision": REV,
                "versions": versions,
                "code_revision": env["CODE_REV"],
                "image": env["BENCH_IMAGE"],
                "runs": successes,
                "failed": failures,
            },
        )
        upload(repo, dest, "speed", "Record measured training speed and loss traces")

    for name in todo:
        if len(successes) >= goal:
            break
        if not explicit:
            if name.startswith("te_") and not have_te:
                continue
            if name == "te_flash" and not have_flash:
                continue
        if name == "winner_large":
            good = [
                x
                for x in successes
                if x["stable"]
                and x["budget"] == DEFAULT_PADDED_TOKENS
                and x["precision"] == "fp8"
            ]
            if not good:
                continue
            name = max(good, key=lambda x: x["residues_s"])["name"] + "_large"
        if name in attempted:
            continue
        attempted.add(name)
        left = int(deadline - time.time() - 90)
        if left < 110:
            break
        print("TRIAL", name, "remaining", left, flush=True)
        output = dest / (name + ".json")
        started = time.monotonic()
        try:
            result = subprocess.run(
                [sys.executable, "-u", "speed.py", "--worker", name],
                timeout=min(560, left),
                check=False,
            )
            error = f"exit {result.returncode}" if result.returncode else None
        except subprocess.TimeoutExpired:
            error = "timeout"
        if error or not output.is_file():
            failures.append({"name": name, "error": error or "missing results"})
            print("FAILED_TRIAL", name, error, flush=True)
            continue
        row = read(output)
        row["process_seconds"] = time.monotonic() - started
        if any(
            x["budget"] == row["budget"] and x["batch_hash"] != row["batch_hash"]
            for x in successes
        ):
            raise ValueError("Mismatched batch order")
        successes.append(row)
        print(
            "RESULT",
            len(successes),
            name,
            round(row["residues_s"]),
            round(row["end_loss"], 5),
            round(row["final_nll"], 5),
            row["stable"],
            round(row["warmup_seconds"], 2),
            flush=True,
        )
        if len(successes) % 3 == 0:
            persist()
    persist()
    if len(successes) < goal:
        raise RuntimeError("Short trial set")
    print("SPEED_COMPLETE", len(successes), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker")
    args = cli.parse_args()
    if args.worker:
        store(ROOT / "speed" / (args.worker + ".json"), trial(args.worker, ROOT))
    else:
        run()
