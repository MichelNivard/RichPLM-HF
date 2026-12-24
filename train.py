"""Train one matched arm on one node. Resume at an exact minibatch boundary."""

import argparse
from bisect import bisect_right
import json
import itertools
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from parallel import ShardedObjective, checkpoint_rng
from batches import Corpus
from fetch import sha256
from model import Preset, ProteinTransformer
from objectives import step_loss
from protocol import (
    DEFAULT_MODEL_SIZE,
    DEFAULT_PADDED_TOKENS,
    FOLDCOMP_WIDTHS,
    GEOMETRY,
    H200_PADDED_TOKENS,
    LENGTH_GROUP,
    LOSS_COUNTS,
    LOSS_VERSION,
    MODEL_SPECS,
    loss_recipe,
    OPTIONAL,
    PRIMARY,
    PROFILE_VERSION,
    TOKEN_HEADS,
    check_model_settings,
    compile_mode,
    foldcomp_heads,
    is_h200,
    model_batch,
    model_peak_lr,
    speedrun_settings,
)
from validation import PERCENT, ValidationCurve


def atomic_save(payload, path):
    tmp = path.with_suffix(".part")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def stress_rows(data, batch):
    """Fill the longest bucket with real geometry, repeating only during warmup."""
    import numpy as np

    context = getattr(data, "context", 512)
    if batch < context:
        raise ValueError("stress batch must fit at least one full context")
    candidates = np.flatnonzero((data.length == context) & (data.ptr >= 0))
    rows = []
    for row in candidates:
        start = int(data.ptr[row])
        if np.isfinite(data.xyz[start : start + context]).all(1).sum() >= 2:
            rows.append(row)
            if len(rows) == batch // context:
                break
    if not rows:
        raise ValueError(f"batch sweep needs a {context}-residue crop with confident coordinates")
    return np.resize(np.asarray(rows), batch // context)


def peak_memory(device, world):
    # Measure the busiest rank, including the allocator cache. The model
    # can otherwise appear to fit on rank zero while another rank is full.
    if device.type != "cuda":
        return {}
    allocated = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    total = torch.cuda.get_device_properties(device).total_memory
    stats = torch.tensor(
        [allocated / 2**30, reserved / 2**30, reserved / total], device=device, dtype=torch.float64
    )
    if world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    return dict(zip(("peak_allocated_gib", "peak_reserved_gib", "peak_fraction"), stats.tolist()))


def default_budget(gpu, world, calibration, size=DEFAULT_MODEL_SIZE):
    """The CLI accepts a global budget. Sweep rows already include the GPU count."""
    if size != DEFAULT_MODEL_SIZE:
        return model_batch(size, legacy=True)
    if is_h200(gpu):
        return H200_PADDED_TOKENS if calibration else H200_PADDED_TOKENS * world
    if calibration:
        return 32_768 if "H100" in gpu.upper() else 8192
    return DEFAULT_PADDED_TOKENS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("run", type=Path)
    experiment = parser.add_mutually_exclusive_group(required=True)
    experiment.add_argument("--losses", choices=LOSS_COUNTS, type=int,
                            help="matched UniRef90 recipe, one pass over the training split")
    experiment.add_argument("--arm", choices=PRIMARY + OPTIONAL + ("3di",),
                            help="custom or historical experiment with explicit --tokens")
    parser.add_argument("--geometry", type=Path)
    parser.add_argument(
        "--foldcomp-heads", nargs="+", choices=tuple(FOLDCOMP_WIDTHS), default=(),
        help="add one loss per selected Foldcomp target to this arm (default: none)",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        help="non-padding residues (automatic for --losses)",
    )
    parser.add_argument("--padded-tokens", type=int, help="global padded tokens per step (production follows calibration)")
    parser.add_argument(
        "--model-size", type=str.lower, choices=tuple(MODEL_SPECS),
        help="for standalone packs only. Calibration and production follow the cohort",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--distance-mode",
        choices=("full", "sampled"),
        help="geometry loss for joint and distance arms (new runs default to full)",
    )
    parser.add_argument("--pairs", type=int, default=256, help="proposals per crop in sampled mode")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        help="compile the training encoder with TorchInductor (production follows calibration)",
    )
    parser.add_argument(
        "--backend", choices=("native", "packed", "mixed"), default="native",
        help="matched encoder execution: native, packed BF16, or packed with selective TE FP8",
    )
    parser.add_argument("--tiny", action="store_true", help="integration fixture architecture")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--minutes",
        type=float,
        default=0,
        help="wallclock per invocation, save then exit",
    )
    parser.add_argument("--chunk-steps", type=int, default=0)
    parser.add_argument(
        "--calibration", action="store_true", help="write a completed throughput record"
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="disposable calibration, including maximum-context memory stress",
    )
    args = parser.parse_args()
    args.mlm_weight = None
    if args.losses is not None:
        if args.foldcomp_heads or args.distance_mode == "sampled" or args.geometry:
            parser.error("--losses uses the pack geometry, fixed heads and full distances")
        args.arm, args.foldcomp_heads, args.mlm_weight = loss_recipe(args.losses)
    elif args.tokens is None:
        parser.error("--arm requires --tokens")
    try:
        angles = foldcomp_heads(args.foldcomp_heads)
    except ValueError as exc:
        parser.error(str(exc))
    manifest = json.loads((args.pack / "manifest.json").read_text())
    selection = manifest.get("selection", {})
    if args.losses is not None:
        if selection.get("kind") != "uniref90":
            parser.error("--losses requires a pack from uniref90.py")
        target = manifest["splits"]["train"]["tokens"]
        if args.tokens is not None and args.tokens != target:
            parser.error("--losses uses the exact training split token count")
        args.tokens = target
    pack_settings = check_model_settings(manifest)
    context = pack_settings["max_length"]
    size = args.model_size or pack_settings["model_size"]
    if selection.get("kind") in ("calibration", "production") and size != pack_settings["model_size"]:
        parser.error("model size is fixed by the cohort. Make a new calibration pack to change it")
    peak_lr = model_peak_lr(size, legacy=args.losses is None)
    if args.sweep and (
        not args.calibration
        or (args.padded_tokens is not None and args.padded_tokens < context)
        or args.arm not in PRIMARY
        or args.distance_mode == "sampled"
    ):
        parser.error(f"sweep requires full-distance primary calibration and at least {context} tokens")
    if args.geometry is None and (args.pack / "geometry/manifest.json").is_file():
        args.geometry = args.pack / "geometry"
    if args.arm in GEOMETRY and not args.geometry:
        parser.error("distance objectives require a completed geometry pack")
    if min(args.tokens, args.pairs, args.save_every, args.log_every) < 1 or (
        args.padded_tokens is not None and args.padded_tokens < 1
    ):
        parser.error("budgets and intervals must be positive")
    started = time.monotonic()
    device = torch.device(args.device)
    use_cuda = device.type == "cuda"
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    packed = args.backend != "native"
    mixed = args.backend == "mixed"
    if packed and (not args.losses or not use_cuda or args.tiny or world != 1):
        parser.error("packed and mixed require a full-size, single-GPU --losses run")
    if mixed and args.compile:
        parser.error("mixed uses Transformer Engine instead of --compile")
    if world > 1:
        if use_cuda:
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if use_cuda else "gloo")
        if args.distance_mode == "sampled":
            parser.error("multi-GPU training requires full distances")
    gpu = torch.cuda.get_device_name(device) if use_cuda else "CPU"
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    preset = (
        Preset(32, 2, 4, 128, 8, context) if args.tiny else Preset.for_size(size, context)
    )
    data = Corpus(args.pack, "train", args.geometry)
    if args.losses is not None:
        if data.loss_version != LOSS_VERSION:
            parser.error("unexpected objective version in UniRef90 pack")
        if (len(data.length) != manifest["splits"]["train"]["proteins"]
                or int(data.off[-1]) != args.tokens):
            parser.error("pack and single-pass totals disagree")
        if args.padded_tokens is None:
            args.padded_tokens = model_batch(size)
        if args.compile is None:
            args.compile = not mixed and ("H100" in gpu.upper() or is_h200(gpu))
    if args.arm in OPTIONAL and (data.loss_version < 5 or args.calibration):
        parser.error("optional arms require a UniRef30 pack with loss version 5 or later")
    profiles = data.loss_version == PROFILE_VERSION
    if selection.get("kind") == "production" and not args.calibration:
        if data.loss_version >= 4 and args.arm not in PRIMARY + OPTIONAL:
            parser.error("invalid UniRef30 production arm")
        expected = selection["settings"]
        if list(angles) != expected.get("foldcomp_heads", []):
            parser.error("production requires the Foldcomp heads chosen during calibration")
        compiled = expected.get("compile", False)
        if args.compile is not None and args.compile != compiled:
            parser.error("production requires the execution mode chosen by calibration")
        args.compile = compiled
        if args.padded_tokens is None:
            args.padded_tokens = expected["batch"]
        blocks = compile_mode(gpu, compiled) == "blocks"
        if expected.get("compile_mode") != ("blocks" if blocks else None):
            parser.error("production requires the same compiler path as calibration")
        if (
            args.tokens != manifest["splits"]["train"]["tokens"]
            or args.padded_tokens != expected["batch"]
            or args.distance_mode == "sampled"
            or world != expected.get("gpus", 1)
            or args.tiny
            or expected["loss_version"] != data.loss_version
        ):
            parser.error(
                "production requires its calibrated batch, full-size model, full geometry and one complete pass"
            )
        if use_cuda and gpu != expected["gpu"]:
            parser.error("production GPU model differs from calibration")
    if args.padded_tokens is None:
        args.padded_tokens = default_budget(gpu, world, args.calibration, size)
    if args.compile is None:
        args.compile = is_h200(gpu)
    mode = "Transformer Engine" if mixed else compile_mode(gpu, args.compile)
    if rank == 0:
        print(
            f"GPU={gpu} size={size} context={context} peak_lr={peak_lr} "
            f"global_padded_tokens={args.padded_tokens} mode={mode}", flush=True,
        )
    if args.arm in GEOMETRY and not (data.ptr >= 0).any():
        raise ValueError("no coordinate coverage; inspect the join before training")
    missing = set(angles).difference(data.foldcomp_info.get("groups", ()))
    if missing:
        parser.error(f"pack lacks {sorted(missing)}. Prepare a pack using foldcomp_pack.py")
    settings = speedrun_settings(size, args.backend) if args.losses else {}
    model_type = ProteinTransformer
    if packed:
        from packed import Fused, Packed, prefetch
        model_type = Fused if mixed else Packed
    model = model_type(
        preset, cs219=data.loss_version >= 4, profiles=profiles,
        foldcomp_heads=angles, engram_width=settings.get("engram_width", 0),
        bond_mean=data.foldcomp_info.get("bond_mean"),
        bond_std=data.foldcomp_info.get("bond_std"),
    ).to(device)
    if mixed:
        model.setup()
    if args.losses:
        from muon import Hybrid
        optimizer = Hybrid(model, peak_lr, settings["muon_peak"])
        if rank == 0:
            print("Speedrun", settings, "parameters", sum(p.numel() for p in model.parameters()), flush=True)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.01, fused=use_cuda)
    signature = dict(
        arm=args.arm,
        loss_version=data.loss_version,
        length_group=LENGTH_GROUP,
        preset=preset.to_dict(),
        seed=args.seed,
        batch=args.padded_tokens,
        pairs=args.pairs,
        tokens=args.tokens,
        pack=sha256(args.pack / "manifest.json"),
        geo=sha256(args.geometry / "manifest.json") if args.geometry else None,
    )
    if args.losses is not None:
        signature.update(losses=args.losses, mlm_weight=args.mlm_weight, **settings)
    if size != DEFAULT_MODEL_SIZE:
        signature["peak_lr"] = peak_lr
    if angles:
        signature["foldcomp_heads"] = list(angles)
        if rank == 0:
            print("Foldcomp heads:", ", ".join(angles), flush=True)
    # Omit the key for eager runs to preserve old checkpoints and validation curves.
    if args.compile:
        signature["compile"] = True
        if mode == "blocks":
            signature["compile_mode"] = mode
        model.compile_encoder(mode=mode)
    distributed = None
    if world > 1:
        signature["world_size"] = world
        distributed = DistributedDataParallel(
            ShardedObjective(model, args, rank, world, data.loss_version),
            device_ids=[device.index] if use_cuda else None,
            find_unused_parameters=True,
        )
        torch.manual_seed(args.seed + 1 + rank)
    args.run.mkdir(parents=True, exist_ok=True)
    latest = args.run / "latest.pt"
    distance_mode = args.distance_mode or "full"
    step = tokens = epoch = cursor = proteins = 0
    if args.sweep and (latest.exists() or (args.run / "steps.jsonl").exists()):
        raise ValueError("sweep requires a fresh trial directory")
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        # A resumed run must keep the objective used for its preceding updates.
        if ck["signature"].get("loss_version") != data.loss_version:
            raise ValueError("Checkpoint loss protocol differs from the current run")
        if (
            selection.get("kind") == "production"
            and signature["loss_version"] != selection["settings"]["loss_version"]
        ):
            raise ValueError("checkpoint and production calibration used different objectives")
        if args.arm in GEOMETRY:
            previous_mode = ck["signature"].get("distance_mode", "sampled")
            ck["signature"]["distance_mode"] = previous_mode
            distance_mode = args.distance_mode or previous_mode
            signature["distance_mode"] = distance_mode
        if ck["signature"] != signature:
            raise ValueError("resume configuration or data changed")
        if distributed is not None:
            distributed.module.loss_version = signature["loss_version"]
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer"])
        if mixed:
            model.restore_precision(ck["precision_state"])
        state = ck["rank_rng"][rank] if world > 1 else dict(cpu=ck["rng"], cuda=ck["cuda_rng"])
        torch.set_rng_state(state["cpu"])
        if use_cuda:
            torch.cuda.set_rng_state(state["cuda"], device)
        step, tokens, epoch, cursor, proteins = ck["position"]
        del ck
    elif args.arm in GEOMETRY:
        signature["distance_mode"] = distance_mode

    if args.losses and rank == 0 and not args.sweep:
        # A hard stop can leave the log ahead of the last atomic checkpoint.
        log = args.run / "steps.jsonl"
        if log.exists():
            tmp = log.with_suffix(".part")
            with log.open() as old, tmp.open("w") as clean:
                for line in old:
                    if not line.endswith("\n") or json.loads(line)["step"] > step:
                        break
                    clean.write(line)
            tmp.replace(log)

    def save():
        ranks = checkpoint_rng(device, world) if world > 1 else None
        if rank:
            return
        base = dict(
            model_state_dict=model.state_dict(),
            architecture=preset.to_dict(),
            step=step,
            position=(step, tokens, epoch, cursor, proteins),
            signature=signature,
        )
        atomic_save(
            dict(
                **base,
                optimizer=optimizer.state_dict(),
                **({"precision_state": model.precision_state()} if mixed else {}),
                rank_rng=ranks,
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(device) if use_cuda else None,
            ),
            latest,
        )
        if tokens >= args.tokens:
            if args.losses and (tokens != args.tokens or proteins != len(data.length) or epoch != 0):
                raise ValueError("final checkpoint did not complete exactly one pass")
            atomic_save(base, args.run / "final.pt")

    curve = None
    marks = []
    if not args.calibration:
        marks = sorted({(args.tokens * percent + 99) // 100 for percent in PERCENT})
        if rank == 0:
            curve = ValidationCurve(Corpus(args.pack, "valid"), device, args.run, signature, step)
            # Old checkpoints can supply their current point. Lost history stays missing.
            if step == 0 or not curve.points or tokens >= args.tokens:
                curve.record(model, step, tokens, proteins)
        if world > 1:
            dist.barrier()

    if tokens >= args.tokens:
        if not (args.run / "final.pt").exists():
            save()
        if world > 1:
            dist.destroy_process_group()
        return
    initial_step = step
    initial_tokens = tokens
    mark, previous_tokens = time.monotonic(), tokens
    stress = stress_rows(data, args.padded_tokens) if args.sweep else None
    stress_tokens = 0
    options = dict(
        want_ss=args.arm in TOKEN_HEADS,
        want_xyz=args.arm in GEOMETRY,
        want_cs219=args.arm in ("joint", "tokens") and data.loss_version >= 4,
        want_profiles=profiles and args.arm == "joint",
        want_foldcomp=angles,
    )
    while tokens < args.tokens:
        batches = data.batches(args.seed, epoch, args.padded_tokens)
        if args.sweep and epoch == 0:
            # Test a full step and another with optimizer state already allocated.
            # These steps fall inside the discarded warmup, never in production.
            batches = itertools.chain((stress, stress), batches)
        remaining = itertools.islice(batches, cursor, None)
        if packed:
            stream = prefetch(data, remaining, device, options)
        else:
            stream = ((rows, data.get(rows, device=device, **options), None) for rows in remaining)
        for index, (rows, batch, layout) in enumerate(stream, start=cursor):
            if packed:
                model.layout = layout
            if mixed:
                model.progress = tokens / args.tokens
            n = int(data.length[rows].sum())
            if args.sweep and step < 2:
                stress_tokens += n
            # Same warmup and cosine decay at the same biological token count in both arms.
            progress = min(1.0, (tokens + n) / args.tokens)
            ratio = (
                progress / 0.03
                if progress < 0.03
                else 0.1 + 0.9 * (1 + math.cos(math.pi * (progress - 0.03) / 0.97)) / 2
            )
            for group in optimizer.param_groups:
                group["lr"] = group.get("lr_scale", 1) * peak_lr * ratio
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                loss, parts = (
                    distributed(batch, step)
                    if distributed is not None
                    else step_loss(
                        model,
                        batch,
                        args.arm,
                        args.seed,
                        step,
                        args.pairs,
                        distance_mode,
                        loss_version=signature["loss_version"],
                        mlm_weight=args.mlm_weight,
                    )
                )
            if step == 0 and args.arm in GEOMETRY and parts["eligible_pairs"].item() == 0:
                raise ValueError(
                    "first update has no geometry labels; increase coverage or batch size"
                )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not packed)
            if packed:
                torch._assert_async(torch.isfinite(norm) & torch.isfinite(loss), "nonfinite loss/gradient")
            optimizer.step()
            step, tokens, proteins, cursor = (
                step + 1,
                tokens + n,
                proteins + len(rows),
                index + 1,
            )
            if marks and bisect_right(marks, tokens - n) < bisect_right(marks, tokens):
                if rank == 0:
                    curve.record(model, step, tokens, proteins)
                if world > 1:
                    dist.barrier()
            if step % args.log_every == 0 or step == 1:
                if use_cuda:
                    torch.cuda.synchronize(device)
                now = time.monotonic()
                row = dict(
                    step=step,
                    tokens=tokens,
                    proteins=proteins,
                    tokens_s=(tokens - previous_tokens) / (now - mark),
                    lr=optimizer.param_groups[0]["lr"],
                    peak_GiB=torch.cuda.max_memory_allocated(device) / 2**30 if use_cuda else 0,
                    **{key: float(val) for key, val in parts.items()},
                )
                if rank == 0:
                    print(json.dumps(row), flush=True)
                    with (args.run / "steps.jsonl").open("a") as out:
                        out.write(json.dumps(row) + "\n")
                mark, previous_tokens = now, tokens
            end_chunk = (args.minutes > 0 and time.monotonic() - started >= 60 * args.minutes) or (
                args.chunk_steps > 0 and step - initial_step >= args.chunk_steps
            )
            if world > 1:
                flag = torch.tensor(int(end_chunk), device=device)
                dist.broadcast(flag, src=0)
                end_chunk = bool(flag.item())
            if not args.sweep and (
                step % args.save_every == 0 or end_chunk or tokens >= args.tokens
                or (args.losses and step == 100)
            ):
                save()
            if end_chunk or tokens >= args.tokens:
                stats = peak_memory(device, world) if args.sweep else {}
                if args.calibration and rank == 0:
                    report = dict(
                        arm=args.arm,
                        device=device.type,
                        gpus=world,
                        gpu=gpu,
                        tiny=args.tiny,
                        model_size=size,
                        max_length=context,
                        peak_lr=peak_lr,
                        compile=bool(args.compile),
                        tokens=tokens - initial_tokens,
                        batch=args.padded_tokens,
                        loss_version=signature["loss_version"],
                        mlm_weight=args.mlm_weight,
                        distance_mode=distance_mode,
                        pack=signature["pack"],
                        geo=signature["geo"],
                        cohort_source=selection.get("source"),
                        elapsed_seconds=time.monotonic() - started,
                    )
                    if args.losses is not None:
                        report.update(losses=args.losses, mlm_weight=args.mlm_weight, **settings)
                    if angles:
                        report["foldcomp_heads"] = list(angles)
                    if args.sweep:
                        report.update(stats, stress_tokens=stress_tokens, steps=step)
                    if mode == "blocks":
                        report["compile_mode"] = mode
                    temp = args.run / "calibration.part"
                    temp.write_text(json.dumps(report, indent=2))
                    temp.replace(args.run / "calibration.json")
                if world > 1:
                    dist.destroy_process_group()
                return
        if args.losses and not args.sweep:
            raise RuntimeError("exhausted the training split before the declared token count")
        epoch, cursor = epoch + 1, 0


if __name__ == "__main__":
    main()
