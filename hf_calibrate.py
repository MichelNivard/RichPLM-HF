"""Calibrate one GPU and promote a five- or seven-loss training pack in place.

Usage: python hf_calibrate.py /work/pack /work/runs
Run once on a fresh local copy. The last output, runs/plan.json, signals success.
"""

import argparse
import fcntl
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import sweep
from batches import Corpus
from cohort import updates
from fetch import sha256
from protocol import (
    CURRENT_VERSIONS,
    DEFAULT_PADDED_TOKENS,
    H200_PADDED_TOKENS,
    PRIMARY,
    PROFILE_NAMES,
    PROFILE_VERSION,
    is_h200,
    pack_loss_version,
)
from train import stress_rows

GRID = (DEFAULT_PADDED_TOKENS, 65_536, 32_768, 16_384, 8_192)
EFFICIENCY = 0.90
# sweep.launch reserves two minutes of the slot for startup/teardown margins.
SLOT_MINUTES = 4


def batch_grid(gpu):
    return (H200_PADDED_TOKENS, *GRID) if is_h200(gpu) else GRID


def preflight(pack, geo, identity, *, gpu_name=""):
    manifest = sweep.read(pack / "manifest.json")
    train = manifest["splits"]["train"]
    version = pack_loss_version(manifest)
    if version not in CURRENT_VERSIONS or version != identity["loss_version"] or train["rows"] <= 0:
        raise ValueError("expected a nonempty pack matching the current calibration protocol")
    source = identity["cohort_source"]
    if source["seed"] != 7:
        raise ValueError("unexpected training seed")
    if version == PROFILE_VERSION and (
        not source.get("profiles")
        or not manifest.get("profiles")
        or any(manifest["profiles"].get(k) != v for k, v in source["profiles"].items())
    ):
        raise ValueError("missing or inconsistent profile source")
    rows = pack / "source_rows.bin"
    if rows.stat().st_size != train["rows"] * 4 or sha256(rows) != manifest["rows_sha256"]:
        raise ValueError("changed training rows")
    indices = np.fromfile(rows, dtype="<i4")
    if indices[0] < 0 or np.any(indices[1:] <= indices[:-1]):
        raise ValueError("training source rows must be unique and sorted")

    geom = sweep.read(geo / "manifest.json")
    for split in ("valid", "test", "train"):
        data = Corpus(pack, split, geo)
        expected = manifest["splits"][split]
        if (
            not len(data.length)
            or len(data.length) != expected["rows"]
            or data.off[0] != 0
            or data.off[-1] != expected["tokens"]
            or np.any((data.length < 1) | (data.length > 512))
            or len(data.xyz) != data.off[-1]
        ):
            raise ValueError(f"inconsistent {split} tracks")
        if geom["sha256"][split] != [sha256(geo / f"{split}.{ext}") for ext in ("ptr", "xyz")]:
            raise ValueError(f"changed {split} geometry")
        if version == PROFILE_VERSION:
            # Corpus checks both sparse payload sizes lazily on the first lookup.
            data.profile_targets(np.array([0]), 1, "cpu")
    if version == PROFILE_VERSION and any(
        data.profile_info[name]["eligible"] <= 0 for name in PROFILE_NAMES
    ):
        raise ValueError("training split lacks usable profile labels")
    stress_rows(data, max(batch_grid(gpu_name)))
    return manifest, geom, data.length


def calibrate(pack, geo, dest, identity, *, gpu_name="", deadline=None):
    """Pick the first batch that passes a fresh joint scan and both confirmations."""
    trials = []
    gpu = gpu_name or None
    compiled = is_h200(gpu_name)

    def trial(stage, arm, batch):
        nonlocal gpu
        if deadline is not None and deadline - time.monotonic() < 60 * SLOT_MINUTES:
            raise RuntimeError("too little time remains for another calibration trial")
        folder = dest / stage / str(batch) / arm
        folder.mkdir(parents=True)
        row = {
            "stage": stage,
            "arm": arm,
            "batch": batch,
            "per_gpu": batch,
            "gpus": 1,
            "compile": compiled,
        }
        if compiled:
            row["compile_mode"] = "blocks"
        print(f"Calibrating {stage} {arm} at {batch} padded tokens", flush=True)
        row["status"] = sweep.launch(folder, pack, geo, row, SLOT_MINUTES)
        if row["status"] == "completed":
            # This also checks both full 512-residue stress steps, the exact
            # input hashes, execution mode, and at least 60 steady seconds.
            row.update(sweep.metrics(folder, identity, row))
        trials.append(row)
        sweep.write(dest / "trials.json", trials)
        print(json.dumps(row), flush=True)
        if row["status"] not in ("ok", "low_headroom", "oom"):
            raise RuntimeError(f"calibration failed, inspect {folder / 'train.log'}")
        if row["status"] != "oom":
            if not row["gpu"] or gpu is not None and row["gpu"] != gpu:
                raise RuntimeError("GPU model changed during calibration")
            gpu = row["gpu"]
        return row

    for batch in batch_grid(gpu_name):
        # Only memory pressure allows a smaller batch. A time limit, training
        # failure, or invalid measurement cannot be treated as a memory signal.
        if trial("scan", "joint", batch)["status"] != "ok":
            continue
        joint = trial("confirm", "joint", batch)
        if joint["status"] != "ok":
            continue
        mlm = trial("confirm", "mlm", batch)
        if mlm["status"] != "ok":
            continue
        confirmed = {"joint": joint, "mlm": mlm}
        for arm, row in confirmed.items():
            actual = sweep.metrics(dest / "confirm" / str(batch) / arm, identity, row)
            if any(row[k] != value for k, value in actual.items()):
                raise RuntimeError(f"{arm} confirmation changed")
        return confirmed
    raise RuntimeError("no batch passed memory checks for both arms")


def promote(pack, geo, runs, identity, manifest, geom, lengths, confirmed):
    version = pack_loss_version(manifest)
    if version not in CURRENT_VERSIONS or version != identity["loss_version"]:
        raise ValueError("loss protocol differs from calibration")
    batch = confirmed["joint"]["batch"]
    gpu = confirmed["joint"]["gpu"]
    compiled = is_h200(gpu)
    if batch not in batch_grid(gpu) or any(
        row["batch"] != batch
        or row["gpu"] != gpu
        or row["compile"] != compiled
        or row.get("compile_mode") != ("blocks" if compiled else None)
        for row in (confirmed[arm] for arm in PRIMARY)
    ):
        raise ValueError("inconsistent paired calibration settings")
    settings = {
        "pack": identity["pack"],
        "geo": identity["geo"],
        "loss_version": version,
        "gpu": gpu,
        "gpus": 1,
        "compile": compiled,
        "batch": batch,
    }
    if compiled:
        settings["compile_mode"] = "blocks"
    rates = {arm: confirmed[arm]["residues_s"] for arm in PRIMARY}
    startup = {arm: confirmed[arm]["startup_s"] for arm in PRIMARY}
    tokens = manifest["splits"]["train"]["tokens"]
    steps = updates(lengths, batch)
    seconds = {arm: tokens / (EFFICIENCY * rates[arm]) + startup[arm] for arm in PRIMARY}
    hours = {arm: seconds[arm] / 3600 for arm in PRIMARY}
    manifest["selection"].update(
        kind="production",
        settings=settings,
        proteins=len(lengths),
        residues=tokens,
        optimizer_updates=steps,
        rates=rates,
        efficiency=EFFICIENCY,
        projected_wall_hours_by_arm=hours,
        projected_hours_by_arm=hours,
        batch_sweep={
            "grid": batch_grid(gpu),
            "policy": "first-safe-pair",
            "memory_limit": sweep.MEMORY_LIMIT,
        },
    )
    # Keep the row order and all data files untouched. Stage both metadata
    # updates locally. A partially replaced pair fails Corpus's binding check.
    pack_path, geo_path = pack / "manifest.json", geo / "manifest.json"
    with tempfile.TemporaryDirectory(dir=pack) as tmp:
        root = Path(tmp)
        new_pack, new_geo = root / "pack.json", root / "geometry.json"
        sweep.write(new_pack, manifest)
        geom["pack_sha256"] = sha256(new_pack)
        sweep.write(new_geo, geom)
        plan = {
            "rates": rates,
            **settings,
            "tokens": tokens,
            "rows": len(lengths),
            "optimizer_updates": steps,
            "seconds": seconds,
            "startup_seconds": startup,
            "efficiency": EFFICIENCY,
            # Bind the plan to the promoted manifests, not the calibration copies.
            "pack": geom["pack_sha256"],
            "geo": sha256(new_geo),
        }
        if sweep.identify(pack, geo) != identity:
            raise ValueError("calibration inputs changed before promotion")
        old_pack, old_geo = root / "old-pack.json", root / "old-geometry.json"
        old_pack.write_bytes(pack_path.read_bytes())
        old_geo.write_bytes(geo_path.read_bytes())
        try:
            new_geo.replace(geo_path)
            new_pack.replace(pack_path)
            if sha256(pack_path) != plan["pack"] or sha256(geo_path) != plan["geo"]:
                raise ValueError("production manifest digest mismatch")
            Corpus(pack, "train", geo)
            sweep.write(runs / "plan.json", plan)
        except BaseException:
            old_pack.replace(pack_path)
            old_geo.replace(geo_path)
            raise
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--deadline", type=float, help="local monotonic deadline in seconds")
    args = parser.parse_args()
    if args.deadline is not None and not math.isfinite(args.deadline):
        parser.error("--deadline must be finite")
    pack, runs = args.pack.resolve(), args.runs.resolve()
    geo = pack / "geometry"
    if (
        int(os.environ.get("WORLD_SIZE", "1")) != 1
        or int(os.environ.get("RANK", "0")) != 0
        or torch.cuda.device_count() != 1
    ):
        parser.error("this calibration requires a single visible CUDA GPU and one process")
    runs.mkdir(parents=True, exist_ok=True)
    lock = os.open(pack, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (runs / "plan.json").exists() or (runs / "train").exists():
            raise FileExistsError("use a fresh runs directory")
        identity = sweep.identify(pack, geo)
        gpu_name = torch.cuda.get_device_name(0)
        manifest, geom, lengths = preflight(pack, geo, identity, gpu_name=gpu_name)
        dest = runs / "calibrate"
        dest.mkdir()
        for name, source in (("pack", pack), ("geometry", geo)):
            (dest / f"{name}.json").write_bytes((source / "manifest.json").read_bytes())
        confirmed = calibrate(pack, geo, dest, identity, gpu_name=gpu_name, deadline=args.deadline)
        plan = promote(pack, geo, runs, identity, manifest, geom, lengths, confirmed)
        print(json.dumps(plan, indent=2), flush=True)
    finally:
        os.close(lock)


if __name__ == "__main__":
    main()
