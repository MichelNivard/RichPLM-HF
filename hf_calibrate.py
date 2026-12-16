"""Calibrate one GPU and promote an exact 1M-row v8 calibration pack in place.

Usage: python hf_calibrate.py /work/pack /work/runs
Run once on a fresh local copy. The last output, runs/plan.json, signals success.
"""

import argparse
import fcntl
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

import sweep
from batches import Corpus
from cohort import updates
from fetch import sha256
from protocol import PRIMARY, PROFILE_NAMES, PROFILE_VERSION
from train import stress_rows

ROWS = 1_000_000
GRID = (8192, 16384, 32768)
EFFICIENCY = 0.90
# sweep.launch reserves two minutes of the slot for startup/teardown margins.
SLOT_MINUTES = 4


def preflight(pack, geo, identity):
    manifest = sweep.read(pack / "manifest.json")
    train = manifest["splits"]["train"]
    if identity["loss_version"] != PROFILE_VERSION or train["rows"] != ROWS:
        raise ValueError(f"expected a v8 calibration pack with exactly {ROWS:,} training rows")
    source = identity["cohort_source"]
    if (
        source["seed"] != 7
        or not source["profiles"]
        or any(manifest["profiles"].get(k) != v for k, v in source["profiles"].items())
    ):
        raise ValueError("inconsistent profile source or unexpected training seed")
    rows = pack / "source_rows.bin"
    if rows.stat().st_size != ROWS * 4 or sha256(rows) != manifest["rows_sha256"]:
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
        # Corpus checks both sparse payload sizes lazily on the first lookup.
        data.profile_targets(np.array([0]), 1, "cpu")
    if any(data.profile_info[name]["eligible"] <= 0 for name in PROFILE_NAMES):
        raise ValueError("training split lacks usable profile labels")
    stress_rows(data, max(GRID))
    return manifest, geom, data.length


def calibrate(pack, geo, dest, identity):
    trials = []

    def trial(stage, arm, batch):
        folder = dest / stage / str(batch) / arm
        folder.mkdir(parents=True)
        row = {
            "stage": stage,
            "arm": arm,
            "batch": batch,
            "per_gpu": batch,
            "gpus": 1,
            "compile": False,
        }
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
        return row

    for batch in GRID:
        if trial("scan", "joint", batch)["status"] == "oom":
            break
    best = sweep.choose(trials)
    if best is None:
        raise RuntimeError("no joint batch passed the memory and throughput checks")
    batch = best["batch"]
    confirmed = {}
    for arm in ("joint", "mlm"):
        row = trial("confirm", arm, batch)
        if row["status"] != "ok":
            raise RuntimeError(f"unsafe {arm} confirmation at {batch} padded tokens")
        confirmed[arm] = row
    if not best["gpu"] or any(r["gpu"] != best["gpu"] for r in trials if "gpu" in r):
        raise RuntimeError("GPU model changed during calibration")
    for arm, row in confirmed.items():
        actual = sweep.metrics(dest / "confirm" / str(batch) / arm, identity, row)
        if any(row[k] != value for k, value in actual.items()):
            raise RuntimeError(f"{arm} confirmation changed")
    return confirmed


def promote(pack, geo, runs, identity, manifest, geom, lengths, confirmed):
    batch = confirmed["joint"]["batch"]
    settings = {
        "pack": identity["pack"],
        "geo": identity["geo"],
        "loss_version": PROFILE_VERSION,
        "gpu": confirmed["joint"]["gpu"],
        "gpus": 1,
        "compile": False,
        "batch": batch,
    }
    rates = {arm: confirmed[arm]["residues_s"] for arm in PRIMARY}
    startup = {arm: confirmed[arm]["startup_s"] for arm in PRIMARY}
    tokens = manifest["splits"]["train"]["tokens"]
    steps = updates(lengths, batch)
    seconds = {arm: tokens / (EFFICIENCY * rates[arm]) + startup[arm] for arm in PRIMARY}
    hours = {arm: seconds[arm] / 3600 for arm in PRIMARY}
    manifest["selection"].update(
        kind="production",
        settings=settings,
        proteins=ROWS,
        residues=tokens,
        optimizer_updates=steps,
        rates=rates,
        efficiency=EFFICIENCY,
        projected_wall_hours_by_arm=hours,
        projected_hours_by_arm=hours,
        batch_sweep={
            "grid": GRID,
            "near_peak": sweep.NEAR_PEAK,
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
            "batch": batch,
            "tokens": tokens,
            "rows": ROWS,
            "optimizer_updates": steps,
            "seconds": seconds,
            "startup_seconds": startup,
            "efficiency": EFFICIENCY,
            "gpu": settings["gpu"],
            "gpus": 1,
            "compile": False,
            "loss_version": PROFILE_VERSION,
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
    args = parser.parse_args()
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
        manifest, geom, lengths = preflight(pack, geo, identity)
        dest = runs / "calibrate"
        dest.mkdir()
        for name, source in (("pack", pack), ("geometry", geo)):
            (dest / f"{name}.json").write_bytes((source / "manifest.json").read_bytes())
        confirmed = calibrate(pack, geo, dest, identity)
        plan = promote(pack, geo, runs, identity, manifest, geom, lengths, confirmed)
        print(json.dumps(plan, indent=2), flush=True)
    finally:
        os.close(lock)


if __name__ == "__main__":
    main()
