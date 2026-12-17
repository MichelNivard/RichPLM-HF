"""Freeze a seed-ordered sample for calibration or a single pass within the measured GPU budget."""

import argparse
from contextlib import ExitStack
import json
import math
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np
from budget import steady_rate
from fetch import sha256
from protocol import (
    BUCKETS, CS219_STATES, LOSS_VERSION, PROFILE_VERSION, compile_mode,
    pack_loss_version, residue_histogram,
)
from sweep import NEAR_PEAK, confirmed, write_table
import profiles


def measured_budget(calibration, source, hours, efficiency, active_hours, loss_version, chunk):
    rates, overhead = {}, {}
    signatures = []
    for arm in ("mlm", "joint"):
        folder = calibration / arm
        record = json.loads((folder / "calibration.json").read_text())
        if record["arm"] != arm or record["tiny"] or record["device"] != "cuda":
            raise ValueError("expected completed GPU calibration for each production-size arm")
        calibrated_source = dict(record["cohort_source"])
        if record["loss_version"] == LOSS_VERSION:
            # A reused calibration pack may have dormant companion tracks.
            calibrated_source.pop("profiles", None)
        if calibrated_source != source:
            raise ValueError(
                "calibration used a different candidate pool, holdout screen or sampling seed"
            )
        if record["loss_version"] != loss_version:
            raise ValueError("repeat calibration with the objectives for this source pack")
        if arm == "joint" and record["distance_mode"] != "full":
            raise ValueError("expected full-distance calibration")
        rates[arm] = steady_rate(folder / "steps.jsonl")
        if not math.isfinite(rates[arm]) or rates[arm] <= 0:
            raise ValueError("invalid calibration rate")
        # Steady rates omit warmup. Reserve the measured excess time once per
        # Slurm segment, since the next node may have a cold compiler cache.
        overhead[arm] = 0.0
        if "tokens" in record:
            excess = (
                record["elapsed_seconds"]
                - (record["tokens"] - record.get("stress_tokens", 0)) / rates[arm]
            )
            overhead[arm] = max(0.0, excess / 3600)
            if overhead[arm] >= chunk:
                raise ValueError("calibration overhead exceeds the requested segment length")
        settings = {k: record[k] for k in ("pack", "geo", "batch", "loss_version", "gpu")}
        settings["compile"] = record.get("compile", False)
        if compile_mode(record["gpu"], settings["compile"]) == "blocks":
            settings["compile_mode"] = "blocks"
        if record.get("compile_mode") != settings.get("compile_mode"):
            raise ValueError("calibration compiler path does not match the GPU")
        settings["gpus"] = int(record.get("gpus", 1))
        if settings["gpus"] not in (1, 2, 4):
            raise ValueError("unrecognized calibration layout")
        signatures.append(settings)
    if signatures[0] != signatures[1]:
        raise ValueError("mismatched calibration settings")
    gpus = signatures[0]["gpus"]
    elapsed = min(hours / gpus, active_hours)
    whole, tail = divmod(elapsed, chunk)
    budget = min(
        rate * (whole * (chunk - overhead[arm]) + max(0, tail - overhead[arm]))
        for arm, rate in rates.items()
    )
    return math.floor(3600 * efficiency * budget), dict(
        rates=rates,
        overhead_hours_per_segment=overhead,
        hours_per_arm=hours,
        efficiency=efficiency,
        settings=signatures[0],
    )


def preferred_layout(layouts, deadline):
    # If the user set a deadline, preserve the largest feasible common corpus first.
    options = [x for x in layouts if x["proteins"] > 0]
    if not options:
        raise ValueError("no complete protein fits the requested selection")
    if deadline is not None:
        largest = max(x["proteins"] for x in options)
        options = [x for x in options if x["proteins"] == largest]
    peak = max(x["slower_arm_per_gpu_s"] for x in options)
    near = [x for x in options if x["slower_arm_per_gpu_s"] >= NEAR_PEAK * peak]
    return min(
        near,
        key=lambda x: (
            x["settings"]["batch"],
            max(x["projected_calendar_hours_by_arm"].values()),
            -x["slower_arm_per_gpu_s"],
        ),
    )


def updates(lengths, batch):
    # Mirror Corpus.batches, including one partial tail per nonempty bucket.
    counts = np.bincount(lengths, minlength=513).cumsum()
    low = total = 0
    for high in BUCKETS:
        size = max(1, batch // high)
        total += (int(counts[high] - counts[low]) + size - 1) // size
        low = high
    return total


def project_trials(trials, tokens, efficiency, chunk, queue):
    for row in trials:
        if row["status"] != "ok":
            continue
        overhead = row["startup_s"] / 3600
        work = tokens / (3600 * efficiency * row["residues_s"])
        if overhead < chunk:
            segments = math.ceil(work / (chunk - overhead))
            wall = work + segments * overhead
            row.update(
                full_pool_residues=tokens,
                full_pool_wall_h=wall,
                full_pool_calendar_h=wall + segments * queue,
                full_pool_gpu_h=wall * row["gpus"],
            )


def index_coordinates(pack):
    """Expose the aligned UniRef coordinates in the same format as a legacy geometry join."""
    dest = pack / "geometry"
    dest.mkdir()
    coverage, digests = {}, {}
    for split in ("train", "valid", "test"):
        root = pack / split
        xyzfile = dest / (split + ".xyz")
        (root / "xyz.bin").rename(xyzfile)
        xyz = np.memmap(xyzfile, mode="r", dtype="<f2").reshape(-1, 3)
        offsets = np.memmap(root / "offsets.bin", mode="r", dtype="<i8")
        if len(xyz) != offsets[-1]:
            raise ValueError(f"incomplete {split} coordinate track")
        pointer = offsets[:-1].copy()
        for start in range(0, len(pointer), 8192):
            block = offsets[start : start + 8193]
            finite = np.isfinite(xyz[block[0] : block[-1], 0])
            covered = np.logical_or.reduceat(finite, block[:-1] - block[0])
            pointer[start : start + len(covered)] = np.where(covered, block[:-1], -1)
        ptrfile = dest / (split + ".ptr")
        pointer.tofile(ptrfile)
        matched = int((pointer >= 0).sum())
        coverage[split] = dict(
            with_coordinates=matched, packed_proteins=len(pointer), fraction=matched / len(pointer)
        )
        digests[split] = [sha256(ptrfile), sha256(xyzfile)]
    report = dict(pack_sha256=sha256(pack / "manifest.json"), coverage=coverage, sha256=digests)
    (dest / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True))


def materialize(pool, out, indices, info, profile_root=None):
    parent = json.loads((pool / "manifest.json").read_text())
    off = np.memmap(pool / "train/offsets.bin", mode="r", dtype="<i8")
    tracks = {
        key: np.memmap(pool / "train" / (key + ".bin"), mode="r", dtype=np.uint8)
        for key in ("aa", "ss")
    }
    if "cs219_states" in parent:
        tracks["cs219"] = np.memmap(pool / "train/cs219.bin", mode="r", dtype=np.uint8)
        tracks["xyz"] = np.memmap(pool / "train/xyz.bin", mode="r", dtype="<f2").reshape(-1, 3)
        aa_cs_counts = np.zeros((20, CS219_STATES), dtype=np.int64)
    if any(len(values) != off[-1] for values in tracks.values()):
        raise ValueError("incomplete candidate tracks")
    selected = np.sort(indices)
    mapping = np.full(len(off) - 1, -1, np.int32)
    mapping[selected] = np.arange(len(selected), dtype=np.int32)
    aa_ss_counts = np.zeros((20, 20), dtype=np.int64)
    train = out / "train"
    train.mkdir()
    with ExitStack() as stack:
        files = {key: stack.enter_context((train / (key + ".bin")).open("wb")) for key in tracks}
        ofs = stack.enter_context((train / "offsets.bin").open("wb"))
        ofs.write((0).to_bytes(8, "little"))
        total = 0
        for start in range(0, len(selected), 2048):
            rows = selected[start : start + 2048]
            lengths = off[rows + 1] - off[rows]
            pos = np.arange(lengths.max())
            points = (off[rows, None] + pos)[pos < lengths[:, None]]
            block = {key: values[points] for key, values in tracks.items()}
            for key, values in block.items():
                values.tofile(files[key])
            aa_ss_counts += residue_histogram(block["aa"], block["ss"])
            if "cs219" in block:
                aa_cs_counts += residue_histogram(block["aa"], block["cs219"], CS219_STATES)
            (total + np.cumsum(lengths)).astype("<i8").tofile(ofs)
            total += int(lengths.sum())
    for split in ("valid", "test"):
        shutil.copytree(
            pool / split, out / split, ignore=shutil.ignore_patterns("profile_keys.bin")
        )
    src = sqlite3.connect((pool / "identity.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    db = sqlite3.connect(out / "identity.sqlite")
    db.execute(src.execute("SELECT sql FROM sqlite_master WHERE name='ids'").fetchone()[0])

    def identities():
        for digest, split, row, start, n in src.execute(
            "SELECT digest,split,rowid_in_split,start,n FROM ids"
        ):
            if split == "train":
                row = int(mapping[row])
                if row < 0:
                    continue
            yield digest, split, row, start, n

    with db:
        db.executemany("INSERT INTO ids VALUES(?,?,?,?,?)", identities())
    src.close()
    db.close()
    selected.astype("<i4").tofile(out / "source_rows.bin")
    splits = {s: parent["splits"][s] for s in ("valid", "test")}
    splits["train"] = dict(rows=len(selected), tokens=total)

    report = dict(
        revision=parent["revision"],
        splits=splits,
        selection=info,
        train_aa_3di_counts=aa_ss_counts.tolist(),
        rows_sha256=sha256(out / "source_rows.bin"),
    )
    if "cs219_states" in parent:
        report.update(dataset=parent["dataset"], cs219_states=parent["cs219_states"])
        report["joint_loss_version"] = PROFILE_VERSION if profile_root is not None else LOSS_VERSION
        report["train_aa_cs219_counts"] = aa_cs_counts.tolist()
    if profile_root is not None:
        report["profiles"] = profiles.attach(
            profile_root, pool, out, selected, info["source"]["profiles"]
        )
    pack_loss_version(report)  # Reject a conflicting calibration before publishing the pack.
    (out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    if "cs219_states" in parent:
        index_coordinates(out)
    return splits["train"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("pool", "screen", "out"):
        p.add_argument(f, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibration-size", type=int)
    mode.add_argument("--calibration", type=Path)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--profiles",
        type=Path,
        help="opt in to seven losses with this pinned companion directory (default: five losses)",
    )
    p.add_argument("--hours-per-arm", type=float, default=400)
    p.add_argument(
        "--wall-days",
        type=float,
        help="training deadline from submission, both arms in parallel",
    )
    p.add_argument(
        "--queue-hours-per-job",
        type=float,
        default=0,
        help="assumed wait before each checkpointed segment, including the first",
    )
    p.add_argument(
        "--chunk-hours", type=int, default=48, help="requested Slurm wall time (1 to 48)"
    )
    p.add_argument("--efficiency", type=float, default=0.9)
    a = p.parse_args()
    if a.out.exists() or not (0 < a.efficiency <= 1 and 0 < a.hours_per_arm <= 400):
        p.error("choose new output and positive budget within 400 hours")
    if not 1 <= a.chunk_hours <= 48 or not 0 <= a.queue_hours_per_job < math.inf:
        p.error("choose 1..48 chunk hours and a finite nonnegative queue delay")
    if a.wall_days is not None and not 0 < a.wall_days < math.inf:
        p.error("a training deadline must be positive and finite")
    deadline = 24 * a.wall_days if a.wall_days is not None else math.inf
    # For each possible number of reservations, deduct that many queue waits.
    # measured_budget also deducts observed startup overhead from each segment.
    available = max(
        0,
        max(
            min(n * a.chunk_hours, deadline - n * a.queue_hours_per_job)
            for n in range(1, math.ceil(a.hours_per_arm / a.chunk_hours) + 1)
        ),
    )
    pool_hash = sha256(a.pool / "manifest.json")
    screen = json.loads((a.screen / "manifest.json").read_text())
    if screen["pool"] != pool_hash or sha256(a.screen / "blocked.npy") != screen["blocked_sha256"]:
        raise ValueError("screen or candidate pack changed")
    source = dict(
        pool=pool_hash,
        screen=sha256(a.screen / "manifest.json"),
        catalog=screen["catalog"],
        seed=a.seed,
    )
    off = np.memmap(a.pool / "train/offsets.bin", dtype="<i8", mode="r")
    allowed = np.ones(len(off) - 1, dtype=bool)
    allowed[np.load(a.screen / "blocked.npy")] = False
    order = np.flatnonzero(allowed).astype(np.int32)
    np.random.default_rng(a.seed).shuffle(order)
    parent = json.loads((a.pool / "manifest.json").read_text())
    loss_version = pack_loss_version(parent)
    if a.profiles:
        if "profile_key_sha256" not in parent or "cs219_states" not in parent:
            raise ValueError("rebuild the base pool with uniref.py before attaching profiles")
        _, source["profiles"] = profiles.inventory(a.profiles)
        loss_version = PROFILE_VERSION
    if loss_version < 4:
        cap = 15_000_000 - sum(parent["splits"][s]["rows"] for s in ("valid", "test"))
        order = order[:cap]
    info = dict(
        source=source,
        eligible_before_cap=int(allowed.sum()),
        excluded=int((~allowed).sum()),
    )
    trials = None
    if a.calibration_size is not None:
        if a.calibration_size < 1:
            p.error("calibration size must be positive")
        rows = order[: a.calibration_size]
        info["kind"] = "calibration"
    else:
        requested = a.calibration / "layouts.txt"
        if (a.calibration / "sweep.json").exists():
            paths, trials = confirmed(a.calibration)
        elif requested.exists():
            paths = [a.calibration / ("gpu-" + g) for g in requested.read_text().split()]
        else:
            paths = sorted(a.calibration.glob("gpu-*")) or [a.calibration]
        lengths = off[order.astype(np.int64) + 1] - off[order]
        cumulative = np.cumsum(lengths)
        if not len(cumulative):
            raise ValueError("empty screened training pool")
        if trials is not None:
            project_trials(
                trials, int(cumulative[-1]), a.efficiency, a.chunk_hours, a.queue_hours_per_job
            )
        alternatives = []
        for path in paths:
            budget, measured = measured_budget(
                path, source, a.hours_per_arm, a.efficiency, available, loss_version, a.chunk_hours
            )
            if requested.exists():
                label = str(measured["settings"]["gpus"])
                if measured["settings"]["compile"]:
                    label += "-compiled"
                if path.name != "gpu-" + label:
                    raise ValueError("calibration folder and measured execution mode disagree")
            n = int(np.searchsorted(cumulative, budget, side="right"))
            total = int(cumulative[n - 1]) if n else 0
            gpus = measured["settings"]["gpus"]
            wall = {}
            for arm, rate in measured["rates"].items():
                work = total / (3600 * a.efficiency * rate)
                overhead = measured["overhead_hours_per_segment"][arm]
                wall[arm] = work + math.ceil(work / (a.chunk_hours - overhead)) * overhead
            alternatives.append(
                dict(
                    proteins=n,
                    residues=total,
                    residue_budget=budget,
                    slower_arm_per_gpu_s=min(measured["rates"].values()) / gpus,
                    optimizer_updates=updates(lengths[:n], measured["settings"]["batch"]),
                    projected_wall_hours_by_arm=wall,
                    projected_calendar_hours_by_arm={
                        arm: t + math.ceil(t / a.chunk_hours) * a.queue_hours_per_job
                        for arm, t in wall.items()
                    },
                    projected_hours_by_arm={arm: t * gpus for arm, t in wall.items()},
                    **measured,
                )
            )
        varying = {"gpus", "compile", "compile_mode"}
        if trials is not None:
            varying.add("batch")
        settings = [
            {k: v for k, v in x["settings"].items() if k not in varying} for x in alternatives
        ]
        if any(s != settings[0] for s in settings):
            raise ValueError("layouts have incompatible calibration settings")
        if trials is not None:
            best = preferred_layout(alternatives, a.wall_days)
            info["batch_sweep"] = dict(
                near_peak=NEAR_PEAK,
                full_pool_tokens=int(cumulative[-1]),
                full_pool_proteins=len(order),
            )
            for trial in trials:
                trial["selected"] = (
                    trial["trial"] == "final" and trial["gpus"] == best["settings"]["gpus"]
                )
        else:
            best = max(
                alternatives,
                key=lambda x: (
                    x["proteins"],
                    -max(x["projected_calendar_hours_by_arm"].values()),
                ),
            )
        rows = order[: best["proteins"]]
        info.update(
            kind="production",
            wall_days=a.wall_days,
            queue_hours_per_job=a.queue_hours_per_job,
            chunk_hours=a.chunk_hours,
            layouts=alternatives,
            **best,
        )
    if not len(rows):
        raise ValueError("no complete protein fits the requested selection")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as t:
        root = Path(t) / "pack"
        root.mkdir()
        train = materialize(a.pool, root, rows, info, a.profiles)
        if trials is not None:
            write_table(root / "calibration.csv", trials)
            print(
                "Chosen GPUs, global batch, compile, updates:",
                best["settings"]["gpus"],
                best["settings"]["batch"],
                best["settings"]["compile"],
                best["optimizer_updates"],
                file=sys.stderr,
            )
        root.rename(a.out)
    print(json.dumps({**info, **train}))


if __name__ == "__main__":
    main()
