"""Bounded Slurm batch trials. Each candidate runs in a fresh training process."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from budget import steady_rate
from fetch import sha256
from protocol import (
    CURRENT_VERSIONS, DEFAULT_PADDED_TOKENS, H200_PADDED_TOKENS, PRIMARY,
    compile_mode, is_h200, pack_loss_version,
)

GRID = (4096, 8192, 16384, 32768, 65536, DEFAULT_PADDED_TOKENS, H200_PADDED_TOKENS)
MEMORY_LIMIT = 0.90
NEAR_PEAK = 0.95
SLOTS = (1, 2, 4)
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def identify(pack, geo):
    manifest = read(pack / "manifest.json")
    if (
        manifest["selection"]["kind"] != "calibration"
        or pack_loss_version(manifest) not in CURRENT_VERSIONS
    ):
        raise ValueError("expected the current UniRef30 calibration pack")
    digest = sha256(pack / "manifest.json")
    if read(geo / "manifest.json")["pack_sha256"] != digest:
        raise ValueError("geometry belongs to another calibration pack")
    return dict(
        pack=digest,
        geo=sha256(geo / "manifest.json"),
        loss_version=pack_loss_version(manifest),
        cohort_source=manifest["selection"]["source"],
    )


def initialize(root, pack, geo):
    from batches import Corpus
    from train import stress_rows

    plan = identify(pack, geo)
    # Fail before booking GPUs if the calibration sample cannot exercise 512.
    stress_rows(Corpus(pack, "train", geo), GRID[0])
    root.mkdir(parents=True, exist_ok=False)
    write(root / "sweep.json", plan)


def choose(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    if not valid:
        return None
    threshold = NEAR_PEAK * max(r["per_gpu_s"] for r in valid)
    near = [r for r in valid if r["per_gpu_s"] >= threshold]
    # Only prefer the measured H200 recipe when the joint scan also supports it.
    for row in near:
        if (row["compile"] and row.get("per_gpu") == H200_PADDED_TOKENS
                and is_h200(row.get("gpu", ""))):
            return row
    return min(
        near,
        key=lambda r: (r["batch"], -r["per_gpu_s"], r["compile"]),
    )


def shortlist(scan, compiled, gpus):
    """Try the single-GPU sweet spot and a smaller batch for strong scaling."""
    pool = [r for r in scan if r["status"] == "ok" and r["compile"] == compiled]
    best = choose(pool)
    if best is None:
        return []
    local = best["per_gpu"]
    others = [r["per_gpu"] for r in pool if r["per_gpu"] != local]
    if not others:
        return [local]
    second = min(others, key=lambda x: abs(x * gpus - local))
    return sorted((local, second))


def launch(folder, pack, geo, row, minutes):
    """Enforce a hard deadline on the launcher and all DDP workers."""
    cmd = [sys.executable]
    if row["gpus"] > 1:
        cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={row['gpus']}"]
    cmd += [
        str(HERE / "train.py"),
        str(pack),
        str(folder),
        "--geometry",
        str(geo),
        "--arm",
        row["arm"],
        "--calibration",
        "--sweep",
        "--log-every",
        "5",
        "--distance-mode",
        "full",
        "--tokens",
        "1000000000000",
        "--padded-tokens",
        str(row["batch"]),
        "--minutes",
        str(minutes - 2),
    ]
    # Do not let an automatic hardware default turn an eager control into a compiled one.
    cmd.append("--compile" if row["compile"] else "--no-compile")
    log = folder / "train.log"
    with log.open("w") as stream:
        proc = subprocess.Popen(
            cmd, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            code = proc.wait(timeout=60 * minutes - 30)
        except subprocess.TimeoutExpired:
            # torchrun needs a chance to tear down its own worker process groups.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                if row["gpus"] > 1:
                    raise RuntimeError("DDP workers may still be active, stopping this Slurm job")
            return "timeout"
    if code:
        message = log.read_text(errors="replace").lower()
        return (
            "oom"
            if (
                "cuda out of memory" in message
                or "cuda.outofmemoryerror" in message
                or "torch.outofmemoryerror" in message
            )
            else "failed"
        )
    return "completed"


def metrics(folder, plan, row):
    record = read(folder / "calibration.json")
    expected = dict(
        **plan, device="cuda", tiny=False, distance_mode="full", stress_tokens=2 * row["batch"]
    )
    expected.update({k: row[k] for k in ("arm", "batch", "gpus", "compile")})
    blocks = compile_mode(record["gpu"], row["compile"]) == "blocks"
    if record.get("compile_mode") != ("blocks" if blocks else None):
        raise ValueError(f"unmatched compiler path at {folder}")
    if any(record[k] != v for k, v in expected.items()):
        raise ValueError(f"unmatched sweep settings at {folder}")
    rate = steady_rate(folder / "steps.jsonl", min_seconds=60)
    fraction = record["peak_fraction"]
    elapsed = record["elapsed_seconds"]
    if not (
        0 < fraction <= 1
        and 0 < elapsed < math.inf
        and 0 < rate < math.inf
        and 0 < record["peak_allocated_gib"] <= record["peak_reserved_gib"] < math.inf
    ):
        raise ValueError(f"invalid sweep measurements at {folder}")
    startup = max(0, elapsed - (record["tokens"] - record["stress_tokens"]) / rate)
    return dict(
        **({"compile_mode": "blocks"} if blocks else {}),
        status="ok" if fraction <= MEMORY_LIMIT else "low_headroom",
        gpu=record["gpu"],
        residues_s=rate,
        per_gpu_s=rate / row["gpus"],
        peak_allocated_gib=record["peak_allocated_gib"],
        peak_reserved_gib=record["peak_reserved_gib"],
        peak_fraction=fraction,
        startup_s=startup,
        steps=record["steps"],
        record_hash=sha256(folder / "calibration.json"),
        log_hash=sha256(folder / "steps.jsonl"),
    )


def write_table(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r if not k.endswith("_hash")))
    with path.open("w", newline="") as f:
        csvout = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        csvout.writeheader()
        csvout.writerows(rows)


def stage(root, pack, geo, gpus, scan_only=False):
    plan = read(root / "sweep.json")
    if identify(pack, geo) != plan:
        raise ValueError("pack changed since submission")
    name = "scan" if scan_only else f"confirm-{gpus}"
    dest = root / name
    dest.mkdir()
    results = []

    def trial(arm, local, compiled, confirm=False):
        mode = "compiled" if compiled else "eager"
        label = "final" if confirm else f"{mode}-{local}"
        folder = dest / label / arm
        folder.mkdir(parents=True)
        # 14 scan candidates × 14 min fits inside the 210-minute job.
        minutes = (44 if gpus == 1 else 29) if confirm else (14 if scan_only else 15)
        row = dict(
            stage=name,
            trial=label,
            arm=arm,
            gpus=gpus,
            per_gpu=local,
            batch=gpus * local,
            compile=compiled,
        )
        start = time.monotonic()
        row["status"] = launch(folder, pack, geo, row, minutes)
        row["elapsed_s"] = round(time.monotonic() - start, 2)
        if row["status"] == "completed":
            try:
                row.update(metrics(folder, plan, row))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                row.update(status="invalid", error=str(exc))
        results.append(row)
        print(json.dumps(row), flush=True)
        write_table(dest / "trials.csv", results)
        return row["status"]

    scan = [] if scan_only else read(root / "scan/done.json")
    if scan_only or gpus > 1:
        for compiled in (False, True):
            sizes = GRID if scan_only else shortlist(scan, compiled, gpus)
            for local in sizes:
                if trial("joint", local, compiled) == "oom":
                    break  # skip larger sizes in this mode, try the other mode independently
    if scan_only:
        if choose(results) is None:
            raise ValueError("no safe GPU batch, inspect scan/trials.csv and train.log")
    else:
        best = choose(scan if gpus == 1 else results)
        if best:
            for arm in ("joint", "mlm"):
                if trial(arm, best["per_gpu"], best["compile"], confirm=True) != "ok":
                    break
    write(dest / "done.json", results)


def confirmed(root):
    """Require every scheduled stage to finish, and verify both arms of each usable pair."""
    plan = read(root / "sweep.json")
    if plan["loss_version"] not in CURRENT_VERSIONS:
        raise ValueError("repeat sweep with current training objective")
    scan = read(root / "scan/done.json")
    if not choose(scan):
        raise ValueError("no successful single-GPU scan")
    rows = list(scan)
    paths = []
    for gpus in SLOTS:
        stage_dir = root / f"confirm-{gpus}"
        if not (stage_dir / "done.json").exists():
            raise ValueError(f"incomplete sweep, waiting for {stage_dir.name}")
        records = read(stage_dir / "done.json")
        rows.extend(records)
        trials = [r for r in records if r["trial"] != "final"]
        best = choose(scan if gpus == 1 else trials)
        final = [r for r in records if r["trial"] == "final" and r["status"] == "ok"]
        if sorted(r["arm"] for r in final) != sorted(PRIMARY):
            continue
        path = stage_dir / "final"
        for r in final:
            if (
                not best
                or r["gpus"] != gpus
                or r["batch"] != best["batch"]
                or r["compile"] != best["compile"]
                or r["per_gpu"] * gpus != r["batch"]
            ):
                raise ValueError("confirmation differs from screened candidate")
            actual = metrics(path / r["arm"], plan, r)
            if actual["status"] != "ok" or any(
                r[k] != actual[k] for k in ("record_hash", "log_hash")
            ):
                raise ValueError("confirmation changed or unsafe")
        paths.append(path)
    if len({r["gpu"] for r in rows if r["status"] == "ok"}) != 1:
        raise ValueError("GPU type changed between sweep jobs")
    if not paths:
        raise ValueError("no pair passed confirmation, inspect each stage's trials.csv")
    return paths, rows


def report(root):
    paths, rows = confirmed(root)
    write_table(root / "trials.csv", rows)
    for compiled in (False, True):
        candidates = [r for r in rows if r["stage"] == "scan" and r["compile"] == compiled]
        completed = [r["per_gpu"] for r in candidates if r["status"] in ("ok", "low_headroom")]
        safe = [r for r in candidates if r["status"] == "ok"]
        fastest = max(safe, key=lambda r: r["per_gpu_s"], default=None)
        print(
            "compiled" if compiled else "eager",
            "largest completed",
            max(completed, default=None),
            "largest with 10% headroom",
            max((r["per_gpu"] for r in safe), default=None),
            "fastest safe batch per GPU",
            fastest["per_gpu"] if fastest else None,
            "residues/GPU-second",
            round(fastest["per_gpu_s"]) if fastest else None,
        )
    for path in paths:
        pair = [r for r in rows if r["stage"] == path.parent.name and r["trial"] == "final"]
        print(
            path.parent.name,
            "global batch",
            pair[0]["batch"],
            "compiled",
            pair[0]["compile"],
            "slower arm residues/GPU-second",
            round(min(r["per_gpu_s"] for r in pair)),
        )
    print(root / "trials.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "scan", "confirm", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("pack", nargs="?", type=Path)
    parser.add_argument("geo", nargs="?", type=Path)
    parser.add_argument("--gpus", choices=SLOTS, type=int, default=1)
    a = parser.parse_args()
    if a.action == "report":
        report(a.root)
        return
    if not a.pack or not a.geo:
        parser.error("pack and geometry required")
    if a.action == "init":
        initialize(a.root, a.pack, a.geo)
    elif a.action == "scan" and a.gpus != 1:
        parser.error("initial scan uses one GPU")
    else:
        stage(a.root, a.pack, a.geo, a.gpus, a.action == "scan")


if __name__ == "__main__":
    main()
