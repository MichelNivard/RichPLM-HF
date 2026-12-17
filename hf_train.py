"""One GPU, two fresh matched arms, fully local data access and private snapshots."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from fetch import sha256
from protocol import CURRENT_VERSIONS, is_h200, pack_loss_version

HERE = Path(__file__).resolve().parent
ARMS = ("mlm", "joint")
MARGIN = 12 * 60
SAVE_MARGIN = 6 * 60


def read(path):
    return json.loads(path.read_text())


def verify_pack(root):
    inventory = read(root / "inventory.json")
    for name, meta in inventory.items():
        p = root / name
        if (
            not p.resolve().is_relative_to(root.resolve())
            or p.stat().st_size != meta["bytes"]
            or sha256(p) != meta["sha256"]
        ):
            raise ValueError(f"Corrupt pack file {name}")
    pack = root / "pack"
    m = read(pack / "manifest.json")
    version = pack_loss_version(m)
    if m["splits"]["train"]["rows"] <= 0 or version not in CURRENT_VERSIONS:
        raise ValueError("Expected a nonempty UniRef30 pack with a supported loss protocol")
    src = m["selection"]["source"]
    for file in ("pool", "screen", "catalog"):
        if sha256(root / (file + ".json")) != src[file]:
            raise ValueError(f"Provenance mismatch in {file}")
    print("Verified pack", m["splits"], flush=True)
    return pack


def run(script, *args):
    subprocess.run(
        [sys.executable, "-u", str(HERE / script), *map(str, args)], check=True
    )


def upload(repo, path, prefix, label):
    if repo is None:
        return
    from huggingface_hub import HfApi

    for attempt in range(3):
        try:
            commit = HfApi().upload_folder(
                folder_path=path,
                repo_id=repo,
                path_in_repo=prefix,
                commit_message=label,
                ignore_patterns=["*.part", ".cache/**"],
            )
            print("HUB_REVISION", label, commit.oid, flush=True)
            return
        except Exception as exc:
            print("Hub write failed", type(exc).__name__, flush=True)
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))


def checkpoint(repo, folder):
    # The trainer replaces checkpoints atomically. Hard-link the previous inode
    # first, then copy the equal or newer curve. The trainer trims it on resume.
    with tempfile.TemporaryDirectory(dir=folder.parent) as root:
        dest = Path(root)
        os.link(folder / "latest.pt", dest / "latest.pt")
        for name in ("validation_curve.json", "steps.jsonl"):
            f = folder / name
            if f.is_file():
                shutil.copyfile(f, dest / name)
        upload(
            repo,
            dest,
            "runs/" + folder.name,
            "Save resumable " + folder.name + " checkpoint",
        )


def check_signature(sig, arm, plan):
    if (
        sig["arm"] != arm
        or sig["loss_version"] not in CURRENT_VERSIONS
        or sig["seed"] != 7
        or sig.get("compile", False) != plan["compile"]
        or sig.get("compile_mode") != plan.get("compile_mode")
        or any(sig[k] != plan[k] for k in ("pack", "geo", "batch", "tokens", "loss_version"))
    ):
        raise ValueError("Checkpoint does not match production plan")
    if arm == "joint" and sig["distance_mode"] != "full":
        raise ValueError("Sampled distance mode is ineligible for this comparison")


def confirm_final(folder, plan):
    import torch

    ck = torch.load(
        folder / "final.pt", map_location="cpu", weights_only=True, mmap=True
    )
    step, tokens, epoch, cursor, n = ck["position"]
    if (step, tokens, epoch, cursor, n) != (
        plan["optimizer_updates"],
        plan["tokens"],
        0,
        step,
        plan["rows"],
    ):
        raise ValueError("Checkpoint stops short of one exact pass")
    check_signature(ck["signature"], folder.name, plan)
    curve = read(folder / "validation_curve.json")
    if curve["signature"] != ck["signature"]:
        raise ValueError("Validation history does not match the final checkpoint")
    if len(curve["points"]) != 23 or curve["points"][-1]["tokens"] != tokens:
        raise ValueError("Incomplete validation history")
    print(
        "COMPLETE",
        folder.name,
        step,
        n,
        tokens,
        curve["points"][-1]["masked_nll"],
        flush=True,
    )


def remaining(runs, plan):
    import torch

    secs = {}
    for arm in ARMS:
        folder = runs / arm
        if (folder / "final.pt").exists():
            confirm_final(folder, plan)
            secs[arm] = 0
            continue
        done = 0
        if (folder / "latest.pt").exists():
            ck = torch.load(
                folder / "latest.pt", map_location="cpu", mmap=True, weights_only=True
            )
            check_signature(ck["signature"], arm, plan)
            done = ck["position"][1]
        secs[arm] = (plan["tokens"] - done) / (
            plan["efficiency"] * plan["rates"][arm]
        ) + plan["startup_seconds"][arm]
        if not math.isfinite(secs[arm]) or secs[arm] < 0:
            raise ValueError("Invalid time estimate")
    return secs


def train_arm(repo, pack, runs, arm, plan, deadline):
    out = runs / arm
    if (out / "final.pt").exists():
        confirm_final(out, plan)
        return
    allowed = (deadline - time.monotonic() - SAVE_MARGIN) / 60
    if allowed <= 0:
        raise RuntimeError("No time left for another arm")
    cmd = [
        sys.executable,
        "-u",
        str(HERE / "train.py"),
        str(pack),
        str(out),
        "--geometry",
        str(pack / "geometry"),
        "--arm",
        arm,
        "--distance-mode",
        "full",
        "--tokens",
        str(plan["tokens"]),
        "--seed",
        "7",
        "--padded-tokens",
        str(plan["batch"]),
        "--compile" if plan["compile"] else "--no-compile",
        "--save-every",
        "500",
        "--log-every",
        "100",
        "--minutes",
        str(allowed),
    ]
    print(
        "TRAIN",
        arm,
        "tokens",
        plan["tokens"],
        "time left (min)",
        round(allowed, 1),
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=1) as io:
        child = subprocess.Popen(cmd)
        last = time.monotonic()
        task = None
        try:
            while child.poll() is None:
                time.sleep(5)
                if (
                    repo
                    and time.monotonic() - last >= 1200
                    and (out / "latest.pt").exists()
                    and (task is None or task.done())
                ):
                    if task:
                        task.result()
                    task = io.submit(checkpoint, repo, out)
                    last = time.monotonic()
            if task:
                task.result()
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
    if out.is_dir():
        upload(
            repo,
            out,
            "runs/" + arm,
            "Save " + arm + " weights, optimizer and validation history",
        )
    if child.returncode:
        raise RuntimeError(f"{arm} trainer exited with {child.returncode}")
    if not (out / "final.pt").exists():
        raise RuntimeError(
            f"Reached the time reserve before {arm} finished. Resume from latest.pt"
        )
    confirm_final(out, plan)


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--repo", help="Private Hugging Face model repository")
    p.add_argument("--pack-rev", help="Hub revision of the completed CPU pack")
    p.add_argument(
        "--resume-rev", help="Hub revision containing a previous production plan"
    )
    p.add_argument("--minutes", type=int, required=True)
    p.add_argument("--calibration-only", action="store_true")
    a = p.parse_args()
    if (
        a.minutes <= 0
        or bool(a.repo) != bool(a.pack_rev)
        or (a.resume_rev and not a.repo)
    ):
        p.error(
            "Use positive minutes. Provide --repo together with --pack-rev for Hub runs"
        )
    w = a.work.resolve()
    w.mkdir(exist_ok=True, parents=True)
    runs = w / "runs"
    # Include package installation and pack transfer in the time budget.
    boot = float(os.environ.get("RICHPLM_START_EPOCH", time.time()))
    deadline = start + 60 * a.minutes - max(0, time.time() - boot)
    import torch

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select one visible CUDA GPU with BF16 support")
    print(
        "ENV",
        torch.__version__,
        torch.version.cuda,
        torch.cuda.get_device_name(0),
        flush=True,
    )
    core_files = (
        "train.py",
        "model.py",
        "objectives.py",
        "batches.py",
        "protocol.py",
        "parallel.py",
        "validation.py",
        "attention_audit.py",
        "hf_calibrate.py",
        "hf_train.py",
        "sweep.py",
    )
    fingerprint = {name: sha256(HERE / name) for name in core_files}
    if a.repo:
        from huggingface_hub import HfApi, snapshot_download

        if not HfApi().model_info(a.repo).private:
            raise ValueError("Refusing to write run data into a public repository")

        def download(rev, pattern):
            snapshot_download(
                repo_id=a.repo,
                revision=rev,
                allow_patterns=pattern,
                local_dir=w,
                max_workers=4,
            )

        download(a.pack_rev, "prepared/*")
        if a.resume_rev:
            download(a.resume_rev, "runs/*")
    pack = w / "prepared/pack"
    if not (runs / "plan.json").is_file():
        if a.resume_rev:
            raise ValueError("No resumable plan found")
        verify_pack(w / "prepared")
        if deadline - time.monotonic() < 19 * 60:
            raise RuntimeError(
                "Reserve at least 19 minutes for calibration after staging"
            )
        try:
            run("hf_calibrate.py", pack, runs, "--deadline", deadline - SAVE_MARGIN)
        except Exception:
            if (runs / "calibrate").exists():
                logs = sorted(
                    (runs / "calibrate").rglob("train.log"),
                    key=lambda p: p.stat().st_mtime,
                )
                if logs:
                    print(logs[-1].read_text()[-1900:], flush=True)
                upload(
                    a.repo,
                    runs / "calibrate",
                    "runs/calibrate",
                    "Save calibration diagnostics",
                )
            raise
        for dest, src in (
            ("production.json", "manifest.json"),
            ("geometry.json", "geometry/manifest.json"),
        ):
            shutil.copy2(pack / src, runs / dest)
        from attention_audit import audit_attention

        audit = audit_attention(read(runs / "plan.json")["batch"])
        audit["probe"] = "native eager reference"
        print("ATTENTION_AUDIT", json.dumps(audit), flush=True)
        (runs / "attention.json").write_text(json.dumps(audit, indent=2) + "\n")
        (runs / "source.json").write_text(
            json.dumps(
                dict(
                    pack_revision=a.pack_rev,
                    code_revision=os.environ.get("CODE_REV"),
                    core_sha256=fingerprint,
                    torch=torch.__version__,
                    cuda=torch.version.cuda,
                ),
                indent=2,
            )
        )
        upload(
            a.repo,
            runs,
            "runs",
            "Record measured throughput and the exact production manifests",
        )
    else:
        original = read(runs / "source.json")
        if (
            original.get("core_sha256") != fingerprint
            or original["torch"] != torch.__version__
            or original["cuda"] != torch.version.cuda
        ):
            raise ValueError(
                "Restore the original model, trainer and PyTorch stack to resume"
            )
        if original["pack_revision"] != a.pack_rev:
            raise ValueError("Resume with the same prepared pack revision")
        for dest, src in (
            ("production.json", "manifest.json"),
            ("geometry.json", "geometry/manifest.json"),
        ):
            shutil.copy2(
                runs / "calibrate" / dest.replace("production", "pack"), pack / src
            )
        verify_pack(w / "prepared")
        for dest, src in (
            ("production.json", "manifest.json"),
            ("geometry.json", "geometry/manifest.json"),
        ):
            shutil.copy2(runs / dest, pack / src)
    plan = read(runs / "plan.json")
    manifest = read(pack / "manifest.json")
    settings = manifest["selection"]["settings"]
    gpu = torch.cuda.get_device_name(0)
    compiled = is_h200(gpu)
    keys = ("gpu", "gpus", "batch", "compile", "loss_version")
    if (
        plan["loss_version"] not in CURRENT_VERSIONS
        or plan["loss_version"] != pack_loss_version(manifest)
        or plan["gpu"] != gpu
        or plan["compile"] != compiled
        or plan.get("compile_mode") != ("blocks" if compiled else None)
        or settings.get("compile_mode") != plan.get("compile_mode")
        or any(settings[k] != plan[k] for k in keys)
        or plan["pack"] != sha256(pack / "manifest.json")
        or plan["geo"] != sha256(pack / "geometry/manifest.json")
    ):
        raise ValueError("Production environment differs from calibration")
    print("Production loss version", plan["loss_version"], flush=True)
    if a.calibration_only:
        return
    estimates = remaining(runs, plan)
    left = deadline - time.monotonic()
    print(
        "BUDGET_CHECK",
        estimates,
        "seconds left",
        round(left),
        "reserve",
        MARGIN,
        flush=True,
    )
    if sum(estimates.values()) + MARGIN > left:
        raise RuntimeError(
            "Both full passes do not fit the remaining time. No new training started"
        )
    for arm in ARMS:
        train_arm(a.repo, pack, runs, arm, plan, deadline)
    run("hf_compare.py", runs)
    with tempfile.TemporaryDirectory(dir=w) as out:
        for name in ("comparison.json", "curves.csv", "curves.svg"):
            shutil.copyfile(runs / name, Path(out) / name)
        upload(
            a.repo,
            out,
            "runs",
            "Compare paired validation curves for both completed models",
        )
    print("PAIR_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
