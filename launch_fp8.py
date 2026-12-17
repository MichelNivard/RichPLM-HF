"""Plan or submit a single 5M-protein FP8 MLM pilot on one H200.

The default is a read-only dry run. Use --execute to submit and --resume only
after a failed attempt. New repositories are private unless --public is set.
Run from one client using a dedicated model repository.
"""

import argparse
import math
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, get_token

from fetch import sha256
from hf_stage import BOOTSTRAP

HERE = Path(__file__).resolve().parent
REPO = "MichelNivard/RichPLM-Pilot-5M-MLM-H200-FP8"
DEVICE = "h200"
PRICE = 83_333  # microdollars per minute
BUDGET = 13_000_000
RESERVE = 2
MAX_MINUTES = 152
FAILED = {"ERROR", "CANCELED", "FAILED", "TIMEOUT", "TIMED_OUT"}
FILES = (
    "fp8_pilot.py",
    "fp8_model.py",
    "compare_fp8.py",
    "launch_fp8.py",
    "batches.py",
    "protocol.py",
    "objectives.py",
    "model.py",
    "validation.py",
    "fetch.py",
    "hf_stage.py",
    "hf_train.py",
    "attention_audit.py",
    "hf_fp8.sh",
)


def build(bundle):
    """Validate and package source files without importing the GPU trainer."""
    with tarfile.open(bundle, "w:gz") as archive:
        for name in FILES:
            path = HERE / name
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Expected a regular file at {path}")
            if path.suffix == ".py":
                compile(path.read_bytes(), name, "exec")
            else:
                subprocess.run(["bash", "-n", str(path)], check=True)
            archive.add(path, arcname=name, recursive=False)
    return sha256(bundle)


def prior_cost(jobs):
    """Charge rounded runtime and reserve per failed attempt in this repository."""
    cost = 0
    for job in jobs:
        if job.status.stage not in FAILED:
            raise ValueError("An active or completed run already exists")
        if job.flavor != DEVICE or job.environment.get("PHASE") != "fp8":
            raise ValueError("Expected a dedicated FP8 H200 output repository")
        seconds = getattr(job.durations, "running_secs", None)
        if (
            not job.started_at
            and not seconds
            and (
                job.status.stage == "CANCELED"
                or "could not be scheduled" in (job.status.message or "").lower()
            )
        ):
            continue
        # Missing timing is charged at the previous job's full reservation.
        minutes = (
            math.ceil(seconds / 60)
            if seconds is not None
            else int(job.environment["TIME_LIMIT_MIN"])
        )
        cost += (minutes + RESERVE) * PRICE
    return cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=REPO, help="Dedicated model repository")
    parser.add_argument(
        "--public",
        action="store_true",
        help="Use a public output repo without changing existing visibility",
    )
    parser.add_argument("--minutes", type=int, default=MAX_MINUTES)
    parser.add_argument("--job-file", type=Path, help="Write the submitted job ID here")
    parser.add_argument("--resume", action="store_true", help="Retry a failed attempt")
    parser.add_argument(
        "--execute", action="store_true", help="Submit billable compute"
    )
    args = parser.parse_args()
    if not 1 <= args.minutes <= MAX_MINUTES:
        parser.error(f"Choose a duration of 1 to {MAX_MINUTES} minutes")
    api = HfApi()
    owner = api.whoami()["name"]
    if not re.fullmatch(re.escape(owner) + "/[a-zA-Z0-9._-]+", args.repo):
        parser.error("Use a dedicated personal model repository under your username")
    jobs = [
        job
        for job in api.list_jobs(namespace=owner)
        if (job.environment or {}).get("OUTPUT_REPO") == args.repo
    ]
    spent = prior_cost(jobs)
    if args.resume != bool(jobs):
        parser.error("Use --resume only for a prior failed job in this repository")
    hardware = next(h for h in api.list_jobs_hardware() if h.name == DEVICE)
    if hardware.unit_label != "minute" or not 0 < hardware.unit_cost_micro_usd <= PRICE:
        parser.error("H200 pricing changed. Review the rate before submitting")
    minutes = min(args.minutes, (BUDGET - spent) // PRICE - RESERVE)
    maximum = (minutes + RESERVE) * PRICE
    balance = api.get_credits().balance_usd
    if minutes < 1 or spent + maximum > BUDGET or maximum / 1e6 > balance:
        parser.error("The remaining budget or credit balance is insufficient")
    exists = api.repo_exists(args.repo)
    if exists != args.resume:
        parser.error("Use a new output repository, or resume the existing failed job")
    resume_rev = ""
    if exists:
        info = api.model_info(args.repo)
        files = {f.rfilename for f in info.siblings}
        if info.private != (not args.public) or "source/fp8.tar.gz" not in files:
            parser.error(
                "Expected an FP8 pilot repository with the requested visibility"
            )
        if any(f in ("comparison/mlm.json", "fp8/second/final.pt") for f in files):
            parser.error("A completed comparison already exists")
        if {"fp8/first/latest.pt", "fp8/second/latest.pt"} & files:
            resume_rev = info.sha
    print(
        f"{args.repo} ({'public' if args.public else 'private'}), "
        f"H200 availability {hardware.availability}, balance ${balance:.2f}, "
        f"timeout {minutes} min, cumulative charge up to ${(spent + maximum) / 1e6:.6f} "
        "including reserves",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as temp:
        bundle = Path(temp) / "fp8.tar.gz"
        digest = build(bundle)
        if not args.execute:
            print("Dry run. Add --execute to submit.")
            return
        if args.job_file:
            args.job_file.parent.mkdir(exist_ok=True, parents=True)
            if args.job_file.exists():
                parser.error("Choose a new path for --job-file")
        token = get_token()
        if not token:
            parser.error("Sign in with the Hugging Face CLI before running")
        if not exists:
            api.create_repo(args.repo, private=not args.public, exist_ok=False)
            info = api.model_info(args.repo)
            if info.private != (not args.public):
                raise ValueError("Unexpected output repository visibility")
        revision = api.upload_file(
            path_or_fileobj=bundle,
            path_in_repo="source/fp8.tar.gz",
            repo_id=args.repo,
            parent_commit=info.sha,
            commit_message="Pin H200 FP8 training and evaluation source",
        )
    print("Pinned source", revision.oid, digest, flush=True)
    env = {
        "OUTPUT_REPO": args.repo,
        "PUBLIC_OUTPUT": "1" if args.public else "0",
        "CODE_REV": revision.oid,
        "CODE_SHA": digest,
        "PHASE": "fp8",
        "HF_HOME": "/work/hf",
        "HF_HUB_DOWNLOAD_TIMEOUT": "240",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "DISK_GB": "30",
        "PYTHONUNBUFFERED": "1",
        "TIME_LIMIT_MIN": str(minutes),
        "RESUME_REV": resume_rev,
    }
    job = api.run_job(
        image="pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime",
        command=["bash", "-ec", BOOTSTRAP],
        flavor=DEVICE,
        env=env,
        secrets={"HF_TOKEN": token},
        timeout=f"{minutes}m",
        scheduling_timeout="4h",
        attempts=1,
        name="richplm-5m-mlm-h200-fp8",
        namespace=owner,
    )
    print(job.url, job.status.stage, flush=True)
    if args.job_file:
        with args.job_file.open("x") as out:
            out.write(job.id + "\n")


if __name__ == "__main__":
    main()
