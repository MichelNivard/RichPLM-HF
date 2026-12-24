"""Plan or submit a private UniRef90 comparison to Hugging Face Jobs."""

import argparse
from decimal import Decimal
import math
from pathlib import Path
import re

from huggingface_hub import HfApi
from hf_stage import PRICES, check_price, stage, submit
from hf_prepare import HOLDOUT
from fetch import sha256
from protocol import DEFAULT_MODEL_SIZE, LOSS_COUNTS, RUN_CONTEXT, model_batch, model_peak_lr, speedrun_settings

# Microdollars per minute. Abort if the live per-minute price exceeds this figure.
GPU_TYPES = ("rtx-pro-6000", "a100-large", "l40sx1", "h200")
LIMITS = {"cpu": 115, "gpu": 478}
FINISHED = {
    "COMPLETED",
    "CANCELED",
    "FAILED",
    "ERROR",
    "DELETED",
    "TIMEOUT",
    "TIMED_OUT",
}


def ledger(api, repo):
    jobs = [
        j
        for j in api.list_jobs(namespace=repo.split("/")[0])
        if (j.environment or {}).get("OUTPUT_REPO") == repo
    ]
    cost = 0
    for j in jobs:
        if j.flavor not in PRICES:
            raise ValueError("Unrecognized hardware for this output repository")
        finished = j.status.stage in FINISHED
        duration = getattr(j.durations, "running_secs", None)
        # The Hub explicitly identifies a capacity timeout. No worker ran.
        # Keep the full reservation for all other failures with missing timing.
        if (
            not j.started_at
            and not duration
            and (
                j.status.stage == "CANCELED"
                or (
                    j.status.stage == "ERROR"
                    and "could not be scheduled" in (j.status.message or "").lower()
                )
            )
        ):
            print(j.url, "queue ended without compute", flush=True)
            continue
        minutes = (
            math.ceil(duration / 60)
            if finished and duration is not None
            else int(j.environment["TIME_LIMIT_MIN"])
        )
        # Include two extra billed minutes per job for rounding and startup.
        cost += PRICES[j.flavor] * (minutes + 2)
        print(j.url, j.status.stage, j.flavor, duration, "running seconds", flush=True)
    return jobs, cost


def launch90(p, a, api, jobs, spent):
    """Run all selected arms on the same local pack in a single H200 job."""
    counts = a.losses or list(LOSS_COUNTS)
    size = a.size or DEFAULT_MODEL_SIZE
    rows = a.proteins if a.proteins is not None else 100_000
    if len(set(counts)) != len(counts):
        p.error("Choose distinct loss counts")
    if not 1 <= rows <= 1_000_000:
        p.error("The HF pilot accepts 1 to 1,000,000 training proteins per model")
    if a.flavor not in (None, "h200"):
        p.error("The UniRef90 HF recipe uses --flavor h200")
    price = PRICES["h200"]
    limit = 55 if a.minutes is None else a.minutes
    minutes = min(limit, LIMITS["gpu"], (int(a.max_usd * 1_000_000) - spent) // price - 2)
    if minutes < 12:
        p.error("Reserve at least 12 minutes for staging, training and checkpoint uploads")
    hw = next(h for h in api.list_jobs_hardware() if h.name == "h200")
    check_price(hw, "h200")
    resume = None
    if a.resume:
        if not jobs:
            p.error("No prior job for this repository")
        # Reuse the initial immutable source bundle when rebuilding the pack.
        original = jobs[0].environment
        rev, digest = original.get("CODE_REV"), original.get("CODE_SHA")
        if not rev or not digest or any(
            j.flavor != "h200"
            or j.environment.get("PHASE") != "u90"
            or j.environment.get("MODEL_SIZE", DEFAULT_MODEL_SIZE) != size
            or j.environment.get("TRAIN_ROWS") != str(rows)
            or j.environment.get("LOSS_COUNTS") != " ".join(map(str, counts))
            or j.environment.get("CODE_REV") != rev
            or j.environment.get("CODE_SHA") != digest
            for j in jobs
        ):
            p.error("Use the original UniRef90 experiment, size, protein count and loss selection")
        info = api.model_info(a.repo)
        if not info.private or any(f.rfilename == "runs/summary.json" for f in info.siblings):
            p.error("Resume requires an incomplete, private experiment")
        resume = info.sha
    elif jobs or api.repo_exists(a.repo):
        p.error("Choose a fresh output repository or use --resume")
    cost = price * (minutes + 2)
    print(
        f"UniRef90 H200, {size}, context {RUN_CONTEXT[size]}, batch {model_batch(size):,}, "
        f"AdamW {model_peak_lr(size):g}, Muon {speedrun_settings(size, 'mixed')['muon_peak']:g}, "
        f"{rows:,} train + 5,000 validation, losses {counts}, "
        f"timeout {minutes} min, cumulative upper bound ${(spent + cost) / 1e6:.4f}",
        flush=True,
    )
    if not a.execute:
        print("Dry run. Add --execute to submit.")
        return
    if api.get_credits().balance_usd < cost / 1e6:
        p.error("Insufficient available credits")
    if not a.resume:
        api.create_repo(a.repo, private=True, repo_type="model", exist_ok=False)
        rev, digest = stage(a.repo, "u90")
    submit(
        a.repo, "u90", rev, digest, minutes, resume_rev=resume,
        gpu_flavor="h200", rows=rows, counts=counts, size=size,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("cpu", "gpu", "status"),
                   help="gpu runs UniRef90. cpu prepares the legacy UniRef30 experiment")
    p.add_argument("--legacy", action="store_true", help="Use the screened UniRef30 GPU path")
    p.add_argument("--proteins", type=int, help="UniRef90 training proteins per arm (default 100,000)")
    p.add_argument("--size", choices=RUN_CONTEXT, help="UniRef90 backbone preset (default 100m)")
    p.add_argument("--losses", choices=LOSS_COUNTS, type=int, nargs="+", help="default 1 5 8")
    p.add_argument(
        "--repo", required=True, help="Your own private Hub model for this experiment"
    )
    p.add_argument("--catalog", type=Path, default=Path("work/catalog"))
    p.add_argument(
        "--mmseqs", type=Path, help="Path to a standalone Linux x86_64 MMseqs2 binary"
    )
    p.add_argument(
        "--profiles",
        action="store_true",
        help="CPU preparation only. Add AA and 3Di profile supervision to the five joint losses.",
    )
    p.add_argument("--max-usd", type=Decimal, help="Cumulative cap for this repo (default 5, legacy 24)")
    p.add_argument(
        "--flavor",
        choices=GPU_TYPES,
        help="UniRef90 uses H200. Legacy jobs default to RTX PRO 6000",
    )
    p.add_argument("--minutes", type=int, help="Timeout in minutes (UniRef90 default 55)")
    p.add_argument(
        "--resume", action="store_true", help="Restore the last saved production state"
    )
    p.add_argument(
        "--execute", action="store_true", help="Stage files and start billable compute"
    )
    a = p.parse_args()
    u90 = a.action == "gpu" and not a.legacy
    if a.max_usd is None:
        a.max_usd = Decimal("5" if u90 else "24")
    if not u90 and (a.proteins is not None or a.losses is not None or a.size is not None):
        p.error("--size, --proteins and --losses are for UniRef90 GPU runs")
    if a.profiles and a.action != "cpu":
        p.error("Use --profiles during CPU preparation. GPU runs follow the frozen pack.")
    api = HfApi()
    owner = api.whoami()["name"]
    if not re.fullmatch(re.escape(owner) + "/[a-zA-Z0-9._-]+", a.repo):
        p.error("Use your personal username and a new model repository name")
    jobs, spent = ledger(api, a.repo)
    if a.action == "status":
        print("Conservative charge including reserved time $", spent / 1e6)
        return
    if not a.max_usd.is_finite() or a.max_usd <= 0:
        p.error("Choose a positive budget")
    if any(j.status.stage not in FINISHED for j in jobs):
        p.error("This output repository has an active job")
    if u90:
        return launch90(p, a, api, jobs, spent)
    budget = int(a.max_usd * 1_000_000)
    gpu = a.action == "gpu"
    if a.flavor and not gpu:
        p.error("--flavor is only for GPU runs")
    hardware = a.flavor or "rtx-pro-6000"
    if gpu and a.resume:
        prior = {j.flavor for j in jobs if j.flavor in GPU_TYPES and j.started_at}
        if len(prior) != 1 or (a.flavor and a.flavor not in prior):
            p.error("Resume on the original GPU model")
        hardware = prior.pop()
    price = PRICES[hardware if gpu else "cpu-xl"]
    minutes = min((budget - spent) // price - 2, LIMITS[a.action])
    if a.minutes is not None:
        minutes = min(minutes, a.minutes)
    if minutes < 1:
        p.error("No time remains within the requested limit")
    pack = resume = None
    if gpu:
        listed = next(h for h in api.list_jobs_hardware() if h.name == hardware)
        check_price(listed, hardware)
        print(
            hardware,
            listed.availability,
            "USD per hour",
            round(listed.unit_cost_usd * 60, 2),
        )
        if not any(
            j.status.stage == "COMPLETED" and j.flavor == "cpu-xl" for j in jobs
        ):
            p.error("Wait for the preparation job to complete")
        info = api.model_info(a.repo)
        files = {f.rfilename for f in info.siblings}
        if not info.private or "prepared/inventory.json" not in files:
            p.error("Missing private prepared data")
        if "runs/comparison.json" in files:
            p.error("Comparison already completed")
        if a.resume != ("runs/plan.json" in files):
            p.error("Use --resume only when a previous production plan exists")
        if a.resume:
            import json
            from huggingface_hub import hf_hub_download

            resume = info.sha
            src = json.loads(
                Path(
                    hf_hub_download(a.repo, "runs/source.json", revision=resume)
                ).read_text()
            )
            pack = src["pack_revision"]
        else:
            pack = info.sha
    else:
        if jobs or a.resume:
            p.error("Use a new, dedicated output repository for each experiment")
        if (
            not a.mmseqs
            or not a.mmseqs.is_file()
            or sha256(a.catalog / "holdout.fasta") != HOLDOUT
        ):
            p.error("Supply MMseqs2 and the verified four-panel catalog")
        print("Joint training:", "seven losses with profiles" if a.profiles else "five losses")
    print(
        f"{a.action} timeout {minutes} min. Maximum including reserved time ${(spent + (minutes + 2) * price) / 1e6:.4f}",
        flush=True,
    )
    if not a.execute:
        print("Dry run. Add --execute to submit.")
        return
    if not gpu:
        api.create_repo(a.repo, private=True, repo_type="model", exist_ok=False)
    rev, digest = stage(a.repo, a.action, mmseqs=a.mmseqs, catalog=a.catalog)
    submit(
        a.repo,
        a.action,
        rev,
        digest,
        minutes,
        pack_rev=pack,
        resume_rev=resume,
        gpu_flavor=hardware,
        profiles=a.profiles,
    )


if __name__ == "__main__":
    main()
