"""Submit a private one-million-protein experiment to Hugging Face Jobs."""

import argparse
from decimal import Decimal
import math
from pathlib import Path
import re

from huggingface_hub import HfApi
from hf_stage import stage, submit
from hf_prepare import HOLDOUT
from fetch import sha256

# Microdollars per minute. Abort if the live per-minute price exceeds this figure.
PRICES = {"cpu-xl": 16667, "rtx-pro-6000": 45833}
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
            j.status.stage == "ERROR"
            and not j.started_at
            and not duration
            and "could not be scheduled" in (j.status.message or "").lower()
        ):
            print(j.url, "expired in queue, no compute", flush=True)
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("cpu", "gpu", "status"))
    p.add_argument(
        "--repo", required=True, help="Your own private Hub model for this experiment"
    )
    p.add_argument("--catalog", type=Path, default=Path("work/catalog"))
    p.add_argument(
        "--mmseqs", type=Path, help="Path to a standalone Linux x86_64 MMseqs2 binary"
    )
    p.add_argument("--max-usd", type=Decimal, default=Decimal("24"))
    p.add_argument("--minutes", type=int, help="Optional lower timeout for this job")
    p.add_argument(
        "--resume", action="store_true", help="Restore the last saved production state"
    )
    p.add_argument(
        "--execute", action="store_true", help="Stage files and start billable compute"
    )
    a = p.parse_args()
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
    budget = int(a.max_usd * 1_000_000)
    gpu = a.action == "gpu"
    price = PRICES["rtx-pro-6000" if gpu else "cpu-xl"]
    minutes = min((budget - spent) // price - 2, LIMITS[a.action])
    if a.minutes is not None:
        minutes = min(minutes, a.minutes)
    if minutes < 1:
        p.error("No time remains within the requested limit")
    pack = resume = None
    if gpu:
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
    submit(a.repo, a.action, rev, digest, minutes, pack_rev=pack, resume_rev=resume)


if __name__ == "__main__":
    main()
