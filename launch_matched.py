"""Submit one matched pair of H200 MLM runs. Only --execute submits billable work."""

import argparse
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, get_token

from fetch import sha256
from hf_stage import BOOTSTRAP

HERE = Path(__file__).resolve().parent
REPO = "MichelNivard/RichPLM-5M-H200-147k"
IMAGE = "nvcr.io/nvidia/pytorch:25.06-py3"
FILES = [
    "matched.py",
    "launch_matched.py",
    "compare_matched.py",
    "hf_matched.sh",
    "te_bench.py",
    "fp8_model.py",
    "model.py",
    "protocol.py",
    "objectives.py",
    "batches.py",
    "validation.py",
    "fetch.py",
    "hf_train.py",
    "hf_stage.py",
]
MINUTES = 58
ARMS = ("fp8", "bf16")
PRICE = 83333


def build(path):
    """Validate training sources without importing PyTorch on the launch client."""
    with tarfile.open(path, "w:gz") as bundle:
        for filename in FILES:
            f = HERE / filename
            if not f.is_file() or f.is_symlink():
                raise ValueError(f"Expected a regular file at {f}")
            if f.suffix == ".py":
                compile(f.read_bytes(), filename, "exec")
            else:
                subprocess.run(["bash", "-n", str(f)], check=True)
            bundle.add(f, arcname=filename, recursive=False)
    return sha256(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="Fresh personal model repository")
    parser.add_argument(
        "--public", action="store_true", help="Publish code and training outputs"
    )
    parser.add_argument(
        "--execute", action="store_true", help="Submit both billable H200 jobs"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("work/matched"), help="Local job ID folder"
    )
    args = parser.parse_args()
    if any((args.out / (arm + ".id")).exists() for arm in ARMS):
        raise ValueError("Existing job ID in output path")
    with tempfile.TemporaryDirectory() as td:
        bundle = Path(td) / "matched.tar.gz"
        digest = build(bundle)
        api = HfApi()
        user = api.whoami()["name"]
        if not re.fullmatch(re.escape(user) + "/[A-Za-z0-9_.-]+", args.repo):
            raise ValueError("Use your own personal repository")
        if api.repo_exists(args.repo) or any(
            (j.environment or {}).get("OUTPUT_REPO") == args.repo
            for j in api.list_jobs(namespace=user)
        ):
            raise ValueError(
                "Choose a fresh output repository. Refusing to duplicate a run."
            )
        h = next(h for h in api.list_jobs_hardware() if h.name == "h200")
        cost = len(ARMS) * (MINUTES + 2) * PRICE / 1e6
        if (
            h.unit_label != "minute"
            or not 0 < h.unit_cost_micro_usd <= PRICE
            or cost > 10
            or api.get_credits().balance_usd < cost
        ):
            raise ValueError("Check H200 pricing, $10 cap and available balance")
        # Check private data availability before submitting anything.
        for src, rev in [
            ("1M", "7fe7b149240c2e084c209ec093073b9727cf7b7b"),
            ("5M", "3fe7fabdcc9c63b800ca2030beb71507c6d3dfc9"),
        ]:
            info = api.model_info(
                "MichelNivard/RichPLM-Pilot-" + src + "-v8", revision=rev
            )
            if "prepared/pack/train/aa.bin" not in {f.rfilename for f in info.siblings}:
                raise ValueError("Missing input pack")
        print(
            "Verified both packs",
            h.availability,
            "max",
            cost,
            "USD",
            args.repo,
            flush=True,
        )
        if not args.execute:
            return
        args.out.mkdir(parents=True, exist_ok=True)
        token = get_token()
        if not token:
            raise ValueError("Log into Hugging Face")
        api.create_repo(args.repo, private=not args.public, exist_ok=False)
        info = api.model_info(args.repo)
        if info.private != (not args.public):
            raise ValueError("Visibility mismatch")
        rev = api.upload_file(
            repo_id=args.repo,
            path_in_repo="source/matched.tar.gz",
            path_or_fileobj=bundle,
            parent_commit=info.sha,
            commit_message="Pin H200 147k MLM training and paired analysis code",
        )
        print("SOURCE", rev.oid, digest, flush=True)
    for arm in ARMS:
        env = {
            "PRECISION_ARM": arm,
            "OUTPUT_REPO": args.repo,
            "PUBLIC_OUTPUT": str(int(args.public)),
            "PHASE": "matched",
            "TIME_LIMIT_MIN": str(MINUTES),
            "CODE_REV": rev.oid,
            "CODE_SHA": digest,
            "DISK_GB": "40",
            "HF_HOME": "/work/hf",
            "HF_HUB_DOWNLOAD_TIMEOUT": "240",
            "HF_HUB_ETAG_TIMEOUT": "60",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "2",
            "PYTHONUNBUFFERED": "1",
        }
        job = api.run_job(
            image=IMAGE,
            command=["bash", "-ec", "unset PIP_CONSTRAINT\n" + BOOTSTRAP],
            flavor="h200",
            env=env,
            secrets={"HF_TOKEN": token},
            timeout=f"{MINUTES}m",
            scheduling_timeout="4h",
            attempts=1,
            name="richplm-5m-147k-" + arm,
            namespace=user,
        )
        print(arm, job.url, job.status.stage, flush=True)
        (args.out / (arm + ".id")).write_text(job.id + "\n")


if __name__ == "__main__":
    main()
