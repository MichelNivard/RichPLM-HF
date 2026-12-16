"""Build and optionally persist a fixed, screened 1M-protein training pack."""

import argparse
import concurrent.futures as futures
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from fetch import sha256

PROFILE_REVISION = "326c164a49decc17f99bcb5216ef34fddfd4e5f1"
HOLDOUT = "2644c26acfb6331372629c93fcb239ec76300bc54776dacbf36a427ef4b6ac02"
N = 1_000_000
HERE = Path(__file__).resolve().parent


def run(script, *args):
    print("Starting", script, flush=True)
    subprocess.run(
        [sys.executable, "-u", str(HERE / script), *map(str, args)], check=True
    )


def get_profiles(dest):
    for i in range(3):
        try:
            run("profiles.py", dest, "--revision", PROFILE_REVISION)
            return
        except subprocess.CalledProcessError:
            if i == 2:
                raise
            time.sleep(5 * (i + 1))


def upload(repo, folder):
    from huggingface_hub import HfApi

    api = HfApi()
    if not api.model_info(repo).private:
        raise ValueError("Use a private output repository for run data")
    for i in range(3):
        try:
            commit = api.upload_folder(
                folder_path=folder,
                repo_id=repo,
                path_in_repo="prepared",
                commit_message="Freeze screened one-million-protein v8 inputs",
            )
            print("PREPARED_REVISION", commit.oid, flush=True)
            return
        except Exception as exc:
            print("Pack upload error", type(exc).__name__, flush=True)
            if i == 2:
                raise
            time.sleep(10 * (i + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--repo")
    parser.add_argument("--threads", type=int, default=14)
    a = parser.parse_args()
    w = a.work.resolve()
    w.mkdir(parents=True, exist_ok=True)
    print("Available disk bytes", shutil.disk_usage(w).free, flush=True)
    if shutil.disk_usage(w).free < 110_000_000_000:
        raise ValueError(
            "Insufficient working disk for both datasets, scratch files and the pack"
        )
    if sha256(a.catalog / "holdout.fasta") != HOLDOUT:
        raise ValueError("Holdout set does not match the reviewed four-panel screen")
    print(
        "MMseqs2",
        subprocess.check_output(["mmseqs", "version"], text=True).strip(),
        flush=True,
    )
    dest = w / "prepared"
    pack = dest / "pack"
    with futures.ThreadPoolExecutor(max_workers=1) as work:
        downloading = work.submit(get_profiles, w / "profiles")
        run("hf_pool.py", w / "base", w / "pool")
        run("screen.py", w / "pool", a.catalog, w / "screen", "--threads", a.threads)
        downloading.result()
    run(
        "cohort.py",
        w / "pool",
        w / "screen",
        pack,
        "--calibration-size",
        N,
        "--profiles",
        w / "profiles",
        "--seed",
        7,
    )
    manifest = json.loads((pack / "manifest.json").read_text())
    train = manifest["splits"]["train"]
    if train["rows"] != N or not manifest.get("profiles"):
        raise ValueError(
            "The cohort must contain exactly 1M training rows and both profile tracks"
        )
    for p, name in [
        (w / "pool", "pool"),
        (w / "screen", "screen"),
        (a.catalog, "catalog"),
    ]:
        shutil.copyfile(p / "manifest.json", dest / (name + ".json"))
    shutil.copyfile(w / "screen" / "blocked.npy", dest / "blocked.npy")
    inventory = {
        str(p.relative_to(dest)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
        for p in sorted(dest.rglob("*"))
        if p.is_file()
    }
    (dest / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(
        "PACK", train, "bytes", sum(r["bytes"] for r in inventory.values()), flush=True
    )
    if a.repo:
        upload(a.repo, dest)


if __name__ == "__main__":
    main()
