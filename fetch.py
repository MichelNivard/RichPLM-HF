"""Download the pinned paired-token release, verifying each published LFS digest."""

import argparse
import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

REPO = "Rostlab/ProstT5Dataset"
REV = "a35fbb7dc26c2e00225098b55153044d76ebff4e"


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download_verified(url, dest, size, expected):
    if dest.exists():
        if dest.stat().st_size != size or sha256(dest) != expected:
            raise ValueError(f"checksum mismatch for existing {dest}")
        return
    partial = dest.with_suffix(".part")
    if not partial.exists() or partial.stat().st_size < size:
        subprocess.run(
            ["curl", "-fLsS", "--retry", "4", "-C", "-", "-o", str(partial), url],
            check=True,
        )
    if partial.stat().st_size != size or sha256(partial) != expected:
        partial.unlink()
        raise ValueError(f"download checksum mismatch for {dest}. Rerun to retry.")
    partial.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--train-shards", type=int, default=131)
    args = parser.parse_args()
    if not 1 <= args.train_shards <= 131:
        parser.error("choose between 1 and 131 train shards")
    args.out.mkdir(exist_ok=True, parents=True)
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/data?limit=1000"
    with urllib.request.urlopen(url, timeout=60) as response:
        files = sorted(json.load(response), key=lambda x: x["path"])
    selected = [
        x
        for x in files
        if x["path"].endswith(".parquet")
        and (
            "/train-" not in x["path"] or int(x["path"].split("/train-")[1][:5]) < args.train_shards
        )
    ]
    if len(selected) != args.train_shards + 2:
        raise ValueError("unexpected upstream file inventory")
    for item in selected:
        dest = args.out / Path(item["path"]).name
        download_verified(
            f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{item['path']}",
            dest,
            item["size"],
            item["lfs"]["oid"],
        )
    print(f"Verified {len(selected)} Parquet shards at {REV}")


if __name__ == "__main__":
    main()
