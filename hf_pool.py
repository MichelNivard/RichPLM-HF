"""Build a deterministic CPU candidate pool from the entire pinned base snapshot.

Usage: python hf_pool.py /work/base /work/pool
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

from fetch import download_verified
import uniref


BASE = f"https://huggingface.co/datasets/{uniref.DATASET}/resolve/{uniref.REVISION}"
TRAIN_THRESHOLD = (11 * (1 << 64)) // 100
EXPECTED_SHARDS = 157
EXPECTED_ROWS = 13_907_411


def inventory():
    raw = subprocess.check_output(
        ["curl", "-fsSL", "--retry", "4", "--connect-timeout", "30", BASE + "/build/manifest.json"]
    )
    manifest = json.loads(raw)
    shards = sorted(
        (s for s in manifest["shards"] if s["status"] == "verified"), key=lambda s: s["name"]
    )
    if (
        manifest["repo_id"] != uniref.DATASET
        or len(shards) != EXPECTED_SHARDS
        or len({s["name"] for s in shards}) != len(shards)
        or sum(s["rows"] for s in shards) != EXPECTED_ROWS
    ):
        raise ValueError("unexpected pinned base inventory")
    for shard in shards:
        if (
            not re.fullmatch(r"data/(part|pilot)-\d+\.parquet", shard["name"])
            or not re.fullmatch("[0-9a-f]{64}", shard["sha256"])
            or min(shard["bytes"], shard["rows"]) < 1
        ):
            raise ValueError("invalid base shard metadata")
    return shards


def fetch_shard(cache, shard):
    name = shard["name"]
    dest = cache / Path(name).name
    for attempt in range(3):
        try:
            download_verified(BASE + "/" + name, dest, shard["bytes"], shard["sha256"])
            return
        except (subprocess.CalledProcessError, ValueError) as exc:
            # The shared downloader removes a bad partial. Never overwrite a bad existing file.
            if dest.exists() or attempt == 2:
                raise
            if isinstance(exc, subprocess.CalledProcessError) and exc.returncode == 33:
                # A server that rejects range requests needs a fresh transfer.
                dest.with_suffix(".part").unlink(missing_ok=True)
            print(f"Retrying {name} after {type(exc).__name__}", flush=True)
            time.sleep(2 ** (attempt + 1))


def build(cache, root, shards):
    cache.mkdir(parents=True, exist_ok=True)
    original_rows = uniref.aligned_rows
    skipped = 0

    # Downloads may finish out of order. The original builder visits the sorted
    # inventory, waiting for each checksum before opening that shard.
    with ThreadPoolExecutor(max_workers=6) as workers:
        pending = {
            Path(s["name"]).name: workers.submit(fetch_shard, cache, s) for s in shards
        }

        def sampled_rows(path, expected_rows):
            nonlocal skipped
            pending[path.name].result()
            for row in original_rows(path, expected_rows):
                digest = row[1]
                # The first 64 bits determine the canonical split. Sample training
                # chains by the next 64 bits so duplicates always share a decision.
                if int(digest[:16], 16) % 10000 >= 2 and int(digest[16:32], 16) >= TRAIN_THRESHOLD:
                    skipped += 1
                    continue
                yield row

        uniref.aligned_rows = sampled_rows
        try:
            report = uniref.build_pool(cache, root, uniref.REVISION, shards)
        finally:
            uniref.aligned_rows = original_rows
            for future in pending.values():
                future.cancel()

    report["prefilter"] = dict(
        train_rule="int(sequence_sha256[16:32], 16) < threshold",
        threshold=TRAIN_THRESHOLD,
        train_fraction=0.11,
        valid_test="retain all before canonical filtering",
        input_rows=sum(s["rows"] for s in shards),
        excluded_train_before_filtering=skipped,
    )
    (root / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new pool directory")
    shards = inventory()
    print(f"Base {uniref.REVISION}, {len(shards)} verified shards", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        root = Path(tmp) / "pool"
        root.mkdir()
        report = build(args.cache / uniref.REVISION, root, shards)
        root.rename(args.out)
    print(json.dumps({k: report[k] for k in ("splits", "prefilter")}), flush=True)


if __name__ == "__main__":
    main()
