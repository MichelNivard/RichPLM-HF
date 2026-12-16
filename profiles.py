"""Fetch a pinned companion snapshot and join the selected crops on CPU."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from fetch import download_verified, sha256
from protocol import PROFILE_K, PROFILE_NAMES

REPO = "MichelNivard/uniref30-evolutionary-profiles"
# Numeric index for vectorized lookups. The signature also checks the original string ID.
KEY = np.dtype([("id", "<u8"), ("signature", "V32"), ("start", "<u4")])
FIELDS = [
    "uniref30_id",
    "representative_accession",
    "length",
    "sequence_sha256",
    "n_members",
    "n_matched",
    "aa_pssm",
    "aa_support",
    "three_di_pssm",
    "three_di_support",
]


def signature(uid, accession, length, digest):
    if not re.fullmatch("[0-9]+", uid) or not accession or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("invalid profile join key")
    return hashlib.sha256(f"{uid}\t{accession}\t{length}\t{digest}".encode("ascii")).digest()


def inventory(root):
    path = root / "build/manifest.json"
    doc = json.loads(path.read_bytes())
    if doc.get("version") != "profiles-v1" and not (
        doc.get("source_repo") == "MichelNivard/uniref30-afdb-3di-cs219-ca"
        and doc.get("status") in ("complete", "verified_subset")
    ):
        raise ValueError("expected the companion candidate or reordered manifest")
    shards = [s for s in doc["shards"] if s["status"] == "verified"]
    if not shards or len({s["name"] for s in shards}) != len(shards):
        raise ValueError("no verified profile shards or duplicate names")
    for s in shards:
        if (
            not re.fullmatch(r"data/(part|pilot)-\d+\.parquet", s["name"])
            or not re.fullmatch("[a-f0-9]{64}", s["sha256"])
            or min(s["rows"], s["bytes"]) < 1
        ):
            raise ValueError("invalid profile shard metadata")
    # The candidate writer certifies these counts from the entire shard. An absent
    # count (for example in reordered files) always falls back to reading the data.
    useful = [
        s for s in shards if not (s.get("aa_depth_ge2") == 0 and s.get("three_di_depth_ge2") == 0)
    ]
    if not useful:
        raise ValueError("no verified shards with usable profiles")
    pin = root / "revision.txt"
    cap = root / "max_shards.txt"
    limit = int(cap.read_text()) if cap.exists() else None
    if limit is not None and limit < 1:
        raise ValueError("invalid companion shard limit")
    return useful[:limit], dict(
        max_shards=limit,
        manifest_sha256=sha256(path),
        verified_shards=len(shards),
        skipped_empty_shards=len(shards) - len(useful),
        revision=pin.read_text().strip() if pin.exists() else None,
        status=doc["status"],
        weight_k=PROFILE_K,
    )


def verify(path, shard):
    if path.stat().st_size != shard["bytes"] or sha256(path) != shard["sha256"]:
        raise ValueError(f"profile checksum mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--revision", help="full commit, defaults to pinning the current snapshot once"
    )
    parser.add_argument("--max-shards", type=int, help="small wiring check in a separate directory")
    a = parser.parse_args()
    a.root.mkdir(exist_ok=True, parents=True)
    pin = a.root / "revision.txt"
    previous = pin.read_text().strip() if pin.exists() else None

    def get(url):
        return subprocess.check_output(["curl", "-fsSL", "--retry", "4", url])

    revision = (
        a.revision
        or previous
        or json.loads(get(f"https://huggingface.co/api/datasets/{REPO}"))["sha"]
    )
    if not re.fullmatch("[a-f0-9]{40}", revision) or (previous and previous != revision):
        parser.error("use an immutable commit and a fresh directory when changing revisions")
    cap = a.root / "max_shards.txt"
    if a.max_shards is not None and a.max_shards < 1:
        parser.error("use a positive shard count")
    if previous and (int(cap.read_text()) if cap.exists() else None) != a.max_shards:
        parser.error("use the same --max-shards when resuming or choose a fresh directory")
    if not previous:
        pin.write_text(revision + "\n")
        if a.max_shards is not None:
            cap.write_text(str(a.max_shards))
    base = f"https://huggingface.co/datasets/{REPO}/resolve/{revision}"
    (a.root / "data").mkdir(exist_ok=True)
    (a.root / "build").mkdir(exist_ok=True)
    manifest = a.root / "build/manifest.json"
    content = get(base + "/build/manifest.json")
    if manifest.exists() and manifest.read_bytes() != content:
        parser.error("profile manifest changed, use a fresh directory")
    manifest.write_bytes(content)
    shards, source = inventory(a.root)
    print(REPO, revision, source, flush=True)
    for i, shard in enumerate(shards, 1):
        name = shard["name"]
        download_verified(base + "/" + name, a.root / name, shard["bytes"], shard["sha256"])
        print(f"Verified profile shard {i}/{len(shards)}", flush=True)


def decode(batch, lengths, prefix, upper):
    """View Arrow binary buffers in place, including when the array is sliced."""

    def array(suffix, width, dtype):
        col = batch[prefix + suffix]
        _, offsets, data = col.buffers()
        bounds = np.frombuffer(offsets, "<i4", len(col) + 1, 4 * col.offset)
        if not np.array_equal(np.diff(bounds), lengths * width):
            raise ValueError(f"bad {prefix}{suffix} byte length")
        return np.frombuffer(memoryview(data)[int(bounds[0]) : int(bounds[-1])], dtype)

    p = array("_pssm", 20, "u1").reshape(-1, 20)
    n = array("_support", 4, "<u4")
    if (
        np.any(np.maximum.reduceat(n, lengths.cumsum() - lengths) > upper)
        or np.any(p.sum(1, dtype=np.uint16) != (n > 0) * 255)
        or np.any((n == 1) & (p.max(1) != 255))
    ):
        raise ValueError(f"invalid profile support or probability mass for {prefix}")
    return p, n


class Track:
    """One pointer per crop. Skip the payload entirely when every site has depth <2."""

    def __init__(self, folder, prefix, size, stack):
        self.ptr = np.full(size, -1, dtype="<i8")
        self.stem = folder / (prefix + "_profile")
        self.prob = stack.enter_context(self.stem.with_suffix(".u8").open("wb"))
        self.depth = stack.enter_context(self.stem.with_suffix(".i32").open("wb"))
        self.sites = self.eligible = self.variable = self.singleton = 0

    def append(self, rows, starts, sizes, prob, depth):
        if not len(rows):
            return
        pos = np.arange(sizes.max())
        idx = (starts[:, None] + pos)[pos < sizes[:, None]]
        offsets = sizes.cumsum() - sizes
        n = depth[idx]
        self.singleton += int((n == 1).sum())
        usable = np.maximum.reduceat(n, offsets) >= 2
        if not usable.any():
            return
        self.ptr[rows[usable]] = self.sites + sizes[usable].cumsum() - sizes[usable]
        idx = idx[np.repeat(usable, sizes)]
        p, n = prob[idx], depth[idx]
        self.sites += len(n)
        self.eligible += int((n >= 2).sum())
        self.variable += int(((n >= 2) & (p.max(1) < 255)).sum())
        p.tofile(self.prob)
        n.astype("<i4", copy=False).tofile(self.depth)

    def finish(self):
        self.ptr.tofile(self.stem.with_suffix(".ptr"))
        return dict(
            crops=int((self.ptr >= 0).sum()),
            eligible=self.eligible,
            singleton=self.singleton,
            variable=self.variable,
            stored=self.sites,
        )


def attach(root, pool, out, selected, source):
    """Stream the unordered companion once per pack. Never modify the base pool."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    shards, current = inventory(root)
    if source != current:
        raise ValueError("companion manifest changed")
    parent = json.loads((pool / "manifest.json").read_text())
    splits = ("train", "valid", "test")
    offsets = {s: np.memmap(out / s / "offsets.bin", mode="r", dtype="<i8") for s in splits}
    ranges = np.cumsum([0] + [len(offsets[s]) - 1 for s in splits])
    keys = np.empty(ranges[-1], dtype=KEY)
    lengths = np.empty(len(keys), dtype=np.int32)
    for i, split in enumerate(splits):
        path = pool / split / "profile_keys.bin"
        if not path.exists() or sha256(path) != parent.get("profile_key_sha256", {}).get(split):
            raise ValueError("missing or changed profile keys, rebuild the pool with uniref.py")
        original = np.memmap(path, mode="r", dtype=KEY)
        span = slice(ranges[i], ranges[i + 1])
        keys[span] = original[selected] if split == "train" else original
        lengths[span] = np.diff(offsets[split])
    order = np.argsort(keys["id"])
    ids = keys["id"][order]
    if (ids[1:] == ids[:-1]).any():
        raise ValueError("duplicate base UniRef30 ID")
    found = np.zeros(len(keys), bool)
    with ExitStack() as stack:
        tracks = {
            (s, name): Track(out / s, name, len(offsets[s]) - 1, stack)
            for s in splits
            for name in PROFILE_NAMES
        }
        for shard in shards:
            path = root / shard["name"]
            verify(path, shard)
            with pq.ParquetFile(path, page_checksum_verification=True) as pf:
                if pf.metadata.num_rows != shard["rows"]:
                    raise ValueError("unexpected profile shard count")
                for batch in pf.iter_batches(batch_size=2048, columns=FIELDS):
                    if any(col.null_count for col in batch.columns) or any(
                        not pa.types.is_binary(batch[k].type) for k in FIELDS[6:]
                    ):
                        raise ValueError("unexpected companion schema or nulls")
                    length = batch["length"].to_numpy().astype(np.int64)
                    members, matched = (batch[k].to_numpy() for k in FIELDS[4:6])
                    if (
                        np.any(length <= 0)
                        or np.any(members < 1)
                        or np.any(matched < 0)
                        or np.any(matched > members)
                    ):
                        raise ValueError("invalid profile length or member counts")
                    uids = batch["uniref30_id"].cast(pa.uint64()).to_numpy()
                    which = np.searchsorted(ids, uids).clip(max=len(ids) - 1)
                    src = np.flatnonzero(ids[which] == uids)
                    if not len(src):
                        continue
                    rows = order[which[src]]
                    if found[rows].any() or len(np.unique(rows)) != len(rows):
                        raise ValueError("duplicate companion UniRef30 ID")
                    found[rows] = True
                    meta = batch.select(FIELDS[:4]).take(pa.array(src))
                    for dest, entry in zip(rows, zip(*(col.to_pylist() for col in meta.columns))):
                        if bytes(keys["signature"][dest]) != signature(*entry):
                            raise ValueError(f"profile identity mismatch for {entry[0]}")
                    crop = keys["start"][rows].astype(np.int64)
                    if np.any(crop + lengths[rows] > length[src]):
                        raise ValueError("profile crop outside chain")
                    starts = (length.cumsum() - length)[src] + crop
                    for name, upper in zip(PROFILE_NAMES, (members, matched)):
                        prob, depth = decode(batch, length, name, upper)
                        for i, split in enumerate(splits):
                            take = (rows >= ranges[i]) & (rows < ranges[i + 1])
                            dest = rows[take]
                            tracks[split, name].append(
                                dest - ranges[i], starts[take], lengths[dest], prob, depth
                            )
            print("Joined", shard["name"], flush=True, file=sys.stderr)
        coverage = {}
        for i, split in enumerate(splits):
            coverage[split] = dict(
                matched_crops=int(found[ranges[i] : ranges[i + 1]].sum()),
                **{name: tracks[split, name].finish() for name in PROFILE_NAMES},
            )
    if any(not coverage["train"][name]["eligible"] for name in PROFILE_NAMES):
        raise ValueError(
            "no usable training targets for one or both profiles, check snapshot coverage"
        )
    print("Profile coverage", json.dumps(coverage), flush=True, file=sys.stderr)
    return dict(**source, coverage=coverage)


if __name__ == "__main__":
    main()
