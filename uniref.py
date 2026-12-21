"""Pack a pinned snapshot of verified UniRef30/AFDB Parquet shards on CPU."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile

import numpy as np
import pyarrow.parquet as pq

from fetch import download_verified, sha256
from geometry import centered_coordinates
from pack import AA
from protocol import CS219_STATES, FOLDCOMP_WIDTHS
from profiles import KEY, signature


DATASET = "MichelNivard/uniref30-afdb-3di-cs219-ca"
REVISION = "c64a42115b909f2b8b100c0d8c72cdf97f54c886"
AA_IDS = bytes(AA.index(chr(i)) if chr(i) in AA else 255 for i in range(256))
SPLITS = ("valid", "test", "train")
COLUMNS = [
    "sequence",
    "sequence_sha256",
    "length",
    "three_di",
    "cs219",
    "ca_xyz",
    "plddt",
    "uniref30_id",
    "representative_accession",
]


def snapshot(cache, revision, limit):
    base = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}"
    raw = subprocess.check_output(["curl", "-fsSL", "--retry", "4", base + "/build/manifest.json"])
    manifest = json.loads(raw)
    if manifest["repo_id"] != DATASET:
        raise ValueError("unexpected dataset in build manifest")
    shards = sorted(
        (item for item in manifest["shards"] if item["status"] == "verified"),
        key=lambda item: item["name"],
    )[:limit]
    if not shards or len({s["name"] for s in shards}) != len(shards):
        raise ValueError("empty or duplicate verified shard inventory")
    cache.mkdir(parents=True, exist_ok=True)
    for i, shard in enumerate(shards, 1):
        name = shard["name"]
        if not re.fullmatch(r"data/(part|pilot)-\d+\.parquet", name):
            raise ValueError(f"unexpected shard path {name}")
        print(f"Verifying {i}/{len(shards)} {name}", flush=True)
        download_verified(
            base + "/" + name, cache / Path(name).name, shard["bytes"], shard["sha256"]
        )
    return shards


# Native reconstruction slots, including O and (where present) Cβ, in pack.AA order.
SLOT_COUNTS = np.zeros(256, dtype=np.uint8)
SLOT_COUNTS[list(AA.encode())] = [2, 3, 5, 6, 8, 1, 7, 5, 6, 5, 5, 5, 4, 6, 8, 3, 4, 4, 11, 9]


def decode_angles(name, column, offsets, sequences):
    """Expand one Arrow batch to [residues, slots] in degrees before cropping."""
    codes = column.field("codes")
    if (
        column.null_count or codes.null_count or codes.values.null_count
        or not np.array_equal(codes.offsets.to_numpy(), offsets)
    ):
        raise ValueError(f"{name}: misaligned residue lists")
    width = FOLDCOMP_WIDTHS[name]
    # Arrow converts null integer elements to NaN. Zero is a valid angle code.
    values = codes.values.values.to_numpy(zero_copy_only=False)
    if name == "sidechain_torsion":
        lengths = np.diff(codes.values.offsets.to_numpy())
        expected = SLOT_COUNTS[np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)]
        if not np.array_equal(lengths, expected):
            raise ValueError("sidechain_torsion: slot count disagrees with sequence")
        angles = np.full((len(lengths), width), np.nan, dtype="<f4")
        angles[np.arange(width) < lengths[:, None]] = values
        # The side-chain scale is a scalar per protein.
        minimum = column.field("minimum").to_numpy(zero_copy_only=False)[:, None]
        step = column.field("step").to_numpy(zero_copy_only=False)[:, None]
    else:
        if codes.type.value_type.list_size != width:
            raise ValueError(f"{name}: unexpected slot count")
        angles = values.astype("<f4").reshape(-1, width)
        minimum = column.field("minimum").flatten().to_numpy(zero_copy_only=False)
        step = column.field("step").flatten().to_numpy(zero_copy_only=False)
        minimum = minimum.reshape(len(column), width)
        step = step.reshape(len(column), width)
    if not np.isfinite(minimum).all() or not np.isfinite(step).all() or (step < 0).any():
        raise ValueError(f"{name}: invalid Foldcomp scale")
    maximum = [4095, 4095, 2047] if name == "backbone_torsion" else 255
    if (angles < 0).any() or (angles > maximum).any():
        raise ValueError(f"{name}: invalid Foldcomp code")
    # Broadcast each protein's own parameters to its residues, channel by channel.
    lengths = np.diff(offsets)
    angles *= np.repeat(step, lengths, axis=0)
    angles += np.repeat(minimum, lengths, axis=0)
    return angles


def aligned_rows(path, expected_rows, *, foldcomp_groups=()):
    """Read nested numeric arrays as flat Arrow buffers, bounded by one batch."""
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != expected_rows:
        raise ValueError(f"unexpected row count in {path}")
    for batch in parquet.iter_batches(columns=COLUMNS + list(foldcomp_groups), batch_size=1024):
        seq, hashes, lengths, ss, cs, xyz, plddt, uids, accessions = batch.columns[: len(COLUMNS)]
        if any(col.null_count for col in batch.columns):
            raise ValueError("null protein field")
        offsets = ss.offsets.to_numpy()
        if not np.array_equal(np.diff(offsets), lengths.to_numpy()):
            raise ValueError("3Di length mismatch")
        if any(not np.array_equal(col.offsets.to_numpy(), offsets) for col in (cs, xyz, plddt)):
            raise ValueError("residue tracks have inconsistent offsets")
        if xyz.type.value_type.list_size != 3 or xyz.values.null_count:
            raise ValueError("expected Cα triples")
        coords = xyz.flatten().flatten().to_numpy().reshape(-1, 3)
        scores = plddt.flatten().to_numpy()
        states, profiles = ss.flatten().to_numpy(), cs.flatten().to_numpy()
        if states.dtype != np.uint8 or profiles.dtype != np.uint8:
            raise ValueError("expected unsigned 3Di and CS219 byte tracks")
        if (states > 20).any() or (profiles > CS219_STATES).any():
            raise ValueError("invalid 3Di or CS219 encoding")
        if not np.isfinite(coords).all() or not ((scores >= 0) & (scores <= 100)).all():
            raise ValueError("invalid coordinate or confidence value")
        sequences = seq.to_pylist()
        angles = [
            decode_angles(name, batch.column(name), offsets, sequences) for name in foldcomp_groups
        ]
        for uid, accession, value, digest, lo, hi in zip(
            uids.to_pylist(),
            accessions.to_pylist(),
            sequences,
            hashes.to_pylist(),
            offsets[:-1],
            offsets[1:],
        ):
            sequence = value.encode("ascii")
            if len(sequence) != hi - lo or hashlib.sha256(sequence).hexdigest() != digest:
                raise ValueError("sequence length or digest mismatch")
            yield (
                sequence,
                digest,
                states[lo:hi],
                profiles[lo:hi],
                coords[lo:hi],
                scores[lo:hi],
                uid,
                accession,
                *(a[lo:hi] for a in angles),
            )


def build_pool(cache, root, revision, shards, *, foldcomp_groups=()):
    report = dict(
        dataset=DATASET,
        revision=revision,
        cs219_states=CS219_STATES,
        input_sha256={s["name"]: s["sha256"] for s in shards},
        split_rule="first 64 bits of sequence_sha256 mod 10000: 0 valid, 1 test, else train",
        splits={},
        invalid=0,
        duplicates=0,
    )
    if foldcomp_groups:
        report["dataset"] = "local-foldcomp-parquet"
        report["split_rule"] = "first 64 bits of SHA256(uniref30_id) mod 20: 0 valid, 1 test, else train"
    with ExitStack() as stack:
        db = sqlite3.connect(root / "identity.sqlite")
        stack.callback(db.close)
        db.execute("PRAGMA cache_size=-262144")
        db.execute(
            "CREATE TABLE ids (digest BLOB PRIMARY KEY, split TEXT, rowid_in_split INTEGER, start INTEGER, n INTEGER) WITHOUT ROWID"
        )
        fasta = stack.enter_context((root / "train.fasta").open("wb"))
        tracks = {}
        for split in SPLITS:
            folder = root / split
            folder.mkdir()
            report["splits"][split] = dict(rows=0, tokens=0, cropped=0)
            tracks[split] = {
                name: stack.enter_context((folder / f"{name}.bin").open("wb"))
                for name in ("aa", "ss", "cs219", "xyz", "offsets", "profile_keys")
            }
            for name in foldcomp_groups:
                tracks[split][name] = stack.enter_context((folder / f"{name}.f32").open("wb"))
            tracks[split]["offsets"].write(bytes(8))
        for shard in shards:
            path = cache / Path(shard["name"]).name
            for sequence, digest, ss, cs, coords, scores, uid, accession, *angles in aligned_rows(
                path, shard["rows"], foldcomp_groups=foldcomp_groups
            ):
                amino = sequence.translate(AA_IDS)
                if len(amino) < 30 or 255 in amino:
                    report["invalid"] += 1
                    continue
                # A stable full-chain split, even as the publisher adds more shards.
                if foldcomp_groups:
                    # Keep members of a cluster together even when protein sequences differ.
                    bucket = int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], "big") % 20
                else:
                    bucket = int(digest[:16], 16) % 10000
                split = SPLITS[bucket] if bucket < 2 else "train"
                stats = report["splits"][split]
                key = hashlib.sha256(amino).digest()  # screen.py hashes the encoded AA bytes.
                start = int.from_bytes(key[:8], "little") % max(1, len(amino) - 511)
                length = min(len(amino), 512)
                inserted = db.execute(
                    "INSERT OR IGNORE INTO ids VALUES(?,?,?,?,?)",
                    (key, split, stats["rows"], start, length),
                ).rowcount
                if not inserted:
                    report["duplicates"] += 1
                    continue
                if split == "train":
                    fasta.write(f">{stats['rows']}\n".encode() + sequence + b"\n")
                crop = slice(start, start + length)
                xyz = centered_coordinates(coords[crop], scores[crop])
                out = tracks[split]
                sig = signature(uid, accession, len(sequence), digest)
                out["profile_keys"].write(np.array((int(uid), sig, start), dtype=KEY).tobytes())
                out["aa"].write(amino[crop])
                out["ss"].write(ss[crop].tobytes())
                out["cs219"].write(cs[crop].tobytes())
                out["xyz"].write(xyz.tobytes())
                for name, degrees in zip(foldcomp_groups, angles, strict=True):
                    out[name].write(degrees[crop].tobytes())
                stats["tokens"] += length
                stats["rows"] += 1
                stats["cropped"] += len(amino) > length
                out["offsets"].write(stats["tokens"].to_bytes(8, "little"))
            db.commit()
            print(f"Packed {path.name} ({report['splits']['train']['rows']:,} train)", flush=True)
    if any(not stats["rows"] for stats in report["splits"].values()):
        raise ValueError("empty split, include more verified shards")
    report["profile_key_sha256"] = {s: sha256(root / s / "profile_keys.bin") for s in SPLITS}
    report["train_fasta_sha256"] = sha256(root / "train.fasta")
    (root / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--revision", default=REVISION, help="immutable Hugging Face commit SHA")
    parser.add_argument(
        "--max-shards", type=int, help="limit to a verified prefix for a wiring check"
    )
    args = parser.parse_args()
    if args.out.exists() or not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("use a new pool directory and a full immutable commit SHA")
    if args.max_shards is not None and args.max_shards < 1:
        parser.error("choose a positive shard count")
    cache = args.cache / args.revision
    shards = snapshot(cache, args.revision, args.max_shards)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        root = Path(tmp) / "pool"
        root.mkdir()
        report = build_pool(cache, root, args.revision, shards)
        root.rename(args.out)
    print(json.dumps(report["splits"]))


if __name__ == "__main__":
    main()
