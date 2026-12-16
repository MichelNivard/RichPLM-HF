"""Stream paired Parquet into unpadded byte arrays. Keep upstream held-out splits."""

import argparse
import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from fetch import REV, sha256

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_LETTERS = bytes.maketrans(bytes(range(len(AA))), AA.encode())
PROST = "ALGV SREDTIPKFQN YMHWC".replace(" ", "")
AA_IDS = np.full(256, 255, np.uint8)
SS_IDS = AA_IDS.copy()
for i, char in enumerate(PROST):
    AA_IDS[i + 3] = SS_IDS[i + 128] = AA.index(char)


def paired_rows(path):
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=512, columns=["input_id_y", "input_id_x"]
    ):
        aa, ss = batch.columns
        offsets = aa.offsets.to_numpy()
        if not np.array_equal(offsets, ss.offsets.to_numpy()):
            raise ValueError("unaligned AA and 3Di tracks")
        a, s = aa.flatten().to_numpy(), ss.flatten().to_numpy()
        if a.min() < 0 or a.max() > 255 or s.min() < 0 or s.max() > 255:
            raise ValueError("unexpected token ID")
        ends = offsets[1:] - 1
        if not ((a[ends] == 1) & (s[ends] == 1)).all():
            raise ValueError("unrecognized EOS convention")
        a, s = AA_IDS[a], SS_IDS[s]
        for lo, hi in zip(offsets[:-1], ends):
            yield a[lo:hi], s[lo:hi]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cap", type=int, default=5_000_000, help="includes validation and test")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--screen-fasta",
        action="store_true",
        help="write full-length training chains for external holdout screening",
    )
    p.add_argument(
        "--partial-source",
        action="store_true",
        help="explicit small integration/calibration build",
    )
    args = p.parse_args()
    if not 1000 <= args.cap <= 15_000_000 or args.out.exists():
        p.error("use a new output directory and a cap from 1,000 to 15,000,000")
    files = {s: sorted(args.parquet.glob(s + "-*.parquet")) for s in ["test", "valid", "train"]}
    if any(not v for v in files.values()) or (
        len(files["train"]) != 131 and not args.partial_source
    ):
        p.error("missing pinned release shards")
    counts = {s: sum(pq.ParquetFile(f).metadata.num_rows for f in fs) for s, fs in files.items()}
    if not args.partial_source and counts != {
        "test": 474,
        "valid": 474,
        "train": 17070828,
    }:
        p.error(f"unexpected release sizes {counts}")
    # Choosing rows uniformly without replacement avoids taking a database prefix.
    rng = np.random.default_rng(args.seed)
    k = min(args.cap - counts["valid"] - counts["test"], counts["train"])
    if k <= 0:
        p.error("cap too small for supplied holdouts")
    take = np.zeros(counts["train"], dtype=bool)
    take[rng.choice(len(take), k, replace=False)] = True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        root = Path(tmp) / "pack"
        root.mkdir()
        db = sqlite3.connect(root / "identity.sqlite")
        db.execute(
            "CREATE TABLE ids (digest BLOB PRIMARY KEY, split TEXT, rowid_in_split INTEGER, start INTEGER, n INTEGER) WITHOUT ROWID"
        )
        report = {
            "revision": REV,
            "seed": args.seed,
            "cap": args.cap,
            "partial": args.partial_source,
            "input_sha256": {},
            "splits": {},
        }
        for split, fs in files.items():
            dest = root / split
            dest.mkdir()
            n = offset = scanned = dup = invalid = cropped = 0
            with (
                (dest / "aa.bin").open("wb") as aa,
                (dest / "ss.bin").open("wb") as ss,
                (dest / "offsets.bin").open("wb") as offsets,
            ):
                fasta = (
                    (root / "train.fasta").open("wb")
                    if args.screen_fasta and split == "train"
                    else None
                )
                offsets.write((0).to_bytes(8, "little"))
                for f in fs:
                    report["input_sha256"][f.name] = sha256(f)
                    for a, s in paired_rows(f):
                        selected = split != "train" or take[scanned]
                        scanned += 1
                        if not selected:
                            continue
                        if len(a) < 30 or 255 in a or 255 in s:
                            invalid += 1
                            continue
                        digest = hashlib.sha256(a.tobytes()).digest()
                        start = int.from_bytes(digest[:8], "little") % max(1, len(a) - 511)
                        length = min(len(a), 512)
                        inserted = db.execute(
                            "INSERT OR IGNORE INTO ids VALUES(?,?,?,?,?)",
                            (digest, split, n, start, length),
                        ).rowcount
                        if not inserted:
                            dup += 1
                            continue
                        if fasta:
                            fasta.write(
                                f">{n}\n".encode() + a.tobytes().translate(AA_LETTERS) + b"\n"
                            )
                        aa.write(a[start : start + length].tobytes())
                        ss.write(s[start : start + length].tobytes())
                        offset += length
                        offsets.write(offset.to_bytes(8, "little"))
                        cropped += len(a) > length
                        n += 1
                    db.commit()
                if fasta:
                    fasta.close()
                    report["train_fasta_sha256"] = sha256(root / "train.fasta")
            if n == 0:
                raise ValueError(f"empty {split}")
            report["splits"][split] = dict(
                rows=n, tokens=offset, duplicates=dup, invalid=invalid, cropped=cropped
            )
        db.close()
        (root / "manifest.json").write_text(json.dumps(report, sort_keys=True, indent=2))
        root.rename(args.out)
    print(json.dumps(report["splits"]))


if __name__ == "__main__":
    main()
