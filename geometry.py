"""Join Foldcomp C-alpha coordinates to an existing token pack by full-chain identity."""

import argparse
import hashlib
import json
import re
import sqlite3
import struct
import tempfile
from pathlib import Path

import numpy as np

from fetch import sha256

AA_TO_ID = {aa: i for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}

AA3 = dict(
    zip(
        "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
        "ACDEFGHIKLMNPQRSTVWY",
    )
)
CA = re.compile(r"^ATOM  .{6} CA .{1}.*$", re.MULTILINE)


# Foldcomp stores the residue in the upper five bits of each 8-byte backbone record.
# See Foldcomp foldcomp.cpp::read / convertBytesToBackboneChain and utility.h.
FCZ_ALPHABET = "ARNDCQEGHILKMFPSTWYV"
RESIDUE = bytes(AA_TO_ID.get(FCZ_ALPHABET[i >> 3], 255) if i >> 3 < 20 else 255 for i in range(256))


def sequence_key(blob):
    if len(blob) < 76 or blob[:4] != b"FCMP":
        raise ValueError("unrecognized Foldcomp record")
    length = struct.unpack_from("<H", blob, 4)[0]
    anchors = blob[12]
    title_length = struct.unpack_from("<I", blob, 24)[0]
    start = 76 + 40 * anchors + title_length + 13
    end = start + 8 * length
    if anchors < 2 or not length or end > len(blob):
        raise ValueError("invalid indexed Foldcomp backbone")
    return hashlib.sha256(blob[start:end:8].translate(RESIDUE)).digest()


def track(pdb):
    letters, coords, scores = bytearray(), [], []
    prev, chain = None, None
    for m in CA.finditer(pdb):
        r = m.group()
        res = int(r[22:26])
        if (prev is not None and res != prev + 1) or (chain is not None and chain != r[21]):
            return None
        if r[16] not in " A" or r[26] != " " or r[17:20] not in AA3:
            return None
        letters.append(AA_TO_ID[AA3[r[17:20]]])
        coords.append((float(r[30:38]), float(r[38:46]), float(r[46:54])))
        scores.append(float(r[60:66]))
        prev, chain = res, r[21]
    if not letters:
        return None
    return (
        hashlib.sha256(letters).digest(),
        np.array(coords, np.float32),
        np.array(scores),
    )


def centered_coordinates(coords, scores):
    """Keep confident endpoints in the crop's local frame before float16 packing."""
    keep = (scores >= 70) & np.isfinite(coords).all(axis=1)
    if keep.sum() < 2:
        return np.full(coords.shape, np.nan, dtype="<f2")
    xyz = coords - coords[keep].mean(0)
    xyz[~keep] = np.nan
    return xyz.astype("<f2")


def attach(pdb, split, key, match, work):
    item = track(pdb)
    if item is None:
        return "invalid_chain"
    actual, coords, scores = item
    if actual != key:
        raise ValueError("compressed and decoded amino-acid tracks disagree")
    row, start, n = match
    crop = slice(start, start + n)
    xyz = centered_coordinates(coords[crop], scores[crop])
    if not np.isfinite(xyz).any():
        return "low_confidence"
    added = work.execute(
        "INSERT OR IGNORE INTO coord VALUES(?,?,?)",
        (split, row, xyz.tobytes()),
    ).rowcount
    return "matched" if added else "duplicate"


def ingest(db, split, fraction, ids, work):
    import foldcomp

    index_path = Path(str(db) + ".index")
    with index_path.open("rb") as idx, db.open("rb") as src:
        cursor = work.execute("SELECT pos,tally FROM progress WHERE split=?", (split,)).fetchone()
        pos, tally = (cursor[0], json.loads(cursor[1])) if cursor else (0, {})
        idx.seek(pos)
        for i, line in enumerate(idx, 1):
            key, off, size = map(int, line.split())
            why = "subsampled"
            if (
                fraction == 1
                or int.from_bytes(hashlib.blake2b(str(key).encode(), digest_size=8).digest(), "big")
                < fraction * 2**64
            ):
                src.seek(off)
                blob = src.read(size)
                if len(blob) != size or blob[:4] != b"FCMP":
                    raise ValueError(f"{db} is not a flat indexed Foldcomp database at key {key}")
                digest = sequence_key(blob)
                match = ids.execute(
                    "SELECT rowid_in_split,start,n FROM ids WHERE digest=? AND split=?",
                    (digest, split),
                ).fetchone()
                if match is None:
                    why = "outside_cohort"
                else:
                    _, pdb = foldcomp.decompress(blob)
                    why = attach(pdb, split, digest, match, work)
            tally[why] = tally.get(why, 0) + 1
            if i % 10000 == 0:
                save_progress(work, split, idx.tell(), tally)
        save_progress(work, split, idx.tell(), tally)
    return tally


def save_progress(db, split, pos, tally):
    db.execute("INSERT OR REPLACE INTO progress VALUES(?,?,?)", (split, pos, json.dumps(tally)))
    db.commit()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    p.add_argument("out", type=Path)
    for s in ("train", "valid", "test"):
        p.add_argument("--" + s + "-db", type=Path, required=True)
    p.add_argument(
        "--keep-train",
        type=float,
        default=1.0,
        help="fraction of source training structures to try (default: all)",
    )
    a = p.parse_args()
    if not 0 < a.keep_train <= 1 or a.out.exists():
        p.error("choose a new output and 0 < keep-train <= 1")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pack_hash = sha256(a.pack / "manifest.json")
    dbs = {s: getattr(a, s + "_db") for s in ("valid", "test", "train")}
    identity = {
        "pack_sha256": pack_hash,
        "fraction": a.keep_train,
        "min_confident_residues": 2,
        "sources": {},
    }
    for s, f in dbs.items():
        identity["sources"][s] = [
            str(f.resolve()),
            f.stat().st_size,
            f.stat().st_mtime_ns,
            sha256(str(f) + ".index"),
        ]
    work_path = a.out.with_name(a.out.name + ".work.sqlite")
    work = sqlite3.connect(work_path)
    work.executescript("""CREATE TABLE IF NOT EXISTS coord(split TEXT,r INTEGER,xyz BLOB,PRIMARY KEY(split,r)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS progress(split TEXT PRIMARY KEY,pos INTEGER,tally TEXT);
        CREATE TABLE IF NOT EXISTS run(id INTEGER PRIMARY KEY,identity TEXT);""")
    signature = json.dumps(identity, sort_keys=True)
    work.execute("INSERT OR IGNORE INTO run VALUES(1,?)", (signature,))
    if work.execute("SELECT identity FROM run").fetchone()[0] != signature:
        raise ValueError("resume inputs changed; use a different output")
    work.commit()
    ids = sqlite3.connect((a.pack / "identity.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    stats = {
        s: ingest(f, s, a.keep_train if s == "train" else 1, ids, work) for s, f in dbs.items()
    }
    ids.close()
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        dest = Path(tmp) / "geometry"
        dest.mkdir()
        digests, coverage = {}, {}
        for s in dbs:
            if stats[s].get("matched", 0) == 0:
                raise ValueError(f"zero usable matches in {s}: {stats[s]}")
            offs = np.memmap(a.pack / s / "offsets.bin", dtype="<i8", mode="r")
            pointer = np.full(len(offs) - 1, -1, "<i8")
            xyzfile = dest / (s + ".xyz")
            with xyzfile.open("wb") as out:
                for row, blob in work.execute(
                    "SELECT r,xyz FROM coord WHERE split=? ORDER BY r", (s,)
                ):
                    if len(blob) != 6 * (offs[row + 1] - offs[row]):
                        raise ValueError("coordinate length mismatch")
                    pointer[row] = out.tell() // 6
                    out.write(blob)
            ptrfile = dest / (s + ".ptr")
            pointer.tofile(ptrfile)
            digests[s] = [sha256(ptrfile), sha256(xyzfile)]
            matched = int(np.count_nonzero(pointer >= 0))
            coverage[s] = {
                "with_coordinates": matched,
                "packed_proteins": len(pointer),
                "fraction": matched / len(pointer),
            }
        (dest / "manifest.json").write_text(
            json.dumps(
                {**identity, "stats": stats, "coverage": coverage, "sha256": digests},
                sort_keys=True,
                indent=2,
            )
        )
        dest.rename(a.out)
    work.close()
    work_path.unlink()
    print(json.dumps({"stats": stats, "coverage": coverage}))


if __name__ == "__main__":
    main()
