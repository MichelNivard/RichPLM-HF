"""Screen full-length candidate proteins against all external test constructs on CPU."""

import argparse
import hashlib
import json
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from fetch import sha256

AA = "ACDEFGHIKLMNPQRSTVWY"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pool", "catalog", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    if a.threads < 1 or a.out.exists():
        p.error("use positive threads and a new output directory")
    manifest = json.loads((a.pool / "manifest.json").read_text())
    fasta = a.pool / "train.fasta"
    targets = a.catalog / "holdout.fasta"
    if sha256(fasta) != manifest.get("train_fasta_sha256"):
        raise ValueError("candidate FASTA and pack differ")
    if (
        sha256(targets)
        != json.loads((a.catalog / "manifest.json").read_text())["files"]["holdout.fasta"]
    ):
        raise ValueError("holdout FASTA changed")
    size = manifest["splits"]["train"]["rows"]
    blocked = np.zeros(size, dtype=bool)
    db = sqlite3.connect((a.pool / "identity.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    alphabet = bytes.maketrans(AA.encode(), bytes(range(20)))
    with targets.open("rb") as f:
        for line in f:
            if line.startswith(b">"):
                continue
            digest = hashlib.sha256(line.strip().translate(alphabet)).digest()
            row = db.execute(
                "SELECT rowid_in_split FROM ids WHERE split='train' AND digest=?", (digest,)
            ).fetchone()
            if row:
                blocked[row[0]] = True
    db.close()
    exact = int(blocked.sum())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as temp:
        tmp = Path(temp)
        root = tmp / "result"
        root.mkdir()
        # Query in the large-pool -> small-holdout direction. Each candidate needs only one hit.
        args = [
            "mmseqs",
            "easy-search",
            str(fasta.resolve()),
            str(targets.resolve()),
            str(tmp / "hits"),
            str(tmp / "work"),
            "--min-seq-id",
            "0.3",
            "-c",
            "0.8",
            "--cov-mode",
            "0",
            "--alignment-mode",
            "3",
            "-s",
            "7.5",
            "--max-accept",
            "1",
            "--format-output",
            "query",
            "--threads",
            str(a.threads),
        ]
        subprocess.run(args, check=True)
        with (tmp / "hits").open() as hits:
            for line in hits:
                idx = int(line.strip())
                if not 0 <= idx < size:
                    raise ValueError("unknown candidate index")
                blocked[idx] = True
        np.save(root / "blocked.npy", np.flatnonzero(blocked).astype(np.int32))
        report = dict(
            pool=sha256(a.pool / "manifest.json"),
            catalog=sha256(a.catalog / "manifest.json"),
            exact=exact,
            exact_or_homolog=int(blocked.sum()),
            candidates=size,
            identity=0.3,
            bidirectional_coverage=0.8,
            mmseqs=subprocess.check_output(["mmseqs", "version"], text=True).strip(),
            blocked_sha256=sha256(root / "blocked.npy"),
        )
        (root / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True))
        root.rename(a.out)
        print(json.dumps(report))


if __name__ == "__main__":
    main()
