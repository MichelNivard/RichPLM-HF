"""Build the frozen four-panel training exclusion catalog with Python 3.12, curl, numpy and lmdb.

Usage: python hf_holdout.py CACHE NEW_CATALOG
Only the ProteinGym reference table, never the variant scores, determines excluded chains.
Use the original benchmarks.py for evaluation tables and variant-level consistency checks.
"""
import argparse
import collections
import csv
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import benchmarks as b
from fetch import sha256

EXPECTED_FASTA = "2644c26acfb6331372629c93fcb239ec76300bc54776dacbf36a427ef4b6ac02"
DMS_REFERENCE = (
    "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/"
    "reference_files/DMS_substitutions.csv"
)


def fetch_checked(cache):
    cache.mkdir(parents=True, exist_ok=True)
    sources = {k: v for k, v in b.SOURCES.items() if k != "subs.zip"}
    # ProteinGym's own copy is byte-identical to the Zenodo reference table.
    sources["subs.csv"] = DMS_REFERENCE, b.SOURCES["subs.csv"][1]
    for name, (url, digest) in sources.items():
        path = cache / name
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                part = Path(tmp) / name
                subprocess.run(
                    ["curl", "-fsSL", "--retry", "5", "-o", str(part), url], check=True
                )
                if sha256(part) != digest:
                    raise ValueError(f"Digest mismatch for {name}")
                part.replace(path)
        elif sha256(path) != digest:
            raise ValueError(f"Digest mismatch for cached {name}")
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("catalog", type=Path)
    args = parser.parse_args()
    cache, dest = args.cache, args.catalog
    if dest.exists():
        parser.error("Choose a new catalog directory")
    sources = fetch_checked(cache)
    held = set()
    counts = collections.Counter()

    def add(task, split, ident, seq, *args):
        if not split.startswith("test"):
            return
        seq = seq.upper()
        if not seq or set(seq) - set(b.AA):
            counts[f"{task}/{split}/noncanonical"] += 1
            return
        counts[f"{task}/{split}/accepted"] += 1
        held.add(seq)

    # Same inclusion rule and same target_seq field as benchmarks.dms.
    with (cache / "subs.csv").open() as f:
        for row in csv.DictReader(f):
            eligible = (
                row["taxon"] in ("Human", "Eukaryote")
                or row["source_organism"] in b.BENIGN_MICROBES
            ) and row["UniProt_ID"] not in {"ACE2_HUMAN", "CCR5_HUMAN", "RAF1_HUMAN", "SCN5A_HUMAN"}
            if eligible:
                add("dms", "test", row["DMS_id"], row["target_seq"])
    with (cache / "ec_test.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            add("ec", "test", row["Entry"], row["Sequence"])
    with (cache / "hpa.csv").open() as f:
        for row in csv.DictReader(f):
            add("loc", "test", row["sid"], row["fasta"])
    with tempfile.TemporaryDirectory() as temp:
        b.tape(cache, Path(temp), add)

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        root = Path(temp) / "catalog"
        root.mkdir()
        with (root / "holdout.fasta").open("w") as f:
            for seq in sorted(held):
                f.write(f">{hashlib.sha256(seq.encode()).hexdigest()}\n{seq}\n")
        digest = sha256(root / "holdout.fasta")
        if digest != EXPECTED_FASTA:
            raise ValueError(f"Unexpected exclusion catalog {digest} with {len(held)} chains")
        report = dict(
            purpose="Training exclusions only. Scoring tables require the full benchmarks.py catalog.",
            counts=dict(counts),
            sources=sources,
            files={"holdout.fasta": digest},
            unique_chains=len(held),
            benchmarks_sha256=sha256(b.__file__),
        )
        (root / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True))
        root.rename(dest)
    print(counts, len(held), report["files"])


if __name__ == "__main__":
    main()
