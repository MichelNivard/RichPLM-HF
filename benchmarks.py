"""Fetch pinned external benchmarks on CPU, export evaluation tables and holdout FASTA."""

import argparse
import csv
import hashlib
import io
import json
import math
import pickle
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from fetch import sha256

AA = "ACDEFGHIKLMNPQRSTVWY"
Z = "https://zenodo.org/records/15293562/files/"
C = "https://raw.githubusercontent.com/tttianhao/CLEAN/f2bf2a4f497fa2cc87dac2a1bb314fee587c0a15/app/data/"
D = "https://services.healthtech.dtu.dk/services/DeepLoc-2.0/data/"
SOURCES = {
    "subs.csv": (
        Z + "DMS_substitutions.csv",
        "a8f498011532a74aa9fe556a50555a75e928c5837d19c06a87592ae04049b308",
    ),
    "subs.zip": (
        Z + "DMS_ProteinGym_substitutions.zip",
        "3a83766254ac9ac9984ec25cb73c6e010ea4418f5e35f143933e6b6e6473b921",
    ),
    "ec_train.tsv": (
        C + "split100.csv",
        "daa045ea3ccf332b95ce1074cfacc0734481d4191ff1b496b61809cc1fd17ed0",
    ),
    "ec_test.tsv": (
        C + "new.csv",
        "33e1ff5356c206b99449b3b2a3903bff41b1f30317be057f66f821d32534e259",
    ),
    "deeploc_train.csv": (
        D + "Swissprot_Train_Validation_dataset.csv",
        "29a07b293fed2994a966b70bdcd6bacc59915b8b01fa200cb2b07d8db18384a2",
    ),
    "hpa.csv": (
        D + "hpa_testset.csv",
        "557553bcd35e3dcb59bbfe90e1fd63341549f0a693c0e725d6c2c8387a463b37",
    ),
    "tape.tar.gz": (
        "https://s3.amazonaws.com/songlabdata/proteindata/data_pytorch/remote_homology.tar.gz",
        "a6c04fc880fc9f52fbc947470942794607167341a60c14b912ae52552f825343",
    ),
}
# The eight common HPA labels are the evaluable classes for this independent test.
LOC = [
    "Cell membrane",
    "Cytoplasm",
    "Endoplasmic reticulum",
    "Golgi apparatus",
    "Lysosome/Vacuole",
    "Mitochondrion",
    "Nucleus",
    "Peroxisome",
]
BENIGN_MICROBES = {
    "Aquifex aeolicus",
    "Bacillus subtilis",
    "Chlorobaculum tepidum",
    "Geobacillus stearothermophilus",
    "Picosynechococcus",
    "Saccharolobus solfataricus",
    "Streptomyces sp",
    "Thermus thermophilus",
}


def records_for(task, rows):
    examples = [r for r in rows if r["task"] == task]
    tests = {r["sequence"] for r in examples if r["split"].startswith("test")}
    return [r for r in examples if r["split"] != "train" or r["sequence"] not in tests]


def similarity(catalog, rows, out, threads):
    """CPU sequence baseline and closest-reference alignment identity for each query."""
    from fetch import sha256

    if out.exists():
        raise ValueError("choose a new sequence baseline output")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as t:
        temp = Path(t)
        for split in ("train", "test"):
            with (temp / split).open("w") as f:
                for r in rows:
                    if r["split"] == split:
                        f.write(f">{r['id']}\n{r['sequence']}\n")
        subprocess.run(
            [
                "mmseqs",
                "easy-search",
                str(temp / "test"),
                str(temp / "train"),
                str(temp / "hits"),
                str(temp / "work"),
                "--threads",
                str(threads),
                "-s",
                "7.5",
                "--alignment-mode",
                "3",
                "-c",
                "0.5",
                "--cov-mode",
                "0",
                "--format-output",
                "query,target,pident,bits",
            ],
            check=True,
        )
        best = {}
        with (temp / "hits").open() as f:
            for query, hit, identity, bits in csv.reader(f, delimiter="\t"):
                if query not in best or float(bits) > best[query][2]:
                    best[query] = [hit, float(identity), float(bits)]
        result = temp / "baseline.json"
        result.write_text(json.dumps(dict(catalog=sha256(catalog / "manifest.json"), hits=best)))
        result.rename(out)


def fetch(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in SOURCES.items():
        dest = cache / name
        if not dest.exists():
            part = cache / (name + ".part")
            subprocess.run(
                ["curl", "-fLsS", "--retry", "3", "-C", "-", "-o", str(part), url], check=True
            )
            if sha256(part) != digest:
                raise ValueError(f"source digest mismatch: {part}")
            part.replace(dest)
        elif sha256(dest) != digest:
            raise ValueError(f"source digest mismatch: {dest}")


def dms(cache, root, add):
    rx = re.compile(f"([{AA}])([0-9]+)([{AA}])")
    counts = Counter()
    with (
        zipfile.ZipFile(cache / "subs.zip") as z,
        (cache / "subs.csv").open() as meta,
        (root / "variants.tsv").open("w") as variants,
        (root / "assays.tsv").open("w") as audit,
    ):
        w = csv.writer(variants, delimiter="\t")
        w.writerow(["assay", "position", "alternate", "score"])
        a = csv.writer(audit, delimiter="\t")
        a.writerow(
            [
                "assay",
                "protein",
                "category",
                "length",
                "context",
                "first",
                "last",
                "singles",
                "in_panel",
            ]
        )
        for row in csv.DictReader(meta):
            assay, seq, protein = row["DMS_id"], row["target_seq"], row["UniProt_ID"]
            panel = (
                row["taxon"] in ("Human", "Eukaryote") or row["source_organism"] in BENIGN_MICROBES
            ) and protein not in {"ACE2_HUMAN", "CCR5_HUMAN", "RAF1_HUMAN", "SCN5A_HUMAN"}
            lower, upper, n = len(seq) + 1, 0, 0
            with z.open("DMS_ProteinGym_substitutions/" + row["DMS_filename"]) as member:
                for v in csv.DictReader(io.TextIOWrapper(member)):
                    m = rx.fullmatch(v["mutant"])
                    if not m:
                        continue
                    wt, idx, alt = m.groups()
                    i = int(idx)
                    score = float(v["DMS_score"])
                    if not (
                        1 <= i <= len(seq)
                        and wt == seq[i - 1]
                        and wt != alt
                        and math.isfinite(score)
                    ):
                        continue
                    n += 1
                    lower = min(lower, i)
                    upper = max(upper, i)
                    if panel:
                        w.writerow((assay, i, alt, score))
            if n != int(row["DMS_number_single_mutants"]):
                raise ValueError(f"single mutant count mismatch: {assay}")
            context = (
                "full"
                if len(seq) <= 512
                else ("one_window" if upper - lower < 512 else "multi_window")
            )
            a.writerow(
                (
                    assay,
                    protein,
                    row["coarse_selection_type"],
                    len(seq),
                    context,
                    lower,
                    upper,
                    n,
                    int(panel),
                )
            )
            counts[("panel" if panel else "outside_panel") + "_" + context] += 1
            if panel:
                add("dms", "test", assay, seq, row["coarse_selection_type"], protein)
    return dict(counts)


def tape(cache, tmp, add):
    import lmdb

    for_split = ("train", "test_family_holdout", "test_superfamily_holdout", "test_fold_holdout")
    with tarfile.open(cache / "tape.tar.gz", "r|gz") as archive:
        seen = set()
        for member in archive:
            for split in for_split:
                if member.name != f"remote_homology/remote_homology_{split}.lmdb/data.mdb":
                    continue
                dest = tmp / "tape.mdb"
                with archive.extractfile(member) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
                with (
                    lmdb.open(str(dest), subdir=False, readonly=True, lock=False) as db,
                    db.begin() as txn,
                ):
                    # Only the checksum-verified publisher archive reaches this reader.
                    for i in range(pickle.loads(txn.get(b"num_examples"))):
                        row = pickle.loads(txn.get(str(i).encode()), encoding="latin1")
                        ident = row["id"]
                        add(
                            "tape",
                            split,
                            ident.decode() if isinstance(ident, bytes) else ident,
                            row["primary"],
                            str(row["fold_label"]),
                            "",
                        )
                seen.add(split)
                dest.unlink()
        if seen != set(for_split):
            raise ValueError("incomplete TAPE archive")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a new catalog directory")
    fetch(a.cache)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as temp:
        tmp = Path(temp)
        root = tmp / "catalog"
        root.mkdir()
        held = set()
        counts = Counter()
        with (root / "proteins.tsv").open("w") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(("task", "split", "id", "sequence", "label", "group"))

            def add(task, split, ident, seq, label, group):
                seq = seq.upper()
                if not seq or set(seq) - set(AA):
                    counts[f"{task}/{split}/noncanonical"] += 1
                    return
                w.writerow((task, split, ident, seq, label, group))
                counts[f"{task}/{split}/accepted"] += 1
                if split.startswith("test"):
                    held.add(seq)

            dcounts = dms(a.cache, root, add)
            for split in ("train", "test"):
                with (a.cache / f"ec_{split}.tsv").open() as rows:
                    for r in csv.DictReader(rows, delimiter="\t"):
                        add("ec", split, r["Entry"], r["Sequence"], r["EC number"], "")
            for split, file, key, seq in (
                ("train", "deeploc_train.csv", "ACC", "Sequence"),
                ("test", "hpa.csv", "sid", "fasta"),
            ):
                with (a.cache / file).open() as rows:
                    for r in csv.DictReader(rows):
                        add(
                            "loc",
                            split,
                            r[key],
                            r[seq],
                            ";".join(k for k in LOC if float(r[k]) == 1),
                            r.get("Partition", ""),
                        )
            tape(a.cache, tmp, add)
        with (root / "holdout.fasta").open("w") as f:
            for seq in sorted(held):
                f.write(f">{hashlib.sha256(seq.encode()).hexdigest()}\n{seq}\n")
        report = dict(
            counts=dict(counts),
            proteingym=dcounts,
            sources=SOURCES,
            files={p.name: sha256(p) for p in root.iterdir()},
        )
        (root / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True))
        root.rename(a.out)
        print(json.dumps(report["counts"]))
        print(json.dumps(dcounts))


if __name__ == "__main__":
    main()
