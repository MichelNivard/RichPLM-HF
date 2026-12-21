"""Pack a Foldcomp-enriched Parquet file or shard directory for train.py."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pyarrow.parquet as pq

from cohort import index_coordinates
from fetch import sha256
from protocol import FOLDCOMP_WIDTHS, foldcomp_heads
from uniref import SPLITS, build_pool


def bond_statistics(path):
    """Fit channel-wise population moments on observed, cropped training labels only."""
    data = np.memmap(path, mode="r", dtype="<f4").reshape(-1, 3)
    count = np.zeros(3, dtype=np.int64)
    total = np.zeros(3, dtype=np.float64)
    squares = np.zeros(3, dtype=np.float64)
    for start in range(0, len(data), 262144):
        x = data[start : start + 262144].astype(np.float64)
        count += np.isfinite(x).sum(axis=0)
        total += np.nansum(x, axis=0)
        squares += np.nansum(x * x, axis=0)
    if not count.all():
        raise ValueError("missing training labels in a bond angle channel")
    mean = total / count
    variance = squares / count - mean**2
    if not np.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("invalid or constant training labels in a bond angle channel")
    return mean.tolist(), np.sqrt(variance).tolist()


def build_pack(source, out, groups=tuple(FOLDCOMP_WIDTHS), context=512):
    """Build a standalone pack. The larger screened-cohort workflow is unchanged."""
    source, out = Path(source), Path(out)
    if context != 512:
        raise ValueError("RichPLM-HF expects a 512-residue context")
    groups = foldcomp_heads(groups)
    if not groups or out.exists():
        raise ValueError("select at least one Foldcomp column and a new output directory")
    files = sorted(source.glob("*.parquet")) if source.is_dir() else [source]
    if not files:
        raise ValueError("expected Parquet shards")
    shards = []
    for path in files:
        parquet = pq.ParquetFile(path)
        missing = set(groups).difference(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"{path} lacks Foldcomp columns {sorted(missing)}")
        shards.append(dict(name=path.name, rows=parquet.metadata.num_rows, sha256=sha256(path)))
    revision = hashlib.sha256(json.dumps(shards, sort_keys=True).encode()).hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "pack"
        root.mkdir()
        report = build_pool(
            files[0].parent, root, revision, shards, foldcomp_groups=groups
        )
        info = dict(groups=list(groups), units="degrees", sha256={})
        for split in SPLITS:
            info["sha256"][split] = {
                name: sha256(root / split / f"{name}.f32") for name in groups
            }
        if "bond_angle" in groups:
            info["bond_mean"], info["bond_std"] = bond_statistics(root / "train/bond_angle.f32")
        report["foldcomp"] = info
        (root / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True))
        # Bind the geometry to the final manifest, including the angle statistics.
        index_coordinates(root)
        root.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--foldcomp-heads", nargs="+", choices=tuple(FOLDCOMP_WIDTHS),
        default=tuple(FOLDCOMP_WIDTHS), help="columns to pack (default: all three)",
    )
    args = parser.parse_args()
    report = build_pack(args.source, args.out, args.foldcomp_heads)
    print(json.dumps(report["splits"]))


if __name__ == "__main__":
    main()
