"""Pack the verified UniRef90 release in shard order. Repeat the command to resume."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from fetch import download_verified, sha256
from protocol import CONTEXTS, CS219_STATES, FOLDCOMP_WIDTHS

DATASET = "MichelNivard/RichPLM-UniRef90-2025-03"
REVISION = "a33918e2c5dee56f0197655cd7b7d732b14fff78"
BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
SHARDS, ROWS = 1262, 138_315_685
GROUPS = tuple(FOLDCOMP_WIDTHS)
# Keep original integer precision. The last byte gives the number of real
# sidechain slots. 65535 is outside every backbone and bond code alphabet.
CODES = np.dtype([(GROUPS[0], "<u2", 3), (GROUPS[1], "<u2", 3), (GROUPS[2], "u1", 11), ("n", "u1")])
MISSING = 65535
SCALES = {GROUPS[0]: slice(0, 3), GROUPS[1]: slice(3, 6), GROUPS[2]: slice(6, 7)}


def read_angles(codes, scale, name):
    """Expand only requested heads to degrees, preserving nulls and zero codes."""
    values = codes[name].astype(np.float32)
    if name == GROUPS[2]:
        values[np.arange(11) >= codes["n"][..., None]] = np.nan
    else:
        values[values == MISSING] = np.nan
    selected = scale[:, :, SCALES[name]]
    return selected[:, None, 0] + values * selected[:, None, 1]


def angle_arrays(batch, offsets, sequence):
    from uniref import SLOT_COUNTS

    codes = np.zeros(offsets[-1], dtype=CODES)
    scale = np.empty((len(batch), 2, 7), dtype="<f4")
    for name in GROUPS:
        group = batch.column(name)
        raw = group.field("codes")
        if (group.null_count or raw.null_count or raw.values.null_count
                or not np.array_equal(raw.offsets.to_numpy(), offsets)):
            raise ValueError(f"{name} alignment")
        data = raw.values.values.to_numpy(zero_copy_only=False)
        if name == GROUPS[2]:
            counts = np.diff(raw.values.offsets.to_numpy())
            if not np.array_equal(counts, SLOT_COUNTS[sequence]) or data.dtype != np.uint8:
                raise ValueError("invalid native sidechain slots")
            codes["n"] = counts
            codes[name][np.arange(11) < counts[:, None]] = data
        else:
            values = data.reshape(-1, 3)
            maximum = [4095, 4095, 2047] if name == GROUPS[0] else 255
            if (values < 0).any() or (values > maximum).any():
                raise ValueError(f"{name} code range")
            codes[name] = np.where(np.isnan(values), MISSING, values)
        for i, key in enumerate(("minimum", "step")):
            param = group.field(key)
            if name != GROUPS[2]:
                param = param.flatten()
            scale[:, i, SCALES[name]] = param.to_numpy().reshape(len(batch), -1)
    if not np.isfinite(scale).all() or (scale[:, 1] < 0).any():
        raise ValueError("invalid Foldcomp scale")
    return codes, scale


def pack_batch(batch, split, files, state, held):
    from uniref import AA_IDS

    get = batch.column
    lengths = get("length").to_numpy().astype(np.int64)
    offsets = get("three_di").offsets.to_numpy()
    if (lengths <= 0).any() or not np.array_equal(np.diff(offsets), lengths):
        raise ValueError("invalid 3Di lengths")
    seqs = get("sequence").to_pylist()
    hashes = get("sequence_sha256").to_pylist()
    for seq, digest, length in zip(seqs, hashes, lengths):
        if len(seq) != length or hashlib.sha256(seq.encode("ascii")).hexdigest() != digest:
            raise ValueError("sequence length or digest mismatch")
        if digest in held:
            raise ValueError("repeated validation sequence")
        if split == "valid":
            held.add(digest)

    raw = "".join(seqs).encode("ascii")
    aa = np.frombuffer(raw.translate(AA_IDS), np.uint8)
    if (aa >= 20).any():
        raise ValueError("unsupported amino acid")
    codes, scale = angle_arrays(batch, offsets, np.frombuffer(raw, np.uint8))
    # One deterministic contiguous crop, shared across every target and arm.
    width = np.minimum(lengths, state["config"]["context"])
    start = np.array([int(h[:16], 16) for h in hashes], dtype=np.uint64)
    start = (start % (lengths - width + 1).astype(np.uint64)).astype(np.int64)
    end = width.cumsum()
    first = end - width
    which = np.repeat(np.arange(len(width)), width)
    idx = np.arange(end[-1]) + (offsets[:-1] + start - first)[which]

    def track(name):
        col = get(name)
        if col.null_count or col.values.null_count or not np.array_equal(col.offsets.to_numpy(), offsets):
            raise ValueError(f"{name} alignment")
        return col.flatten()

    ss = track("three_di").to_numpy()
    cs = track("cs219").to_numpy()
    has = get("has_cs219").to_numpy(zero_copy_only=False)
    if (ss.dtype != np.uint8 or cs.dtype != np.uint8 or ss.max() > 20 or cs.max() > CS219_STATES
            or np.any(np.minimum.reduceat(cs, offsets[:-1])[~has] < CS219_STATES)):
        raise ValueError("unexpected 3Di or CS219 labels")
    xyz = track("ca_xyz").flatten().to_numpy().reshape(-1, 3)[idx]
    scores = track("plddt").to_numpy()[idx]
    if not np.isfinite(xyz).all() or not ((scores >= 0) & (scores <= 100)).all():
        raise ValueError("invalid coordinates or confidence")
    confident = scores >= 70
    count = np.add.reduceat(confident, first)
    total = np.add.reduceat(np.where(confident[:, None], xyz, 0), first, axis=0, dtype=np.float64)
    xyz -= (total / np.maximum(count, 1)[:, None])[which]
    xyz[~confident | (count[which] < 2)] = np.nan

    stats = state["splits"][split]
    codes = codes[idx]
    for name, array in (
        ("aa", aa[idx]), ("ss", ss[idx]), ("cs219", cs[idx]), ("codes", codes), ("scales", scale),
        ("offsets", (end + stats["tokens"]).astype("<i8")),
        ("ptr", np.where(count >= 2, first + stats["tokens"], -1).astype("<i8")),
        ("xyz", xyz.astype("<f2")),
    ):
        files[name].write(array.tobytes())
    if split == "train":
        bonds = codes["bond_angle"].astype(np.float64)
        mask = bonds != MISSING
        values = scale[which, 0, 3:6] + bonds * scale[which, 1, 3:6]
        values[~mask] = 0
        acc = np.array([mask.sum(0), values.sum(0), (values * values).sum(0)])
        state["moments"] = (np.array(state["moments"]) + acc).tolist()
    stats["proteins"] += len(width)
    stats["rows"] = stats["proteins"]
    stats["tokens"] += int(end[-1])
    stats["cropped"] += int((lengths > width).sum())
    stats["cs219_labels"] += int((cs[idx] < CS219_STATES).sum())


def tracks(root, split, stats, stack):
    """Roll back an interrupted append to the last complete shard."""
    folder = root / split
    folder.mkdir(exist_ok=True)
    n, t = stats["proteins"], stats["tokens"]
    sizes = dict(aa=t, ss=t, cs219=t, codes=t*CODES.itemsize, scales=56*n,
                 offsets=(n+1)*8, ptr=n*8, xyz=t*6)
    for name, size in sizes.items():
        path = (root / "geometry" / f"{split}.{name}" if name in ("ptr", "xyz")
                else folder / f"{name}.bin")
        handle = stack.enter_context(path.open("a+b"))
        if name == "offsets" and n == 0 and handle.tell() == 0:
            handle.write(bytes(8))
        if handle.tell() < size:
            raise ValueError(f"incomplete track {path}")
        handle.truncate(size)
        handle.seek(0, 2)
        yield name, handle


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False))
    tmp.replace(path)


def remote_shard(root, i):
    receipt = json.loads(subprocess.check_output(
        ["curl", "-fsSL", "--retry", "5", f"{BASE}/build/receipts/{i:04d}.json"]))
    if receipt["part"] != i or not receipt["validated"]:
        raise ValueError("invalid shard receipt")
    name = f"shard-{i:04d}.parquet"
    path = root / name
    download_verified(f"{BASE}/data/{name}", path, receipt["bytes"], receipt["sha256"])
    return path, receipt["sha256"], receipt["rows"]


def build(root, context=512, source=None, limit=None, valid=5000):
    import pyarrow.parquet as pq

    root = Path(root)
    if context not in CONTEXTS or valid < 1 or (limit is not None and limit <= valid):
        raise ValueError("choose a supported context and reserve at least one train and validation row")
    local = sorted(Path(source).glob("*.parquet")) if source is not None else None
    if local is not None and not local:
        raise ValueError("no local Parquet shards")
    if local is None and limit is not None and limit > ROWS:
        raise ValueError("limit exceeds release")
    config = dict(version=1, revision=REVISION if local is None else "local",
                  context=context, limit=limit, valid=valid)
    root.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        lock = stack.enter_context((root / ".lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = root / "progress.json"
        if progress.exists():
            state = json.loads(progress.read_text())
            if config != state["config"]:
                raise ValueError("changed pack settings, use a fresh directory")
        else:
            if any(p.name != ".lock" for p in root.iterdir()):
                raise ValueError("use a new or resumable pack directory")
            state = dict(config=config, inputs=[], held=[], moments=np.zeros((3, 3)).tolist(),
                         splits={s: dict(proteins=0, rows=0, tokens=0, cropped=0, cs219_labels=0)
                                 for s in ("train", "valid")})
            atomic(progress, state)
        inputs = state["inputs"]
        if local is not None:
            for i, item in enumerate(inputs):
                if i >= len(local) or item != [local[i].name, sha256(local[i])]:
                    raise ValueError("local shard changed since previous run")
        if (root / "manifest.json").exists() and (root / "geometry/manifest.json").exists():
            if local is not None and limit is None and len(local) != len(inputs):
                raise ValueError("changed local shard inventory")
            return json.loads((root / "manifest.json").read_text())

        (root / "geometry").mkdir(exist_ok=True)
        handles = {s: dict(tracks(root, s, stats, stack)) for s, stats in state["splits"].items()}
        held = set(state["held"])
        seen = sum(s["proteins"] for s in state["splits"].values())
        target = limit if limit is not None else (ROWS if local is None else None)
        columns = ["length", "sequence", "sequence_sha256", "three_di", "cs219",
                   "has_cs219", "ca_xyz", "plddt", *GROUPS]
        for i in range(len(inputs), SHARDS if local is None else len(local)):
            if seen == target:
                break
            if local is None:
                path, digest, expected = remote_shard(root, i)
            else:
                path, digest, expected = local[i], sha256(local[i]), None
            parquet = pq.ParquetFile(path)
            if expected is not None and parquet.metadata.num_rows != expected:
                raise ValueError("row count differs from receipt")
            for batch in parquet.iter_batches(columns=columns, batch_size=1024):
                if seen == target:
                    break
                remaining = len(batch) if target is None else min(len(batch), target - seen)
                offset = 0
                while offset < remaining:
                    split = "valid" if seen < valid else "train"
                    size = min(remaining - offset, valid - seen) if seen < valid else remaining - offset
                    # Nested Arrow slices can retain buffers and offsets from the parent.
                    part = batch if size == len(batch) else batch.take(np.arange(offset, offset + size))
                    pack_batch(part, split, handles[split], state, held)
                    offset += size
                    seen += size
            parquet.close()
            for group in handles.values():
                for handle in group.values():
                    handle.flush()
            inputs.append([path.name, digest])
            state["held"] = sorted(held)
            atomic(progress, state)
            if local is None:
                path.unlink()
            print(f"Committed {path.name}, {seen:,} proteins including validation", flush=True)

        if (target is not None and seen != target) or seen <= valid:
            raise ValueError("insufficient input proteins")
        if local is None and limit is None and len(inputs) != SHARDS:
            raise ValueError("incomplete release")
        count, total, squares = np.array(state["moments"])
        if (count < 1).any():
            raise ValueError("no training labels in a bond channel")
        mean = total / count
        var = squares / count - mean**2
        if not (var > 0).all():
            raise ValueError("constant training bond angle channel")
        report = dict(dataset=DATASET if local is None else "local-uniref90",
                      revision=REVISION if local is None else hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
                      selection=dict(kind="uniref90", limit=limit, valid=valid), max_length=context,
                      input_sha256=dict(inputs), cs219_states=CS219_STATES, splits=state["splits"],
                      split_rule="first validation rows in shard order, all remaining rows train",
                      foldcomp=dict(groups=list(GROUPS), encoding="native-v1", units="degrees",
                                    bond_mean=mean.tolist(), bond_std=np.sqrt(var).tolist()))
        atomic(root / "manifest.json", report)
        atomic(root / "geometry/manifest.json", dict(pack_sha256=sha256(root / "manifest.json")))
        return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, metavar="OUT")
    p.add_argument("--context", type=int, choices=CONTEXTS, default=512)
    p.add_argument("--source", type=Path, help="local Parquet directory instead of the verified Hub release")
    p.add_argument("--limit", type=int, help="source row limit including validation")
    p.add_argument("--valid", type=int, default=5000, help="number of leading rows reserved for validation")
    print(json.dumps(build(**vars(p.parse_args()))["splits"]))
