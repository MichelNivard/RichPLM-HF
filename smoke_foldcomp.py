"""Run all eight joint-loss configurations offline on the 335-protein Foldcomp pilot."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pyarrow.parquet as pq
import torch

from batches import Corpus
from model import Preset, ProteinTransformer
from objectives import step_loss
from pack import AA
from protocol import FOLDCOMP_WIDTHS

GROUPS = tuple(FOLDCOMP_WIDTHS)
BASE = ("mlm", "3di", "cs219", "distance_global", "distance_long")


def reference(source):
    """Independently decode every raw label and reproduce the default 512-residue crops."""
    expected = {}
    for row in pq.read_table(source, columns=["sequence", *GROUPS]).to_pylist():
        aa = bytes(AA.index(a) for a in row["sequence"])
        seed = int.from_bytes(hashlib.sha256(aa).digest()[:8], "little")
        start = seed % max(1, len(aa) - 511)
        crop = slice(start, start + 512)
        labels = {}
        for name, width in FOLDCOMP_WIDTHS.items():
            track = row[name]
            codes = np.full((len(aa[crop]), width), np.nan, np.float32)
            for i, values in enumerate(track["codes"][crop]):
                codes[i, :len(values)] = values
            labels[name] = (
                codes * np.asarray(track["step"], np.float32)
                + np.asarray(track["minimum"], np.float32)
            )
        expected[aa[crop]] = labels
    assert len(expected) == 335 and sum(map(len, expected)) == 59_114
    return expected


def check_targets(source, splits, stats):
    expected = reference(source)
    bonds = []
    for split, data in splits.items():
        for rows in data.batches(7, 0, 2048):
            batch = data.get(rows, True, True, "cpu", want_cs219=True, want_foldcomp=GROUPS)
            aa, valid = batch[:2]
            for i in range(len(rows)):
                # pop checks that each protein appears exactly once across all splits.
                key = aa[i, valid[i]].numpy().astype("u1").tobytes()
                labels = expected.pop(key)
                for name, degrees in labels.items():
                    actual = batch[6][name][i]
                    np.testing.assert_allclose(actual[valid[i]].numpy(), degrees, equal_nan=True)
                    assert actual[~valid[i]].isnan().all()
                if split == "train":
                    bonds.append(labels["bond_angle"])
    assert not expected
    train = np.concatenate(bonds).astype(np.float64)
    np.testing.assert_allclose(stats["bond_mean"], np.nanmean(train, 0), rtol=1e-6)
    np.testing.assert_allclose(stats["bond_std"], np.nanstd(train, 0), rtol=1e-6)


def tiny_model(names, stats):
    torch.manual_seed(7)
    return ProteinTransformer(
        Preset(32, 2, 4, 128, 8),
        foldcomp_heads=names,
        bond_mean=stats["bond_mean"],
        bond_std=stats["bond_std"],
    )


def exercise(names, splits, stats):
    model = tiny_model(names, stats)
    assert tuple(model.foldcomp_heads) == names
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    terms = BASE + names
    counts = dict.fromkeys(names, 0)
    steps = 0
    for split, data in splits.items():
        data.foldcomp_tracks.clear()
        training = split == "train"
        model.train(training)
        seen = []
        for rows in data.batches(7, 0, 2048):
            seen.extend(rows)
            batch = data.get(rows, True, True, "cpu", want_cs219=True, want_foldcomp=names)
            assert len(batch) == (7 if names else 5)
            if names:
                assert tuple(batch[6]) == names
            optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                loss, parts = step_loss(model, batch, "joint", 7, steps, 256)
            assert torch.isfinite(loss) and loss.requires_grad == training
            assert set(parts).intersection(GROUPS) == set(names)
            torch.testing.assert_close(loss, sum(parts[k] for k in terms) / len(terms))
            for name in names:
                n = int(batch[6][name].isfinite().sum())
                assert parts[name + "_labels"].item() == n
                counts[name] += n
            if training:
                loss.backward()
                for head in model.foldcomp_heads.values():
                    assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                steps += 1
            else:
                assert all(p.grad is None for p in model.parameters())
        assert sorted(seen) == list(range(len(data.length)))
        assert set(data.foldcomp_tracks) == set(names)
    print(json.dumps(dict(heads=names, steps=steps, labels=counts)), flush=True)


def check_learning(data, stats):
    """Can each head fit one fixed training batch? This does not measure generalization."""
    model = tiny_model(GROUPS, stats)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    rows = np.argsort(np.abs(data.length - 100))[:8]
    batch = data.get(rows, True, True, "cpu", want_cs219=True, want_foldcomp=GROUPS)

    @torch.no_grad()
    def measure():
        model.eval()
        _, parts = step_loss(model, batch, "joint", 7, 0, 256)
        return {k: float(parts[k]) for k in GROUPS}

    before = measure()
    model.train()
    for _ in range(100):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = step_loss(model, batch, "joint", 7, 0, 256)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    after = measure()
    print(json.dumps(dict(fixed_batch_before=before, fixed_batch_after=after)))
    assert all(after[k] < before[k] for k in GROUPS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    with tempfile.TemporaryDirectory() as tmp:
        pack = Path(tmp) / "pack"
        script = Path(__file__).with_name("foldcomp_pack.py")
        subprocess.run([sys.executable, script, args.parquet, pack], check=True)
        stats = json.loads((pack / "manifest.json").read_text())["foldcomp"]
        splits = {s: Corpus(pack, s, pack / "geometry") for s in ("train", "valid", "test")}
        check_targets(args.parquet, splits, stats)
        for size in range(len(GROUPS) + 1):
            for names in combinations(GROUPS, size):
                exercise(names, splits, stats)
        check_learning(splits["train"], stats)
    print("PASS: 8 combinations, 335 proteins each (train updates, validation and test inference).")


if __name__ == "__main__":
    main()
