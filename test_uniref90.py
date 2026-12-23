"""Small offline checks for the exact one-pass UniRef90 pack and sampler."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from batches import Corpus
import uniref90 as u


def fixture(path, lengths):
    seqs = ["A" * n for n in lengths]
    n = sum(lengths)
    off = np.cumsum([0, *lengths]).astype(np.int32)
    has = np.array([x % 2 == 0 for x in lengths])

    def track(data):
        return pa.ListArray.from_arrays(off, data)

    def triple(data):
        return pa.FixedSizeListArray.from_arrays(data, 3)

    def angles(codes, low, step):
        return pa.StructArray.from_arrays([track(codes), low, step], names=["codes", "minimum", "step"])

    values = np.arange(n * 3) % 128
    missing = np.zeros(n * 3, bool)
    missing[3 * off[:-1]] = True
    minimum = triple(pa.array(np.repeat(lengths, 3).astype("float32")))
    step = triple(pa.array(np.full(3 * len(lengths), 0.5, np.float32)))
    table = pa.table(dict(
        sequence=seqs, length=lengths, has_cs219=has,
        sequence_sha256=[hashlib.sha256(seq.encode()).hexdigest() for seq in seqs],
        three_di=track(pa.array(np.arange(n).astype("uint8") % 20)),
        cs219=track(pa.array(np.repeat(np.where(has, 7, 219), lengths).astype("uint8"))),
        ca_xyz=track(triple(pa.array(np.arange(n * 3).astype("float32")))),
        plddt=track(pa.array(np.where(np.arange(n) == off[1], 69, 70))),
        backbone_torsion=angles(triple(pa.array(values.astype("uint16"), mask=missing)), minimum, step),
        bond_angle=angles(triple(pa.array(values.astype("uint8"), mask=missing)), minimum, step),
        sidechain_torsion=angles(pa.FixedSizeListArray.from_arrays(
            pa.array(np.zeros(n * 2, np.uint8)), 2).cast(pa.list_(pa.uint8())),
            pa.array([-180.0] * len(lengths)), pa.array([360/255] * len(lengths))),
    ))
    pq.write_table(table, path)


class TestPack(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pack = self.root / "pack"
        fixture(self.root / "1.parquet", [33, 35, 40])
        fixture(self.root / "2.parquet", [800, 1026])

    def test_alignment_and_limit(self):
        report = u.build(self.pack, context=768, source=self.root, valid=1, limit=4)
        stats = report["splits"]["train"]
        self.assertEqual((stats["proteins"], stats["tokens"], stats["cropped"]), (3, 843, 1))
        self.assertEqual(stats["cs219_labels"], 808)
        data = Corpus(self.pack, "train", self.pack / "geometry")
        aa, valid, ss, xyz, cs, _, angles = data.get(
            np.array([0, 1]), True, True, "cpu", want_cs219=True, want_foldcomp=u.GROUPS)
        self.assertEqual(aa.shape, (2, 40))
        self.assertTrue(cs[0].eq(-100).all())
        self.assertTrue(cs[1].eq(7).all())
        self.assertTrue(xyz[0, 0].isnan().all())
        self.assertTrue(xyz[0, 1].isfinite().all())
        for name in u.GROUPS[:2]:
            self.assertTrue(angles[name][0, 0, 0].isnan())
            self.assertEqual(angles[name][0, 0, 1], 35 + (3 * 33 + 1) * 0.5)
            self.assertEqual(angles[name][1, 0, 1], 40 + ((3 * 68 + 1) % 128) * 0.5)
            self.assertTrue(angles[name][0, 35:].isnan().all())
        self.assertTrue(angles[u.GROUPS[2]][0, 0, :2].eq(-180).all())
        self.assertTrue(angles[u.GROUPS[2]][0, 0, 2:].isnan().all())

    def test_resume_after_partial_shard(self):
        original = u.pack_batch

        def interrupt(batch, split, files, state, held):
            original(batch, split, files, state, held)
            if state["inputs"]:
                raise RuntimeError("interrupted")

        with patch.object(u, "pack_batch", interrupt), self.assertRaises(RuntimeError):
            u.build(self.pack, source=self.root, valid=1)
        self.assertFalse((self.pack / "manifest.json").exists())
        with self.assertRaises(ValueError):
            u.build(self.pack, source=self.root, valid=2)
        u.build(self.pack, source=self.root, valid=1)
        other = self.root / "clean"
        u.build(other, source=self.root, valid=1)
        for file in other.rglob("*"):
            if file.is_file():
                self.assertEqual(file.read_bytes(), (self.pack / file.relative_to(other)).read_bytes())

    def test_validation_duplicate(self):
        fixture(self.root / "2.parquet", [33, 60])
        with self.assertRaisesRegex(ValueError, "validation sequence"):
            u.build(self.pack, source=self.root, valid=1)

    def test_block_shuffle_replays_every_row_once(self):
        data = Corpus.__new__(Corpus)
        data.native_angles = True
        data.length = np.full(530_000, 63, np.int32)
        data.ptr = None
        rows = np.concatenate(list(data.batches(7, 0, 98_304)))
        again = np.concatenate(list(data.batches(7, 0, 98_304)))
        np.testing.assert_array_equal(rows, again)
        np.testing.assert_array_equal(np.sort(rows), np.arange(len(data.length)))
        self.assertEqual(np.count_nonzero(np.diff(rows // 262_144)), 2)


if __name__ == "__main__":
    unittest.main()
