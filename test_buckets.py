"""CPU checks for the planner, replay cursor and padding in training batches."""

import unittest
from itertools import islice

import numpy as np

from batches import Corpus
from cohort import updates
from protocol import BUCKETS


def padded(rows, lengths):
    width = (int(lengths[rows].max()) + 7) // 8 * 8
    return len(rows) * width


class TestBatches(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.data = Corpus.__new__(Corpus)
        self.data.length = rng.gamma(2, 96, size=100_003).clip(30, 512).astype(np.int32)
        self.data.ptr = None

    def test_coverage_and_padding(self):
        lengths = self.data.length
        for budget in (32_768, 98_304, 147_456):
            grouped = list(self.data.batches(7, 0, budget))
            original = list(self.data.batches(7, 0, budget, group_lengths=False))
            self.assertEqual(len(grouped), updates(lengths, budget))
            np.testing.assert_array_equal(
                np.sort(np.concatenate(grouped)), np.arange(len(lengths))
            )
            for rows, prior in zip(grouped, original, strict=True):
                self.assertLessEqual(padded(rows, lengths), budget)
                self.assertEqual(len(rows), len(prior))
                high = next(h for h in BUCKETS if lengths[prior].max() <= h)
                if len(rows) < budget // high:
                    np.testing.assert_array_equal(rows, prior)
            before = sum(padded(r, lengths) for r in original)
            after = sum(padded(r, lengths) for r in grouped)
            self.assertLess(after, 0.95 * before)

    def test_replay_and_geometry(self):
        self.data.ptr = np.full(len(self.data.length), -1, dtype=np.int64)
        self.data.ptr[::4096] = 0
        run = list(self.data.batches(7, 0, 98_304))
        self.assertTrue((self.data.ptr[run[0]] >= 0).any())
        cursor = len(run) // 2
        resumed = islice(self.data.batches(7, 0, 98_304), cursor, None)
        for expected, actual in zip(run[cursor:], resumed, strict=True):
            np.testing.assert_array_equal(expected, actual)
        next_epoch = np.concatenate(list(self.data.batches(7, 1, 98_304)))
        self.assertFalse(np.array_equal(np.concatenate(run), next_epoch))
        geom = list(self.data.batches(7, 0, 4096, geom_only=True))
        np.testing.assert_array_equal(
            np.sort(np.concatenate(geom)), np.flatnonzero(self.data.ptr >= 0)
        )


if __name__ == "__main__":
    unittest.main()
