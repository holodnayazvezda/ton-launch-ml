"""The revised payout study must not change its baseline or leak late labels."""

import copy
import unittest

import numpy as np

from ton_v2 import corpus

from . import resolution as r
from . import resolution_heads as h


class ResolutionTests(unittest.TestCase):
    def setUp(self):
        self.row = {"id": 7, "j": 1, "flag": 1, "net": -500_000_000 - corpus.COST}
        self.entry = [7, 1, 0, -corpus.REFUSAL]

    def test_isolated_rows(self):
        ref = [copy.copy(self.row)]
        out = r.change_late(ref, [self.entry])
        self.assertEqual(ref[0], self.row)
        self.assertEqual((out[0]["flag"], out[0]["net"]), (0, -corpus.REFUSAL))

    def test_only_unknowns(self):
        for row in ({**self.row, "flag": 2}, {**self.row, "net": 0}):
            with self.assertRaises((ValueError, RuntimeError)):
                r.change_late([row], [self.entry])

    def test_one_change(self):
        for edits in (
            [self.entry, self.entry],
            [[7, 1, 0, -12]],
            [[7, 1, 2, 500_000_001]],
            [[7, 3, 2, 0]],
            [[7, 1, 2, -999_999_999]],
        ):
            with self.assertRaises((ValueError, RuntimeError)):
                r.change_late([self.row], edits)

    def test_equal_launch_weights(self):
        x = np.zeros((5, len(r.LABELS)))
        y = x.copy()
        y[:4] = 1
        keys = np.array([5, 5, 5, 5, 7])
        result = r.compare(
            x, y, np.array([0.25] * 4 + [1]), keys, keys, intervals=True, weeks=False
        )
        self.assertEqual(result["crps"]["model"], 0.5)
        self.assertEqual(result["crps"]["issuer_ci95"], [0.0, 1.0])
        self.assertIsNone(result["crps"]["reduction_pct"])
        self.assertIsNone(result["crps"]["week_ci95"])
        self.assertIsNone(result["crps"]["drop_best_10_issuers_delta"])

    def test_archived_corrections(self):
        old, new = r.late_rows()
        self.assertEqual(sum(a != b for a, b in zip(old, new, strict=True)), 24)
        self.assertEqual(sum(a["flag"] == 1 for a in old), 56)
        self.assertEqual(sum(a["flag"] == 1 for a in new), 32)
        self.assertTrue(
            all(a["law"] == b["law"] for a, b in zip(old, new, strict=True))
        )

    def test_reject_contamination(self):
        sample = r.late_rows()[0]
        n = len(sample)
        x = {k: np.zeros((n, v), dtype=np.float32) for k, v in h.SHAPES.items()}
        for name in ("id", "j"):
            x[name] = np.asarray([row[name] for row in sample])
        x["stress20"] = np.full(n, 0.1)
        h.validate(x, sample)
        with self.assertRaises((ValueError, RuntimeError)):
            h.validate({**x, "outcome": x["j"]}, sample)
        x["returns"][1, 5] = 1
        with self.assertRaises((ValueError, RuntimeError)):
            h.validate(x, sample)


if __name__ == "__main__":
    unittest.main()
