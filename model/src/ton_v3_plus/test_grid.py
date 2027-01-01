"""Portable tests of the experimental distribution and its separate clock."""

import contextlib
import io
import itertools
import math
import random
import unittest
from unittest.mock import patch

from tonml.core import read

from . import cli, grid, partition, second, second_view


class Grid(unittest.TestCase):
    def test_exact_corners(self):
        for v in itertools.product((0.0, 1.0), repeat=6):
            a, b, c, u, m, k = v
            if b <= a and c == u + k and a + c + m <= 1:
                ref = dict(zip(partition.FIELDS, v, strict=True))
                self.assertEqual(partition.project(ref), ref)

    def test_probability_constraints(self):
        gen = random.Random(243)
        for _ in range(150):
            row = {k: gen.random() for k in partition.FIELDS}
            q = partition.project(row)
            self.assertLessEqual(q["nominal20"], q["positive"])
            self.assertAlmostEqual(q["unresolved"] + q["loss_known_joint"], q["loss20"])
            masses = partition.components(q)
            self.assertTrue(all(v >= 0 for v in masses.values()))
            self.assertAlmostEqual(math.fsum(masses.values()), 1.0)
            again = partition.project(q)
            for k, v in q.items():
                self.assertAlmostEqual(v, again[k])

    def test_bad_values(self):
        for v in (1.01, -0.01, math.nan, math.inf):
            with self.assertRaises((ValueError, RuntimeError)):
                partition.project(dict.fromkeys(partition.FIELDS, v))

    def test_full_size(self):
        archive = grid.demo()
        self.assertEqual(len(archive), 3)
        self.assertIsNone(archive[-1]["by_nanoton"])
        for r in archive[:2]:
            self.assertFalse(r["execution_allowed"] or r["trading_signal"])
            self.assertEqual(r["clock"], [80, 85, 245])
            self.assertEqual(set(map(int, r["by_nanoton"])), set(partition.SIZES))
            for k, q in r["by_nanoton"].items():
                s = q["single_buy_scenario"]
                self.assertGreater(s["break_even_nt"], 0)
                self.assertGreater(s["payment_plus20_nt"], s["break_even_nt"])
                self.assertLess(s["flat_net_nt"], 0)
                self.assertAlmostEqual(
                    int(k) * s["flat_net_fraction"], s["flat_net_nt"]
                )
                self.assertGreaterEqual(min(partition.components(q).values()), 0)
        self.assertIn("22.71%", "\n".join(grid.describe(archive)))

    def test_timeliness(self):
        ex = read(second.T / "examples.json", second_view.verify()["examples"])[1]
        q = object.__new__(grid.Session)
        q.bundle = grid.load()
        q.adapter = None
        with (
            patch.object(
                second, "ingest", return_value=(ex["launch"], ex["events"], {})
            ),
            patch.object(grid.time, "perf_counter_ns", side_effect=[0, 40_000_001]),
        ):
            proof = q.one("a", "b")
        self.assertEqual(proof["reason"], "local_timeout")
        self.assertIsNone(proof["by_nanoton"])
        ex["events"][0]["event_utc"] = ex["launch"]["activation_utc"] + 80
        with self.assertRaises((ValueError, RuntimeError)):
            grid.evaluate(q.bundle, ex["launch"], ex["events"])

    def test_outputs(self):
        q = grid.summary()
        self.assertEqual(
            [q["by_size"][str(k)]["observed"]["positive"] for k in partition.SIZES],
            [3, 12, 12, 13],
        )
        self.assertEqual(q["modes"]["pre_entry"]["tokens"], 606)
        self.assertIn("2 424", "\n".join(grid.report_text(q)))
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (
                ["--observe", "tmp"],
                ["--second"],
                ["--case", "2"],
                ["--distribution"],
            ):
                with self.assertRaises(SystemExit):
                    cli.parse(["--grid", *bad])


if __name__ == "__main__":
    unittest.main()
