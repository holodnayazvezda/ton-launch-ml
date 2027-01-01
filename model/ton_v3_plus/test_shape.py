"""Age-15 compatibility, post-projection safety, deadlines and isolated policy."""

from __future__ import annotations

import math
import random
import unittest
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

from tonml.core import read

from . import cli, exhibit_pin, exhibit_source, portable
from . import shape_math as math15
from . import shape_view as view


class GeometryTests(unittest.TestCase):
    def assert_projected(self, size, row):
        point = math15.project(size, row)
        self.assertEqual(len(point), 6)
        self.assertLessEqual(math15.excess(size, point), 1e-12)
        self.assertTrue(all(0 <= v <= 1 for v in point[1:]))
        self.assertEqual(math15.project(size, point), point)
        limits = math15.interval(size, point)
        self.assertIsNotNone(limits)
        self.assertLessEqual(limits[0], point[4] + 1e-11)
        self.assertGreaterEqual(limits[1], point[4] - 1e-11)
        for label in math15.vertices(size):
            delta = math.fsum(
                (a - p) * (v - p) for a, p, v in zip(row, point, label, strict=True)
            )
            self.assertLessEqual(delta, 1e-12)
            self.assertLessEqual(
                math.dist(point, label) ** 2 + math.dist(row, point) ** 2,
                math.dist(row, label) ** 2 + 1e-11,
            )

    def test_endpoints(self):
        for size in math15.SIZES:
            vertices = math15.vertices(size)
            self.assertEqual(len(set(vertices)), 13)
            for x in vertices:
                self.assert_projected(size, x)
                self.assertEqual(math15.project(size, x), x)
            unknown = (-size - 16_967_256) / size
            for x in ((unknown, 1, 1, 0, 0, 0), (unknown, 1, 0, 1, 0, 0)):
                self.assertEqual(math15.excess(size, x), 0.0)
            self.assertGreater(math15.excess(size, (unknown, 1, 1, 0, 0, 1)), 0.0)
            self.assertIsNone(
                math15.interval(size, (0.1, 0.95, 0.02, 0.94, 0.01, 0.01))
            )

    def test_boundary_and_mixture(self):
        rng = random.Random(1378109)
        for size in math15.SIZES:
            self.assert_projected(size, (0.0, 0.5, 1.0, 0.0, 1.0, 0.0))
            for _ in range(120):
                row = (rng.uniform(-1, 1), *(rng.random() for _ in range(5)))
                self.assert_projected(size, row)
                left, right = rng.sample(math15.vertices(size), 2)
                weight = rng.random()
                mix = tuple(
                    weight * a + (1 - weight) * b
                    for a, b in zip(left, right, strict=True)
                )
                self.assertEqual(math15.project(size, mix), mix)

    def test_malformed(self):
        with self.assertRaises(ValueError):
            math15.project(0, (0.0,) * 6)
        for row in (
            (0, 0, 1, -1, 0, 1),
            (0.0,) * 5,
            (0.0, 0.0, 1.0, 1.0, float("nan"), 1.0),
            (-5.0, 0, 0, 0, 0, 0),
        ):
            with self.assertRaises(ValueError):
                math15.project(math15.SIZES[0], row)


class OperatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = read(exhibit_source.OUT / "input.json", exhibit_pin.INPUT)
        cls.sample = d["recorded"]["first"]["profile"]
        cls.base = {
            "t0": d["t0"],
            "token": d["token_sha256"],
            "policy": d["recorded"]["first"]["policy"],
            "source": "archived_example",
        }

    def test_untouched_input_and_unchanged_large_sizes(self):
        original = deepcopy(self.sample)
        q = view.attach(self.sample, **self.base)
        self.assertEqual(original, self.sample)
        self.assertEqual(q["original_policy"], self.base["policy"])
        self.assertFalse(
            q["execution_allowed"]
            or q["trading_signal"]
            or q["operator_precedes_launch"]
        )
        for size, p in q["by_nanoton"].items():
            self.assertEqual(p["changed"], int(size) == math15.SIZES[0])
            self.assertEqual(set(p["raw"]), set(portable.COLUMNS))
            self.assertLessEqual(
                p["joint"]["p_robust_up20"], p["joint"]["p_stressed_positive"] + 1e-13
            )
            self.assertEqual(
                p["raw"]["p_stressed_positive"], original[size]["p_stressed_positive"]
            )
        self.assertIn("Дополнительная", " ".join(view.describe(q)))

    def test_timeout_and_abstention(self):
        with patch.object(view.time, "perf_counter_ns", side_effect=[30, 33]):
            q = view.attach(self.sample, **self.base, inherited_ns=39_999_998)
        self.assertTrue(q["over_budget"])
        self.assertIsNone(q["by_nanoton"])
        self.assertEqual(q["state"], "abstain")
        self.assertNotIn("0.189", " ".join(view.describe(q)))
        blocked = {
            **self.base,
            "policy": {"state": "abstain", "reason": "conflict", "stake_nanoton": None},
        }
        self.assertIsNone(view.attach(self.sample, **blocked)["by_nanoton"])
        with self.assertRaises(ValueError):
            view.attach(None, **self.base)
        with self.assertRaises(ValueError):
            view.attach(self.sample, inherited_ns=-1, **self.base)

    def test_wrong_profile_or_method(self):
        wrong = deepcopy(self.sample)
        wrong["100000000"]["stake_nanoton"] = 500_000_000
        with self.assertRaises(ValueError):
            view.calculate(wrong)
        with self.assertRaises(ValueError):
            view.calculate({})
        with patch.object(view, "PLAN", "0" * 64), self.assertRaises(ValueError):
            view.version()

    def test_nonfinite_inputs_are_rejected_before_bounds(self):
        for value in (float("nan"), float("inf"), float("-inf"), "0.3", True):
            wrong = deepcopy(self.sample)
            wrong["100000000"]["expected_capped_roi"] = value
            with (
                patch.object(
                    math15, "interval", side_effect=AssertionError("Bound caller")
                ),
                self.assertRaises(ValueError),
            ):
                view.calculate(wrong)

    def test_combinations(self):
        for args in (
            ["--report"],
            ["--case", "1"],
            ["--json"],
            ["--demo"],
            ["--files", "a", "b"],
        ):
            self.assertTrue(cli.parse(["--joint", *args]).joint)
        for op in (
            "--mvp",
            "--field",
            "--grid",
            "--explain",
            "--cash",
            "--second",
            "--distribution",
            "--validate",
            "--recorded",
        ):
            with (
                self.subTest(op=op),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                cli.parse(["--joint", op])

    def test_paired_results(self):
        q = view.report()
        x, y = q["history"]["all"], q["late"]["all"]
        self.assertEqual(
            [x["rows"], x["changed"], x["additional_conflicts"]], [30937, 2254, 347]
        )
        self.assertEqual(
            [y["rows"], y["changed"], y["additional_conflicts"]], [2008, 158, 29]
        )
        self.assertEqual(y["positive_only"]["unavailable"], 29)
        self.assertEqual(q["late"]["by_nanoton"]["100000000"]["changed"], 158)
        for obj in (x, y):
            self.assertEqual(obj["increases"], 0)
            self.assertLess(
                obj["loss"]["joint"]["combined"], obj["loss"]["v3_plus"]["combined"]
            )
        self.assertGreater(
            x["loss"]["joint"]["positive"], x["loss"]["v3_plus"]["positive"]
        )
        self.assertIn("Суммарная ошибка", " ".join(view.display_report(q)))
