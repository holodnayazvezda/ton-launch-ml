"""Portable tests with a real, previously packaged public example."""

import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tonml.core import encode, read

from . import cli, exhibit, exhibit_pin
from . import field_replay as f


class FieldExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ex = read(exhibit.OUT / "input.json", exhibit_pin.INPUT)
        cls.token = ex["token_sha256"]
        cls.view = ex["inputs"]["first"]
        cls.history = ex["inputs"]["second"]["events"]
        cls.t = ex["t0"]
        cls.prob = ex["recorded"]["first"]["profile"]
        cls.money = read(exhibit.OUT / "observed.json")["by_nanoton"]

    def test_boundaries(self):
        f._inputs(self.token, self.view)
        f._later(self.view["prefix"], self.history)
        for t in (self.t - 1, self.t + 15):
            item = copy.deepcopy(self.view)
            item["records"][0]["utime"] = t
            with self.assertRaises(ValueError):
                f._inputs(self.token, item)
        with self.assertRaises(ValueError):
            f._inputs("a" * 64, self.view)
        with self.assertRaises(ValueError):
            f._inputs(self.token, {**self.view, "label": None})
        for when in (self.t - 1, self.t + 80):
            value = {**self.history[0], "event_utc": when}
            with self.assertRaises(ValueError):
                f._later(self.view["prefix"], [*self.history, value])

    def test_prefix_required(self):
        with self.assertRaises(ValueError):
            f._later(self.view["prefix"], [])
        with self.assertRaises(ValueError):
            f._later(self.view["prefix"], [{**self.history[0], "quote_nanoton": 0}])
        with self.assertRaises(ValueError):
            f._later(self.view["prefix"], [{**self.history[0], "account": "x"}])

    def test_inference_precedes_labels(self):
        seen = []

        def check_read(path):
            seen.append(path.name)
            self.assertIn(path.name, ("age15.json", "age80.json"))
            return read(path)

        with tempfile.TemporaryDirectory() as root:
            a = Path(root) / "fixture"
            a.mkdir()
            (a / "age15.json").write_bytes(encode({self.token: self.view}))
            (a / "age80.json").write_bytes(encode({self.token: self.history}))
            with (
                patch.object(f, "EXAMPLES", Path(root)),
                patch.object(f, "read", check_read),
            ):
                y, _ = f.predict(("fixture",))
        self.assertEqual(seen, ["age15.json", "age80.json"])
        one = y["fixture"][self.token]
        exhibit._match(one["forecast"]["by_nanoton"], self.prob)
        self.assertIsNone(one["age80"]["reason"])
        self.assertFalse(one["age80"]["execution_allowed"])

    def test_closed_and_unverified(self):
        from unittest.mock import Mock

        model = Mock()
        raw = {"profiles": None}
        model._checked.return_value = raw
        with patch.object(
            f.core, "combine", return_value={"status": "closed"}
        ) as combine:
            self.assertIs(f._score15(model, self.view), model._closed.return_value)
            combine.assert_called_once_with(
                [raw], f.release.rt.MODEL, source="archived_example"
            )
            model._finish.assert_not_called()
        with (
            patch.object(f.core, "combine", return_value={"status": "conflict"}),
            self.assertRaises(ValueError),
        ):
            f._score15(model, self.view)
        model._checked.side_effect = ValueError("Invalid source")
        with self.assertRaises(ValueError):
            f._score15(model, self.view)
        model._closed.assert_called_once()

    def test_skip_is_not_a_zero_payout(self):
        labels = {
            k: {
                "pnl": v["first"],
                "positive": False,
                "tail": 5 * v["first"] <= -int(k),
                "target": v["first"] / int(k),
                "cash_status": v["first_status"],
            }
            for k, v in self.money.items()
        }
        a = f.amounts({"by_nanoton": self.prob}, labels, True)
        self.assertEqual(len(a), 4)
        self.assertEqual(a["1000000000"]["simulated_pnl_nanoton"], -74371349)
        labels["1000000000"]["positive"] = True
        with self.assertRaises(ValueError):
            f.amounts({"by_nanoton": self.prob}, labels, True)
        with self.assertRaises(ValueError):
            f.amounts({"by_nanoton": None}, labels, True)

    def test_missing_and_inconsistent_are_not_zero(self):
        values = copy.deepcopy(self.prob)
        low = "100000000"
        labels = {k: None for k in values}
        for k in values:
            if k != low:
                values[k] = None
        values[low]["marginals_consistent"] = False
        labels[low] = {
            "pnl": -50000000,
            "positive": False,
            "tail": True,
            "target": -0.5,
            "cash_status": "bounded",
        }
        result = f.amounts({"by_nanoton": values}, labels, True)
        self.assertIsNone(result[low]["positive"])
        self.assertIsNone(result["1000000000"])
        self.assertIsNone(f.amounts({"by_nanoton": None}, None, False))

    def test_empty_and_absent_second(self):
        row = {
            "utc": "2027-01-01T04:05:06Z",
            "token_sha256": self.token,
            "age15": {
                "policy": {"state": "abstain"},
                "confirmed": False,
                "by_nanoton": None,
            },
            "age80": None,
        }
        words = "\n".join(f.describe({"original": [row], "extension": []}))
        for label in ("04:05:06", "вне окна", "нет оценки", "нет подходящих"):
            self.assertIn(label, words)

    def test_cli(self):
        args = cli.parse(["--field", "--explain", "--json"])
        self.assertTrue(args.field and args.explain)
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (
                "--mvp",
                "--cash",
                "--dual",
                "--distribution",
                "--grid",
                "--joint",
                "--second",
            ):
                with self.assertRaises(SystemExit):
                    cli.parse(["--field", "--explain", bad])


if __name__ == "__main__":
    unittest.main()
