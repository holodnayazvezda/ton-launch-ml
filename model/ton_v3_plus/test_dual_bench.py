"""Deadline accounting for the optional two-clock API benchmark."""

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from . import cli
from . import dual_bench as b


def item(age, reason=None, **changes):
    q = {
        "available": reason is None,
        "reason": reason,
        "activation_utc": 17,
        "token_sha256": "a" * 64,
        "profiles": [age] * 4,
        "trading_signal": False,
        "execution_allowed": False,
    }
    return SimpleNamespace(**{**q, **changes})


class Bench(unittest.TestCase):
    def setUp(self):
        self.cases = [(17, age, b"", b"", None, None) for age in (15, 80)]
        self.engine = Mock()

    def simulate(self, answers, durations):
        self.engine.forecast.side_effect = answers
        clock = iter([z for dt in durations for z in (0, dt)])
        return b.sample(
            self.engine, self.cases, len(answers) // 2 - 1, clock=clock.__next__
        )

    def test_external_deadline(self):
        warm, q = self.simulate(
            [item(15), item(80)] * 2, [90_000_000, 3000, 40_000_000, 40_000_001]
        )
        self.assertEqual(len(warm), 2)
        self.assertTrue(warm[0]["over_budget"])
        self.assertEqual(q["15"]["valid_in_budget"], 1)
        self.assertEqual(q["80"]["valid_in_budget"], 0)
        self.assertEqual(q["80"]["available_after_budget"], 1)
        self.assertEqual(q["80"]["timeouts"], 0)
        self.assertEqual(q["15"]["p99_ms"], 40)
        kw = self.engine.forecast.call_args_list[-1].kwargs
        self.assertEqual(kw["covered_until_utc_exclusive"], 97)
        self.assertEqual(kw["expected_token_sha256"], "a" * 64)

    def test_busy_rejection_not_dropped(self):
        _, q = self.simulate(
            [item(15), item(80), item(15, "local_timeout"), item(80)],
            [9000, 9000, 41_000_000, 5000],
        )
        self.assertEqual(q["15"]["timeouts"], 1)
        self.assertEqual(q["15"]["n"], 1)
        self.assertEqual(q["15"]["valid_in_budget"], 0)
        self.assertEqual(q["15"]["available_after_budget"], 0)
        self.assertEqual(q["15"]["over_budget"], 1)

    def test_reject_drift(self):
        for bad in (
            item(15, "invalid_evidence"),
            item(15, token_sha256="b" * 64),
            item(15, profiles=[1] * 4),
            item(15, execution_allowed=True),
        ):
            with self.assertRaises(ValueError):
                self.simulate([item(15), item(80), bad, item(80)], [100] * 4)

    def test_cli(self):
        self.assertEqual(cli.parse(["--bench", "--dual"]).bench, 5)
        self.assertTrue(cli.parse(["--dual", "--bench", "1", "--json"]).json)
        with contextlib.redirect_stderr(io.StringIO()):
            for name in (
                "--cash",
                "--grid",
                "--distribution",
                "--explain",
                "--joint",
                "--second",
            ):
                with self.assertRaises(SystemExit):
                    cli.parse(["--bench", "--dual", name])
        for n in (False, 0, 201):
            with self.assertRaises(ValueError):
                b.run(n)

    def test_cli_range(self):
        for name, limit in (("--case", 323), ("--bench", 200)):
            flag = name[2:]
            for n in (1, limit):
                self.assertEqual(getattr(cli.parse([name, str(n)]), flag), n)
            for n in (-1, 0, limit + 1):
                stderr = io.StringIO()
                with (
                    contextlib.redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as exc,
                ):
                    cli.parse([name, str(n)])
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(f"от 1 до {limit}", stderr.getvalue())
        self.assertEqual(cli.cases(323)["case"], 323)
        with self.assertRaises(ValueError):
            cli.cases(324)

    def test_data(self):
        examples = b.fixtures()
        self.assertEqual(len(examples), 4)
        self.assertEqual(len({t for t, *_ in examples}), 2)
        self.assertEqual([x[1] for x in examples], [15, 80, 15, 80])


if __name__ == "__main__":
    unittest.main()
