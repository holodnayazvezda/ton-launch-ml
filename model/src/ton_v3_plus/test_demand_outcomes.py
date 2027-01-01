"""Deterministic transaction-page tests. Never contact an endpoint."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from tonml.core import encode, read

from . import cli
from . import demand_outcomes as d
from .sources import HOME


class Clock:
    def __init__(self, now):
        self.now = now
        self.pauses = []

    def stamp(self):
        return {"utc_ns": self.now, "mono_ns": self.now - 10 * d.NS}

    def sleep(self, delay):
        self.pauses.append(delay)
        self.now += round(delay * d.NS)


class Capture(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(contextlib.ExitStack())
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        src = HOME / "example_dual"
        self.original = root / "source"
        self.dest = root / "future"
        launch = read(src / "input.json")["inputs"]["second"]["launch"]
        self.t0 = launch["activation_utc"]
        self.raw = (src / "second.bin").read_bytes()
        self.token = "a" * 64
        self.records = {self.token: (launch, [], "b" * 64)}
        self.plan = {
            "schema": d.SCHEMA,
            "activations": 2,
            "ready_at": self.t0 + d.AGE,
            "targets": [
                {
                    "token_sha256": self.token,
                    "t0": self.t0,
                    "forecast": {
                        **dict(zip(d.METHODS, (0.10, 0.20, 0.15), strict=True)),
                        "weights_precede_launch": True,
                    },
                }
            ],
        }
        self.clock = Clock(self.plan["ready_at"] * d.NS)
        self.responses = [200, 200]
        self.urls = []
        self.buys = 1
        self.outcome = {
            "external_buys": 1,
            "first_external_age_s": 100,
            "transactions": 2,
            "chain_sha256": "e" * 64,
        }
        stack.enter_context(
            patch.object(d, "load_session", return_value=(self.plan, self.records))
        )
        stack.enter_context(
            patch.object(d.io, "exclusive_reader", side_effect=contextlib.nullcontext)
        )
        stack.enter_context(patch("socket.socket.connect", side_effect=AssertionError))
        stack.enter_context(patch.object(d.io, "http_transport", return_value=self.get))
        stack.enter_context(patch.object(d.w, "stamp", side_effect=self.clock.stamp))
        stack.enter_context(
            patch.object(d.time, "time_ns", side_effect=lambda: self.clock.now)
        )
        stack.enter_context(
            patch.object(
                d.time,
                "monotonic_ns",
                side_effect=lambda: self.clock.stamp()["mono_ns"],
            )
        )
        stack.enter_context(patch.object(d.time, "sleep", side_effect=self.clock.sleep))
        self.judge = stack.enter_context(
            patch.object(d, "_classify", return_value=self.outcome)
        )

    def get(self, url, limit):
        self.assertEqual(limit, d.io.HTTP_BUDGET)
        self.assertTrue(url.startswith("https://toncenter.com/api/v3/transactions?"))
        self.urls.append(url)
        status = self.responses.pop(0)
        if status == "interrupt":
            raise KeyboardInterrupt
        self.clock.now += 10**7
        return {
            "wire_finished": self.clock.stamp(),
            "status": status,
            "wire_error": None if status == 200 else "failed",
            "encoding": "gzip" if self.raw[:2] == b"\x1f\x8b" else "identity",
            "retry_after": getattr(self, "retry", None) if status == 429 else None,
        }, self.raw if status == 200 else b""

    def run_capture(self):
        return d.run(self.original, self.dest, True)

    def test_delivery_offline(self):
        q = self.run_capture()
        self.assertEqual(q["network_requests"], 2)
        self.assertEqual(q["prior_weights"]["hits"], 1)
        self.assertEqual(q["missing"], 0)
        self.assertAlmostEqual(
            q["prior_weights"]["methods"]["blended_probability"]["brier"], 0.85**2
        )
        self.assertFalse(
            q["forecast_issued_live"]
            or q["execution_allowed"]
            or q["index_complete_proven"]
        )
        self.assertEqual(self.urls[0], self.urls[1])
        self.assertEqual(self.clock.pauses, [1.35])
        query = parse_qs(urlsplit(self.urls[0]).query)
        self.assertEqual(query["start_utime"], [str(self.t0)])
        self.assertEqual(query["end_utime"], [str(self.t0 + 244)])
        self.assertEqual(query["limit"], ["1000"])
        self.assertNotIn("api_key", query)
        self.assertIn("покупок 1", "\n".join(d.describe(q)))
        self.assertEqual({**q, "network_requests": 0}, d.run(self.original, self.dest))
        self.assertEqual(len(self.urls), 2)
        with self.assertRaises(ValueError):
            self.run_capture()

    def test_incomplete(self):
        self.responses = [200, "interrupt"]
        q = self.run_capture()
        self.assertEqual(q["stop"], "interrupted")
        self.assertEqual(q["missing"], 1)
        self.assertEqual(q["confirmed80"], 1)
        self.assertEqual(q["all_replayed"]["n"], 0)
        self.assertIsNone(q["all_replayed"]["observed"])
        self.judge.assert_not_called()

    def test_no_buy(self):
        self.outcome.update(external_buys=0, first_external_age_s=None)
        self.plan["targets"][0]["forecast"]["weights_precede_launch"] = False
        q = self.run_capture()
        self.assertEqual(q["all_replayed"]["hits"], 0)
        self.assertEqual(q["all_replayed"]["n"], 1)
        self.assertEqual(q["prior_weights"]["n"], 0)
        self.assertAlmostEqual(
            q["all_replayed"]["methods"]["blended_probability"]["brier"], 0.15**2
        )

    def test_not_ready(self):
        self.clock.now -= 1
        q = self.run_capture()
        self.assertFalse(q["ready"])
        self.assertFalse(self.dest.exists() or self.urls)

    def test_deny(self):
        self.responses = [403]
        q = self.run_capture()
        self.assertEqual(q["stop"], "access_denied")
        self.assertEqual(q["missing"], 1)
        self.assertEqual(q["network_requests"], 1)

    def test_transient(self):
        self.responses = [429, 200, 502, 200]
        self.retry = "17"
        q = self.run_capture()
        self.assertEqual(q["network_requests"], 4)
        self.assertEqual(q["prior_weights"]["n"], 1)
        self.assertEqual(self.clock.pauses, [17.0, 1.35, 2.0])

    def test_long_pause(self):
        self.responses = [429]
        self.retry = "180"
        self.assertEqual(self.run_capture()["stop"], "long_backoff")

    def test_bounded_retries(self):
        self.responses = [503, 503, 503]
        q = self.run_capture()
        self.assertEqual(q["stop"], "transport")
        self.assertEqual(q["network_requests"], 3)
        self.assertEqual(q["all_replayed"]["n"], 0)

    def test_mismatch_and_changed_bytes(self):
        self.judge.side_effect = ValueError("test")
        q = self.run_capture()
        self.assertEqual(q["missing"], 1)
        self.assertIsNone(q["all_replayed"]["observed"])
        self.assertEqual(q["rows"][0]["missing"], "invalid_or_inconsistent")
        d.path(self.dest, 1).write_bytes(b"0" * len(self.raw))
        with self.assertRaises(ValueError):
            d.run(self.original, self.dest)

    def test_empty(self):
        self.records.clear()
        self.plan.update(targets=[], ready_at=0)
        q = self.run_capture()
        self.assertFalse(self.urls)
        self.assertEqual(q["all_replayed"]["n"], 0)
        self.assertEqual(q["stop"], "finished")

    def test_timing_tamper(self):
        self.run_capture()
        doc = read(self.dest / "receipts.json")
        doc["requests"][1]["started"] = doc["requests"][0]["ended"]
        raw = encode(doc)
        (self.dest / "receipts.json").write_bytes(raw)
        (self.dest / "complete.json").write_bytes(
            encode({"receipt_sha256": d.sha(raw)})
        )
        with self.assertRaises(ValueError):
            d.run(self.original, self.dest)

    def test_different_run(self):
        self.run_capture()
        self.plan["targets"][0]["forecast"]["probability"] = 0.5
        with self.assertRaises(ValueError):
            d.run(self.original, self.dest)

    def test_paths_and_flags(self):
        for other in (self.original, self.original / "future", self.original.parent):
            with self.assertRaises(ValueError):
                d.run(self.original, other, True)
        for option in ("--capture-demand", "--check-demand"):
            args = [option, "session", "folder", "--json"]
            self.assertTrue(cli.parse(args).json)
            with contextlib.redirect_stderr(io.StringIO()):
                for bad in (
                    "--dual",
                    "--explain",
                    "--report",
                    "--grid",
                    "--joint",
                    "--distribution",
                    "--cash",
                    "--mvp",
                    "--field",
                    "--validate",
                ):
                    with self.assertRaises(SystemExit):
                        cli.parse([*args, bad])


if __name__ == "__main__":
    unittest.main()
