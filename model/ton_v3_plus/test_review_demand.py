"""Replay a synthetic two-clock journal made entirely from the bundled trial01."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from tonml.core import encode, read

from . import (
    arrivals_view,
    demand_view,
    engine,
    observer,
    paired,
    payoff_view,
    portable,
    review,
    second,
    second_view,
)
from . import review_demand as replay
from .sources import HOME
from .test_paired import ReplayClock


@contextlib.contextmanager
def no_weights():
    with (
        patch.object(arrivals_view, "load", side_effect=AssertionError),
        patch.object(demand_view, "params", side_effect=AssertionError),
    ):
        yield


class DemandReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve() / "synthetic"
        mock = ReplayClock()
        w = observer.w
        primary = engine.load()
        later = paired.Evaluator()
        # As in test_paired, only the synthetic grid/forest are backdated.
        # Keep the actual fit timestamps on both demand estimators.
        with (
            contextlib.ExitStack() as stack,
            contextlib.redirect_stdout(io.StringIO()),
            patch("socket.socket.connect", side_effect=AssertionError),
            patch.object(w.io, "http_transport", return_value=mock.request),
            patch.object(
                w.io, "exclusive_reader", return_value=contextlib.nullcontext()
            ),
            patch.object(w, "stamp", side_effect=mock.stamp),
            patch.object(paired.time, "sleep", return_value=None),
            patch.object(engine, "load", return_value=primary),
            patch.object(portable, "load", return_value=primary),
            patch.object(later, "forest", (later.forest[0], 0, later.forest[2])),
            patch.object(later, "grid", (later.grid[0], 0)),
            patch.object(paired, "Evaluator", return_value=later),
        ):
            stack.callback(os.umask, os.umask(0o077))
            original = paired.observe(cls.root, 94)
            cls.verified = paired.verify(cls.root)
            if original != cls.verified:
                raise AssertionError("Synthetic journal verification failed")
        cls.report = review.summarize(cls.root, cls.verified)
        cls.token, cls.state = next(
            iter(cls.verified["age80"]["summary"]["scores"].items())
        )
        cls.sub = cls.root / paired.SUB
        n = int(Path(cls.state["confirmed"]).stem)
        deployment = next(
            x["n"]
            for x in replay._ledger(cls.root, cls.verified["ledger"])
            if x["parsed"].get("discovered")
        )
        cls.factory = observer.journal_path(cls.root, deployment)
        cls.master = observer.journal_path(cls.sub, n)

    def test_exact_projection_and_private_recovery(self):
        source = encode([self.verified, self.report])
        report = replay.attach(self.root, self.verified, self.report)
        self.assertEqual(source, encode([self.verified, self.report]))
        self.assertIsNot(report, self.report)
        self.assertEqual(report, replay.attach(self.root, self.verified, report))
        recovered = replay.recover(self.root, self.verified, report)
        self.assertEqual(list(recovered), [self.token])
        launch, tape, chain = recovered[self.token]
        self.assertEqual(chain, self.state["chain"])
        self.assertEqual(launch["activation_utc"], self.state["t0"])
        self.assertTrue(all(0 <= v["event_utc"] - self.state["t0"] < 80 for v in tape))
        self.assertFalse(
            any(
                launch[key].encode() in encode(report)
                for key in ("account", "request_sender")
            )
        )
        item = report["launches"][0]["age80"]
        self.assertEqual(item["file"], self.state["confirmed"])
        result = item.pop("demand_replay")
        self.assertEqual(report, self.report)
        self.assertTrue(result["offline_replay"] and result["research_only"])
        for key in (
            "live",
            "used_in_policy",
            "execution_allowed",
            "trading_signal",
            "completeness_proven",
            "training_precedes_launch",
            "process_precedes_launch",
            "weights_precede_launch",
        ):
            self.assertIs(result[key], False)
        self.assertEqual(result["prefix_until_exclusive"], 80)
        self.assertEqual(result["age_from"], 85)
        self.assertEqual(result["age_until_exclusive"], 245)
        item["demand_replay"] = result
        self.assertIn(
            "дополнительный пересчёт, веса появились позже",
            "\n".join(review.describe(report)),
        )
        self.assert_matches_model(launch, tape, result)

    def assert_matches_model(self, launch, tape, result):
        expected = arrivals_view.evaluate(
            payoff_view.load(), demand_view.params(), arrivals_view.load(), launch, tape
        )["demand"]
        for key in (
            "probability",
            "process_probability",
            "blended_probability",
            "observed_trades",
            "training_precedes_launch",
            "process_precedes_launch",
            "fit",
            "process_fit",
            "target",
            "branch",
            "age_from",
            "age_until_exclusive",
        ):
            self.assertEqual(result[key], expected[key])

    def test_packaged_examples_and_cutoffs(self):
        samples = read(second.T / "examples.json", second_view.verify()["examples"])
        flow = demand_view.params()
        params = arrivals_view.load()
        for sample in samples[:2]:
            launch, tape = sample["launch"], sample["events"]
            self.assert_matches_model(
                launch, tape, replay._forecast(flow, params, launch, tape)
            )
        t0 = launch["activation_utc"]
        ns = t0 * observer.NS
        for a, b in ((ns - 1, ns - 1), (ns, ns - 1), (ns - 1, ns), (ns, ns)):
            result = replay._forecast(
                (flow[0], a), (*params[:2], b, params[3]), launch, tape
            )
            self.assertIs(result["training_precedes_launch"], a < ns)
            self.assertIs(result["process_precedes_launch"], b < ns)
            self.assertIs(result["weights_precede_launch"], max(a, b) < ns)
        with self.assertRaises(ValueError):
            replay._forecast(
                flow, params, launch, [*tape, {**tape[-1], "event_utc": t0 + 80}]
            )
        with self.assertRaises(ValueError):
            replay._forecast(flow, params, samples[2]["launch"], samples[2]["events"])
        with self.assertRaises(ValueError):
            replay._forecast(flow, params, {**launch, "account": "other"}, tape)

    def test_no_reading_or_disagreement(self):
        single = HOME / "onair/trial01"
        original = observer.verify(single)
        report = review.summarize(single, original)
        with (
            no_weights(),
            patch.object(replay.core, "adapter", side_effect=AssertionError),
        ):
            self.assertEqual(replay.attach(single, original, report), report)
            for key, value in (
                ("confirmed", None),
                ("conflict", True),
                ("cross", "changed"),
                ("eligible", False),
            ):
                altered = deepcopy(self.verified)
                altered["age80"]["summary"]["scores"][self.token][key] = value
                desc = review.summarize(self.root, altered)
                self.assertIsNone(desc["launches"][0]["age80"]["by_nanoton"])
                self.assertFalse(replay.recover(self.root, altered, desc))
                desc["launches"][0]["age80"]["demand_replay"] = {"stale": True}
                clean = replay.attach(self.root, altered, desc)
                self.assertNotIn("demand_replay", clean["launches"][0]["age80"])

    def test_unrelated_or_edited_report(self):
        with (
            no_weights(),
            patch.object(replay.core, "adapter", side_effect=AssertionError),
        ):
            for key, value in (
                ("file", self.state["first"]),
                ("ack_age_ns", 85 * observer.NS),
            ):
                altered = deepcopy(self.report)
                altered["launches"][0]["age80"][key] = value
                with self.assertRaises(ValueError):
                    replay.attach(self.root, self.verified, altered)
            altered = deepcopy(self.verified)
            altered["age80"]["summary"]["scores"][self.token]["chain"] = "0" * 64
            with self.assertRaises(ValueError):
                replay.attach(self.root, altered, self.report)

    def test_only_the_confirmed_prefix(self):
        # Verification has already read the complete session. Recovery only
        # needs the deployment and the original confirmation, never a later page.
        with (
            no_weights(),
            patch.object(
                replay.core.local, "_bytes", wraps=replay.core.local._bytes
            ) as reader,
        ):
            self.assertTrue(replay.recover(self.root, self.verified, self.report))
            self.assertEqual(
                {call.args[0] for call in reader.call_args_list},
                {self.factory, self.master},
            )

    def test_changed_evidence(self):
        with no_weights():
            for path in (
                self.factory,
                self.master,
                self.sub / "scores" / self.state["confirmed"],
                self.sub / "scores" / self.state["first"],
                self.sub / "requests.jsonl",
            ):
                old = path.read_bytes()
                try:
                    path.write_bytes(old + b" ")
                    with self.assertRaises(ValueError):
                        replay.attach(self.root, self.verified, self.report)
                finally:
                    path.write_bytes(old)

    def test_inconsistent_decoding(self):
        original = second.ingest

        def altered(*args):
            launch, tape, pins = original(*args)
            return launch, [*tape, {}], pins

        with no_weights():
            for module, name, fn in (
                (second, "ingest", altered),
                (paired, "original_input", lambda *args: []),
            ):
                with (
                    patch.object(module, name, side_effect=fn),
                    self.assertRaises(ValueError),
                ):
                    replay.attach(self.root, self.verified, self.report)
