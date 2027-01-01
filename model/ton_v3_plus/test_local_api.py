"""Portable integration tests, using two verified examples from the release."""

from __future__ import annotations

import gc
import gzip
import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import patch

from ton_v2 import kernel, release
from ton_v3_plus import cash_view, cli, payoff_view, second

from . import local_api as api


def examples():
    # 04 and 10. Transaction hashes match the archived [0,80) prefixes,
    # including the quiet tails. The other release pages are not +80 fixtures.
    groups = release.rt.example_pairs()
    for i, t0 in ((1, 1798630998), (3, 1798631909)):
        f, p, pins = groups[i][0]
        yield (f, p), (f.read_bytes(), p.read_bytes()), pins, t0


def cli_sample(age, paths):
    # Same argv, handlers and JSON as CLI. Avoid installing main's permanent
    # audit hook in the test runner process.
    flags, handler = (
        (["--cash"], cash_view) if age == 15 else (["--grid", "--explain"], payoff_view)
    )
    args = cli.parse([*flags, "--files", *map(str, paths), "--json"])
    result = io.StringIO()
    with redirect_stdout(result):
        handler.run(args, cli.output)
    return json.loads(result.getvalue())["rows"][0]


class LocalAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = list(examples())
        cls.refs = {}
        for age in (15, 80):
            for paths, _, _, t0 in cls.inputs:
                cls.refs[age, t0] = cli_sample(age, paths)
                gc.collect()
        cls.session = api.Session()

    def check_early(self, result, row):
        v, c = row["v3_plus"], row["cash15"]
        self.assertEqual(result.clock, tuple(c["clock"]))
        self.assertEqual(result.fee_bps, c["fee_bps"])
        self.assertEqual(result.cash_weights_precede_launch, c["weights_precede_launch"])
        self.assertEqual(result.policy_state, v["policy"]["state"])
        self.assertEqual(result.policy_reason, v["policy"]["reason"])
        self.assertEqual(result.policy_source, "v3")
        self.assertEqual(result.policy_stake_nanoton, row["v3"]["policy"]["stake_nanoton"])
        self.assertEqual(result.policy_weights_precede_launch, row["v3"]["weights_precede_launch"])
        self.assertEqual(result.plus_weights_precede_launch, v["weights_precede_launch"])
        self.assertEqual(result.coverage_warning, v["diagnostics"]["coverage_warning"])
        self.assertIsNone(result.demand)
        for q in result.profiles:
            x = c["by_nanoton"][str(q.stake_nanoton)]
            self.assertTrue(q.available)
            self.assertIsNone(q.grid)
            self.assertIsNone(q.payoff)
            self.assertEqual(q.p_positive, x["p_positive"])
            self.assertEqual(q.p_loss20, x["p_loss20"])
            self.assertEqual(q.p_miss, x["p_ordinary_miss"])
            self.assertEqual(q.p_writeoff, x["p_writeoff"])
            self.assertEqual(q.mean_capped_roi, x["mean_capped_roi"])
            decision = row["v3"]["by_nanoton"][str(q.stake_nanoton)]
            self.assertEqual(q.policy_capped_roi, decision["expected_capped_roi"])
            self.assertEqual(q.policy_coherent, decision["coherent"])
            original = v["by_nanoton"][str(q.stake_nanoton)]
            self.assertEqual(q.marginals_consistent, original["marginals_consistent"])
            self.assertEqual(q.cash.p_net20, x["p_net20"])
            self.assertEqual(q.cash.quantiles_nanoton, tuple(x["quantiles_nanoton"]))
            self.assertEqual(q.cash.same_fee_hits, x["same_fee_hits"])
            self.assertEqual(q.cash.same_fee_n, x["same_fee_n"])

    def check_late(self, result, row):
        self.assertEqual(result.clock, tuple(row["clock"]))
        self.assertEqual(result.fee_bps, row["fee_bps"])
        self.assertEqual(result.grid_rule_precedes_launch, row["training_and_rule_before_launch"])
        self.assertEqual(result.payoff_precedes_launch, row["combination_precedes_launch"])
        self.assertEqual(result.group, row["group"])
        self.assertIsNone(result.policy_state)
        self.assertIsNone(result.policy_source)
        self.assertIsNone(result.policy_stake_nanoton)
        self.assertIsNone(result.policy_weights_precede_launch)
        self.assertIsNone(result.plus_weights_precede_launch)
        for name, value in result.as_dict()["demand"].items():
            self.assertEqual(value, row["demand"][name])
        for q in result.profiles:
            key = str(q.stake_nanoton)
            g, p = row["by_nanoton"][key], row["payoff"][key]
            self.assertIsNone(q.policy_capped_roi)
            self.assertIsNone(q.policy_coherent)
            self.assertIsNone(q.marginals_consistent)
            self.assertTrue(q.available)
            self.assertIsNone(q.cash)
            self.assertEqual(q.p_positive, g["positive"])
            self.assertEqual(q.p_loss20, g["loss20"])
            self.assertEqual(q.p_miss, g["miss"])
            self.assertEqual(q.p_writeoff, g["unresolved"])
            self.assertEqual(q.mean_capped_roi, p["mean"])
            self.assertEqual(q.grid.p_nominal20, g["nominal20"])
            self.assertEqual(q.grid.p_loss_known_joint, g["loss_known_joint"])
            self.assertEqual(q.grid.on_boundary, tuple(g["on_boundary"]))
            for name in ("status", "flat_net_nt", "break_even_nt", "payment_plus20_nt"):
                self.assertEqual(
                    getattr(q.grid.single_buy, name), g["single_buy_scenario"].get(name)
                )
            for name in (
                "given_win",
                "given_nonwin_cost",
                "break_even_probability_at_same_severities",
                "sensitivity_excluding_unknown",
                "positive_samples",
                "effective_positives",
            ):
                self.assertEqual(getattr(q.payoff, name), p[name])

    def test_exact_cli_values(self):
        for _, pages, pins, t0 in self.inputs:
            for age in (15, 80):
                with self.subTest(age=age, t0=t0):
                    ref = self.refs[age, t0]
                    self.assertFalse(ref["over_budget"])
                    result = self.session.forecast(
                        *pages,
                        age=age,
                        covered_until_utc_exclusive=t0 + age,
                        expected_pages=pins,
                        expected_token_sha256=ref["token_sha256"],
                    )
                    self.assertTrue(result.available)
                    self.assertIsNone(result.reason)
                    self.assertEqual(result.activation_utc, t0)
                    self.assertEqual(result.token_sha256, ref["token_sha256"])
                    self.assertEqual(tuple(q.stake_nanoton for q in result.profiles), api.SIZES)
                    self.assertFalse(
                        result.execution_allowed
                        or result.trading_signal
                        or result.input_completeness_verified
                    )
                    self.assertTrue(result.research_only)
                    (self.check_early if age == 15 else self.check_late)(result, ref)

    def test_bytes_only_and_invalid_pages(self):
        paths, pages, pins, t0 = self.inputs[0]
        f, p = pages
        dup = b'{"transactions":[],"transactions":[]}'
        for age in (15, 80):
            cut = {"age": age, "covered_until_utc_exclusive": t0 + age}
            for x, y in (
                paths,
                (bytearray(f), p),
                (f, memoryview(p)),
                (p, f),
                (f, b""),
                (f, b"bad"),
                (f, p + p),
                (f, dup),
                (f, self.inputs[1][1][1]),
            ):
                with self.subTest(age=age, types=(type(x).__name__, type(y).__name__)):
                    self.check_failure(self.session.forecast(x, y, **cut), "invalid_evidence")
            self.check_failure(
                self.session.forecast(f, p, **cut, expected_pages=pins[::-1]),
                "page_checksum_mismatch",
            )
            self.check_failure(
                self.session.forecast(f, p, **cut, expected_pages=("bad",)), "invalid_page_pins"
            )
            self.check_failure(
                self.session.forecast(f, p, **cut, expected_pages=("x" * 64, pins[1])),
                "invalid_page_pins",
            )
            self.check_failure(
                self.session.forecast(f, p, **cut, expected_token_sha256="0" * 64), "token_mismatch"
            )

    def check_failure(self, result, reason):
        self.assertFalse(result.available or result.trading_signal or result.execution_allowed)
        self.assertEqual(result.reason, reason)
        self.assertIsNone(result.demand)
        self.assertIsNone(result.policy_state)
        self.assertIsNone(result.policy_stake_nanoton)
        self.assertIsNone(result.policy_source)
        self.assertEqual(len(result.profiles), 4)
        for v in result.profiles:
            self.assertFalse(v.available)
            self.assertEqual(v.reason, reason)
            self.assertIsNone(v.p_positive)
            self.assertIsNone(v.mean_capped_roi)
            self.assertIsNone(v.policy_capped_roi)
            self.assertIsNone(v.policy_coherent)
            self.assertIsNone(v.cash)
            self.assertIsNone(v.grid)
            self.assertIsNone(v.payoff)

    def test_cutoff_and_age(self):
        _, pages, _, t0 = self.inputs[0]
        for age in (15, 80):
            for wrong in (t0 + 95 - age, t0 + age - 1, t0 + age + 1):
                self.check_failure(
                    self.session.forecast(*pages, age=age, covered_until_utc_exclusive=wrong),
                    "cutoff_mismatch",
                )
            self.check_failure(
                self.session.forecast(*pages, age=age, covered_until_utc_exclusive=True),
                "invalid_cutoff",
            )
        for age in (0, 15.0, True, 16, 85):
            with self.assertRaises(ValueError):
                self.session.forecast(*pages, age=age, covered_until_utc_exclusive=t0 + 15)

    def test_uncompressed_and_immutable(self):
        _, pages, _, t0 = self.inputs[0]
        raw = tuple(map(gzip.decompress, pages))
        for age in (15, 80):
            cut = {"age": age, "covered_until_utc_exclusive": t0 + age}
            a = self.session.forecast(*pages, **cut)
            b = self.session.forecast(*raw, **cut)
            self.assertTrue(a.available)
            self.assertEqual(a, b)
            with self.assertRaises(FrozenInstanceError):
                a.execution_allowed = True
            doc = a.as_dict()
            self.assertTrue(json.loads(json.dumps(doc, allow_nan=False))["available"])
            doc["profiles"][0]["p_positive"] = -1
            self.assertEqual(self.session.forecast(*pages, **cut), b)

    def test_late_transaction_and_invalid_finality(self):
        _, (f, p), _, t0 = self.inputs[0]
        for age in (15, 80):
            cut = {"age": age, "covered_until_utc_exclusive": t0 + age}
            for key, value in (("now", t0 + age), ("emulated", True), ("finality", "pending")):
                obj = json.loads(gzip.decompress(p))
                max(obj["transactions"], key=lambda x: int(x["lt"]))[key] = value
                self.check_failure(
                    self.session.forecast(f, json.dumps(obj).encode(), **cut), "invalid_evidence"
                )

    def test_base_release_gate(self):
        _, pages, _, t0 = self.inputs[0]
        adapters = self.session._early._model._adapter, self.session._late.adapter
        for age, (port, _) in zip((15, 80), adapters, strict=True):
            gate = SimpleNamespace(ISSUED_NS=t0 * 10**9 + 1)
            engine = SimpleNamespace(local=port._engine.local, pattern=gate)
            with patch.object(port, "_engine", engine):
                result = self.session.forecast(
                    *pages, age=age, covered_until_utc_exclusive=t0 + age
                )
            self.check_failure(result, "before_base_release")

    def test_timeout_boundary(self):
        _, pages, _, t0 = self.inputs[0]
        for age in (15, 80):
            cut = {"age": age, "covered_until_utc_exclusive": t0 + age}
            with patch.object(api, "perf_counter_ns", side_effect=[0, second.LIMIT]):
                self.assertTrue(self.session.forecast(*pages, **cut).available)
            with patch.object(api, "perf_counter_ns", side_effect=[0, second.LIMIT + 1]):
                self.check_failure(self.session.forecast(*pages, **cut), "local_timeout")

    def test_selection_is_not_the_cash_argmax(self):
        from copy import deepcopy

        row = deepcopy(self.refs[15, self.inputs[0][-1]])
        parent, plus, cash = row["v3"], row["v3_plus"], row["cash15"]
        parent["weights_precede_launch"] = True
        plus["weights_precede_launch"] = False
        for i, size in enumerate(api.SIZES):
            key = str(size)
            # The best ROI is incoherent. The next two tie. The cash ranking
            # prefers the largest size, which must not affect the policy.
            score = parent["by_nanoton"][key]
            score.update(expected_capped_roi=(0.3, 0.1, 0.1, -0.2)[i], coherent=i != 0)
            cash["by_nanoton"][key]["mean_capped_roi"] = (-0.2, -0.1, 0.2, 0.4)[i]
        plus["by_nanoton"][str(api.SIZES[1])]["marginals_consistent"] = False
        parent["policy"] = kernel.decision(parent["by_nanoton"])
        plus["policy"] = dict(parent["policy"])
        result = api._early(row)
        self.assertEqual(result.policy_state, "watch")
        self.assertEqual(result.policy_stake_nanoton, 500_000_000)
        self.assertTrue(result.policy_weights_precede_launch)
        self.assertFalse(result.plus_weights_precede_launch)
        selected = result.as_dict()["profiles"][1]
        self.assertEqual(selected["policy_capped_roi"], 0.1)
        self.assertEqual(selected["mean_capped_roi"], -0.1)
        self.assertTrue(selected["policy_coherent"])
        self.assertFalse(selected["marginals_consistent"])
        self.assertFalse(result.trading_signal or result.execution_allowed)
        plus["policy"]["stake_nanoton"] = api.SIZES[-1]
        with self.assertRaisesRegex(RuntimeError, "policy disagree"):
            api._early(row)
        parent["policy"] = dict(plus["policy"])
        with self.assertRaisesRegex(RuntimeError, "unusable watch"):
            api._early(row)
        plus["policy"]["state"] = "skip"
        parent["policy"] = dict(plus["policy"])
        with self.assertRaisesRegex(RuntimeError, "state or stake"):
            api._early(row)

    def test_unavailable_profiles_and_zero(self):
        t0 = self.inputs[0][-1]
        late = self.refs[80, t0]
        self.check_failure(
            api._late(
                {**late, "reason": "other_fee", "by_nanoton": None, "payoff": None, "demand": None}
            ),
            "other_fee",
        )
        q = api._late({**late, "demand": {**late["demand"], "probability": 0.0}})
        self.assertTrue(q.available)
        self.assertEqual(q.demand.probability, 0.0)
        row = self.refs[15, t0]
        first = str(api.SIZES[0])
        cash = row["cash15"]
        panel = {**cash, "by_nanoton": {**cash["by_nanoton"], first: None}}
        missing = api._early({**row, "cash15": panel, "profiles": {first: {"status": "blocked"}}})
        self.assertTrue(missing.available)
        self.assertFalse(missing.profiles[0].available)
        self.assertEqual(missing.profiles[0].reason, "blocked")
        self.assertTrue(all(v.available for v in missing.profiles[1:]))


if __name__ == "__main__":
    unittest.main()
