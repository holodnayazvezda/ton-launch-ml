"""Portable offline regression checks for the transaction-local Factory parser."""

from __future__ import annotations

import ast
import base64
import gzip
import inspect
import textwrap
import unittest
from copy import deepcopy

import ton_ml_indexed as idx
import ton_ml_latency as feed
import ton_verified_local as local
from ton_v2 import release
from ton_v3_plus import confirm as c

from . import factory_cells as cells


class _Reference(ast.NodeTransformer):
    """Undo exactly one new self argument and the explicit reader qualification."""

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            if node.attr == "deployment":
                return ast.Attribute(ast.Name("idx", ast.Load()), node.attr, ast.Load())
            if node.attr in ("checked_cell", "state_init", "read_body"):
                return ast.Name(node.attr, ast.Load())
            raise ValueError("Unexpected reader use")
        return self.generic_visit(node)


def _tree(fn):
    return ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]


def _raw(rows):
    return c._canonical({"transactions": rows})


class FactoryCells(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f, _, _ = release.rt.example_pairs()[1][0]
        cls.raw = f.read_bytes()
        cls.rows = c._decode(cls.raw)[0]
        cls.start = min(tx["now"] for tx in cls.rows)
        cls.end = max(tx["now"] for tx in cls.rows) + 1
        if len(cls.rows) != 2:
            raise ValueError("Embedded pair changed")

    def test_reference_ast_and_dependencies(self):
        for fn in (
            idx.read_body,
            idx.state_init,
            idx.deployment,
            feed.factory_candidates,
        ):
            with self.subTest(parser=fn.__name__):
                expected = _tree(fn)
                actual = _tree(getattr(cells._Reader, fn.__name__))
                self.assertEqual(actual.args.args.pop(0).arg, "self")
                self.assertEqual(
                    ast.dump(expected), ast.dump(_Reference().visit(actual))
                )
                for key in fn.__code__.co_names:
                    if key in fn.__globals__ and key not in (
                        "checked_cell",
                        "read_body",
                        "state_init",
                    ):
                        self.assertIs(fn.__globals__[key], getattr(cells, key))
        self.assertIs(cells.idx, feed.idx)
        self.assertIs(cells.local._envelope, local._envelope)
        for key in (
            "FACTORY",
            "BUY_EVENT",
            "SELL_EVENT",
            "MEME_CODE_HASH",
            "number",
            "address",
            "hexhash",
            "opcode",
            "successful",
        ):
            self.assertIs(getattr(idx, key), getattr(cells._Reader, key))

    def test_same_complete_deployments(self):
        for variant in (
            self.raw,
            _raw(self.rows),
            gzip.compress(_raw(self.rows[::-1])),
        ):
            ref = local._page(variant, idx, idx.FACTORY)
            rows, actual = cells.decode(variant, self.start, self.end)
            self.assertTrue(rows == ref and actual == feed.factory_candidates(ref))
            self.assertEqual(len(actual), 2)

    def test_outside_range_not_selectable(self):
        for a, b in ((self.start + 1, self.end), (self.start, self.end - 1)):
            rows, actual = cells.decode(self.raw, a, b)
            self.assertEqual(len(rows), 2)
            self.assertEqual(actual, {})
        rows = deepcopy(self.rows)
        rows[1]["description"]["destroyed"] = True
        with self.assertRaises(ValueError):
            cells.decode(_raw(rows), self.start, self.end - 1)

    def test_same_cell_but_fresh_cursor(self):
        reader = cells._Reader()
        f = self.rows[0]["in_msg"]["message_content"]
        item = reader.checked_cell(f)
        op = item.begin_parse().load_uint(32)
        again = reader.checked_cell(dict(f))
        self.assertIs(item, again)
        self.assertEqual(again.begin_parse().load_uint(32), op)
        self.assertIsNot(cells._Reader().checked_cell(f), item)
        self.assertIsNot(idx.checked_cell(f), item)

    def test_discard_cells_between_transactions(self):
        reader = cells._Reader()
        loop = reader.verified(self.rows)
        f = next(loop)["in_msg"]["message_content"]
        cell = reader.checked_cell(f)
        second = next(loop)["in_msg"]["message_content"]
        self.assertNotEqual(f["body"], second["body"])
        self.assertNotIn((f["body"], f["hash"]), reader._cells)
        self.assertIsNot(cell, reader.checked_cell(f))
        self.assertFalse(list(loop))
        self.assertFalse(reader._cells)

    def test_both_strings_must_match(self):
        reader = cells._Reader()
        first, second = (t["in_msg"]["message_content"] for t in self.rows)
        reader.checked_cell(first)
        for key in ("body", "hash"):
            with self.assertRaises(ValueError):
                reader.checked_cell({**first, key: second[key]})
        with self.assertRaises(ValueError):
            reader.checked_cell({**first, "hash": base64.b64encode(bytes(32)).decode()})

    def test_cache_limit_never_bypasses_checks(self):
        reader = cells._Reader()
        for i in range(16):
            raw = object()
            # Test only the occupancy limit. No preloaded value is looked up.
            reader._cells[("bad", str(i))] = raw
        f = self.rows[0]["in_msg"]["message_content"]
        self.assertIsNot(reader.checked_cell(f), reader.checked_cell(f))
        with self.assertRaises(ValueError):
            reader.checked_cell({**f, "body": "!"})
        self.assertEqual(len(reader._cells), 16)

    def test_page_wide_duplicate_message_detected(self):
        rows = deepcopy(self.rows)
        rows[1]["in_msg"]["hash"] = rows[0]["in_msg"]["hash"]
        self._bad(_raw(rows))

    def test_unrelated_corruption(self):
        for change in (
            lambda v: v.update(emulated=True),
            lambda v: v.update(finality="not_finalized"),
            lambda v: v.update(end_status="uninit"),
            lambda v: v["in_msg"].update(bounced=True),
            lambda v: v["in_msg"]["message_content"].update(body="!"),
            lambda v: v["in_msg"].update(opcode="0x0"),
            lambda v: v["account_state_after"].update(
                hash=v["account_state_before"]["hash"]
            ),
            lambda v: next(m for m in v["out_msgs"] if m.get("init_state"))[
                "init_state"
            ].update(body="!"),
        ):
            rows = deepcopy(self.rows)
            change(rows[0])
            self._bad(_raw(rows))

    def test_deployment_specific_failure(self):
        rows = deepcopy(self.rows)
        msg = next(m for m in rows[0]["out_msgs"] if m.get("init_state"))
        msg["destination"] = idx.FACTORY
        raw = _raw(rows)
        self.assertEqual(len(local._page(raw, idx, idx.FACTORY)), 2)
        self._bad(raw)

    def test_grammar_and_chain(self):
        raw = _raw(self.rows)
        for body in (
            raw[:-1] + b',"metadata":{},"metadata":{}}',
            raw[:-1] + b',"metadata":{"x":NaN}}',
            raw[:-1] + b',"address_book":[]}',
            raw[:-1] + b',"unknown":{}}',
            gzip.compress(raw) + gzip.compress(raw),
            gzip.compress(raw)[:-4],
            _raw([]),
            _raw([*self.rows, self.rows[0]]),
        ):
            self._bad(body)

    def _bad(self, raw):
        with self.assertRaises((ValueError, TypeError, KeyError)):
            ref = local._page(raw, idx, idx.FACTORY)
            feed.factory_candidates(ref)
        with self.assertRaises((ValueError, TypeError, KeyError)):
            cells.decode(raw, self.start, self.end)
