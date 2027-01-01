from __future__ import annotations

import json
import math
import zlib

from model.engine.chain import transactions as idx


class _Reject(Exception):
    pass


def _need(condition, reason="invalid_evidence"):
    if not condition:
        raise _Reject(reason)


def _decode(raw, ceiling=idx.MAX_BODY):
    # Match the checked decoder's top-level grammar and reject trailing gzip
    # streams and duplicate fields, including when reassembling pagination.
    if raw.startswith(b"\x1f\x8b"):
        z = zlib.decompressobj(31)
        raw = z.decompress(raw, ceiling + 1)
        _need(
            z.eof and not z.unused_data and not z.unconsumed_tail, "invalid_compression"
        )
    _need(0 < len(raw) <= ceiling, "body_limit")

    def finite(x):
        val = float(x)
        _need(math.isfinite(val))
        return val

    doc = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=idx.unique,
        parse_constant=finite,
        parse_float=finite,
    )
    _need(
        type(doc) is dict
        and doc.keys() <= {"transactions", "metadata", "address_book"}
        and all(type(doc.get(k, {})) is dict for k in ("metadata", "address_book"))
    )
    rows = doc["transactions"]
    _need(type(rows) is list)
    return rows, len(raw)
