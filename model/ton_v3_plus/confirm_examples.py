"""Read-only historical data. Simulated receipt times for API tests only."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from hashlib import sha256

from ton_v2.release import rt
from tonml.core import require

from .confirm import NS, Page, Pages, Receipt, RepeatGuard


def decode(blob):
    return json.loads(gzip.decompress(blob) if blob[:2] == b"\x1f\x8b" else blob)


def page(raw, offset=0):
    return Page(offset, raw, sha256(raw).hexdigest())


def single(raw):
    return Pages((page(raw),))


def pack(rows, *, compressed=False, decorate=False):
    doc = {"transactions": rows}
    if decorate:
        doc["address_book"] = {"arbitrary": "metadata"}
        doc["metadata"] = {"capture": {"sequence": 9}}
        doc["transactions"] = [dict(reversed(tuple(v.items()))) for v in rows]
    raw = json.dumps(doc, ensure_ascii=True, allow_nan=False).encode()
    return gzip.compress(raw, compresslevel=3, mtime=1) if compressed else raw


def split(blob, limit=1, desc=False):
    txs = sorted(decode(blob)["transactions"], key=lambda x: int(x["lt"]), reverse=desc)
    out = []
    for offset in range(0, len(txs) + 1, limit):
        rows = txs[offset : offset + limit]
        out.append(page(pack(rows, compressed=True, decorate=True), offset))
    return Pages(tuple(out), limit, "desc" if desc else "asc")


def stamp(c, n, *, age=None):
    base = (c.t0 + (age if age is not None else c.age)) * NS
    asked = base + (n - 1) * 200_000_000 + 1_000_000
    return Receipt(n, asked, asked + 10_000_000)


def new(model, c, age=None):
    age = c.age if age is None else age
    return RepeatGuard(
        model,
        age=age,
        covered_until_utc_exclusive=c.t0 + age,
        expected_token_sha256=c.token,
    )


@dataclass(frozen=True, slots=True, repr=False)
class Snapshot:
    token: str
    t0: int
    factory: Pages
    master: Pages
    age: int = 15


def fixtures():
    docs = rt.examples()
    require(
        len(docs) == 12
        and all(
            1798416000 <= v["prefix"]["launch"]["activation_utc"] < 1798761600
            for v in docs
        ),
        "Different fixtures",
    )
    result = {}
    pairs = rt.example_pairs()
    for i, rec in enumerate(docs):
        f, m, pins = pairs[i // 3][i % 3]
        launch = rec["prefix"]["launch"]
        token = sha256(launch["account"].upper().encode()).hexdigest()
        factory, master = f.read_bytes(), m.read_bytes()
        require(
            (sha256(factory).hexdigest(), sha256(master).hexdigest()) == pins,
            "Pinned raw examples",
        )
        result[i + 1] = Snapshot(
            token,
            launch["activation_utc"],
            Pages.single(factory, pins[0]),
            Pages.single(master, pins[1]),
        )
    return result
