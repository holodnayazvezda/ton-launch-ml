"""One immutable row of causal features per activation, without touching V3."""

from __future__ import annotations

import gzip
import io
import json
import sqlite3
import sys
from collections import deque
from contextlib import closing

import numpy as np

from ton_v2 import corpus as c
from ton_v2 import orders
from ton_v3 import context_train
from ton_v3 import dataset as ds
from tonml.core import digest, encode, read, require

from . import collect, plan, sources, visible
from .sources import HOME, ident

PIN = "586199435e874188707f798d10808ed2296bb31a98f40777f19c102af24d22c5"
MATRIX = HOME / "feature.npz"
MANIFEST = HOME / "matrix.json"
STATE = HOME / "context.json.gz"


def origin(txs, t):
    """First observed inbound, not proof of funding, identity or beneficial ownership."""
    row = txs[0]
    start = row["now"]
    inbound = row.get("in_msg") or {}
    source = inbound.get("source") or ""
    amount = int(inbound.get("value") or 0)
    require(0 < start <= txs[-1]["now"] < t and amount >= 0, "Premier clock")
    credited = (
        inbound.get("bounced") is False
        and row["end_status"] != "nonexist"
        and amount > 0
    )
    if not (credited and len(source) == 66 and source.startswith("0:")):
        source = ""
    if source:
        require(len(bytes.fromhex(source[2:])) == 32, "Unrecognized sender")
    return (
        t,
        start,
        ident(source) if source else "",
        amount if credited else 0,
        len(txs),
        any(x["end_status"] == "active" for x in txs),
        txs[-1]["now"] - start,
        sum(len(x["out_msgs"]) for x in txs),
        credited,
    )


def origins():
    verified = read(sources.BASE / "verified.json")
    require(
        verified["plan"] == collect.PIN and verified["wallets"] == 5561,
        "Unexpected wallet plan",
    )
    jobs, pin = sources.plan()
    require(pin == collect.PIN, "Wallet job pin")
    require(
        sum(job["first"] < c.END for job in jobs) == 5405, "Split by first encounter"
    )
    facts = {}
    from hashlib import sha256

    chain = sha256()
    with closing(sqlite3.connect(collect.DB.as_uri() + "?mode=ro", uri=True)) as db:
        for job in jobs:
            k = job["key"]
            lane, t, st, end, category, n, h, packed = db.execute(
                "select lane,cutoff,started,finished,category,n,sha,packed from pages where id=?",
                (k,),
            ).fetchone()
            raw = collect.decoded(packed, True)
            status, txs = collect.verify(job, raw)
            require(
                t == job["first"]
                and lane == job["lane"]
                and (category, n) == (status, len(txs))
                and sha256(raw).hexdigest() == h
                and st <= end,
                "Origin evidence mismatch",
            )
            chain.update(encode([k, t, h, lane, st, end]))
            if status == "verified" and t + visible.COOL <= c.END:
                facts[k] = origin(txs, t)
    require(chain.hexdigest() == verified["commitment"], "Changed evidence")
    return facts


def visible_claim(marks):
    return any(
        r.op == "creator_claim" and r.creator and not r.aborted and not r.filled
        for r in marks[0]
    )


def build():
    require(plan.lock() == PIN, "Unexpected design")
    book = origins()
    z = ds.load()
    path = c.BASE.parent / "intent/inputs.jsonl.gz"
    require(digest(path) == ds.plan()["intent"], "Unexpected requests")
    with gzip.open(path) as f:
        marks = {
            r["key"]: (r["t"], orders.from_marks(r["marks"]))
            for r in map(json.loads, f)
        }
    require(len(marks) == 14329, "Invalid roster")
    state = visible.initial()
    queue = deque()

    def advance(stamp):
        while queue and queue[0][0] + visible.COOL <= stamp:
            visible.update(state, queue.popleft())

    outputs = {
        k: [] for k in ("activity", "wallet", "instant", "burst", "fee", "claim")
    }
    keys = set(z.key)
    for k, px in sources.train_prefixes():
        roles = visible.parties(px)
        t = roles[0]
        stamp, req = marks.pop(k)
        require(t == stamp < c.END, "Timing mismatch")
        advance(t)
        if k in keys:
            i = len(outputs["fee"])
            require(z.key[i] == k and t + c.m.READY == z.ready[i], "Training order")
            outputs["activity"].append(visible.repeat_features(state, roles))
            outputs["wallet"].append(visible.wallet_features(book, roles))
            outputs["instant"].append(visible.wallet_features(book, roles, True))
            outputs["burst"].append(visible.burst_features(px, req))
            outputs["fee"].append(roles[4])
            outputs["claim"].append(visible_claim(req))
        queue.append(roles)
    advance(c.END)
    require(
        not marks and len(outputs["fee"]) == len(z.key), "Incomplete launch evidence"
    )
    x = {
        k: np.asarray(v, dtype={"fee": "<i4", "claim": "?"}.get(k, "<f4"))
        for k, v in outputs.items()
    }
    require(all(np.isfinite(v).all() for v in x.values()), "Undefined predictor inputs")
    buf = io.BytesIO()
    np.savez_compressed(buf, **x)
    visible_state = {
        "through": c.END,
        "cooldown": visible.COOL,
        "state": state,
        "book": book,
    }
    meta = {
        "design": PIN,
        "origins": digest(sources.BASE / "verified.json"),
        "transactions": read(sources.BASE / "verified.json")["commitment"],
        "context": c.once(STATE, gzip.compress(encode(visible_state), mtime=0)),
        "data": c.once(MATRIX, buf.getvalue()),
        "feature_definition": digest(visible.__file__),
        "dimensions": {k: list(v.shape) for k, v in x.items()},
        "snapshot_wallets": len(book),
        "first_wallet_known": int(x["wallet"][:, 0].sum()),
        "eager_known": int(x["instant"][:, 0].sum()),
        "prior_owner": int(x["activity"][:, 0].sum()),
        "marked": int(x["claim"].sum()),
        "execution_allowed": False,
    }
    print(c.once(MANIFEST, encode(meta, pretty=True)), meta, flush=True)
    return meta


def load():
    m = read(MANIFEST)
    require(
        m["design"] == digest(plan.PROTOCOL) == PIN
        and m["data"] == digest(MATRIX)
        and m["context"] == digest(STATE)
        and m["origins"] == digest(sources.BASE / "verified.json")
        and m["feature_definition"] == digest(visible.__file__)
        and not m["execution_allowed"],
        "Matrix lock",
    )
    z = context_train.extend(ds.load())
    with np.load(MATRIX, allow_pickle=False) as data:
        z.extra = {k: data[k] for k in data.files}
    require(
        {k: list(v.shape) for k, v in z.extra.items()} == m["dimensions"],
        "Auxiliary data shape",
    )
    return z


def project(z, name):
    v = z.views["peers"]
    base, context = v[:, :329], v[:, 329:]
    b, a, w = (
        z.extra[k]
        for k in ("burst", "activity", "instant" if name == "instant" else "wallet")
    )
    parts = {
        "base": [v],
        "repeats": [v, a],
        "wallet": [v, w],
        "burst": [v, b],
        "focused": [base[:, 168:], context, b, a, w],
        "compact": [base[:, :168], context, a, w],
        "all": [v, b, a, w],
        "instant": [v, b, a, w],
    }[name]
    x = np.ascontiguousarray(np.column_stack(parts), dtype=np.float32)
    for i in np.linspace(0, len(v) - 1, 37, dtype=int):
        r = visible.vector(
            name, base[i], context[i], tuple(b[i]), tuple(a[i]), tuple(w[i])
        )
        require(np.array_equal(x[i], r), "Feature schema differs at inference")
    require(np.isfinite(x).all(), "Non-finite column")
    z.views["plus"] = x
    return x


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    build()
    z = load()
    for name in sorted({v[0] for v in plan.ARMS.values()}):
        print(name, project(z, name).shape, flush=True)
