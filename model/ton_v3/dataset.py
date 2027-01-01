"""Rebuild or replay the compact joint token matrix. Strictly offline."""

from __future__ import annotations

import gzip
import io
import json
import sys
from contextlib import closing

import numpy as np

from ton_v2 import corpus as c
from ton_v2 import market as m
from ton_v2 import orders, refit, release
from tonml.core import digest, encode, read, require

from . import flow

ROOT = c.BASE.parent / "model_v3"
PLAN = "a99917517e1424bc462434f0746c92c1a328473d489919bb9b89e56e9155b466"
MATRIX = ROOT / "tokens.npz"
SIZES = np.asarray(m.SIZES)
TARGETS = ("roi", "risk", "gain", "failed", "green", "robust")
ENDS = {
    "base": flow.BASE,
    "flow": flow.BASE + len(flow.FLOW),
    "intent": flow.BASE + len(flow.FLOW) + len(orders.NAMES) + len(orders.PHYSICAL),
}


def plan():
    doc = read(ROOT / "protocol.json", PLAN)
    require(
        doc["v2"] == release.BUNDLE
        and doc["cutoff"] == c.END
        and not doc["execution_allowed"],
        "Unrecognized research design",
    )
    return doc


def source():
    spec = plan()
    _, d, warm = refit.source(release.payload()[0])
    predictions = refit.matrix(
        c.BASE / "runtime/oof_predictions.npz", spec["v2_oof"]
    ).forecasts
    require(predictions.shape == (4, len(d.stake)), "V2 fold forecasts")
    return d, warm, predictions


def build():
    spec = plan()
    _d, w, _ = source()
    path = c.BASE.parent / "intent/inputs.jsonl.gz"
    require(
        digest(c.DB) == spec["source_db"] and digest(path) == spec["intent"],
        "Training source changed",
    )
    with gzip.open(path, "rb") as f:
        requests = {
            r["key"]: (r["t"], orders.from_marks(r["marks"]))
            for r in map(json.loads, f)
        }
    with closing(c.reader()) as db:
        truth = c.targets(db)
        prefix = db.execute(
            "SELECT launch, t0, issuer_id, input_json FROM prefix15 ORDER BY t0,launch"
        )
        n = len(truth)
        X = np.empty((n, ENDS["intent"]), dtype="<f8")
        events = np.full((n, 4), -1, dtype="i1")
        status = np.full_like(events, -1)
        keys, issuers, queue = [], [], []
        prior = m.empty_state()
        cursor = 0
        latest = np.zeros(n, dtype="i8")
        for key, t, owner, raw in prefix:
            if key not in truth:
                continue
            i = len(keys)
            px = json.loads(raw)
            launch = px["launch"]
            stamp, marks = requests.pop(key)
            require(
                t == launch["activation_utc"] == stamp
                and m.token(launch["account"]) == key
                and m.token(launch["request_sender"]) == owner,
                "Unmatched request or identity",
            )
            for event, order in zip(
                px["events"], (r for r in marks[0] if r.filled), strict=True
            ):
                require(
                    event["event_utc"] == t + order.age
                    and (order.op == "init" or order.op == event["side"])
                    and event[
                        "jetton_raw" if event["side"] == "buy" else "quote_nanoton"
                    ]
                    == order.output,
                    "Unmatched fill",
                )
            cut = m.fm.day_cut(t)
            while cursor < len(queue) and queue[cursor][0] <= cut:
                settled, issuer, buyers, labels = queue[cursor]
                m.learn(prior, issuer, buyers, settled, labels)
                cursor += 1
            latest[i] = queue[cursor - 1][0] if cursor else 0
            meta = m.actors(px)
            parts = m.common(px, prior, meta)
            X[i] = flow.vector(parts, px, marks, "intent")
            keys.append(key)
            issuers.append(owner)
            for j, (event, money, flag, _) in truth[key].items():
                events[i, j], status[i, j] = event, flag
            queue.append(
                (t + m.READY, owner, meta[1], c.outcome_bits(truth[key].values()))
            )
    require(
        len(keys) == n == 11624 and np.array_equal(w.x[w.j == 0], X[:, : flow.BASE]),
        "The original 168 point-in-time features failed to reproduce",
    )
    require(
        np.array_equal(w.ready[w.j == 0], [row[0] for row in queue]),
        "Different token clock",
    )
    content = io.BytesIO()
    np.savez_compressed(
        content,
        x=X,
        events=events,
        status=status,
        key=np.asarray(keys),
        issuer=np.asarray(issuers),
        latest=latest,
    )
    record = {
        "schema": "v3-one-row-per-launch",
        "plan": PLAN,
        "columns": ENDS,
        "flow_module": digest(flow.__file__),
        "orders_module": digest(orders.__file__),
        "matrix": c.once(MATRIX, content.getvalue()),
        "execution_allowed": False,
    }
    print(c.once(ROOT / "tokens.json", encode(record, pretty=True)), record, flush=True)
    load()


def load():
    d, w, estimates = source()
    doc = read(ROOT / "tokens.json")
    require(
        doc["plan"] == PLAN
        and doc["flow_module"] == digest(flow.__file__)
        and doc["orders_module"] == digest(orders.__file__)
        and doc["columns"] == ENDS
        and not doc["execution_allowed"],
        "Feature drift",
    )
    z = refit.matrix(MATRIX, doc["matrix"])
    z.ready = w.ready[w.j == 0]
    z.cut = np.array([m.fm.day_cut(int(stamp - m.READY)) for stamp in z.ready])
    z.lookup = w.id[w.order]
    z.j = d.stake
    z.complete = (z.events >= 0).all(axis=1)
    z.mature = z.ready[z.complete]
    require(
        z.x.shape == (11624, ENDS["intent"])
        and np.isfinite(z.x).all()
        and z.complete.sum() == 11621
        and np.all(np.diff(z.ready) >= 0)
        and (z.latest <= z.cut).all()
        and (z.cut < z.ready).all()
        and (z.ready <= c.END).all()
        and np.array_equal(z.x[:, : flow.BASE], w.x[w.j == 0])
        and np.array_equal(z.key[z.lookup], d.key[d.launch])
        and np.array_equal(z.ready[z.lookup], d.ready)
        and np.array_equal(z.cut[z.lookup], d.rowcut)
        and np.array_equal(z.events[z.lookup, z.j], d.y)
        and np.array_equal(z.status[z.lookup, z.j], d.status),
        "Misaligned forecasts",
    )
    pnl = np.zeros_like(z.events, dtype="i8")
    pnl[w.id, w.j] = w.pnl
    z.flat = np.zeros_like(pnl, dtype=float)
    z.flat[w.id, w.j] = w.cash
    z.Y = np.stack(
        (
            np.minimum(1, pnl / SIZES),
            5 * pnl <= -SIZES,
            z.events >= 5,
            z.events == 0,
            pnl > 0,
            z.events == 6,
        ),
        axis=1,
    )
    z.target = z.Y[z.lookup, :, z.j].T
    z.old = np.stack((estimates[1], estimates[3], d.v[:, 5] + d.v[:, 6], d.v[:, 0]))
    z.ds = d
    z.views = {
        mode: np.ascontiguousarray(z.x[:, :end], dtype=np.float32)
        for mode, end in ENDS.items()
    }
    require(
        np.array_equal(z.target[0], d.target)
        and np.array_equal(z.target[1], d.tail)
        and np.isfinite(z.Y[z.complete]).all(),
        "Inconsistent economic outcomes",
    )
    return z


def folds(z, stride=1, until=c.END):
    """Pool adjacent dates only for research, using the earliest cut of each group."""
    calendar = z.ds.rowcut
    cuts = np.unique(calendar[calendar < until])
    for pos in range(0, len(cuts), stride):
        group = cuts[pos : pos + stride]
        cut = int(group[0])
        fit = np.flatnonzero(z.complete & (z.ready <= cut))
        take = np.flatnonzero((group[0] <= calendar) & (calendar <= group[-1]))
        test, back = np.unique(z.lookup[take], return_inverse=True)
        require(
            len(fit)
            and z.ready[fit].max() <= cut < z.ready[test].min()
            and np.intersect1d(fit, test).size == 0,
            "Training leakage",
        )
        yield cut, fit, test, take, back


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    build()
