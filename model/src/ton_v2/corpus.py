"""Build auditable features from the immutable first-15s database and the frozen daily forecasts."""

from __future__ import annotations

import argparse
import gzip
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import ton_final_core as core
import ton_final_history as history
import ton_final_runtime as runtime
from tonml.core import DATA, ROOT, digest, encode, read, require

from . import market as m

BASE = DATA / "ton_fleet/model_v2"
PROTOCOL = "3cce539cc479e9f124dadbf5a59a9bce5106681e57dba4c4bbbf621473c39663"
DB = DATA / "ton_fleet/dataset15/current/training.sqlite3"
PAYMENT_PIN = "0c0cac53f46ef6847ff5eeaeff3c570bf0bc363bf3c33229f308ea0477ef98a5"
END = 1798502400
EXTRA = 10_000_000
COST = EXTRA + core.TERMS["cost_nanoton"]
REFUSAL = 388_735
MILLION = 1_000_000


def offline(event, args):
    if event.startswith("socket."):
        raise RuntimeError("Network disabled for study")


def once(dst, raw):
    dst = Path(dst)
    require(dst.is_absolute() and dst.resolve() == dst, "Refuse indirect output")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        with dst.open("xb") as stream:
            stream.write(raw)
    require(
        dst.read_bytes() == raw,
        "An existing artifact differs. Use a new experiment directory.",
    )
    return digest(dst)


def protocol(*, full=False):
    spec = read(BASE / "protocol.json", PROTOCOL)
    require(
        not spec["execution_allowed"]
        and spec["cut"] == END
        and spec["latency_ms"] == 40,
        "Protocol",
    )
    if full:
        for name, h in spec["baseline"].items():
            path = ROOT / name
            require(
                path.resolve() == path and digest(path) == h,
                "Changed baseline: " + name,
            )
    return spec


def stressed(size, status, low):
    require(size in m.SIZES, "Unsupported principal")
    if status == "unknown":
        return -size - COST
    if status == "miss":
        return -REFUSAL
    require(
        status in ("strict", "bounded")
        and type(low) is int
        and low >= -size - core.TERMS["cost_nanoton"],
        "Empty payout interval",
    )
    return low - EXTRA


def proof():
    import ton_r2_tail15 as source

    require(source.plan()["fixed"] == PAYMENT_PIN, "Source pin")
    truth = source.corrected(source.plan())
    count = 0
    with closing(reader()) as db:
        for key, ready, amount, status, lo, hi, y in db.execute(
            "SELECT launch,available_at,stake_nt,ordinary_status,ordinary_low_nt,ordinary_high_nt,event_id FROM outcomes"
        ):
            q = truth[key]["ordinary"][str(amount)]
            require(
                (q.status, q.low, q.high, truth[key]["available"])
                == (status, lo, hi, ready),
                "Ledger mismatch",
            )
            if y is None:
                continue
            require(
                stressed(amount, status, lo) == source.risk.stress(q, amount)[0],
                "Conservative cash calculation",
            )
            count += 1
    require(count == 46499, "Payout coverage")
    return count


def reader():
    db = sqlite3.connect(DB.as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("pragma query_only=ON")
    db.execute("pragma trusted_schema=OFF")
    return db


@dataclass(slots=True)
class Corpus:
    x: np.ndarray
    v: np.ndarray
    stake: np.ndarray
    y: np.ndarray
    pnl: np.ndarray
    status: np.ndarray
    launch: np.ndarray
    moment: np.ndarray
    issuer: np.ndarray
    key: np.ndarray
    cutoff: np.ndarray
    latest: np.ndarray

    @property
    def weight(self):
        return 1.0 / np.bincount(self.launch)[self.launch]

    @property
    def roi(self):
        return self.pnl / np.array(m.SIZES)[self.stake]

    @property
    def target(self):
        return np.minimum(1.0, self.roi)

    @property
    def active(self):
        return np.flatnonzero(np.bincount(self.launch, minlength=len(self.moment)))

    @property
    def rowcut(self):
        return self.cutoff[self.launch]

    @property
    def ready(self):
        return self.moment[self.launch] + m.READY

    def check(self):
        distinct = np.unique(self.rowcut)
        n = len(self.y)
        require(
            len(self.moment)
            == len(self.issuer)
            == len(self.key)
            == len(self.cutoff)
            == 9888
            and len(set(self.key)) == 9888
            and np.all(np.diff(self.moment) >= 0),
            "Calendar",
        )
        require(
            n == 30937
            and len(self.active) == 7735
            and len(distinct) == 154
            and self.ready.max() <= END
            and np.all(self.latest <= self.rowcut)
            and np.all(self.ready > self.rowcut),
            "Lookahead",
        )
        require(
            np.all(np.diff(self.launch * 4 + self.stake) > 0)
            and len(set(self.issuer)) == 2041,
            "Deployment and amount order",
        )
        require(
            self.x.shape == (n, len(m.NAMES))
            and self.v.shape == (n, 7)
            and np.isfinite(self.x).all()
            and np.all(self.v > 0)
            and np.allclose(self.v.sum(1), 1, rtol=0, atol=1e-11),
            "Matrix",
        )
        require(
            len(np.unique(self.launch[self.y >= 5])) == 157
            and np.all(self.pnl >= -np.array(m.SIZES)[self.stake] - COST),
            "Targets",
        )
        return self

    def summary(self):
        return {
            "calendar": len(self.moment),
            "open_launches": len(self.active),
            "open_amounts": len(self.y),
            "daily_folds": len(np.unique(self.rowcut)),
            "features": len(m.NAMES),
            "counts": np.bincount(self.y, minlength=7).tolist(),
            "cash_counts": np.bincount(self.status, minlength=3).tolist(),
            "min_gap_s": int((self.moment[self.launch] - self.latest).min()),
        }


def targets(db):
    groups = defaultdict(dict)
    for key, t, at, amount, y, cohort, status, lo in db.execute(
        "SELECT launch,t0,available_at,stake_nt,event_id,cohort,ordinary_status,ordinary_low_nt FROM outcomes "
        "WHERE cohort!='outside' AND event_id IS NOT NULL ORDER BY t0,launch,stake_nt"
    ):
        j = m.SIZES.index(amount)
        require(
            at == t + m.READY <= END and j not in groups[key] and y in range(7),
            "Targets",
        )
        cash = stressed(amount, status, lo)
        groups[key][j] = (
            y,
            cash,
            0 if status == "miss" else 1 if status == "unknown" else 2,
            cohort,
        )
    require(
        len(groups) == 11624 and sum(map(len, groups.values())) == 46491, "Training set"
    )
    return groups


def outcome_bits(observations):
    return tuple(
        int(any(values))
        for values in (
            (y >= 5 for y, _, _, _ in observations),
            (y == 2 for y, _, _, _ in observations),
            (v > 0 for _, v, _, _ in observations),
            (s == 1 for _, _, s, _ in observations),
            (s == 0 for _, _, s, _ in observations),
        )
    )


def data():
    import json

    rows = history.tape()
    index = {r.key: i for i, r in enumerate(rows)}
    with closing(reader()) as db:
        labels = targets(db)
        entries = [
            (key, t, owner, json.loads(px))
            for key, t, owner, px in db.execute(
                "SELECT launch,t0,issuer_id,input_json FROM prefix15 ORDER BY t0,launch"
            )
            if key in labels
        ]
    pending = []
    prefixes = {}
    for k, t, issuer, px in entries:
        meta = m.actors(px)
        require(
            meta[0] == issuer
            and m.token(px["launch"]["account"]) == k
            and t == px["launch"]["activation_utc"],
            "Actor identity",
        )
        current = labels[k]
        require(
            all((k in index) == (s[3] == "oos") for s in current.values()),
            "Warmup row joined to forecast",
        )
        pending.append(
            (t + m.READY, k, issuer, meta[1], outcome_bits(current.values()))
        )
        if k in index:
            prefixes[k] = px, meta
    require(len(pending) == 11624 and len(prefixes) == 7735, "Observation counts")
    state = m.empty_state()
    p = 0

    def advance(cut):
        nonlocal p
        while p < len(pending) and pending[p][0] <= cut:
            ready, _, owner, buyers, bits = pending[p]
            m.learn(state, owner, buyers, ready, bits)
            p += 1
        require(
            p
            and pending[p - 1][0] <= cut
            and (p == len(pending) or pending[p][0] > cut),
            "History clock",
        )
        return pending[p - 1][0]

    x, v, y, stake, launch, amounts, status, latest = [], [], [], [], [], [], [], []
    for i, row in enumerate(rows):
        if not any(row.cells):
            require(row.key not in labels, "No base forecast")
            continue
        newest = advance(row.cut)
        px, meta = prefixes[row.key]
        require(
            row.t0 == px["launch"]["activation_utc"]
            and m.fm.day_cut(row.t0) == row.cut,
            "Misaligned clocks",
        )
        context = m.common(px, state, meta)
        for j, cell in enumerate(row.cells):
            if cell is None:
                require(j not in labels[row.key], "Blocked")
                continue
            target, cash, flag, _ = labels[row.key][j]
            require(
                cell[0] == target and abs(sum(cell[2][5:]) - cell[1]) <= 1e-13,
                "Different historical comparator",
            )
            x.append(m.signals(context, m.SIZES[j], cell[2]))
            v.append(cell[2])
            y.append(target)
            stake.append(j)
            launch.append(i)
            amounts.append(cash)
            status.append(flag)
            latest.append(newest)
    advance(END)
    require(p == len(pending), "Rows unavailable at publication")
    columns = [
        x,
        v,
        stake,
        y,
        amounts,
        status,
        launch,
        [r.t0 for r in rows],
        [r.author for r in rows],
        [r.key for r in rows],
        [r.cut for r in rows],
        latest,
    ]
    return Corpus(*map(np.asarray, columns)).check(), state


def load():
    path = BASE / "corpus"
    spec = read(path / "manifest.json")
    require(
        spec["protocol"] == PROTOCOL
        and spec["features"] == digest(m.__file__)
        and spec["code"] == digest(__file__)
        and spec["matrix"] == digest(path / "oof.npz"),
        "Changed feature dataset",
    )
    with np.load(path / "oof.npz", allow_pickle=False) as db:
        return Corpus(**dict(db)).check()


def build():
    import io
    from dataclasses import asdict

    protocol(full=True)
    audited = proof()
    result, state = data()
    path = BASE / "corpus"
    buff = io.BytesIO()
    np.savez_compressed(buff, **asdict(result))
    matrix = once(path / "oof.npz", buff.getvalue())
    memory = once(
        path / "roles.json.gz", gzip.compress(encode(state), compresslevel=6, mtime=0)
    )
    doc = {
        "schema": "ton-v2-corpus-1",
        "protocol": PROTOCOL,
        "matrix": matrix,
        "features": digest(m.__file__),
        "fields": m.NAMES,
        "code": digest(__file__),
        "base": runtime.MODEL,
        "history": history.PIN,
        "memory": memory,
        "counts": result.summary(),
        "actors": {k: len(v) for k, v in state.items()},
        "matured_by": END,
        "cash_proof": audited,
        "execution_allowed": False,
    }
    pin = once(path / "manifest.json", encode(doc, pretty=True))
    print(pin, doc["counts"], doc["actors"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--build", action="store_true", required=True)
    parser.parse_args()
    sys.addaudithook(offline)
    build()
