"""Build and compare point-in-time templates without changing prior snapshots."""

from __future__ import annotations

import gzip
import io
import json
import sys
from contextlib import closing

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus as c
from tonml.core import digest, encode, read, require

from . import dataset as ds
from . import peers, train

OUT = ds.ROOT / "context"


def build(z):
    spec = ds.plan()
    require(digest(c.DB) == spec["source_db"], "Wrong source")
    ids = set(z.key)
    queue, state, matrix = [], {}, []
    cursor = 0

    def advance(stamp):
        nonlocal cursor
        while cursor < len(queue) and queue[cursor][0] <= stamp:
            ready, keys, values = queue[cursor]
            peers.observe(state, keys, ready, values)
            cursor += 1

    with closing(c.reader()) as db:
        for key, t, raw in db.execute(
            "SELECT launch, t0, input_json FROM prefix15 ORDER BY t0, launch"
        ):
            if key not in ids:
                continue
            i = len(matrix)
            require(
                key == z.key[i] and t + c.m.READY == z.ready[i], "Peer row mismatch"
            )
            advance(z.cut[i])
            groups = peers.groups(json.loads(raw))
            matrix.append(peers.features(state, groups, t))
            y = z.Y[i][:, z.events[i] >= 0].mean(axis=1)
            values = [*y[:5].tolist(), float((z.status[i] == 1).any())]
            queue.append((t + c.m.READY, groups, values))
    advance(c.END)
    require(cursor == len(matrix) == len(z.key), "Incomplete templates")
    buf = io.BytesIO()
    np.savez_compressed(buf, x=np.array(matrix))
    config = {
        "protocol": ds.PLAN,
        "layout": digest(peers.__file__),
        "state": c.once(OUT / "final.json.gz", gzip.compress(encode(state), mtime=0)),
        "x": c.once(OUT / "prior.npz", buf.getvalue()),
        "matured": cursor,
        "execution_allowed": False,
    }
    print(
        "summary",
        c.once(OUT / "manifest.json", encode(config, pretty=True)),
        len(state),
        flush=True,
    )


def extend(z):
    info = read(OUT / "manifest.json")
    require(
        info["layout"] == digest(peers.__file__)
        and info["protocol"] == ds.PLAN
        and info["x"] == digest(OUT / "prior.npz")
        and not info["execution_allowed"],
        "Changed templates",
    )
    with np.load(OUT / "prior.npz", allow_pickle=False) as f:
        extra = f["x"]
    require(
        extra.shape == (len(z.key), peers.WIDTH) and np.isfinite(extra).all(),
        "Template data",
    )
    z.views["peers"] = np.column_stack((z.views["intent"], extra)).astype(np.float32)
    z.views["templates"] = np.column_stack((z.views["base"], extra)).astype(np.float32)
    return z


SCREEN = {
    "peer_et": train.spec(view="peers", depth=17, leaf=6, features=36),
    "template_et": train.spec(view="templates", depth=17, leaf=6, features=36),
    "peer_dist": train.spec(view="peers", depth=16, leaf=12, features=32, center=True),
}


def run():
    z = ds.load()
    build(z)
    extend(z)
    for name, cfg in SCREEN.items():
        q, history = train.walk(z, cfg, 7, screen=True, label=name)
        train.store(name, cfg, q, history)
        score = train.compare(z, q, name)
        c.once(
            ds.ROOT / "screen" / name / "exploration.json", encode(score, pretty=True)
        )


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    with threadpool_limits(limits=1):
        run()
