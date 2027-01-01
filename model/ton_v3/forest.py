"""Numerical inference only. JSON split tables contain no executable objects."""

from __future__ import annotations

import gzip
import json
import math
from array import array
from hashlib import sha256

from ton_v2 import market as m
from ton_v2 import orders, release
from tonml.core import DATA, read, require

from . import flow, peers

ROOT = DATA / "ton_fleet/model_v3"
SELECTED = "64a6c8b2dd06c9c5b3e15cc1c647d0e04d6fa77916663a735ac569bc8f2b0e88"
WIDTH = {
    "template_et": flow.BASE + peers.WIDTH,
    "peer_et": flow.BASE
    + len(flow.FLOW)
    + len(orders.NAMES)
    + len(orders.PHYSICAL)
    + peers.WIDTH,
}


def load_gz(file, expected):
    require(file == file.resolve(), "Indirect model path")
    raw = file.read_bytes()
    require(sha256(raw).hexdigest() == expected, "Modified model file")
    return json.loads(gzip.decompress(raw))


def load(path, stamp):
    info = read(path, stamp)
    spec = read(ROOT / "selection.json", SELECTED)
    require(
        info["selection"] == SELECTED
        and info["v2"] == release.BUNDLE
        and not info["execution_allowed"]
        and set(info["trees"]) == set(WIDTH)
        and info["cutoff"] == release.k.CUTOFF,
        "Wrong base version",
    )
    data = {}
    for arm, width in WIDTH.items():
        ensemble = load_gz(ROOT / "runtime" / (arm + ".json.gz"), info["trees"][arm])
        require(len(ensemble) == spec["arms"][arm]["count"], "Missing trees")
        for nodes, leaves in ensemble:
            require(len(nodes) + 1 == len(leaves), "Invalid tree")
            for i, (feat, split, left, right) in enumerate(nodes):
                require(
                    0 <= feat < width
                    and math.isfinite(split)
                    and all(
                        (-len(leaves) <= ptr < 0 or i < ptr < len(nodes))
                        for ptr in (left, right)
                    ),
                    "Corrupted split",
                )
            require(
                all(len(r) == 24 and all(map(math.isfinite, r)) for r in leaves),
                "Corrupted leaf",
            )
        data[arm] = ensemble
    state = load_gz(ROOT / "context/final.json.gz", info["peers"])
    require(
        all(v[0] <= info["cutoff"] and len(v) == 12 for v in state.values()),
        "Peer state exceeds cutoff",
    )
    return data, state


def predict_one(ensemble, x):
    # scikit-learn rounds inputs to float32 before comparing with float64 splits.
    x32 = array("f", x)
    output = [0.0] * 24
    for nodes, leaves in ensemble:
        idx = 0 if nodes else -1
        while idx >= 0:
            j, split, left, right = nodes[idx]
            idx = left if x32[j] <= split else right
        leaf = leaves[-1 - idx]
        for k, v in enumerate(leaf):
            output[k] += v
    result = [v / len(ensemble) for v in output]
    require(all(map(math.isfinite, result)), "Invalid forest forecast")
    return result


def evaluate(trees, state, roles, view):
    px = view["prefix"]
    t = px["launch"]["activation_utc"]
    require(t >= release.k.CUTOFF, "Use historical weights for older launches")
    parts = m.common(px, roles)
    previous = peers.features(state, peers.groups(px), t)
    terms = flow.vector(parts, px, orders.from_view(view), "intent")
    pair = {"template_et": terms[: flow.BASE] + previous, "peer_et": terms + previous}
    require(all(len(pair[k]) == WIDTH[k] for k in WIDTH), "Feature width")
    a, b = (predict_one(trees[k], pair[k]) for k in WIDTH)
    return [(u + v) * 0.5 for u, v in zip(a, b, strict=True)]
