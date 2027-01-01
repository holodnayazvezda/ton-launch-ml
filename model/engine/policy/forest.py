"""Numerical inference only. JSON split tables contain no executable objects."""

from __future__ import annotations

import gzip
import json
import math
from array import array
from hashlib import sha256

from model.engine.baseline import payouts as release
from model.engine.common.artifacts import DATA, read, require
from model.engine.features import order_flow as flow
from model.engine.features import orders, peers
from model.engine.pricing import execution

ROOT = DATA / "policy"
SELECTED = "060095e2334de5239e2c34bb7f3225d38555535c17fb58a8c66e87690c164f7b"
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
        and info["cutoff"] == release.selection.CUTOFF,
        "Wrong base version",
    )
    forests = {}
    for arm, width in WIDTH.items():
        ensemble = load_gz(DATA / (arm + ".json.gz"), info["trees"][arm])
        require(len(ensemble) == spec["arms"][arm]["count"], "Missing trees")
        for nodes, leaves in ensemble:
            require(len(nodes) + 1 == len(leaves), "Invalid tree")
            for node_index, (feature_index, split, left, right) in enumerate(nodes):
                require(
                    0 <= feature_index < width
                    and math.isfinite(split)
                    and all(
                        (-len(leaves) <= child < 0 or node_index < child < len(nodes))
                        for child in (left, right)
                    ),
                    "Corrupted split",
                )
            require(
                all(
                    len(leaf) == 24 and all(map(math.isfinite, leaf)) for leaf in leaves
                ),
                "Corrupted leaf",
            )
        forests[arm] = ensemble
    state = load_gz(DATA / "peers.json.gz", info["peers"])
    require(
        all(v[0] <= info["cutoff"] and len(v) == 12 for v in state.values()),
        "Peer state exceeds cutoff",
    )
    return forests, state


def predict_one(ensemble, x):
    # scikit-learn rounds inputs to float32 before comparing with float64 splits.
    features_f32 = array("f", x)
    output = [0.0] * 24
    for nodes, leaves in ensemble:
        node_index = 0 if nodes else -1
        while node_index >= 0:
            feature_index, split, left, right = nodes[node_index]
            node_index = left if features_f32[feature_index] <= split else right
        leaf = leaves[-1 - node_index]
        for output_index, value in enumerate(leaf):
            output[output_index] += value
    result = [value / len(ensemble) for value in output]
    require(all(map(math.isfinite, result)), "Invalid forest forecast")
    return result


def evaluate(trees, state, roles, view):
    prefix = view["prefix"]
    activation_time = prefix["launch"]["activation_utc"]
    require(
        activation_time >= release.selection.CUTOFF,
        "Use historical weights for older launches",
    )
    parts = execution.common(prefix, roles)
    peer_features = peers.features(state, peers.groups(prefix), activation_time)
    launch_features = flow.vector(parts, prefix, orders.from_view(view), "intent")
    inputs = {
        "template_et": launch_features[: flow.BASE] + peer_features,
        "peer_et": launch_features + peer_features,
    }
    require(
        all(len(inputs[model_name]) == WIDTH[model_name] for model_name in WIDTH),
        "Feature width",
    )
    template_outputs, peer_outputs = (
        predict_one(trees[model_name], inputs[model_name]) for model_name in WIDTH
    )
    return [
        (template + peer) * 0.5
        for template, peer in zip(template_outputs, peer_outputs, strict=True)
    ]
