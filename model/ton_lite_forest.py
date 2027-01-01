"""Scalar inference for the frozen auxiliary estimate, without ML packages."""

import math

import ton_final_math as fm
import ton_lite_risk as risk
from tonml.core import require


def feature(state, j, p, flow):
    require(len(flow) == len(fm.FLOW), "Flow vector")
    return risk.features(state, fm.SIZES[j], p) + list(flow)


def score(v, x, trees):
    require(
        len(x) == risk.WIDTH + len(fm.FLOW)
        and all(map(math.isfinite, x))
        and len(trees) == 16,
        "Forest input",
    )

    def walk(node):
        while isinstance(node, list):
            k, threshold, left, right = node
            node = left if x[k] <= threshold else right
        return node

    delta = math.fsum(walk(tree) for tree in trees)
    # Apply the identical cap and conditional normalization used by the linear control.
    return risk.adjust(
        v, [delta] + [0.0] * (risk.WIDTH - 1), [1.0] + [0.0] * (risk.WIDTH - 1)
    )
