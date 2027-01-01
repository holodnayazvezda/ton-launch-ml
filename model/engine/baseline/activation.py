from __future__ import annotations

import math

from model.engine.baseline import aggregation as envelope
from model.engine.common.artifacts import require

TAGS = ("tree", "softmax", "bucket", "rate")
FIT = TAGS[:2]
K = envelope.K
SPLITS = (
    ((0,), tuple(range(1, 12))),
    ((1,), tuple(range(2, 12))),
    (tuple(range(2, 9)), (9, 10, 11)),
    ((2, 3, 4, 5), (6, 7, 8)),
    ((9, 10), (11,)),
    ((2, 3), (4, 5)),
    ((2,), (3,)),
    ((4,), (5,)),
    ((6,), (7, 8)),
    ((7,), (8,)),
    ((9,), (10,)),
)
PATHS = tuple(
    tuple(
        (j, int(k in right))
        for j, (left, right) in enumerate(SPLITS)
        if k in left or k in right
    )
    for k in range(K)
)


def sigmoid(x):
    y = math.exp(-abs(x))
    return y / (1 + y) if x < 0 else 1 / (1 + y)


def joint(tag, logits):
    require(
        tag in FIT
        and len(logits) == K - int(tag == "tree")
        and all(math.isfinite(z) for z in logits),
        "Wrong terminal distribution",
    )
    if tag == "softmax":
        peak = max(logits)
        val = [math.exp(z - peak) for z in logits]
        total = math.fsum(val)
        return envelope.valid([z / total for z in val])
    # Compute both tails directly. Avoid forming 1 - sigmoid for large positive logits.
    tails = [(sigmoid(-z), sigmoid(z)) for z in logits]
    return envelope.valid(
        [math.prod(tails[index][take] for index, take in path) for path in PATHS]
    )
