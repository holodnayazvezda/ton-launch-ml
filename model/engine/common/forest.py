"""Vectorized traversal for the two NPZ forests. Terminal edges point to themselves."""

import numpy as np

from .artifacts import require


def terminal_nodes(forest, features, error: str) -> np.ndarray:
    values = np.asarray(features, dtype=np.float32)
    require(values.shape == (forest.width,) and np.isfinite(values).all(), error)
    nodes = forest.root
    for _ in range(forest.depth):
        left = values[forest.feature[nodes]] <= forest.threshold[nodes]
        nodes = np.where(left, forest.left[nodes], forest.right[nodes])
    return nodes
