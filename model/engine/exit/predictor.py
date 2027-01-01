"""Read-only, single-launch prediction from numeric parameters. No training packages.

Each tree assigns an observation to a terminal node. The parameter file holds
(a) the members of each such node in the training set and (b) sparse changes
of their historical outcomes over time. Both are anonymous numeric arrays.
No evaluation results or addresses are loaded at inference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model.engine.common import manifest
from model.engine.common.artifacts import arrays, require
from model.engine.pricing.costs import COST

from . import outcomes, risk, selection
from .selection import PROFIT, REFUSED, SEVERE, SIZES

FORMAT = 3
SCHEMA = {"genesis": ("wallet", 467), "returns": ("compact", 356)}


class Nodes:
    def __init__(self, z, prefix, n):
        self.width = SCHEMA[prefix][1]
        self.count = n
        for key in (
            "root",
            "left",
            "right",
            "feature",
            "threshold",
            "offset",
            "size",
            "members",
            "depth",
        ):
            setattr(self, key, z[prefix + "_" + key])
        self.depth = int(self.depth.item())
        m = len(self.feature)
        require(
            0 < self.depth <= 32
            and np.isfinite(self.threshold).all()
            and len(self.root) > 0,
            "Invalid tree properties",
        )
        require(
            all(
                a.shape == (m,)
                for a in (self.left, self.right, self.threshold, self.offset, self.size)
            ),
            "Tree shape",
        )
        require(
            all(
                (a >= 0).all() and (a < m).all()
                for a in (self.root, self.left, self.right)
            ),
            "Tree edges",
        )
        require(
            (self.feature >= 0).all() and (self.feature < self.width).all(),
            "Unexpected feature",
        )
        require(
            np.all((self.members >= 0) & (self.members < n))
            and len(self.members) == n * len(self.root),
            "Leaf data",
        )
        require(
            np.all(self.offset >= 0)
            and np.all(self.size >= 0)
            and (self.offset + self.size).max() <= len(self.members),
            "Leaf ranges",
        )
        self.flatten = np.arange(np.max(self.size) * len(self.root), dtype=np.int32)

    def weights(self, x):
        x = np.asarray(x, dtype="f")
        require(
            x.shape == (self.width,) and np.isfinite(x).all(), "Expected finite inputs"
        )
        pos = self.root
        for _ in range(self.depth):
            go = x[self.feature[pos]] <= self.threshold[pos]
            pos = np.where(go, self.left[pos], self.right[pos])
        count = self.size[pos]
        require(np.all(count > 0), "Unreachable leaf")
        # There is no Python loop over individual trees or neighbors.
        start = self.offset[pos]
        end = np.cumsum(count)
        order = self.flatten[: int(end[-1])] + np.repeat(start - end + count, count)
        neighbors = self.members[order]
        weights = np.repeat(1.0 / (len(self.root) * count), count)
        return np.bincount(neighbors, weights, minlength=self.count)


@dataclass(frozen=True, slots=True)
class Decision:
    reference: np.ndarray
    coherent: np.ndarray
    adverse: np.ndarray
    chosen: int
    exit_age: int | None = None
    exit_scores: np.ndarray | None = None
    distribution: np.ndarray | None = None


class Predictor:
    def __init__(self):
        with arrays("exit.npz", manifest.EXIT) as z:
            require(
                int(z["version"].item()) == FORMAT
                and np.array_equal(z["sizes"], SIZES),
                "Incompatible parameter format",
            )
            self.asof = int(z["asof"].item())
            self.latest = int(z["last_mature"].item())
            self.earliest = int(z["first"].item())
            self.times = z["times"]
            require(z["strategy"].item() == "two_stage", "Unexpected exit rule")
            require(z["calibration"].item() == "beta", "Unexpected calibration")
            self.coef = z["coef"]
            self.category = z["category"]
            self.unknown = z["unknown"]
            self.n = len(self.category)
            self.names = tuple(z["variants"].tolist())
            require(
                0 < self.earliest < self.latest <= self.asof and self.n > 0,
                "Invalid training boundary",
            )
            require(
                self.coef.shape == (3,) and np.isfinite(self.coef).all(),
                "Invalid correction",
            )
            require(
                set(self.names) == set(SCHEMA) and len(self.names) == 2,
                "Unexpected forest",
            )
            require(
                np.array_equal(self.times, np.arange(28, 201)), "Incorrect age grid"
            )
            self.slot = int(np.flatnonzero(self.times == selection.REFERENCE).item())
            self.width = len(self.times) * 3
            require(
                self.category.shape == (self.n, 4)
                and np.all((0 <= self.category) & (self.category < 4)),
                "Outcome class",
            )
            require(
                self.unknown.shape == self.category.shape
                and self.unknown.dtype == np.bool_
                and (self.category[self.unknown] == SEVERE).all(),
                "Bad uncertainty labels",
            )
            self.states = z["states"]
            require(
                self.states.shape == (4, len(self.times), self.n)
                and self.states.dtype == np.int8
                and self.states.min() >= 0
                and self.states.max() < outcomes.CLASSES,
                "Invalid cash outcomes",
            )
            require(
                np.array_equal(self.states[:, self.slot].T == 1, self.unknown)
                and np.array_equal(
                    self.states[:, self.slot].T >= 4, self.category == PROFIT
                )
                and np.array_equal(
                    self.states[:, self.slot].T == 0, self.category == REFUSED
                )
                and np.array_equal(
                    np.isin(self.states[:, self.slot].T, [1, 2]),
                    self.category == SEVERE,
                ),
                "Inconsistent outcome partition",
            )
            require(
                not np.any(
                    (self.states == 0)
                    ^ (self.states[:, self.slot : self.slot + 1] == 0)
                ),
                "Refusal cannot depend on the sale",
            )
            self.models = {f: Nodes(z, f, self.n) for f in self.names}
            self.steps = []
            for j in range(len(SIZES)):
                r = z[f"row_{j}"]
                c = z[f"col_{j}"]
                delta = z[f"delta_{j}"]
                require(
                    r.shape == c.shape == delta.shape
                    and np.isfinite(delta).all()
                    and np.all((r >= 0) & (r < self.n))
                    and np.all((c >= 0) & (c < self.width)),
                    "Change point data",
                )
                self.steps.append((r, c, delta))

    def neighbors(self, features):
        weights = sum(
            nodes.weights(features[SCHEMA[name][0]])
            for name, nodes in self.models.items()
        ) / len(self.models)
        require(abs(weights.sum() - 1) < 1e-10, "Neighbor mass")
        return weights

    def calibrate(self, base):
        """Apply the fitted beta correction to the chance of a profitable attempt."""
        q = np.clip(selection.partition(base)[:, PROFIT], 1e-5, 1 - 1e-5)
        score = np.log(q) - np.log1p(-q) + self.coef[0]
        score += self.coef[1] * np.log(q) - self.coef[2] * np.log1p(-q)
        return 1 / (1 + np.exp(-np.clip(score, -700, 700)))

    def trajectory(self, index, weights, mass, reference):
        """Reconstruct only the chosen stake's path from sparse changes at each age."""
        row, col, delta = self.steps[index]
        category = self.category[:, index]
        past = np.bincount(category, weights, minlength=4)
        scale = np.divide(mass, past, where=past > 0, out=np.zeros(4))
        scaled = weights * scale[category]
        jumps = np.bincount(col, scaled[row] * delta, minlength=self.width)
        path = np.cumsum(jumps.reshape(-1, 3), axis=0)
        scores = reference + (path - path[self.slot])
        scores[:, 0] = np.clip(scores[:, 0], -1 - COST / SIZES[index], 1)
        scores[:, 1:] = np.clip(scores[:, 1:], 0, 1)
        excess = np.maximum(0, scores[:, 1] + scores[:, 2] - 1) / 2
        scores[:, 1:] -= excess[:, None]
        scores[self.slot] = reference
        require(np.isfinite(scores).all(), "Non-finite exit trajectory")
        return scores

    def predict(self, features, base, eligible, activation, cash) -> Decision:
        """Fix the stake before looking at any other exit horizon."""
        require(activation >= self.asof, "Before the training cutoff")
        require(
            base.shape == (4, 6)
            and eligible.shape == (4,)
            and eligible.dtype == np.bool_
            and np.array_equal(
                np.isfinite(base), np.broadcast_to(eligible[:, None], base.shape)
            )
            and np.isnan(base[~eligible]).all()
            and eligible.any()
            and np.array_equal(eligible, np.isfinite(cash[:, 0])),
            "Missing or inconsistent scores",
        )
        require(
            ((base[eligible, 1:] >= 0) & (base[eligible, 1:] <= 1)).all()
            and np.all(base[eligible, 0] >= -1 - COST / SIZES[eligible])
            and np.all(base[eligible, 0] <= 1),
            "Invalid reference scores",
        )
        weights = self.neighbors(features)
        subset = np.flatnonzero(weights)
        adverse = risk.correction(
            weights[subset], self.category[subset], self.unknown[subset], cash
        )
        adjusted = risk.update(base, cash, adverse)
        mass = selection.partition(adjusted, self.calibrate(adjusted))
        reference = np.column_stack((adjusted[:, 0], mass[:, PROFIT], mass[:, SEVERE]))
        valid = selection.coherent(reference, mass[:, REFUSED], SIZES)
        chosen = selection.choose_stake(reference, eligible & valid)
        if chosen < 0:
            return Decision(reference, valid, adverse, -1)

        scores = self.trajectory(chosen, weights, mass[chosen], reference[chosen])
        slot = selection.choose_exit(
            self.times, scores, mass[chosen, REFUSED], SIZES[chosen]
        )
        distribution = outcomes.propagate(
            self.states[chosen, self.slot],
            self.states[chosen, slot],
            weights,
            outcomes.anchor(cash[chosen], adverse[chosen]),
        )
        return Decision(
            reference,
            valid,
            adverse,
            chosen,
            int(self.times[slot]),
            scores[slot],
            distribution,
        )
