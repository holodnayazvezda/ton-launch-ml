"""ExtraTrees inference for four stakes, with a fixed exit at age 66."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model.engine.common import manifest
from model.engine.common.artifacts import arrays, require
from model.engine.common.forest import terminal_nodes
from model.engine.pricing.execution import SIZES, token

from . import features

VERSION = 1
CLOCK = (1, 6, 66)
SETTLEMENT_SECONDS = 1_025
CORE = 176
HISTORY = 9


@dataclass(frozen=True)
class Opening:
    raw: np.ndarray
    chosen: int
    eligible: np.ndarray
    fee: int
    repeat: bool


def choice(score, eligible):
    """One offer. Same monetary ranking and deterministic ties as in the rolling simulation."""
    roi = score[:, 0]
    allowed = eligible & (roi > 0) & (score[:, 1] > 0.5)
    if not allowed.any():
        return -1
    expected_nanoton = np.rint(roi * SIZES)
    return int(np.where(allowed, expected_nanoton, -np.inf).argmax())


def history_cutoff(t):
    """Round down after a 60 s margin, then leave another full UTC day out."""
    return ((int(t) - 60) // 86_400 - 1) * 86_400


def summary(count, last, total, t):
    require(
        count >= 0
        and total.shape == (6,)
        and (not count or last + SETTLEMENT_SECONDS <= history_cutoff(t)),
        "History after model clock",
    )
    return np.array(
        [
            np.log1p(count),
            count == 0,
            np.log1p(t - last) if count else 0.0,
            *(total / max(1, count)),
        ],
        dtype="f",
    )


class Predictor:
    """Numeric terminal-node estimates and compact issuer statistics, frozen at fit time."""

    def __init__(self):
        with arrays("opening.npz", manifest.OPENING) as t:
            require(
                int(t["schema"].item()) == VERSION
                and np.array_equal(t["clock"], CLOCK)
                and np.array_equal(t["sizes"], SIZES),
                "Incompatible launch parameters",
            )
            self.asof = int(t["cut"].item())
            self.latest = int(t["latest"].item())
            self.width = int(t["width"].item())
            self.depth = int(t["depth"].item())
            for key in (
                "root",
                "left",
                "right",
                "feature",
                "threshold",
                "leaf",
                "q",
                "last",
                "cumulative",
                "offset",
                "creator",
            ):
                setattr(self, key, t[key])
        self._validate_trees()
        self._index_issuers()

    def _validate_trees(self):
        require(
            0 < self.latest <= self.asof
            and 0 < self.depth <= 32
            and self.width == CORE + HISTORY,
            "Invalid launch clock",
        )
        n = len(self.left)
        require(
            n > 0
            and len(self.root) > 0
            and all(
                q.shape == (n,)
                for q in (self.right, self.feature, self.threshold, self.leaf)
            ),
            "Invalid launch nodes",
        )
        require(
            all(((q >= 0) & (q < n)).all() for q in (self.left, self.right, self.root))
            and np.isfinite(self.threshold).all()
            and (self.feature >= 0).all()
            and (self.feature < self.width).all(),
            "Invalid launch partitions",
        )
        terminal = self.left == np.arange(n)
        require(
            np.array_equal(terminal, self.right == np.arange(n))
            and (self.leaf[terminal] >= 0).all()
            and (self.leaf[terminal] < len(self.q)).all()
            and (self.leaf[~terminal] == -1).all(),
            "Invalid launch leaf",
        )
        # Capped return, P(net>0), P(net<=-20%), P(net>=20%), miss, writeoff.
        require(
            self.q.shape == (int(terminal.sum()), 4, 6)
            and np.isfinite(self.q).all()
            and (self.q[:, :, 1:] >= 0).all()
            and (self.q[:, :, 1:] <= 1).all()
            and (self.q[:, :, 1] + self.q[:, :, 2] + self.q[:, :, 4] <= 1 + 1e-12).all()
            and (self.q[:, :, 3] <= self.q[:, :, 1] + 1e-12).all()
            and (self.q[:, :, 5] <= self.q[:, :, 2] + 1e-12).all(),
            "Invalid launch probabilities",
        )

    def _index_issuers(self):
        self.owners = {k: i for i, k in enumerate(self.creator.astype("U64").tolist())}
        require(
            len(self.owners) == len(self.creator)
            and len(self.offset) == len(self.owners) + 1
            and self.offset[0] == 0
            and self.offset[-1] == len(self.last)
            and (np.diff(self.offset) > 0).all()
            and self.last.max() + SETTLEMENT_SECONDS == self.latest
            and self.cumulative.shape == (len(self.last), 6)
            and np.isfinite(self.cumulative).all(),
            "Invalid historical aggregates",
        )
        require(
            all(
                np.all(np.diff(self.last[a:b]) >= 0)
                for a, b in zip(self.offset, self.offset[1:])
            ),
            "Unsorted issuer history",
        )

    def history(self, issuer, t0):
        """Keep only matured launches known both at fit time and at the decision."""
        issuer_index = self.owners.get(issuer)
        if issuer_index is None:
            return summary(0, 0, np.zeros(6), t0)
        start, stop = self.offset[issuer_index : issuer_index + 2]
        cutoff = min(self.asof, history_cutoff(t0)) - SETTLEMENT_SECONDS
        count = int(np.searchsorted(self.last[start:stop], cutoff, side="right"))
        if not count:
            return summary(0, 0, np.zeros(6), t0)
        latest = start + count - 1
        return summary(count, int(self.last[latest]), self.cumulative[latest], t0)

    def forest(self, x):
        node = terminal_nodes(self, x, "Malformed activation features")
        leaves = self.leaf[node]
        require((leaves >= 0).all(), "Unreachable activation leaf")
        return self.q[leaves].mean(axis=0)

    def predict(self, view) -> Opening:
        launch = view["prefix"]["launch"]
        issuer = token(launch["request_sender"])
        t0 = launch["activation_utc"]
        fee = launch["parameters"]["base_fee_bps"]
        inputs, eligible = features.project(view)
        require(
            t0 >= self.asof
            and inputs.shape == (CORE,)
            and eligible.shape == (4,)
            and eligible.dtype == bool
            and np.isfinite(inputs).all()
            and int(inputs[0]) == int(fee),
            "Activation model input",
        )
        context = self.history(issuer, int(t0))
        scores = self.forest(np.concatenate([inputs, context]))
        return Opening(
            scores, choice(scores, eligible), eligible, int(fee), not bool(context[1])
        )
