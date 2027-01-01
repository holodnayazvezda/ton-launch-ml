"""Launch-conditional signed transaction volumes on a lattice, with FFT error controls."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from tonml.core import require

from . import arrivals_design as clock
from . import volume_design as d

DECAY = np.exp(-1 / np.asarray(clock.SCALES))
START, BUY, END = clock.START, clock.BUY, clock.END


def typed(seq, amounts, stop):
    h, net = amounts
    require(
        type(h) is int and h > 0 and stop in (START, END) and len(seq) == len(net),
        "Invalid trade amounts",
    )
    last = 0
    out = []
    for (t, c), v in zip(seq, net, strict=True):
        require(
            type(t) is int
            and last <= t < stop
            and type(c) is int
            and c in (0, 1, 2)
            and type(v) is int
            and v != 0
            and (v < 0) == (c == 2),
            "Trade type or age",
        )
        out.append((t, 2 * c + int(abs(v) * 4 >= h)))
        last = t
    return out


def dense(tapes, stop, channels):
    require(channels in (3, 6) and stop in (START, END), "Arrival specification")
    events = np.zeros((len(tapes), stop, channels), dtype=np.int32)
    for i, seq in enumerate(tapes):
        prev = 0
        for t, c in seq:
            require(
                type(t) is int
                and prev <= t < stop
                and type(c) is int
                and 0 <= c < channels,
                "Wrong channel or time",
            )
            events[i, t, c] += 1
            prev = t
    return events


def learn_inputs(tapes):
    x = dense(tapes, END, 6)
    n = len(tapes)
    forms = []
    latent = np.zeros((n, 6, 3))
    for t in range(END):
        if t >= START:
            b = np.zeros((n, 5))
            b[:, np.searchsorted(clock.BINS[1:], t, side="right")] = 1 / 60
            forms.append(np.column_stack((b, latent.reshape(n, 18))))
        latent = latent * DECAY + (1 - DECAY) * x[:, t, :, None]
    return np.vstack(forms), x[:, START:].transpose(1, 0, 2).reshape(-1, 6)


def solve(x, target):
    exposure = x.sum(0)
    exposure[:5] += 1
    keep = target > 0
    design = x[keep]
    counts = target[keep].astype(float)
    tot = int(counts.sum())
    require(tot > 0 and x.shape == (len(target), 23), "Missing training stratum")

    def loss(b):
        mu = design @ b
        objective = (
            exposure @ b
            - counts @ np.log(mu)
            - 0.25 * np.log(b[:5]).sum()
            + 5 * (b[5:] @ b[5:])
        )
        gradient = exposure - design.T @ (counts / mu)
        gradient[:5] -= 0.25 / b[:5]
        gradient[5:] += 10 * b[5:]
        return objective / tot, gradient / tot

    prior = np.r_[
        (0.25 + 60 * design[:, :5].T @ counts) / exposure[:5], np.repeat(0.005, 18)
    ]
    opt = minimize(
        loss,
        prior,
        jac=True,
        method="L-BFGS-B",
        bounds=[(1e-12, None)] * 5 + [(0, None)] * 18,
        options={
            "maxiter": 5000,
            "maxls": 100,
            "ftol": 1e-15,
            "gtol": 1e-10,
            "maxcor": 25,
        },
    )
    b = opt.x
    err = float(np.abs(np.where((b == 0) & (opt.jac > 0), 0, opt.jac)).max())
    require(
        np.isfinite(b).all() and (b >= 0).all() and (b[:5] > 0).all() and err < 1e-5,
        "Gradient check",
    )
    return b, {"events": tot, "iterations": int(opt.nit), "projected_gradient": err}


def learn(tapes):
    X, Y = learn_inputs(tapes)
    fit = [solve(X, t) for t in Y.T]
    b = np.column_stack([w for w, q in fit])
    beta = b[5:].reshape(6, 3, 6)
    return {
        "rate": (b[:5] / 60).tolist(),
        "beta": beta.tolist(),
        "training": len(tapes),
        "fit": [q for w, q in fit],
        "radius": float(abs(np.linalg.eigvals(beta.sum(1))).max()),
    }


def signed_ticks(v, h, mode):
    require(
        type(v) is int
        and type(h) is int
        and h > 0
        and mode in ("floor", "ceil", "nearest"),
        "Tick units",
    )
    n = d.TICKS * v
    if mode == "floor":
        return n // h
    if mode == "ceil":
        return -((-n) // h)
    return (2 * n + h) // (2 * h)


def laws(seqs, marks, n, mode):
    require(n in (3, 6), "Channel number")
    buckets = [Counter() for _ in range(n)]
    for seq, (h, volumes) in zip(seqs, marks, strict=True):
        for (t, c), v in zip(seq, volumes, strict=True):
            if BUY <= t < END:
                buckets[c][signed_ticks(v, h, mode)] += 1
    require(all(buckets), "Unobserved size type")
    return [[[int(k), int(v)] for k, v in sorted(bucket.items())] for bucket in buckets]


@dataclass(frozen=True)
class Kernel:
    rates: np.ndarray
    beta: np.ndarray
    n: int

    @classmethod
    def load(cls, model):
        rates = np.repeat(np.asarray(model["rate"], float), np.diff(clock.BINS), axis=0)
        beta = np.asarray(model["beta"], float)
        n = len(beta)
        require(
            n in (3, 6)
            and beta.shape == (n, 3, n)
            and rates.shape == (END - START, n)
            and all(np.isfinite(v).all() and (v >= 0).all() for v in (beta, rates)),
            "Kernel shape",
        )
        return cls(rates, beta, n)

    def exposures(self, prefix):
        counts = dense(prefix, START, self.n)
        elapsed = np.arange(START - 1, -1, -1)[:, None]
        past = np.einsum("nai,ak->nik", counts, DECAY**elapsed)
        return np.einsum("nik,ikj->nkj", past, self.beta).reshape(
            len(prefix), 3 * self.n
        )

    def transform(self, marks):
        # If G is the transform of a cluster, log(G/M) is a weighted sum
        # of transforms of potential children minus one. The gap has M=1.
        n = self.n
        require(
            marks.ndim == 2
            and marks.shape[0] == n
            and marks.dtype.kind in "fc"
            and np.isfinite(marks).all(),
            "Mark transform",
        )
        width = marks.shape[1]
        h = np.zeros((3, n, width), dtype=marks.dtype)
        base = np.zeros(width, dtype=marks.dtype)
        beta = self.beta.reshape(n, 3 * n).astype(marks.dtype)
        rates = self.rates.astype(marks.dtype)
        decay = DECAY[:, None, None]
        with np.errstate(over="raise", invalid="raise"):
            for t in range(END - 1, START - 1, -1):
                g = beta @ h.reshape(3 * n, width)
                np.exp(g, out=g)
                if t >= BUY:
                    g *= marks
                g -= 1.0
                base += rates[t - START] @ g
                h *= decay
                h += (1 - decay) * g
        return base, h.reshape(3 * n, width)

    def external(self, exposure):
        signal = np.ones((self.n, 1))
        signal[: self.n // 3] = 0.0
        base, h = self.transform(signal)
        return -np.expm1((base + exposure @ h)[:, 0])

    def alias_bound(self, exposure, law):
        # |sum X| is bounded by the sum of absolute movements. Evaluate
        # several admissible Chernoff bounds; retain their pointwise minimum.
        bound = np.ones(len(exposure))
        for theta in (0.0025, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12):
            try:
                with np.errstate(over="raise", invalid="raise"):
                    mgf = np.array(
                        [[p @ np.exp(theta * np.abs(t) / d.TICKS)] for t, p in law]
                    )
                    base, h = self.transform(mgf)
                    log = (base + exposure @ h)[:, 0] - theta * (d.WIDTH // 2) / d.TICKS
                if np.isfinite(log).all():
                    bound = np.minimum(bound, np.exp(np.minimum(0.0, log)))
            except FloatingPointError:
                continue
        return bound

    def cdf(self, exposure, buckets):
        require(
            exposure.ndim == 2
            and exposure.shape[1] == 3 * self.n
            and np.isfinite(exposure).all()
            and (exposure >= 0).all()
            and len(buckets) == self.n,
            "Invalid prefix",
        )
        if not len(exposure):
            return np.empty(0), np.empty(0)
        law = []
        grid = np.zeros((self.n, d.WIDTH))
        for i, bucket in enumerate(buckets):
            require(
                bucket
                and all(type(t) is int and type(n) is int and n > 0 for t, n in bucket),
                "Count grid",
            )
            t, c = np.asarray(bucket, dtype=np.int64).T
            p = c / c.sum()
            require(
                math.isclose(float(p.sum()), 1.0, rel_tol=0, abs_tol=1e-12), "Not a law"
            )
            law.append((t, p))
            np.add.at(grid[i], t % d.WIDTH, p)
        mark = np.fft.rfft(grid, axis=1)
        mark[:, 0] = 1.0
        base, h = self.transform(mark)
        result = np.empty(len(exposure))
        for start in range(0, len(exposure), 24):
            x = exposure[start : start + 24]
            transform = x.astype(complex) @ h
            transform += base
            np.exp(transform, out=transform)
            pmf = np.fft.irfft(transform, n=d.WIDTH, axis=1)
            require(
                abs(pmf.sum(axis=1) - 1).max() < 1e-11 and pmf.min() > -1e-12,
                "FFT normalization",
            )
            result[start : start + len(x)] = pmf[:, d.TICKS : d.WIDTH // 2].sum(axis=1)
        require(result.min() > -1e-11 and result.max() < 1 + 1e-11, "Bad CDF")
        return np.clip(result, 0, 1), self.alias_bound(exposure, law)
