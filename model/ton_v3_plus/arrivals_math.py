"""Forward Poisson cluster probabilities over a finite grid of UTC seconds.

Let K[t,i,j] be expected type j offspring from a type i event t seconds ago.
If B[s,j] is the probability that a type j event at s or its descendants
produce a target buy, Poisson thinning gives B[s,j]=1-exp(-K*B), except at
target times where type j = external buy implies B=1. The same thinning
applies to immigrants and children of already observed parents only.
"""

from __future__ import annotations

import math

import numpy as np

from tonml.core import require

from . import arrivals_design as d


def series(seqs, length):
    require(length in (d.START, d.END), "Unexpected grid")
    x = np.zeros((len(seqs), length, len(d.CHANNELS)), dtype=np.int32)
    for i, seq in enumerate(seqs):
        prev = 0
        for age, channel in seq:
            require(
                type(age) is int
                and type(channel) is int
                and prev <= age < length
                and 0 <= channel < len(d.CHANNELS),
                "Invalid order or future timestamp",
            )
            prev = age
            x[i, age, channel] += 1
    return x


def kernel(beta, length):
    weight = np.asarray(beta, dtype=float)
    require(
        weight.shape == (3, 3, 3) and np.isfinite(weight).all() and weight.min() >= 0,
        "Expected [sender, timescale, child]",
    )
    decay = np.exp(-1 / np.asarray(d.SCALES))
    lag = np.arange(length)[:, None]
    return np.einsum("lk,ikj->lij", (1 - decay) * decay**lag, weight)


def response(k, length, first):
    """Output at step s only contains children at steps strictly greater than s."""
    require(
        length > 0
        and 0 <= first < length
        and k.shape[0] >= length - 1
        and np.isfinite(k).all()
        and np.min(k) >= 0,
        "Kernel grid",
    )
    b = np.zeros((length, 3))
    for t in reversed(range(length)):
        step = np.einsum("aij,aj->i", k[: length - t - 1], b[t + 1 :])
        b[t] = -np.expm1(-step)
        if t >= first:
            b[t, 0] = 1.0
    return b


def compile_kernel(model):
    mu = np.asarray(model["rate"], float)
    require(
        mu.shape == (len(d.BINS) - 1, 3) and mu.min() > 0 and np.isfinite(mu).all(),
        "Immigration",
    )
    k = kernel(model["beta"], d.END)
    b = response(k, d.END - d.START, d.BUY - d.START)
    base = float(np.sum(np.repeat(mu, np.diff(d.BINS), axis=0) * b))
    # For observed time a and unobserved s, the first available lag is s-a.
    # Array index zero represents a lag of one second.
    contribution = np.stack(
        [
            np.einsum("aij,aj->i", k[d.START - a - 1 : d.END - a - 1], b)
            for a in range(d.START)
        ]
    )
    require(
        math.isfinite(base)
        and base > 0
        and contribution.shape == (80, 3)
        and np.isfinite(contribution).all()
        and contribution.min() >= 0,
        "Nonnegative intensity",
    )
    return base, contribution


def predict(compiled, counts):
    base, effect = compiled
    require(
        counts.ndim == 3
        and counts.shape[1:] == (d.START, 3)
        and counts.dtype.kind in "iu"
        and (counts >= 0).all(),
        "Age or count",
    )
    result = -np.expm1(-(base + np.einsum("nai,ai->n", counts, effect)))
    require(
        np.isfinite(result).all() and np.all((0 <= result) & (result <= 1)),
        "Invalid probability",
    )
    return result
