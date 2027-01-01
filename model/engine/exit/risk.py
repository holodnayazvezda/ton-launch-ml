"""Estimate unpriceable and severe-but-priced outcomes separately at the +80 anchor.

A write-off is a stress convention. It does not assert an observed default.
Never substitute a price in a branch the transaction replay could not verify.
"""

from __future__ import annotations

import numpy as np

from model.engine.common.artifacts import require

from .selection import OTHER, SEVERE, SIZES

# The base cash scorer uses twelve pooled observations for shrinkage.
STRENGTH = 12
CASH_FIELDS = ("p_positive", "p_loss20", "p_writeoff", "p_ordinary_miss", "p_net20")


def read_cash(row):
    table = (row.get("cash15") or {}).get("by_nanoton") or {}
    return np.array(
        [
            [item[name] for name in CASH_FIELDS]
            if item is not None
            else [np.nan] * len(CASH_FIELDS)
            for item in (table.get(str(size)) for size in SIZES)
        ],
        dtype="f8",
    )


def correction(weights, category, unknown, cash):
    """Weighted sample in the non-positive, non-refused execution group."""
    require(cash.shape == (4, len(CASH_FIELDS)), "Invalid cash profile")
    green, risk, writeoff, miss, gain = cash.T
    valid = np.isfinite(green)
    eps = 64 * np.finfo(float).eps
    require(
        np.isfinite(cash[valid]).all()
        and np.isnan(cash[~valid]).all()
        and np.all(cash[valid] >= -eps)
        and np.all(cash[valid] <= 1 + eps)
        and np.all((green + risk + miss)[valid] <= 1 + eps)
        and np.all(gain[valid] <= green[valid] + eps)
        and np.all(writeoff[valid] <= risk[valid] + eps),
        "Incoherent cash profile",
    )
    # Keep one unit of training weight per token. No stake is counted twice.
    residual = (category == OTHER) | (category == SEVERE)
    reserve = np.maximum(0.0, 1.0 - green - miss)
    severe = category == SEVERE
    w = weights[:, None]
    mass = np.sum(w * residual, axis=0)
    square = np.sum(w * w * residual, axis=0)
    effective = np.divide(
        mass * mass, square, out=np.zeros_like(mass), where=square > 0
    )
    blend = effective / (effective + STRENGTH)

    def mix(indicator, prior):
        hits = (w * indicator).sum(axis=0)
        conditional = np.divide(hits, mass, out=np.zeros_like(mass), where=mass > 0)
        return (1 - blend) * prior + blend * reserve * conditional

    unresolved = mix(unknown, writeoff)
    lower_loss = mix(severe & ~unknown, risk - writeoff)
    combined = unresolved + lower_loss
    require(
        np.all(combined[valid] <= reserve[valid] + eps)
        and np.all(unresolved[valid] <= combined[valid] + eps),
        "Incoherent risk estimate",
    )
    return np.stack((combined, unresolved, lower_loss), axis=-1)


def update(base, cash, tails):
    new = base.copy()
    new[..., 1] = tails[..., 0]
    new[..., 3] = cash[..., 3]
    new[..., 4] = cash[..., 0]
    return new
