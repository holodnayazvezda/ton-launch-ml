from __future__ import annotations

from . import lab_early_probe as probe
from .inference import make_prefix

AGE = 15


def _identity(tx):
    return [probe.feed.idx.number(tx["lt"]), probe.feed.idx.hexhash(tx["hash"])]
