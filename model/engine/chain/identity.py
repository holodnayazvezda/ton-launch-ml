from __future__ import annotations

from model.engine.chain import feed as probe
from model.engine.chain.events import make_prefix

AGE = 15


def _identity(tx):
    return [probe.feed.idx.number(tx["lt"]), probe.feed.idx.hexhash(tx["hash"])]
