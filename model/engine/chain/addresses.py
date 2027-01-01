from __future__ import annotations

import re
import time

from model.engine.common.artifacts import require
from model.engine.features.market import FACTORY


def account_id(value):
    require(
        type(value) is str and bool(re.fullmatch(r"0:[0-9a-fA-F]{64}", value)),
        "Expected a raw workchain-0 address",
    )
    account = value.upper()
    require(
        account != FACTORY and account.startswith(FACTORY[:4]),
        "Expected a Uranus v3.1 Meme master",
    )
    return account


def boundary(payload, now=None):
    require(
        type(payload) is dict and type(payload.get("launch")) is dict,
        "Missing launch object",
    )
    account_id(payload["launch"].get("account"))
    until = payload.get("through_utc_exclusive")
    require(
        type(until) is int and until <= (time.time() if now is None else now),
        "Observation minute is still open",
    )
