from __future__ import annotations

import math

from . import ladder as m
from .core import HOME, read, require
from .market import FULL
from .score import compress

BASE = HOME / "domain"
PLAN = "1489a2730ca93abde120d21fa012046f11f44871a67d4d35137a4f76e395f178"
TAGS = ("domain", "decay", "both", "flow")


def plan():
    spec = read(BASE / "plan.json", PLAN)
    require(
        tuple(spec["sizes"]) == m.SIZES
        and tuple(spec["levels"]) == m.LEVELS
        and spec["clock"] == [60, 65, 245]
        and spec["cost"] == m.COST
        and tuple(spec["variants"]) == TAGS
        and set(spec["flow"]) <= set(FULL)
        and set(spec["flow"]).isdisjoint(m.COLUMNS),
        "Wrong partial pooling registration",
    )
    return spec


def columns(tag):
    require(tag in TAGS, "Unregistered domain model")
    return (*m.COLUMNS, *plan()["flow"]) if tag == "flow" else m.COLUMNS


def vector(x, names):
    values = tuple(compress(float(x[k])) for k in names)
    require(all(math.isfinite(a) for a in values), "Bad market feature")
    return values
