from __future__ import annotations

import math

from model.engine.common.artifacts import HOME, read, require
from model.engine.features import columns as ladder
from model.engine.features.market import FULL
from model.engine.features.transforms import compress

BASE = HOME / "domain"
PLAN = "1489a2730ca93abde120d21fa012046f11f44871a67d4d35137a4f76e395f178"
TAGS = ("domain", "decay", "both", "flow")


def plan():
    spec = read(BASE / "plan.json", PLAN)
    require(
        tuple(spec["sizes"]) == ladder.SIZES
        and tuple(spec["levels"]) == ladder.LEVELS
        and spec["clock"] == [60, 65, 245]
        and spec["cost"] == ladder.COST
        and tuple(spec["variants"]) == TAGS
        and set(spec["flow"]) <= set(FULL)
        and set(spec["flow"]).isdisjoint(ladder.COLUMNS),
        "Wrong partial pooling registration",
    )
    return spec


def columns(tag):
    require(tag in TAGS, "Unregistered domain model")
    return (*ladder.COLUMNS, *plan()["flow"]) if tag == "flow" else ladder.COLUMNS


def vector(x, names):
    values = tuple(compress(float(x[k])) for k in names)
    require(all(math.isfinite(a) for a in values), "Bad market feature")
    return values
