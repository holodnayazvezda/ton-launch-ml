from __future__ import annotations

import gzip
import json
from hashlib import sha256

from tonml.core import digest, encode, read, require

from . import distribution as serve
from . import distribution_fit as fit
from . import grid
from .sources import HOME

OUT = HOME / "distribution"
PIN = "e391101807ac86d3bde01b52df2a61f6ab43714636c8940b53873c0f58285ed7"


def load():
    grid.load()
    plan = read(OUT / "design.json", fit.PLAN)
    receipt = read(OUT / "fit.json", PIN)
    require(
        receipt["plan"] == fit.PLAN
        and receipt["code"] == digest(fit.__file__)
        and receipt["serving"] == digest(serve.__file__)
        and plan["time_ns"]
        <= receipt["time_ns"]
        < plan["additional_hours"]["start"] * 10**9
        and plan["grid"] == grid.RULE,
        "Late/different fit",
    )
    raw = (HOME.parents[1] / "distribution.json.gz").read_bytes()
    require(sha256(raw).hexdigest() == receipt["sha256"], "Corrupt forest")
    model = json.loads(gzip.decompress(raw))
    serve.validate_support(model)
    require(
        model["config"] == plan["tree"]
        and sha256(encode(model)).hexdigest() == receipt["payload"],
        "Unpinned tree",
    )
    return model, receipt["time_ns"], receipt["sha256"]
