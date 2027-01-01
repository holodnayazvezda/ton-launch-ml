from __future__ import annotations

import gzip
import json
from hashlib import sha256

from model.engine.common.artifacts import digest, encode, read, require
from model.engine.common.identifiers import HOME
from model.engine.late import distribution as serve
from model.engine.late import outcomes as grid
from model.engine.late import parameters as fit

OUT = HOME / "distribution"
PIN = "f00bd56c62ffb5233e04791e0f335b62b96f5fae08e8f87c4118351cf41ec773"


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
    raw = (HOME.parent / "distribution.json.gz").read_bytes()
    require(sha256(raw).hexdigest() == receipt["sha256"], "Corrupt forest")
    model = json.loads(gzip.decompress(raw))
    serve.validate_support(model)
    require(
        model["config"] == plan["tree"]
        and sha256(encode(model)).hexdigest() == receipt["payload"],
        "Unpinned tree",
    )
    return model, receipt["time_ns"], receipt["sha256"]
