"""One fit and immutable receipt for each joint flow law."""

import gzip
import json
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import arrivals_fit, phase_check
from . import exposure_design as d
from . import exposure_features as ef
from . import exposure_math as m
from .sources import check_write

PLAN = "5cd8a135e29b15adde23a6a2e0e0a2b75d316bb8abffc8c293f81cfa6eda1b05"
DATA = "6de92197fcc441370c8b362a291e8d772daae3cde9c7df7d25efe33437cfb627"


def load():
    conf = read(d.PLAN, PLAN)
    require(
        digest(d.EVIDENCE) == DATA
        and conf["code"] == digest(d.__file__)
        and conf["phase"] == phase_check.PIN
        and conf["l2"] == d.L2,
        "Changed experiment",
    )
    saved = json.loads(gzip.decompress(d.EVIDENCE.read_bytes()))
    require(
        saved["engine"] == digest(ef.__file__)
        and saved["fields"] == list(ef.FIELDS)
        and saved["parent"] == arrivals_fit.COUNTS
        and saved["plan"] == PLAN,
        "Different feature map",
    )
    return saved["data"]


def make():
    spec = read(d.PLAN, PLAN)
    phase = phase_check.load()
    states = load()["recent"]
    seqs, base = arrivals_fit.load()
    y = phase["classes"]
    rows = base["recent"]
    require(
        y == [m.phase_math.label(seq) for seq in seqs["recent"]]
        and len(rows) == len(states) == len(y) == 847,
        "Different training set",
    )
    x = np.array([v["x"] for v in rows])
    control = m.fit(x, y)
    inventory = m.fit(np.column_stack((x, states)), y)
    ns = read(d.MODEL)["time_ns"] if d.MODEL.exists() else time.time_ns()
    require(spec["time_ns"] <= ns < spec["future"]["start"] * 10**9, "Late fit")
    return {
        "time_ns": ns,
        "code": digest(__file__),
        "engine": digest(m.__file__),
        "data": DATA,
        "features": list(ef.FIELDS),
        "plan": PLAN,
        "control": control,
        "inventory": inventory,
        "promotion": False,
        "execution_allowed": False,
    }


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    with threadpool_limits(limits=1):
        print(check_write(d.MODEL, encode(make(), pretty=True)))
