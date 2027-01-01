"""One immutable conditional empirical model for the age-15 diagnostic."""

from __future__ import annotations

import gzip
import sys
import time
from hashlib import sha256

from tonml.core import digest, encode, read, require

from . import cash_curve as curve
from . import partition, weights
from .sources import HOME, check_write

OUT = HOME / "cash15"
MODEL = OUT / "atoms.json.gz"
RECEIPT = OUT / "fit.json"


def atoms(z, split):
    import numpy as np

    result = {}
    for j, k in enumerate(partition.SIZES):
        live = (z.ready <= split) & (z.events[:, j] >= 0)
        net = z.Y[live, 0, j]
        converted = np.rint(net * k).astype("i8")
        require(
            np.array_equal(net, converted / k)
            and np.array_equal(5 * converted <= -k, z.Y[live, 1, j])
            and np.array_equal(converted > 0, z.Y[live, 4, j]),
            "Economic labels changed",
        )
        result[str(k)] = np.stack(
            (z.extra["fee"][live], z.events[live, j], converted, z.status[live, j]),
            axis=1,
        ).tolist()
    return result


def run():
    from ton_v2 import corpus
    from . import cash_design, matrix

    require(
        cash_design.lock() == curve.PLAN
        and (corpus.REFUSAL, corpus.COST) == (curve.MISS, curve.COST),
        "Design contract",
    )
    spec = read(OUT / "design.json", curve.PLAN)
    z = matrix.load()
    data = atoms(z, corpus.END)
    counts = {}
    for stake in partition.SIZES:
        group = data[str(stake)]
        table = curve.Table(stake, group)
        counts[str(stake)] = {
            "n": len(group),
            "classes": table.pool,
            "ordinary_writeoffs": sum(x[3] == 1 for x in group),
            "ordinary_misses": sum(x[3] == 0 for x in group),
            "ordinary_net20": sum(x[2] * 5 >= stake for x in group),
        }
    require(
        int(z.ready.max()) <= corpus.END
        and sum(len(q) for q in data.values()) == 46491,
        "Historical training universe",
    )
    raw = encode(data)
    compressed = check_write(MODEL, gzip.compress(raw, compresslevel=7, mtime=0))
    ns = read(RECEIPT)["time_ns"] if RECEIPT.exists() else time.time_ns()
    require(spec["time_ns"] <= ns < spec["future"]["start"] * 10**9, "Freeze missed")
    receipt = {
        "time_ns": ns,
        "plan": curve.PLAN,
        "version": weights.BUNDLE,
        "training": len(z.ready),
        "n": counts,
        "latest": int(z.ready.max()),
        "cutoff": corpus.END,
        "forecast": digest(curve.__file__),
        "code": digest(__file__),
        "data": compressed,
        "unpacked": sha256(raw).hexdigest(),
        "execution_allowed": False,
        "promotion": False,
    }
    print(check_write(RECEIPT, encode(receipt, pretty=True)), counts)


if __name__ == "__main__":

    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("Offline only")

    sys.addaudithook(offline)
    run()
