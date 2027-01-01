"""Only an anonymous depth bucket per training atom accompanies the cash law."""

import gzip
import sys

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import anchor_design as d
from . import anchor_study as a
from . import cash_data, law_math, partition
from .sources import check_write

PIN = "174072a695f5f6004a536d3101295961e50b5936bf9e108ed23173751c92be64"


def build():
    spec, z, states, code = a.lock(True)
    require(code == PIN, "Changed conditions")
    proof, atoms = cash_data.model()
    bins = [law_math.bucket(q) for q in states["states"]]
    result = {}
    for j, k in enumerate(partition.SIZES):
        use = (z.ready <= proof["cutoff"]) & (z.events[:, j] >= 0)
        data = [v for v, active in zip(bins, use, strict=True) if active]
        require(
            len(data) == len(atoms[str(k)]) and 0 <= min(data) <= max(data) <= 7,
            "Missing states",
        )
        result[str(k)] = data
    return {
        "law": cash_data.PIN,
        "code": digest(__file__),
        "model": PIN,
        "buckets": result,
        "time_ns": read(d.FREEZE)["time_ns"],
        "promotion": False,
        "execution_allowed": False,
    }


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    print(check_write(d.OUT / "depth.json.gz", gzip.compress(encode(build()), mtime=0)))
