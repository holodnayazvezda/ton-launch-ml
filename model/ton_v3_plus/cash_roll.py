"""Produce a pinned set of aggregate scores, no addresses or blockchain paths."""

from __future__ import annotations

import io
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import cash_curve, cash_data, cash_fit, matrix
from . import cash_scores as scores
from .sources import HOME, check_write

OUT = cash_data.OUT
EVIDENCE = OUT / "scores.npz"
RECORD = OUT / "rolling.json"


def replay(progress=None):
    spec = read(OUT / "design.json", cash_curve.PLAN)
    path = HOME / "scores.npz"
    doc, atoms = cash_data.model()
    require(digest(path) == spec["source"], "Changed rolling predictions")
    z = matrix.load()
    require(cash_fit.atoms(z, doc["cutoff"]) == atoms, "Different final fit")
    with np.load(path, allow_pickle=False) as archive, threadpool_limits(limits=1):
        rows, values, observed = scores.history(z, archive, progress=progress)
    _, g = np.unique([r["group"] for r in rows], return_inverse=True)
    metadata = {"creator": g, "data": values, "truth": observed}
    metadata.update(
        {
            k: np.asarray([r[k] for r in rows])
            for k in ("t", "id", "j", "fee", "roi", "flag", "selected")
        }
    )
    return metadata


def run():
    data = replay(lambda n: print(n, "/154", flush=True))
    b = io.BytesIO()
    np.savez_compressed(b, **data)
    report = {
        "n": len(np.unique(data["id"])),
        "rows": len(data["id"]),
        "shape": data["data"].shape,
        "fields": scores.FIELDS,
        "arms": scores.ARMS,
        "targets": scores.OUTCOME,
        "folds": 154,
        "fit": cash_data.PIN,
        "code": digest(__file__),
        "engine": digest(scores.__file__),
        "data": check_write(EVIDENCE, b.getvalue()),
        "promotion": False,
        "execution_allowed": False,
    }
    print(check_write(RECORD, encode(report, pretty=True)), report["n"])


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    run()
