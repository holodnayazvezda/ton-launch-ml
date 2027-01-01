"""Cross frozen conditional TON forecast means with multi-amount execution bounds. No wallet access."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from hashlib import sha256
from typing import NamedTuple

from . import response_grid as g
from . import response_refine_grid as refined
from . import return_dist_execution as anchor
from .core import HOME, digest, encode, put, read, require, save
from .price_assess import unzip

BASE = HOME / "return_dist_grid_execution"
PLAN = "26e7ffe47e597c21806014dbf41ac2c7721cd9a8356cb9e1e7bf56121ce4864f"
GRID = "0e5826540f916361c155422b9b430b96f31cdf42bd28306740bea8f0f5da445d"
MEANS = "c71472971977108252065a0f69f94348e4817b0eafbea1ffd38a2d2a2f99887e"
SEAL = "b03023419d68aa6c388854ee7b2c0f7e37cc858dea57c5a5910123e7b39d615e"
N = 9886
CELLS = 237261
SIZES, CAPS = g.SIZES, g.CAPS
TAG = tuple((size, cap) for size in SIZES for cap in CAPS)
A = anchor.dist
METHODS = A.METHODS
CAPACITY = ("all", "one")
LIMIT = 28_000_000


class Forecast(NamedTuple):
    key: str
    t0: int
    period: str
    issuer: str
    half: tuple
    donor: tuple

    @property
    def day(self):
        return (self.t0 + anchor.rb.DECISION) // 86400


def design():
    spec = read(BASE / "plan.json", PLAN)
    anchor.design()
    refined.design()
    require(
        spec["schema"] == "ton-return-dist-grid-execution-1"
        and spec["inputs"]
        == dict(
            distribution=A.rd.SEAL,
            donor=A.SEAL,
            anchor=anchor.SEAL,
            original=g.SEAL,
            refined_plan=refined.PLAN,
        )
        and refined.SEAL == GRID
        and spec["n"] == N
        and spec["eligible_cells"] == CELLS
        and tuple(spec["amounts"]) == SIZES == A.rd.SIZES
        and tuple(spec["caps"]) == CAPS == A.rd.CAPS
        and tuple(spec["clock"]) == anchor.CLOCK
        and spec["pair_cost_nt"] == g.COST == A.rd.COST
        and spec["miss_nt"] == 0
        and spec["miss_stress_nt"] == anchor.MISS
        and spec["higher_pair_stress_nt"] == anchor.HIGH_COST
        and tuple(spec["methods"]) == METHODS
        and spec["execution_allowed"] is False,
        "Cross-study inputs or protocol changed",
    )
    return spec


def parse(raw):
    seen = set()
    count = 0
    records = []
    for line in raw.splitlines():
        key, t0, period, issuer, first, second = json.loads(line)
        require(
            key not in seen
            and g.rb.allowed(t0)
            and period in A.prior.FOLDS
            and len(first) == len(second) == len(TAG)
            and len(issuer) == len(key) == 64,
            "Forecast clock or identity mismatch",
        )
        seen.add(key)
        for k, (a, b) in enumerate(zip(first, second, strict=True)):
            require(
                (a is None) == (b is None) == (first[3 * (k // 3)] is None)
                and (a is None or type(a) is type(b) is float and math.isfinite(a) and math.isfinite(b)),
                "Impossible eligibility or mean",
            )
            count += a is not None
        require(first[refined.ANCHOR] is not None, "Missing anchor")
        records.append(Forecast(key, t0, period, issuer, tuple(first), tuple(second)))
    require(len(records) == N and count == CELLS, "Forecast census changed")
    return records


def means_card():
    design()
    require(MEANS, "Forecast roster not released")
    card = read(BASE / "means.json", MEANS)
    require(
        card["plan"] == PLAN
        and card["n"] == N
        and card["eligible_cells"] == CELLS
        and card["execution_allowed"] is False,
        "Changed means roster",
    )
    return card


def raw_means():
    card = means_card()
    file = BASE / "means.jsonl.gz"
    require(
        file.is_file() and not file.is_symlink() and digest(file) == card["archive"],
        "Changed means archive",
    )
    raw = unzip(file, LIMIT)
    require(sha256(raw).hexdigest() == card["raw"], "Changed means")
    return raw


def forecasts():
    return parse(raw_means())


def publish_means(raw):
    from . import return_dist_grid_execution_check as check

    design()
    require(not MEANS and not (BASE / "means.json").exists(), "Already frozen")
    evidence = check.confirm(parse(raw))
    out = gzip.compress(raw, compresslevel=5, mtime=0)
    put(BASE / "means.jsonl.gz", out)
    card = dict(
        plan=PLAN,
        n=N,
        eligible_cells=CELLS,
        execution_allowed=False,
        check=evidence,
        archive=sha256(out).hexdigest(),
        raw=sha256(raw).hexdigest(),
    )
    save(BASE / "means.json", card)
    print("Means release", digest(BASE / "means.json"))


def compute():
    from . import return_dist_grid_execution_stats as stats

    return stats.summary(forecasts())


def publish():
    require(not SEAL and not (BASE / "seal.json").exists(), "Already frozen")
    doc = compute()
    save(BASE / "report.json", doc)
    card = dict(
        plan=PLAN,
        means=MEANS,
        refined=refined.SEAL,
        execution_allowed=False,
        report=digest(BASE / "report.json"),
    )
    save(BASE / "seal.json", card)
    print("SHA-256", digest(BASE / "seal.json"))
    return doc


def report():
    means_card()
    require(SEAL, "No cross-study release")
    card = read(BASE / "seal.json", SEAL)
    require(
        card["plan"] == PLAN
        and card["means"] == MEANS
        and card["refined"] == refined.SEAL
        and card["execution_allowed"] is False,
        "Mismatched execution audit",
    )
    return read(BASE / "report.json", card["report"])


def verify(*, sources=False):
    from . import return_dist_grid_execution_check as check

    if sources:
        from . import return_dist_grid_execution_fit as fit

        require(fit.reconstruct() == raw_means(), "Held predictions changed")
    require(check.confirm(forecasts()) == means_card()["check"], "Forecast subgroup changed")
    doc = report()
    require(compute() == doc, "Selection or admitted cash estimates changed")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", action="store_true", help="Reconstruct all forecasts and intervals")
    parser.add_argument("--verify", action="store_true", help="Verify all means and selected positions")
    parser.add_argument("--method", choices=METHODS, default="half")
    parser.add_argument("--slots", choices=CAPACITY, default="one")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    doc = verify(sources=args.sources) if args.verify or args.sources else report()
    if args.json:
        print(encode(doc).decode(), end="")
    else:
        from . import return_dist_grid_execution_stats as stats

        stats.show(doc, args.method, args.slots)


if __name__ == "__main__":
    main()
