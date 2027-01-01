"""Audit of frozen upside-tail transfer on the complete terminal TON return law."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from hashlib import sha256

from . import donors as donor
from . import return_dist as rd
from . import return_dist_assess as prior
from .core import HOME, digest, encode, put, read, require, save

BASE = HOME / "return_dist_donor"
PLAN = "cce2b0c9c7579a9ec797a239c9ba8f2f56071d027c79e466bcc13ab095fd6ea1"
SEAL = "a0c30e19df19aea941dc38ba74deecb6dfee2b5db547dd8b04c1b00c28f9dc5e"
METHODS = ("half", "donor")
SCOPE = ("main", "grid", "anchor")
SIGN = ("half_positive", "donor_positive", "both_positive", "new_positive", "lost_positive")
EXTRA = (
    "predicted_positive_part",
    "predicted_negative_part",
    "predicted_above_one",
    "actual_positive_part",
    "actual_negative_part",
    "actual_above_one",
    "predicted_fee",
    "actual_fee",
    "predicted_bad_exit",
    "actual_bad_exit",
    "pre_mean",
)
COLUMNS = (*prior.FIELDS, *EXTRA)
IX = {k: i for i, k in enumerate(COLUMNS)}


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["schema"] == "ton-return-dist-donor-1"
        and spec["inputs"]
        == {
            "distribution": rd.SEAL,
            "donors": donor.SEAL,
            "surface": rd.surface.SEAL,
            "fit": rd.surface.FIT,
        }
        and tuple(spec["methods"]) == METHODS
        and spec["n"] == 9886
        and spec["clock"] == [60, 65, 245]
        and spec["pair_cost_nt"] == rd.COST
        and spec["refusal_stress_nt"] == rd.REFUSAL
        and spec["execution_allowed"] is False,
        "Incorrect design or changed historical release",
    )
    rd.design()
    donor.design()
    return spec


def donor_rows():
    card = donor.release()
    payload = gzip.decompress((donor.BASE / "scores.csv.gz").read_bytes())
    require(sha256(payload).hexdigest() == card["table"], "Donor projection changed")
    yield from csv.DictReader(io.StringIO(payload.decode()))


def baseline():
    return rd.projection(rd.manifest()["projection"])["records"]


def checksum(row):
    return sha256(row.encode()).hexdigest()


def stamp(row):
    return [
        checksum(row["jetton"]),
        int(row["t0"]),
        row["period"],
        checksum(row["issuer"]),
        float(row["original_missing"]),
        float(row["remaining"]),
        float(row["mass"]),
    ]


def legacy_metrics_error(row, reference, admission):
    master, ts, period, _, excluded, _, _, parts = row
    require(
        row[:-1] == stamp(admission)
        and reference[:3] == [master, ts, period]
        and abs(reference[4] - excluded) < 1e-10
        and parts["main"][0] == reference[5]
        and parts["grid"][0] == int(admission["n"])
        and parts["anchor"][0] == 1
        and parts["main"][0] + 3 == parts["grid"][0],
        "Different release, identity or number of supported cells",
    )
    baseline_difference = max(
        abs(a - b)
        for a, b in zip(parts["main"][-1][0][: len(prior.FIELDS)], reference[-1][1], strict=True)
    )
    donor_difference = max(
        abs(parts["grid"][-1][i][IX["up20_ll"]] - float(admission[tag + "_up20"]))
        for i, tag in enumerate(METHODS)
    )
    require(
        baseline_difference < 1e-9 and donor_difference < 1e-10,
        f"Different distribution or +20 score at {ts}, errors {baseline_difference:g}, {donor_difference:g}",
    )
    return baseline_difference, donor_difference


def release():
    design()
    require(SEAL, "Unsealed audit")
    card = read(BASE / "seal.json", SEAL)
    require(card["plan"] == PLAN and card["execution_allowed"] is False, "Incomplete frozen audit")
    return card


def report():
    return read(BASE / "report.json", release()["report"])


def verify(*, sources=False):
    from . import return_dist_donor_stats as stats

    doc = report()
    pin = release()
    file = BASE / "audit.json.gz"
    require(
        file.resolve() == file and file.stat().st_size <= 60_000_000 and digest(file) == pin["archive"],
        "Modified compressed audit",
    )
    with gzip.open(file, "rb") as stream:
        raw = stream.read(180_000_001)
    require(len(raw) <= 180_000_000 and sha256(raw).hexdigest() == pin["table"], "Replaced audit table")
    table = json.loads(raw)
    del raw
    require(stats.summary(table) == doc, "Aggregate changed")
    del table
    if sources:
        from . import return_dist_donor_fit as fit

        require(
            sha256(encode(fit.reconstruct())).hexdigest() == pin["table"], "Historical transfer changed"
        )
    return doc


def publish(*, table=None):
    from . import return_dist_donor_stats as stats

    require(not SEAL and not (BASE / "seal.json").exists(), "Already frozen")
    if table is None:
        from . import return_dist_donor_fit as fit

        table = fit.reconstruct(progress=True)
    doc = stats.summary(table)
    raw = encode(table)
    archive = gzip.compress(raw, compresslevel=5, mtime=0)
    require(len(raw) <= 180_000_000 and len(archive) <= 60_000_000, "Audit too large")
    if (BASE / "audit.json.gz").exists():
        require(
            digest(BASE / "audit.json.gz") == sha256(archive).hexdigest(),
            "Existing first-pass table does not match reconstructed transfer",
        )
    else:
        put(BASE / "audit.json.gz", archive)
    save(BASE / "report.json", doc)
    card = {
        "plan": PLAN,
        "table": sha256(raw).hexdigest(),
        "archive": sha256(archive).hexdigest(),
        "report": digest(BASE / "report.json"),
        "execution_allowed": False,
    }
    save(BASE / "seal.json", card)
    print(digest(BASE / "seal.json"))
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", action="store_true", help="Recompute all seven historical forests")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    doc = verify(sources=args.sources)
    if args.json:
        print(encode(doc).decode(), end="")
    else:
        from . import return_dist_donor_stats as stats

        stats.show(doc)


if __name__ == "__main__":
    main()
