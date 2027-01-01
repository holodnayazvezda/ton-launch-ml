"""Audit of the strictly positive 1 TON conditional quote under the original response bounds."""

from __future__ import annotations

import argparse
import gzip
import json
from hashlib import sha256
from typing import NamedTuple

from . import participants as people
from . import response_bounds as rb
from . import return_dist_donor as dist
from .core import HOME, TON, digest, encode, read, require, save

BASE = HOME / "return_dist_execution"
PLAN = "b832027c920cb953b35a643672b16045df5c2b8e7f31b825516c1d30a85eb881"
SEAL = "2f1f4298f6487545c9e38bc7ad692bb21eb7a3fb3e900d9480557e30399f9eed"
COST = rb.COST
HIGH_COST = 10_000_000
MISS = dist.rd.REFUSAL
CLOCK = (rb.DECISION, rb.ENTRY, rb.EXIT)
STREAMS = ("half", "donor", "extra")


class Decision(NamedTuple):
    key: str
    t0: int
    period: str
    issuer: str
    buyers: tuple[str, ...]
    omitted: int
    sparse: bool
    half: float
    donor: float

    @property
    def day(self):
        return (self.t0 + rb.DECISION) // 86400


class Outcome(NamedTuple):
    quote: int
    passed: bool
    response: dict


def design():
    spec = read(BASE / "plan.json", PLAN)
    pins = spec["inputs"]
    require(
        spec["schema"] == "ton-return-dist-execution-1"
        and pins["forecast_seal"] == dist.SEAL
        and pins["response_seal"] == rb.SEAL
        and pins["participant_plan"] == people.PLAN
        and pins["participant_proof"] == digest(people.PROOF)
        and spec["stake_nt"] == TON
        and spec["pair_cost_nt"] == dist.rd.COST == COST
        and spec["miss_nt"] == 0
        and spec["miss_stress_nt"] == MISS
        and spec["higher_pair_stress_nt"] == HIGH_COST
        and spec["cap_bps"] == rb.CAP == 500
        and tuple(spec["clock"]) == CLOCK == (60, 65, 245)
        and spec["execution_allowed"] is False,
        "Release, inputs or schedule changed",
    )
    rb.design()
    dist.design()
    return spec


def forecasts():
    """Only as-of means, membership and early roles leave this reader. Held labels stay separate."""
    design()
    pin = dist.release()
    file = dist.BASE / "audit.json.gz"
    require(
        file.resolve() == file and file.stat().st_size <= 60_000_000 and digest(file) == pin["archive"],
        "Modified transfer archive",
    )
    with gzip.open(file, "rb") as stream:
        raw = stream.read(180_000_001)
    require(
        len(raw) <= 180_000_000 and sha256(raw).hexdigest() == pin["table"], "Invalid transfer table"
    )
    table = json.loads(raw)
    del raw
    require(
        table["plan"] == dist.PLAN
        and tuple(table["fields"]) == dist.COLUMNS
        and table["execution_allowed"] is False
        and len(table["records"]) == 9886,
        "Unexpected return-law archive",
    )
    roles = {dist.checksum(r["jetton"]): r for r in people.interactions()}
    require(
        len(roles) == rb.N and all(rb.allowed(r["t0"]) for r in roles.values()),
        "Unexpected early participant history",
    )
    seen = set()
    signals = []
    quoted = {}
    ix = dist.IX
    for key, t0, period, issuer, excluded, _, _, parts in table["records"]:
        roles_row = roles[key]
        require(
            key not in seen
            and rb.allowed(t0)
            and t0 == roles_row["t0"]
            and issuer == dist.checksum(roles_row["issuer"])
            and period in dist.prior.FOLDS
            and parts["anchor"][0] == 1,
            "Anchor identity mismatch",
        )
        seen.add(key)
        means = tuple(x[ix["pre_mean"]] for x in parts["anchor"][-1])
        require(
            (means[0] > 0) == ("anchor.half_positive" in parts)
            and (means[1] > 0) == ("anchor.donor_positive" in parts),
            "Activation sign changed",
        )
        if max(means) <= 0:
            continue
        buyers = tuple(dist.checksum(key) for key, _ in roles_row["buyers"])
        require(
            len(buyers) == len(set(buyers)) == min(roles_row["external"], people.MAX_BUYERS)
            and issuer not in buyers,
            "Changed top-buyer membership",
        )
        signals.append(
            Decision(
                key,
                t0,
                period,
                issuer,
                buyers,
                roles_row["external"] - len(buyers),
                excluded > 0.01,
                *means,
            )
        )
        n, entries, unmarked, values = parts["anchor"]
        actual = values[0][ix["known_observed"]] * TON
        require(
            n == 1
            and entries in (0, 1)
            and not unmarked
            and abs(actual - round(actual)) < 1e-4
            and all(
                v[ix["known_n"]] == 1 and abs(v[ix["known_observed"]] * TON - actual) < 1e-4
                for v in values
            )
            and (entries or round(actual) == 0),
            "Unexpected missing or altered static quote",
        )
        quoted[key] = (round(actual), bool(entries))
    signals.sort(key=lambda x: (x.t0, x.key))
    return signals, quoted


def streams(signals):
    half = [x for x in signals if x.half > 0]
    donor = [x for x in signals if x.donor > 0]
    extra = [x for x in signals if x.donor > 0 and x.half <= 0]
    require(
        len(half) == 583
        and len(donor) == len(signals) == 598
        and len(extra) == 15
        and all(x.donor > 0 for x in half),
        "Frozen positive-mean roster changed",
    )
    return {"half": half, "donor": donor, "extra": extra}


def schedule(ordered):
    """Ex-ante reservation. Outcome information is never supplied, even after a possible miss."""
    free = 0
    selected = []
    for signal in ordered:
        if signal.t0 + rb.DECISION >= free:
            selected.append(signal)
            free = signal.t0 + rb.EXIT + 1
    return selected


def halt(ordered, labels):
    """Diagnostic stress only. At +245, stop if the first unresolved record remains open."""
    result = []
    for x in ordered:
        result.append(x)
        if labels[x.key].response["status"] == "unknown":
            break
    return result


def gather():
    signals, quote = forecasts()
    cohorts = streams(signals)
    one = {key: schedule(group) for key, group in cohorts.items()}
    roster = sha256(encode([[x.key, x.t0, x.half, x.donor] for x in signals])).hexdigest()
    for tag, n, expected in (
        ("half", 483, 22864332272),
        ("donor", 497, 23884272568),
        ("extra", 14, 1019940296),
    ):
        require(
            sum(quote[x.key][1] for x in cohorts[tag]) == n
            and sum(quote[x.key][0] for x in cohorts[tag]) == expected,
            "Unmatched signal count or static amount",
        )
    # Original frozen bounds only. No corrective overlay or recoding of open prices.
    source = {dist.checksum(r["jetton"]): r for r in rb.rows()}
    facts = {}
    for x in signals:
        record = source[x.key]
        require(record["eligible"] and record["t0"] == x.t0, "Unmatched activation or minute")
        facts[x.key] = Outcome(*quote[x.key], record)
    return cohorts, one, facts, roster


def compute():
    from . import return_dist_execution_stats as stats

    cohorts, one, facts, roster = gather()
    return stats.assess(cohorts, one, facts, roster)


def report():
    design()
    require(SEAL, "Unsealed execution study")
    spec = read(BASE / "seal.json", SEAL)
    require(spec["plan"] == PLAN and spec["execution_allowed"] is False, "Wrong response study")
    return read(BASE / "report.json", spec["report"])


def verify():
    doc = report()
    require(compute() == doc, "Selection, response intervals or capacity changed")
    return doc


def publish():
    require(not SEAL and not (BASE / "seal.json").exists(), "Already frozen")
    doc = compute()
    save(BASE / "report.json", doc)
    save(
        BASE / "seal.json",
        {
            "plan": PLAN,
            "roster": doc["roster"],
            "report": digest(BASE / "report.json"),
            "execution_allowed": False,
        },
    )
    print(digest(BASE / "seal.json"))
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    doc = verify()
    if args.json:
        print(encode(doc).decode(), end="")
    else:
        from . import return_dist_execution_stats as stats

        stats.show(doc)


if __name__ == "__main__":
    main()
