"""Paired payout sensitivity of the unchanged +120 trigger, with an exhaustive short-path audit."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256

from . import exit_trigger as ordinary
from . import exit_trigger_audit as independent
from . import exit_trigger_forward as portable
from . import exit_trigger_stats as stats
from . import payout_grid as payments
from .core import HOME, digest, encode, put, read, require, save
from .price_assess import unzip
from .rb_fresh_engine import FreshPath

BASE = HOME / "exit_trigger_payout"
PLAN = "c6339dd26da374677933cf5364d5ae2fcf14cfbcec9314c55c6ee1f21694e83a"
SEAL = "3ba2179f9ca7a5b326d29d761abb593863f7014e6ef2fd99f968a7294265a0fb"
g = ordinary.g
dx = ordinary.FORECAST
fixed = ordinary.fixed
e = ordinary.engine


def design():
    spec = read(BASE / "plan.json", PLAN)
    old = ordinary.design()
    require(
        spec["inputs"]
        == dict(
            trigger=ordinary.SEAL,
            ordinary_design=ordinary.PLAN,
            fixed=fixed.SEAL,
            payout=payments.SEAL,
            verified_payments=payments.m.SEAL,
        )
        and all(
            spec[k] == old[k]
            for k in (
                "clock",
                "pair_cost",
                "target_nt",
                "cap_bps",
                "size",
                "rule",
                "bootstrap",
                "limits",
                "n",
                "held",
                "metrics",
                "execution_allowed",
            )
        )
        and spec["schema"] == "ton-exit-trigger-payout-1"
        and spec["conditional_payout"] is True
        and spec["audit_max"] == independent.MAX_AFTER_ENTRY
        and independent.DEBIT == e.CASH
        and independent.THRESHOLD == e.TARGET,
        "Different approval, trigger or sources",
    )
    return spec


def compute():
    design()
    tape = g.rb.unpack(g.rb.TAPE, g.rb.TAPE_SHA)
    states = g.surface.j.o.c.rows()
    cases = payments.chosen()
    raw = bytearray()
    checks = Counter()
    audit = {k: Counter() for k in ("ordinary", "payout")}
    for i, (signal, line, old, paid) in enumerate(
        zip(states, tape.splitlines(), ordinary.rows(), fixed.rows("payout"), strict=True)
    ):
        asset = signal["jetton"]
        require(
            (dx.A.checksum(asset), signal["t0"]) == (old.key, old.t0) == (paid.key, paid.t0)
            and g.rb.allowed(old.t0),
            "Unmatched historical window",
        )
        path = FreshPath(json.loads(line), signal)
        row = cases.pop(i, None)
        clean = FreshPath((asset, row["records"], [], None), signal) if row is not None else None
        try:
            pair = portable.one(path, clean, row)
            require(
                pair.ordinary == old[2:] and pair.conditional[1:] == (paid.cells[1], paid.cells[-1]),
                "Disagreement with frozen prices",
            )
            q = pair.conditional.outcome
            independent.compare(path, [], old.outcome, audit["ordinary"])
            independent.compare(clean or path, [] if row is None else row["claims"], q, audit["payout"])
        except (ValueError, TypeError) as err:
            raise ValueError(f"Different outcome at historical ordinal {i}") from err
        if row is not None:
            checks["verified"] += 1
            checks["later_payment"] += int(any(x["age"] > 65 for x in row["claims"]))
            checks["earlier_payment"] += int(any(x["age"] < 65 for x in row["claims"]))
            checks["before_trigger_after_entry"] += int(any(65 < x["age"] < 120 for x in row["claims"]))
            checks["tie"] += int(any(x["age"] == 125 for x in row["claims"]))
            checks["changed"] += int(q != old.outcome)
            checks[old.outcome.status + "_to_" + q.status] += 1
        checks["all_keys"] += 1
        raw.extend(encode((old.key, old.t0, q)))
    require(not cases and checks["all_keys"] == g.N, "Missing original launches")
    return bytes(raw), dict(projection=dict(checks), audit={k: dict(v) for k, v in audit.items()})


def parse(raw):
    require(len(raw) <= ordinary.LIMIT, "Unexpected sensitivity archive")
    rows = []
    for line, control, prior in zip(
        raw.splitlines(), fixed.rows("payout"), ordinary.rows(), strict=True
    ):
        key, t0, body = json.loads(line)
        q = e.Result(*body)
        require(
            (key, t0, q.entries)
            == (control.key, control.t0, control.entry_ranks)
            == (prior.key, prior.t0, prior.outcome.entries),
            "Unaligned sensitivity archive",
        )
        r = ordinary.Record(key, t0, q, control.cells[1], control.cells[-1])
        ordinary.validate(r)
        if prior.outcome.status != "unknown":
            require(prior.outcome == q, "Closed adaptive classification changed")
        rows.append(r)
    require(len(rows) == g.N, "Missing evidence")
    return rows


def summary(rows, checks):
    index = {r.key: r for r in rows}
    groups = {"all": [r for r in rows if r.outcome.allowed], "held": [], "december": []}
    periods = {}
    for tag in (*dx.A.prior.FOLDS, *dx.METHODS):
        groups[tag] = []
    for f in dx.forecasts():
        r = index[f.key]
        require(r.t0 == f.t0 and r.outcome.allowed, "Different forecast cohort")
        groups["held"].append(r)
        groups[f.period].append(r)
        periods[r.key] = f.period
        if f.period.startswith("dec"):
            groups["december"].append(r)
        for tag in dx.METHODS:
            if getattr(f, tag)[fixed.engine.ANCHOR] > 0:
                groups[tag].append(r)
    for tag in dx.METHODS:
        groups[tag + "_fixed"] = stats.clocks.schedule(
            sorted(groups[tag], key=lambda r: (r.t0, r.key)), ordinary.LATE
        )
    reference = fixed.report("payout")
    original = {r.key: r.outcome for r in ordinary.rows()}
    by = {tag: stats.assess(part) for tag, part in groups.items()}
    for tag, panel in by.items():
        for key, t in zip(stats.FIXED, portable.TIMES, strict=True):
            frozen = reference["by"][tag][str(t)]
            require(
                all(
                    frozen[k] == panel[key][k]
                    for k in ("n", "status", "counts", "base", "strict_nt", "cost_stress")
                ),
                "Mismatched fixed assessment",
            )
        new = [
            r.outcome
            for r in groups[tag]
            if original[r.key].status == "unknown" and r.outcome.status != "unknown"
        ]
        panel["recovered"] = stats.outcomes(new)
        panel["resolved_unknown_trigger"] = sum(
            original[r.key].trigger == "unknown" and r.outcome.trigger != "unknown" for r in groups[tag]
        )
    ci = stats.block_ci(groups["held"], periods)
    require(ci["n_blocks"] == reference["paired_held"]["n_blocks"], "Different paired blocks")
    joint = (
        ci["intervals"]["early"]["yes20"][0] > 0
        and by["held"]["outcome"]["uncertain20"] <= by["held"]["early"]["uncertain20"]
    )
    return dict(
        plan=PLAN,
        n=len(rows),
        unavailable=len(rows) - len(groups["all"]),
        conditional_payout=True,
        execution_allowed=False,
        checks=checks,
        by=by,
        paired_held=ci,
        primary_joint_condition=joint,
    )


def release():
    design()
    require(SEAL, "No sensitivity release")
    card = read(BASE / "seal.json", SEAL)
    require(
        card["plan"] == PLAN
        and card["fields"] == list(e.Result._fields)
        and card["conditional_payout"] is True
        and card["execution_allowed"] is False,
        "Unverified trigger release",
    )
    return card


def report():
    return read(BASE / "report.json", release()["report"])


def dataset():
    card = release()
    file = BASE / "labels.jsonl.gz"
    require(
        file.is_file() and not file.is_symlink() and digest(file) == card["archive"],
        "Corrupt alternative labels",
    )
    raw = unzip(file, ordinary.LIMIT)
    require(sha256(raw).hexdigest() == card["raw"], "Wrong alternative trigger data")
    return raw


def rows():
    return parse(dataset())


def publish(*, projected=None):
    design()
    require(not SEAL and not (BASE / "seal.json").exists(), "Sensitivity archive already sealed")
    raw, checks = projected if projected is not None else compute()
    doc = summary(parse(raw), checks)
    body = gzip.compress(raw, compresslevel=5, mtime=0)
    put(BASE / "labels.jsonl.gz", body)
    save(BASE / "report.json", doc)
    card = dict(
        plan=PLAN,
        fields=list(e.Result._fields),
        archive=sha256(body).hexdigest(),
        raw=sha256(raw).hexdigest(),
        report=digest(BASE / "report.json"),
        conditional_payout=True,
        execution_allowed=False,
    )
    save(BASE / "seal.json", card)
    print("SHA-256", digest(BASE / "seal.json"))
    return doc


def verify(*, sources=False):
    doc = report()
    if sources:
        raw, checks = compute()
        require(dataset() == raw and doc["checks"] == checks, "Reproduced branches differ")
    require(summary(rows(), doc["checks"]) == doc, "Changed conditional counts")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--part",
        choices=("all", "held", "december", "half", "donor", "half_fixed", "donor_fixed"),
        default="held",
    )
    args = parser.parse_args()
    doc = verify(sources=args.sources) if args.verify or args.sources else report()
    if args.json:
        print(encode(doc).decode(), end="")
    else:
        print("Сценарий с условным сохранением резервов при выплате. Исполнение кошельком не проверено.")
        stats.show(doc["by"][args.part])


if __name__ == "__main__":
    main()
