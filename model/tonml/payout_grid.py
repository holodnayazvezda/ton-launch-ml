"""An isolated conditional scenario. Never a source of unconditional fills."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256

from . import impact as impact
from . import payout as m
from . import payout_grid_engine as engine
from . import response_grid as g
from . import response_refine_grid as rg
from .core import HOME, TON, digest, encode, put, read, require, save
from .price_assess import unzip

BASE = HOME / "payout_grid"
PLAN = "3f6ac449a335681baf1769c36ccb1234df2dad2c8fcbbe1e7f58e07f97e67d92"
SEAL = "60e38bc410148a6ffaf304719753e6953db37451d2b564433acef6859bc8c6a2"
LIMIT = 12_000_000


def design():
    spec = read(BASE / "plan.json", PLAN)
    links = dict(payout=m.SEAL, original=g.SEAL, refined_plan=rg.PLAN, conditional_model=impact.SEAL)
    require(
        spec["inputs"] == links
        and spec["population"] == g.N
        and spec["execution_allowed"] is False
        and spec["clock"] == [60, 65, 245]
        and spec["cost"] == g.COST
        and spec["schema"] == "ton-payout-response-sensitivity-v1",
        "Changed settlement price protocol",
    )
    require(rg.SEAL, "Range grid not sealed")
    return spec


def chosen():
    return {r["ordinal"]: r for r in m.packed() if r["reason"] is None}


def reconstruct():
    design()
    cases = m.cases()
    records = chosen()
    stats = {z: Counter() for z in g.SIZES}
    prior = m.pre.rows()
    out = []
    states = g.surface.j.o.c.rows()
    for i, ((a, t, old), state) in enumerate(zip(rg.rows(), states, strict=True)):
        if i not in records:
            continue
        row = records[i]
        path = m.path(cases[i], row, state)
        revised, credit = engine.project(path, row, old, stats)
        require(
            state["jetton"] == a == prior[i]["jetton"] and state["t0"] == t == prior[i]["t0"],
            "Misaligned settlement",
        )
        if credit is None:
            v = prior[i]
            q = revised[10]
            if v["status"] in ("strict", "miss"):
                require(
                    q.status == v["status"] and q.low == v["low_nt"] and q.high == v["high_nt"],
                    "Different pre-entry status",
                )
            if v["status"] == "bounded":
                require(
                    q.status == "bounded" and v["low_nt"] <= q.low <= q.high <= v["high_nt"],
                    "Widened pre-entry case",
                )
        out.append(encode((i, revised, credit)))
    require(
        len(records) == len(out) == m.report()["by"]["all"]["verified"],
        "Incomplete payout response audit",
    )
    return b"".join(out), {str(k): dict(v) for k, v in stats.items()}


def join(body, *, detail=None):
    records = chosen()
    material = [json.loads(line) for line in body.splitlines()]
    require([r[0] for r in material] == sorted(records), "Unknown conditional rows")
    material = {i: (cells, credit) for i, cells, credit in material}
    for i, (a, t, old) in enumerate(rg.rows()):
        if i in material:
            items, credit = material.pop(i)
            row = records[i]
            later = any(p["age"] > 65 for p in row["claims"])
            require((credit is not None) == later, "Unexpected payout timing")
            new = engine.validate(old, tuple(g.Cell(*u) for u in items), later=later)
            if detail is not None:
                detail(i, row, a, t, old, new, credit)
            yield a, t, new
        else:
            yield a, t, old
    require(not material, "Orphaned settlement records")


def summarize(body, checks):
    roster = g.held()
    group_names = ("all", "held", "december")
    coverage = {key: Counter() for key in group_names}
    value = {key: Counter() for key in group_names}
    transitions = {key: {f"{z}_{b}": Counter() for z in g.SIZES for b in g.CAPS} for key in group_names}

    def detail(i, row, a, t, old, new, credit):
        keys = ["all"]
        ref = roster.get(sha256(a.encode()).hexdigest())
        if ref:
            require(ref[0] == t, "Mismatched calendar")
            keys.append("held")
            if ref[1].startswith("dec"):
                keys.append("december")
        for key in keys:
            scope = "upper_sensitivity" if credit else "pre_only"
            coverage[key][scope] += 1
            if credit is not None:
                cause, change = credit
                value[key][cause] += 1
                if cause == "counted":
                    require(type(change) is int, "Missing conditional amount")
                    value[key]["changed"] += int(change != 0)
                    value[key]["larger"] += int(change > 0)
                    value[key]["smaller"] += int(change < 0)
                    value[key]["sum_delta_nt"] += change
                else:
                    require(change is None, "Made-up claim amount")
            for j, (u, v) in enumerate(zip(old, new, strict=True)):
                z, b = g.SIZES[j // 3], g.CAPS[j % 3]
                dest = transitions[key][f"{z}_{b}"]
                dest[f"{u.status}_to_{v.status}"] += 1
                if u.allowed:
                    for k in g.THRESHOLDS:
                        x0, x1 = g.interval(u, z, k)
                        y0, y1 = g.interval(v, z, k)
                        require(x0 <= y0 <= y1 <= x1, "Changed resolved event")
                        dest["added_" + str(k)] += y0 - x0
                        dest["excluded_" + str(k)] += x1 - y1

    counts = g.census(join(body, detail=detail))
    require(
        coverage["all"]["upper_sensitivity"] == m.report()["by"]["all"]["after"]
        and coverage["all"]["pre_only"] == m.report()["by"]["all"]["pre_only"],
        "Uncounted settlement periods",
    )
    return dict(
        plan=PLAN,
        range_seal=rg.SEAL,
        n=g.N,
        execution_allowed=False,
        conditional_only=True,
        checks=checks,
        changes=transitions,
        fee_delta=value,
        coverage=coverage,
        by=counts,
    )


def release():
    design()
    require(SEAL, "Conditional settlement experiment not yet released")
    card = read(BASE / "seal.json", SEAL)
    require(
        card["plan"] == PLAN
        and card["n"] == g.N
        and card["range_seal"] == rg.SEAL
        and card["conditional_only"] is True
        and card["execution_allowed"] is False,
        "Wrong sensitivity release",
    )
    return card


def report():
    return read(BASE / "report.json", release()["report"])


def payload():
    index = release()
    file = BASE / "differences.jsonl.gz"
    require(
        file.is_file() and not file.is_symlink() and digest(file) == index["archive"],
        "Conditional tape replaced",
    )
    data = unzip(file, LIMIT)
    require(sha256(data).hexdigest() == index["raw"], "Wrong conditional tape")
    return data


def rows():
    yield from join(payload())


def build():
    require(SEAL is None and not (BASE / "seal.json").exists(), "Already sealed")
    m.verify()
    raw, checks = reconstruct()
    doc = summarize(raw, checks)
    require(len(raw) < LIMIT, "Extra settlement records")
    body = gzip.compress(raw, compresslevel=5, mtime=0)
    put(BASE / "differences.jsonl.gz", body)
    save(BASE / "report.json", doc)
    card = dict(
        plan=PLAN,
        range_seal=rg.SEAL,
        n=g.N,
        execution_allowed=False,
        conditional_only=True,
        report=digest(BASE / "report.json"),
        raw=sha256(raw).hexdigest(),
        archive=sha256(body).hexdigest(),
    )
    save(BASE / "seal.json", card)
    print("SHA-256", digest(BASE / "seal.json"))
    return doc


def verify(*, sources=False):
    doc = report()
    body = payload()
    if sources:
        raw, checks = reconstruct()
        require(body == raw and checks == doc["checks"], "Wrong order reconstruction")
    require(doc == summarize(body, doc["checks"]), "Changed settlement sensitivity")
    return doc


def show(doc):
    print("Сценарий с выплатами · предположения о кривой · 1 TON, лимит +5%")
    print("Окно      Запуски   Ранее открыто   Осталось   Нижняя +20%   Верхняя +20%")
    for group in ("all", "held", "december"):
        k = f"{TON}_500"
        item = doc["by"][group][k]
        prior = item["unknown"] + sum(
            v
            for field, v in doc["changes"][group][k].items()
            if field.startswith("unknown_to_") and field != "unknown_to_unknown"
        )
        print(
            f"{group:10} {item['eligible']:6}   {prior:8}   {item['unknown']:9}   {item['low_20']:9}   {item['high_20']:10}"
        )
    print("Оценка выплаты в изменённых условиях", doc["fee_delta"]["all"])
    print("Расчёт условный. Подтверждение исполнения и торговля отсутствуют.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for name in ("build", "verify", "sources"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    doc = (
        build()
        if args.build
        else verify(sources=args.sources)
        if args.verify or args.sources
        else report()
    )
    show(doc)


if __name__ == "__main__":
    main()
