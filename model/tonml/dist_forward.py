"""Separate distribution, delayed-sale and stake sensitivity forecasts on the same first minutes."""

from __future__ import annotations

import time
from hashlib import sha256

from .core import digest, encode, read, require
from .dist_data import BASE, PLAN
from .dist_model import forecast, load
from .update import config, directory
from .verify import lines

WEIGHTS = "1010b245c28d4499a78d3e453109fc753d9c74d6ae26519e285603b59fd9375a"
FROZEN = "5b04a263601d87240e20f8f7c78a09f60910ee4fcbb7b86252c86571b04afd98"


def forecasts(root):
    from . import (
        allocation,
        allocation_check,
        jump_check,
        jumps,
        rolling,
        rolling_check,
    )

    registration = config()
    require(root.name in registration["windows"], "No registered secondary comparison")
    manifest = read(BASE / "seal.json", FROZEN)
    m = load()
    require(m[1] == manifest["files"]["future/model.json"] == WEIGHTS, "Expected frozen weights")
    locked = read(root / "commitment.json")
    require(
        locked["window"] == root.name
        and locked["study"] == "both"
        and locked["prefixes_sha256"] == digest(root / "prefixes.jsonl")
        and locked["model_sha256"]
        == {k: registration["forecast_version"][k] for k in ("quote", "latest")},
        "Different primary input commitment",
    )
    prefixes = lines(root / "prefixes.jsonl")
    rows = [forecast(p, *m) for p in prefixes]
    require(
        len(rows) == len({r["jetton"] for r in rows}) == locked["count"], "Lost or repeated first minute"
    )
    raw = b"".join(encode(r) for r in rows)
    timed = jump_check.validate()
    extra = b"".join(encode(jumps.forecast(p, *timed)) for p in prefixes)
    sizes = allocation_check.validate()
    trials = b"".join(encode(allocation.forecast(p, *sizes)) for p in prefixes)
    updated = rolling_check.frozen()
    retrained = b"".join(encode(rolling.forecast(p, *updated)) for p in prefixes)
    receipt = dict(
        window=root.name,
        primary_sha256=digest(root / "commitment.json"),
        prefixes_sha256=locked["prefixes_sha256"],
        forecasts_sha256=sha256(raw).hexdigest(),
        model_sha256=WEIGHTS,
        release=FROZEN,
        plan=PLAN,
        jumps=dict(
            model_sha256=timed[1],
            plan=jumps.PLAN,
            release=jump_check.LOCK,
            forecasts_sha256=sha256(extra).hexdigest(),
        ),
        allocation=dict(
            model_sha256=sizes[1],
            plan=allocation.PLAN,
            release=allocation_check.LOCK,
            forecasts_sha256=sha256(trials).hexdigest(),
        ),
        rolling=dict(
            model_sha256=updated[1],
            plan=rolling.PLAN,
            release=rolling_check.LOCK,
            forecasts_sha256=sha256(retrained).hexdigest(),
        ),
        count=len(rows),
    )
    return (
        {
            "estimates.jsonl": raw,
            "jumps.jsonl": extra,
            "allocation.jsonl": trials,
            "rolling.jsonl": retrained,
        },
        receipt,
        locked["sealed_utc_ns"],
    )


def check_time(root, earliest, saved):
    require(type(saved) is int and earliest <= saved <= time.time_ns(), "Invalid secondary seal clock")
    requests = root / "late/requests.jsonl"
    if requests.is_file():
        require(all(r["start_ns"] >= saved for r in lines(requests)), "Late secondary forecast")
    elif (root / "results.json").exists():
        require(read(root / "commitment.json")["count"] == 0, "Missing later request times")


def verify_secondary(name):
    root = directory(name)
    path = root / "distribution"
    require(path.resolve() == path, "Redirected secondary study")
    files, receipt, first = forecasts(root)
    saved = read(path / "commitment.json")
    check_time(root, first, saved["saved_ns"])
    require(
        saved == dict(**receipt, saved_ns=saved["saved_ns"])
        and all(
            (path / f).resolve() == path / f and (path / f).read_bytes() == raw
            for f, raw in files.items()
        ),
        "Changed secondary forecasts",
    )
    return digest(path / "commitment.json")


def seal_secondary(name):
    import ton_ml_window as archive

    root = directory(name)
    path = root / "distribution"
    with archive.locked(root):
        if not (path / "commitment.json").exists():
            archive.assert_no_history(root)
            files, receipt, first = forecasts(root)
            for f, raw in files.items():
                archive.save(path / f, raw)
            receipt["saved_ns"] = time.time_ns()
            check_time(root, first, receipt["saved_ns"])
            archive.save(path / "commitment.json", encode(receipt, pretty=True))
        return verify_secondary(name)


def assessment(names):
    """The secondary comparison has its own coverage. Unsupported fees are explicit abstentions."""
    from .core import TON
    from .dist_assess import KEYS, MAIN, group, statistics, truth
    from .dist_model import OUTPUTS
    from .update import observations
    from .window_report import amounts

    require(list(names) == config()["windows"], "Secondary comparison needs all three windows")
    all_cases, details = [], []
    by_window, receipts = {}, {}
    seen = set()
    complete = True
    selected = {k: {"watch": [], "value_gate": []} for k in ("quote", "distribution")}
    for name in names:
        receipts[name] = verify_secondary(name)
        p = group(lines(directory(name) / "distribution/estimates.jsonl"))
        src, records = observations(name)
        complete = complete and not (src["unknown_inputs"] or src["unknown_outcomes"])
        require(src["versions"] == config()["forecast_version"], "Switched reference model")
        n = len(all_cases)
        for r in records:
            a = r["row"]["jetton"]
            require(a not in seen, "Repeated launch")
            seen.add(a)
            d, q = p.pop(a), r["forecasts"]["quote"]
            require(q["prefix_sha256"] == d["prefix_sha256"], "Different input")
            for label, estimate in (("quote", q), ("distribution", d)):
                if estimate["status"].startswith("watch"):
                    selected[label]["watch"].append(r)
                if estimate["status"] == "watch_positive_estimate":
                    selected[label]["value_gate"].append(r)
            ok = r["covered"] and d["status"] != "unavailable" and r["row"]["eligible"]
            net = r.get("net")
            actual = truth(net, r["targets"]["active"]) if r["covered"] else {}
            details.append(
                dict(
                    window=name,
                    jetton=a,
                    decision=d["decision_utc"],
                    eligible_both=int(ok),
                    covered=int(r["covered"]),
                    prefix_sha256=d["prefix_sha256"],
                    status=d["status"],
                    reason=d.get("reason"),
                    **{k: d[k] for k in OUTPUTS},
                    **{"target_" + k: actual.get(k) for k in OUTPUTS},
                    net_ton=net / TON if net is not None else None,
                    execution_allowed=False,
                )
            )
            if ok:
                all_cases.append(
                    dict(
                        quote={k: q[k] for k in (*KEYS, "status")},
                        distribution=d,
                        truth=actual,
                        net=net,
                        quote_rank=q[MAIN],
                        reserve_momentum=r["reserve_momentum"],
                    )
                )
        require(not p, "Unknown forecast")
        by_window[name] = dict(
            n=len(records),
            scored=len(all_cases) - n,
            deployments=src["deployments"],
            excluded=src["excluded"],
            unknown_inputs=src["unknown_inputs"],
            unknown_outcomes=src["unknown_outcomes"],
        )
    return dict(
        note="Separate distribution diagnostic on the same prefixes. No execution or automatic promotion.",
        weights=WEIGHTS,
        receipts=receipts,
        complete=complete,
        windows=by_window,
        n=len(details),
        scored=len(all_cases),
        all_issued={
            k: {rule: amounts(cases) for rule, cases in groups.items()} for k, groups in selected.items()
        },
        models={k: statistics(all_cases, k) for k in ("quote", "distribution")},
    ), details


def present(card):
    from .dist_assess import BINARY
    from .window_report import num

    print("Отдельная проверка распределения · общие примеры", card["scored"], "из", card["n"])
    m = card["models"]["distribution"]
    if not card["scored"]:
        return
    for k in BINARY:
        r = m[k]
        print(
            f"{k:26} случаев {r['positive']:4}   по прогнозу {r['n'] * r['mean_p']:6.2f}   AP {num(r['ap'])}   LL {num(r['log_loss'])}"
        )
    g = card["all_issued"]["distribution"]["value_gate"]
    print(
        "Прошли оба фильтра",
        g["n"],
        "· неизвестно",
        g["unknown"],
        "· сумма известных котировок в TON",
        num(g["sum_known_ton"], 6),
    )
