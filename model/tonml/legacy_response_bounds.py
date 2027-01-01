"""Read the aligned, training-only auxiliary tables with explicit evidence and maturity clocks."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from hashlib import sha256

from . import entry_model, envelope, participants, price
from . import legacy_data as old
from . import legacy_response as audit
from . import response_grid as grid
from . import strict_probability as m
from .core import ROOT, TON, digest, encode, read, require, utc
from .inference import decode
from .mark_plan import COST

BASE = audit.BASE
OUT = BASE / "bounds"
PLAN = "417b0f9bc61db5e738a2ecc58199e721337c6404f6f18f6b1544ccd09292eaf3"
METHODS = ("index", "storage")
PREFIX = "features.jsonl.gz"
LABEL = "labels.jsonl.gz"
ROLES = ("creator", "protocol", "partner", "referrer", "static_partner")
MAX_BYTES = 64000000
MATURITY = 1800
RATE = 500
N = 8608
END = utc("2026-11-28")
START = utc("2025-01-01")


def plan():
    spec = read(BASE / "bounds_plan.json", PLAN)
    require(
        spec["parent"] == audit.PLAN
        and spec["followup"] == audit.FOLLOWUP
        and spec["legacy_indexes"] == old.INDEXES
        and spec["feature_names"] == list(m.FEATURES)
        and spec["reference_grid"] == grid.SEAL
        and spec["reference_classes"] == list(envelope.CLASSES)
        and spec["reference_targets"] == list(envelope.NAMES)
        and len(m.FEATURES) == 40
        and spec["maturity"] == MATURITY
        and spec["n"] == N
        and spec["clock"] == [60, 65, 245]
        and spec["thresholds"] == [20, 50]
        and spec["cost"] == COST == grid.COST
        and spec["size"] == TON
        and spec["cap_bps"] == RATE
        and spec["training_only"] is True
        and spec["execution_allowed"] is False,
        "Different transfer design",
    )
    return spec


def quote(minute):
    allowed, x, y, credit, limits = entry_model.context(minute, TON, [(105, 100)])
    require(allowed, "Unavailable first minute")
    floor, visible, blocked = limits[0]
    gross = x * TON // (y + TON)
    units = x * credit // (y + credit)
    require(
        0 < units <= gross and visible == (units >= floor) and (not visible or not blocked),
        "Changed quote",
    )
    # Price is always a rational amount of nanoton per raw token unit.
    return dict(
        spot=[y, x],
        effective_before_fee=[TON, gross],
        effective_after_fee=[TON, units],
        amount_nanoton=TON,
        credit_nanoton=credit,
        fee_nanoton=TON - credit,
        units_before_fee_raw=gross,
        units_after_fee_raw=units,
        min_out_raw=floor,
        visible=visible,
        blocked=blocked,
    )


def baseline(signal):
    net = audit.curve.net(signal, TON)
    ratio = price.entry_ratio(signal, TON)
    cap = price.within(ratio, 105, 100)
    ups = {f"up{k}": int(cap and price.observed(net, TON, k)) for k in (20, 50)}
    return dict(
        label_source="legacy_fixed_trajectory",
        cap=cap,
        net_nanoton=net,
        missing=net is None,
        entry_ratio=list(ratio) if ratio else None,
        **ups,
    )


def rates(q):
    grid.validate(q, TON)
    require(q.allowed, "Ineligible price interval")
    legacy = dict(status=q.status, low_nt=q.low, high_nt=q.high)
    label = envelope.label(legacy)
    y = dict(zip(envelope.NAMES, envelope.target(label), strict=True))
    for k, key in ((0, "positive"), (20, "up20"), (-20, "down20")):
        require(
            grid.interval(q, TON, k) == (y[key + "_low"], y[key + "_high"]),
            "Different interval category",
        )
    levels = {
        f"up{k}": (
            [0, 1]
            if q.status == "unknown"
            else [int(100 * q.low >= k * TON), int(100 * q.high >= k * TON)]
        )
        for k in (20, 50)
    }
    require(
        levels["up20"] == [y["up20_low"], y["up20_high"]]
        and all(a <= b for a, b in zip(levels["up50"], levels["up20"], strict=True)),
        "Incorrect threshold order",
    )
    return dict(
        label=label,
        y=y,
        gain_bounds=levels,
        cash=[q.low, q.high],
        evidence=q.status,
        ranks=q.ranks,
        misses=q.misses,
        open_ranks=q.open_ranks,
    )


def verify_feature(r):
    require(
        set(r)
        == {
            "jetton",
            "t0",
            "available",
            "domain",
            "period",
            "factory_time",
            "owner",
            "memory",
            "obs",
            "minute",
            "quote60",
            "fees60",
        }
        and r["domain"] == r["period"] in old.VERSIONS
        and r["memory"] is None
        and type(r["t0"]) is int
        and type(r["factory_time"]) is int
        and START <= r["factory_time"] <= r["t0"]
        and r["t0"] + MATURITY == r["available"] <= END
        and type(r["owner"]) is str
        and len(r["owner"]) == 64
        and int(r["owner"], 16) >= 0,
        "Bad feature key or admission clock",
    )
    participants.tag(r["jetton"])
    o = r["obs"]
    q = r["quote60"]
    require(
        set(o) == {"raw", "visible", "blocked", "slot", "net"}
        and len(o["raw"]) == 40
        and all(type(x) in (float, int) and math.isfinite(x) for x in o["raw"])
        and o["visible"] is q["visible"]
        and o["blocked"] is q["blocked"]
        and 0 <= o["slot"] < 12
        and type(o["net"]) is int
        and entry_model.minute(r["minute"]) == r["minute"]
        and q == quote(r["minute"]),
        "Wrong first-minute features or price",
    )
    fees = r["fees60"]
    total = fees["gross_nanoton"]
    amounts = fees["recipient_nanoton"]
    require(
        set(fees)
        == {
            "base_fee_bps",
            "tail16",
            "has_tail16",
            "initial_buy_nanoton",
            "initial_partner_bps",
            "initial_referrer_bps",
            "gross_nanoton",
            "recipient_nanoton",
            "shares",
            "trade_count",
            "last_event_age",
        }
        and fees["base_fee_bps"] == r["minute"]["parameters"]["base_fee_bps"]
        and fees["has_tail16"] is (r["domain"] == "v30")
        and type(fees["tail16"]) is int
        and 0 <= fees["tail16"] <= 10000
        and (fees["has_tail16"] or fees["tail16"] == 0)
        and type(fees["trade_count"]) is int
        and fees["trade_count"] >= 0
        and type(total) is int
        and set(amounts) == set(ROLES)
        and all(type(x) is int and x >= 0 for x in amounts.values())
        and sum(amounts.values()) == total
        and fees["shares"] == ({k: z / total for k, z in amounts.items()} if total else None)
        and (
            fees["last_event_age"] is None
            if fees["trade_count"] == 0
            else 0 <= fees["last_event_age"] < 60
        ),
        "Wrong or late fee fields",
    )


def paired(feature, row):
    require(
        all(row[k] == feature[k] for k in ("jetton", "t0", "available", "domain"))
        and set(row) == {"jetton", "t0", "available", "domain", "baseline", *METHODS},
        "Mismatched paired launch",
    )
    baseline = row["baseline"]
    net = baseline["net_nanoton"]
    require(
        baseline["label_source"] == "legacy_fixed_trajectory"
        and baseline["missing"] is (net is None)
        and baseline["cap"] is price.within(baseline["entry_ratio"], 105, 100)
        and all(
            baseline["up" + str(k)] == int(baseline["cap"] and price.observed(net, TON, k))
            for k in (20, 50)
        ),
        "Different static path",
    )
    q = feature["quote60"]
    for key in METHODS:
        v = row[key]
        c = grid.Cell(
            v["evidence"],
            q["min_out_raw"],
            q["visible"],
            q["blocked"],
            v["ranks"],
            v["misses"],
            v["open_ranks"],
            *v["cash"],
        )
        expected = rates(c)
        require(
            v["label_source"] == "legacy_" + key + "_curve_bounds_v1"
            and encode({k: v[k] for k in expected}) == encode(expected)
            and (v["evidence"] == "unknown" or not v["open_ranks"]),
            "Changed interval labels",
        )
    main, other = row["index"], row["storage"]
    require(
        main["ranks"] == other["ranks"]
        and main["open_ranks"] <= other["open_ranks"]
        and (other["evidence"] == "unknown" or main["cash"] == other["cash"]),
        "Data-hash sensitivity contradicts a resolved estimate",
    )


def summary(rows):
    spec = plan()
    prior = read(BASE / "report.json", spec["raw_audit"])

    def group(part):
        info = dict(
            n=len(part),
            baseline_cap=sum(r["baseline"]["cap"] for r in part),
            missing_marks=sum(r["baseline"]["missing"] for r in part),
        )
        for method in METHODS:
            c = Counter(r[method]["evidence"] for r in part)
            info[method] = dict(
                status=dict(c),
                ranks=sum(r[method]["ranks"] for r in part),
                open_ranks=sum(r[method]["open_ranks"] for r in part),
                ties=sum(r[method]["ranks"] > 1 for r in part),
            )
        for level in ("up20", "up50"):
            hits = [r for r in part if r["baseline"][level]]
            info["baseline_" + level] = len(hits)
            for method in METHODS:

                def counts(sample):
                    p = [x[method]["gain_bounds"][level] for x in sample]
                    return dict(
                        n=len(p),
                        low=sum(a for a, b in p),
                        high=sum(b for a, b in p),
                        ambiguous=sum(a != b for a, b in p),
                        unsupported=sum(r[method]["evidence"] == "unknown" for r in sample),
                    )

                info[method][level] = dict(all=counts(part), baseline_hits=counts(hits))
        return info

    result = {k: group([r for r in rows if r["domain"] == k]) for k in old.VERSIONS}
    result["all"] = group(rows)
    for k, q in result.items():
        counts = (prior["all"] if k == "all" else prior["cohorts"][k])["coverage"]
        require(
            q["n"] == counts["eligible"]
            and q["baseline_cap"] == counts["static_admit"]
            and q["baseline_up20"] == counts["static_cap_gain20"]
            and q["missing_marks"] == counts["static_missing"],
            "Legacy population or static trajectory changed",
        )
    return result


def release():
    from .legacy_response_bounds_guard import SEAL

    require(bool(SEAL), "Missing Legacy bounds release")
    manifest = read(OUT / "seal.json", SEAL)
    spec = plan()
    require(
        manifest["plan"] == PLAN
        and manifest["n"] == N
        and manifest["execution_allowed"] is False
        and manifest["reference_columns"] == spec["feature_names"]
        and set(manifest["files"]) == {PREFIX, LABEL},
        "Unexpected Legacy response release",
    )
    return manifest


def table(name, manifest):
    path = OUT / name
    meta = manifest["files"][name]
    require(
        name in (PREFIX, LABEL)
        and path.is_file()
        and path.resolve() == path
        and 0 < meta["bytes"] <= MAX_BYTES
        and digest(path) == meta["sha256"],
        "Changed transfer file",
    )
    with gzip.open(path, "rb") as f:
        raw = f.read(meta["bytes"] + 1)
    require(
        len(raw) == meta["bytes"] and sha256(raw).hexdigest() == meta["raw_sha256"],
        "Different uncompressed transfer archive",
    )
    rows = [decode(s) for s in raw.splitlines()]
    require(
        len(rows) == N == len({r["jetton"] for r in rows})
        and rows == sorted(rows, key=lambda r: (r["t0"], r["jetton"])),
        "Missing, duplicate or reordered master",
    )
    signature = sha256(b"".join(encode((r["jetton"], r["t0"], r["domain"])) for r in rows)).hexdigest()
    require(signature == manifest["keys_sha256"], "Different join keys or version")
    return rows


def features():
    """Prefix table only. The outcome archive is never opened."""
    rows = table(PREFIX, release())
    for r in rows:
        verify_feature(r)
        r["obs"]["raw"] = tuple(r["obs"]["raw"])
    return rows


def load(*, cutoff=None, method="index"):
    """Match the envelope_data schema, retaining an explicit legacy evidence source."""
    require(method in METHODS and (cutoff is None or type(cutoff) is int), "Bad method or cutoff")
    manifest = release()
    x = features()
    labels = table(LABEL, manifest)
    result = []
    for r, label in zip(x, labels, strict=True):
        paired(r, label)
        if cutoff is not None and r["available"] > cutoff:
            continue
        base = label["baseline"]
        z = label[method]
        result.append(
            dict(
                **r,
                **{k: v for k, v in z.items() if k != "cash"},
                cash=tuple(z["cash"]),
                baseline=base,
                net=base["net_nanoton"],
            )
        )
    return result


def signatures():
    names = (
        "legacy_response_bounds",
        "legacy_response_bounds_source",
        "legacy_response",
        "legacy_response_source",
        "strict_probability",
        "envelope",
        "response_grid_replay",
        "response_grid",
        "wallet_limits",
        "entry_model",
        "market",
        "price",
        "scenario_curve",
        "pilot_execution_replay",
        "legacy_data",
        "legacy_market",
        "legacy_source",
    )
    return {n: digest(ROOT / "tonml" / (n + ".py")) for n in names}


def verify(*, sources=False):
    meta = release()
    labels = table(LABEL, meta)
    xs = features()
    for x, y in zip(xs, labels, strict=True):
        paired(x, y)
    require(meta["groups"] == summary(labels), "Inconsistent transfer report")
    if sources:
        from .legacy_response_bounds_source import build

        require(
            signatures() == meta["code"] and build(write=False) == meta,
            "Different raw historical replay",
        )
    return meta


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--sources", action="store_true", help="Include the original archived transaction pages"
    )
    args = cli.parse_args()
    print(json.dumps(verify(sources=args.sources)["groups"]["all"], indent=2))
