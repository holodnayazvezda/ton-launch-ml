"""Paired six-target scoring of the frozen +15 correction. No fitting."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time

from tonml.core import digest, encode, read, require

from . import field_view, portable
from . import shape_design as design
from . import shape_math as hull
from .sources import HOME, check_write

PLAN = "0087e9753dfcda3d1a76d90d923add78f6dd36b9d8fbb12af2953d91ad2afc1d"
LATE = "658d717125d7347a85feadab5d722ae9e5dd906d9e2aa91b9c9fe01fd6812c27"
NAMES = portable.LABELS


def freeze(verify):
    spec = read(design.PLAN, PLAN)
    stamp = read(design.FREEZE)["time_ns"] if design.FREEZE.exists() else time.time_ns()
    require(
        spec["time_ns"] <= stamp < spec["monitor"]["start"] * 10**9
        and digest(design.__file__) == spec["code"]
        and not spec["promotion"]
        and not spec["execution_allowed"]
        and spec["profiles"] == list(portable.COLUMNS)
        and spec["monitor"]["protocol"] == field_view.EXTRA
        and digest(design.OUT / "late.json.gz") == LATE
        and spec["sources"]["late"] == digest(HOME / "late.json")
        and spec["sources"]["history"] == digest(HOME / "scores.npz"),
        "Study or source changed",
    )
    doc = {
        "time_ns": stamp,
        "plan": PLAN,
        "algorithm": digest(hull.__file__),
        "scoring": digest(__file__),
        "late": LATE,
        "arms": ["v3_plus", "joint", "v3", "joint_v3"],
        "promotion": False,
        "training": False,
        "execution_allowed": False,
        "auxiliary": "V3 before and after the same geometry for context. No automatic decision or model choice.",
    }
    if verify:
        require(read(design.FREEZE) == doc, "Unrecognized geometry")
        return digest(design.FREEZE)
    return check_write(design.FREEZE, encode(doc, pretty=True))


def archive(group):
    path = design.OUT / (group + ".json.gz")
    root = HOME / ("late.json" if group == "late" else "extension_hour/after.json")
    record = read(root)
    d = json.loads(gzip.decompress(path.read_bytes()))
    spec = read(design.PLAN, PLAN)
    require(
        group in ("late", "extra")
        and d["plan"] == PLAN
        and d["time_split"] == group
        and d["version"] == spec["version"]
        and d["source"] == digest(root)
        and not d["execution_allowed"]
        and not d["training"]
        and record["statistics"]["n"] == d["launches"]
        and d["columns"]
        == [
            "launch_id",
            "size",
            "watch",
            "net_nanoton",
            "event",
            *portable.COLUMNS,
            "reference_positive",
        ],
        "Archive changed",
    )
    if group == "extra":
        require(
            record["protocol"] == field_view.EXTRA and len(record["windows"]) == 1,
            "Additional hour",
        )
    seen = set()
    rows = []
    for ix, size, pick, net, event, *rest in d["rows"]:
        require(
            type(ix) is int
            and 0 <= ix < d["launches"]
            and size in hull.SIZES
            and type(net) is int
            and type(pick) is bool
            and (ix, size) not in seen
            and event in range(7)
            and len(rest) == 7,
            "Launch profile",
        )
        seen.add((ix, size))
        y = (
            min(1.0, net / size),
            int(5 * net <= -size),
            int(event >= 5),
            int(event == 0),
            int(net > 0),
            int(event == 6),
        )
        row = tuple(rest[:6])
        ref = (*row[:4], rest[6], row[5])
        rows.append((ix, size, pick, y, row, ref))
    require(
        len({i for i, _ in seen}) == record["statistics"]["active"], "Missing launch"
    )
    if group == "late":
        require(len(rows) == 2008 and d["launches"] == 503, "Late census")
    return d["launches"], rows, digest(path)


def history():
    import numpy as np

    from ton_v3 import dataset

    z = dataset.load()
    path = HOME / "scores.npz"
    with np.load(path, allow_pickle=False) as scores:
        selected = set(scores["selected"].tolist())
        rows = list(
            zip(
                z.lookup.tolist(),
                (hull.SIZES[j] for j in z.j.tolist()),
                (i in selected for i in range(len(z.j))),
                z.target.T.tolist(),
                scores["promoted"].T.tolist(),
                scores["reference"].T.tolist(),
                strict=True,
            )
        )
    require(
        len(rows) == 30937
        and len(selected) == 323
        and len({r[0] for r in rows}) == 7735,
        "History census",
    )
    return 7735, rows, digest(path)


def annotate(items):
    output = []
    for token, size, chosen, label, current, baseline in items:
        current = tuple(current)
        baseline = tuple(baseline)
        require(
            current[:4] == baseline[:4]
            and current[5] == baseline[5]
            and hull.excess(size, label) <= hull.EPS
            and all(bit in (0, 1) for bit in label[1:]),
            "Insufficient support or changed comparator",
        )
        adjusted = hull.project(size, current)
        ref = hull.project(size, baseline)
        visible = portable.profile(current, size)["marginals_consistent"]
        bounds = hull.interval(size, current)
        if bounds is not None:
            bounded = (
                *current[:4],
                max(bounds[0], min(bounds[1], current[4])),
                current[5],
            )
            require(
                hull.excess(size, bounded) < 2e-11, "Invalid one-coordinate comparison"
            )
        else:
            bounded = None
        for raw, fixed in ((current, adjusted), (baseline, ref)):
            require(
                hull.excess(size, fixed) <= hull.EPS
                and (raw == fixed or hull.certificate(size, raw, fixed) <= hull.EPS),
                "Rejected projection",
            )
        output.append(
            (
                token,
                size,
                chosen,
                visible,
                label,
                current,
                adjusted,
                baseline,
                ref,
                bounded,
            )
        )
    return output


def loss(rows, col):
    parts = [[(a - b) ** 2 for a, b in zip(r[col], r[4], strict=True)] for r in rows]
    means = [math.fsum(t) / len(parts) for t in zip(*parts, strict=True)]
    return dict(zip(NAMES, means, strict=True)) | {"combined": math.fsum(means) / 6}


def summary(rows):
    if not rows:
        return {"rows": 0, "tokens": 0}
    changes = [r for r in rows if r[5] != r[6]]
    partial = [r for r in rows if r[9] is not None]
    arms = {
        name: loss(rows, i)
        for i, name in enumerate(("v3_plus", "joint", "v3", "joint_v3"), 5)
    }
    shifts = [
        [
            ((a - y) ** 2 - (b - y) ** 2)
            for a, b, y in zip(r[6], r[5], r[4], strict=True)
        ]
        for r in changes
    ]
    combined = [math.fsum(t) / 6 for t in shifts]
    require(not combined or max(combined) < 1e-10, "Aggregate loss grew")
    return {
        "rows": len(rows),
        "tokens": len({r[0] for r in rows}),
        "changed": len(changes),
        "changed_tokens": len({r[0] for r in changes}),
        "prior_hidden": sum(not r[3] for r in rows),
        "additional_conflicts": sum(r[3] for r in changes),
        "v3_conflicts": sum(r[7] != r[8] for r in rows),
        "nonpositive_to_positive_mean": sum(r[5][0] <= 0 < r[6][0] for r in changes),
        "positive_to_nonpositive_mean": sum(r[6][0] <= 0 < r[5][0] for r in changes),
        "increases": sum(x > 1e-10 for x in combined),
        "decreases": sum(x < -1e-10 for x in combined),
        "max_single_loss_increase": dict(
            zip(
                NAMES,
                [max(0.0, max(q)) for q in zip(*shifts, strict=True)]
                if shifts
                else [0.0] * 6,
                strict=True,
            )
        ),
        "increases_by_field": dict(
            zip(
                NAMES,
                [sum(v > 1e-10 for v in q) for q in zip(*shifts, strict=True)]
                if shifts
                else [0] * 6,
                strict=True,
            )
        ),
        "loss": arms,
        "positive_only": {
            "unavailable": len(rows) - len(partial),
            "baseline": loss(partial, 5)["positive"] if partial else None,
            "limited": loss(partial, 9)["positive"] if partial else None,
        },
    }


def evaluate(source):
    total, items, pin = source()
    rows = annotate(items)
    return {
        "input": pin,
        "launches": total,
        "all": summary(rows),
        "watch": summary([r for r in rows if r[2]]),
        "previously_visible": summary([r for r in rows if r[3]]),
        "by_nanoton": {
            str(k): summary([r for r in rows if r[1] == k]) for k in hull.SIZES
        },
    }


def comparable(obj):
    if isinstance(obj, dict):
        return {k: comparable(v) for k, v in obj.items()}
    if type(obj) is float:
        return round(obj, 12)
    return obj


def run(stage, verify=False):
    method = freeze(verify or stage == "extra")
    report = {
        "operator": method,
        "execution_allowed": False,
        "promotion": False,
        "training": False,
    }
    if stage == "record":
        path = design.REPORT
        report.update(history=evaluate(history), late=evaluate(lambda: archive("late")))
    else:
        require(stage == "extra", "Wrong sample")
        path = design.OUT / "extra_report.json"
        report.update(extra=evaluate(lambda: archive("extra")))
    report = comparable(report)
    if verify:
        require(report == read(path), "Joint report changed")
    else:
        check_write(path, encode(report, pretty=True))
    print(digest(path))
    for k, item in report.items():
        if isinstance(item, dict):
            s = item["all"]
            print(
                k,
                s["rows"],
                s.get("changed", 0),
                {name: v["combined"] for name, v in s.get("loss", {}).items()},
            )


if __name__ == "__main__":

    def no_network(event, args):
        if event.startswith("socket."):
            raise RuntimeError("Offline scoring")

    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("record", "extra"))
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
