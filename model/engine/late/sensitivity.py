from __future__ import annotations

from functools import lru_cache

from model.engine.common.artifacts import digest, read, require
from model.engine.common.identifiers import HOME
from model.engine.late import probabilities as partition
from model.engine.late import thresholds as size_math

OUT = HOME / "size80"
OPERATOR = "25165c5ea38e6a219ab36357c4e1a46eaa3cff75bd322ad514edb2fddc8763bc"


@lru_cache(maxsize=1)
def load(parent):
    method = read(OUT / "operator.json", OPERATOR)
    plan = read(OUT / "design.json", method["plan"])
    ref = read(OUT / "reference.json", method["reference"])
    rows = tuple(tuple(r) for r in ref["ratios"])
    require(
        plan["parent"] == parent == method["parent"]
        and not (
            method["training"] or method["execution_allowed"] or method["promotion"]
        )
        and not (ref["training"] or ref["execution_allowed"])
        and plan["hurdles"] == digest(size_math.grid.__file__)
        and method["engine"] == digest(size_math.__file__)
        and ref["plan"] == method["plan"]
        and len(rows) == 847
        and all(type(x) is type(y) is int and y > 0 for x, y in rows)
        and plan["time_ns"] <= method["time_ns"] < plan["calendar"]["start"] * 10**9,
        "Size source",
    )
    return rows, method["time_ns"]


def attach(parent, op, w, tape, grid, t):
    ratios, ns = load(parent)
    raw = [grid[str(s)]["single_buy_scenario"] for s in partition.SIZES]
    amount = [q.get("break_even_nt") if q else None for q in raw]
    depth = [q * 100 // 103 if q is not None else None for q in amount]
    p = size_math.solve(op, ratios, depth, w, tape)
    for k, data in p.items():
        g = grid[k]
        value = data["p_positive"]
        valid = (
            value + g["loss20"] + g["miss"] <= 1 + 1e-12
            and value + 1e-12 >= g["nominal20"]
        )
        data["compatible_with_grid"] = bool(valid)
        # Expose an independently named estimate only when the size is supported.
        if not data["supported"]:
            data.update(p_positive=None, p_flow=None, compatible_with_grid=None)
    return {
        "operator": OPERATOR,
        "by_nanoton": p,
        "weights_precede_launch": ns < t * 10**9,
        "research_only": True,
        "used_in_policy": False,
        "execution_allowed": False,
    }
