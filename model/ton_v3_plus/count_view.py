"""Count tails of the fitted arrival process. Finite polynomial recursion, stdlib only."""

from __future__ import annotations

import math

from tonml.core import read, require

from .sources import HOME

REPORT = "627c9cecc6b264f1d707192852ad1b51953ac687f04889eeb12cc27f9f8fa3fa"
MODEL = "8cbce2a3c9ef5d3aca630ea3c29fe7af7895d105b5d255c1b45d6c792ceb430b"
LEVELS = (2, 3, 5, 10)
N = 10
_EMPTY = (0.0,) * N


def expansion(v):
    """First ten coefficients of exp(A). Higher degrees cannot feed lower ones."""
    g = [math.exp(v[0])]
    for k in range(1, N):
        g.append(math.fsum(j * v[j] * g[k - j] for j in range(1, k + 1)) / k)
    return g


def prepare(weights, bins, decay):
    """Backward convolution with the geometric kernel. No forecasts for a specific token."""
    beta = weights["beta"]
    state = [[_EMPTY for _ in range(3)] for _ in decay]
    base = [0.0] * N
    grid = []
    z = len(bins) - 2
    for s in reversed(range(245)):
        effect = []
        for i in range(3):
            terms = [
                (beta[i][k][j], state[k][j])
                for k in range(len(decay))
                for j in range(3)
                if beta[i][k][j]
            ]
            effect.append(
                tuple(math.fsum(w * v[n] for w, v in terms) for n in range(N))
            )
        if s >= 80:
            if s < bins[z]:
                z -= 1
            require(bins[z] <= s < bins[z + 1], "Age bin")
            event = [expansion(a) for a in effect]
            if s >= 85:
                # The event counts itself once. g[0]=0 means exactly zero mass at zero.
                event[0] = [0.0] + event[0][:-1]
            for j, g in enumerate(event):
                g[0] -= 1
                rate = weights["rate"][z][j]
                for n, value in enumerate(g):
                    base[n] += rate * value
        else:
            # Observations before age 80 are conditioned on, never sampled again.
            grid.append(tuple(effect))
            event = (_EMPTY,) * 3
        state = [
            [
                tuple(r * q[n] + (1 - r) * event[j][n] for n in range(N))
                for j, q in enumerate(left)
            ]
            for r, left in zip(decay, state, strict=True)
        ]
    require(len(grid) == 80 and z == 0, "Incomplete count table")
    return tuple(base), tuple(reversed(grid))


def predict(compiled, events, at_least_one):
    base, grid = compiled
    v = list(base)
    last = 0
    for age, ch in events:
        require(
            type(age) is int and last <= age < 80 and type(ch) is int and 0 <= ch < 3,
            "Unexpected count prefix",
        )
        last = age
        for n, impulse in enumerate(grid[age][ch]):
            v[n] += impulse
    require(
        all(math.isfinite(x) and x >= 0 for x in v[1:])
        and abs(-math.expm1(v[0]) - at_least_one) < 1e-11,
        "Incompatible zero probability",
    )
    mass = expansion(v)
    tail = 1 - math.fsum(mass)
    require(min(mass) >= 0 and -1e-11 <= tail <= 1, "Count mass loss")
    # Keep one coherent process probability, separate from the direct and blended estimates.
    return tuple(
        min(at_least_one, math.fsum((*mass[k:], max(0.0, tail)))) for k in LEVELS
    )


def report():
    doc = read(HOME / "counts/report.json", REPORT)
    require(
        doc["sample"] == "record"
        and doc["fit"] == MODEL
        and doc["metrics"]["valid"] == 606
        and not doc["promotion"]
        and not doc["execution_allowed"],
        "Unexpected count validation",
    )
    return doc


def describe(doc):
    stats = doc["metrics"]["arms"]
    yield "Число покупок с других адресов в интервале [85, 245) с. Повторные покупки учитываются."
    yield "Порог        Факт      Оценка по потоку     Ошибка Брайера"
    for level in LEVELS:
        item = stats["process"]["levels"][str(level)]
        yield f"  ≥{level:<2}       {item['hits']:>2}/606           {item['predicted']:>7.2%}              {item['brier']['model']:.6f}"
    yield "Оценки могут завышать частоту. Для пяти и более покупок наблюдений особенно мало."
    yield "Средняя ошибка по четырём порогам у согласованной регрессии, процесса и их смеси (отдельный эксперимент)"
    yield " · ".join(
        f"{stats[name]['average']['model']:.6f}" for name in ("base", "process", "half")
    )
