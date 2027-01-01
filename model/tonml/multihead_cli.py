"""Interpretable first-stage logits and a simple CPU network command."""

from __future__ import annotations

import math
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

from . import multihead as net
from .core import HOME, TON, encode, require
from .inference import decode
from .price_cli import DEMO, nanos, percent
from .score import logistic
from .serving import records


def arguments(modes):
    cmd = modes.add_parser("neural", help="compare conditional neural probabilities for four amounts")
    cmd.add_argument("--variant", choices=net.TAGS, help="select a network explicitly")
    cmd.add_argument("--amounts", nargs="+", type=nanos, default=list(net.m.SIZES), metavar="TON")
    cmd.add_argument("--input", help="JSON prefix, - for stdin or a saved launch by default")
    cmd.add_argument("--run", type=Path)
    cmd.add_argument(
        "--explain", action="store_true", help="exact first-stage attribution for each seed"
    )
    group = cmd.add_mutually_exclusive_group()
    group.add_argument("--json", action="store_true")
    group.add_argument("--jsonl", action="store_true")
    review = modes.add_parser("neural-report", help="compare nonlinear forecasts on identical launches")
    review.add_argument("--run", type=Path)
    review.add_argument("--verify", action="store_true")
    review.add_argument("--json", action="store_true")
    train = modes.add_parser("train-neural", help="train three networks with two fixed seeds each")
    train.add_argument("--out", type=Path)


def explain(x, amount, bundle):
    """Integrate each tanh derivative analytically from z=0 to this prefix.

    Keep the reserve barrier as a separate feature. Alignments explain each
    seed's positive-return logit. Only probabilities are averaged over seeds.
    """
    base = bundle["flow"]
    model = bundle["model"]
    residual = model["tag"] == "residual"
    z = net.features(x, base)
    flow_term = base["steps"][0]
    points = []
    for member in model["members"]:
        v = member["parameters"]
        offset = v["intercept"][0]
        slope = v["slope"][0]
        coef = v["skip"][0][:]
        if residual:
            offset += flow_term["intercept"]
            slope += flow_term["barrier"]
            for j, (b, c) in enumerate(zip(base["common"], flow_term["deviation"], strict=True)):
                coef[j] += b + c
        else:
            slope -= 1.0
        for row, b, w in zip(v["hidden"], v["bias"], v["output"][0], strict=True):
            delta = math.fsum(a * h for a, h in zip(z, row, strict=True))
            start = math.tanh(b)
            offset += start * w
            derivative = (math.tanh(b + delta) - start) / delta if abs(delta) > 1e-10 else 1 - start**2
            for j, h in enumerate(row):
                coef[j] += h * w * derivative
        effects = {k: z[j] * coef[j] for j, k in enumerate(net.COLUMNS)}
        effects["cost_barrier"] = net.m.barriers(x, amount)[0] * slope
        logit = math.fsum([offset, *effects.values()])
        points.append(
            dict(
                seed=member["seed"],
                intercept=offset,
                contributions=effects,
                logit=logit,
                p_positive=logistic(logit),
            )
        )
    mean = {
        k: math.fsum(t["contributions"][k] for t in points) / len(points)
        for k in points[0]["contributions"]
    }
    return dict(
        per_seed=points,
        top_by_mean_logit=sorted(mean, key=lambda k: -abs(mean[k]))[:5],
        mean_logit_effects=mean,
        causal=False,
    )


def predict(prefix, bundle, *, amounts=net.m.SIZES, explanation=False):
    doc = net.forecast(prefix, bundle, amounts=amounts)
    if explanation and doc["status"] == "ok":
        x = net.market_inputs(prefix)
        for row in doc["amounts"]:
            if row["eligible"]:
                effect = explain(x, row["amount_nanoton"], bundle)
                p = math.fsum(t["p_positive"] for t in effect["per_seed"]) / len(net.SEEDS)
                require(
                    math.isclose(p, row["probabilities"][0], abs_tol=1e-11),
                    "Attribution lost seed probabilities",
                )
                row["positive_explanation"] = effect
    return doc


def show(doc):
    print(f"TON · Uranus v3.1 · {doc['method']} · {doc['fit_n']} запусков · {doc['decision']}")
    print(doc["jetton"])
    if doc["status"] != "ok":
        print("Прогноз недоступен для этой первой минуты.")
        return
    print(
        "Котировка после расходов. Вход на 65-й секунде, выход на 245-й, без ограничения цены покупки."
    )
    print("    TON      Плюс      +20%      +50%     +100%     +300%")
    for row in doc["amounts"]:
        size = row["amount_nanoton"] / TON
        if not row["eligible"]:
            print(f"{size:7g}    Недоступно")
            continue

        def cell(k, row=row):
            return percent(row["probabilities"][k]) + ("*" if k == 300 else "")

        print(f"{size:7g}" + "".join(f"{cell(k):>10s}" for k in net.m.LEVELS))
        if "positive_explanation" in row:
            q = row["positive_explanation"]
            print(
                "  Средние вклады в логит плюса · "
                + ", ".join(f"{k} {q['mean_logit_effects'][k]:+.3f}" for k in q["top_by_mean_logit"])
            )
    if not doc["accepted"]:
        print("Исследовательская сеть. Не все условия отбора пройдены.")
    print("* Для +300% менее 25 подтверждённых исходов в проверке. Исполнение сделки не подтверждено.")


def main(opts):
    if opts.action != "neural":
        from . import multihead_assess as qa

        if opts.action == "train-neural":
            from . import multihead_fit as learn

            name = "network-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            folder = opts.out or HOME / "runs" / name
            require(not folder.exists(), "Use a new training folder")
            learn.run(folder)
            qa.show(qa.deliver(folder, build=True))
            print("Веса и оценки записаны в", folder)
            return
        card = qa.deliver(opts.run or net.BASE) if opts.verify else net.report(opts.run)
        if opts.json:
            print(encode(card, pretty=True).decode().strip())
        else:
            qa.show(card)
        return
    bundle = net.load(opts.variant, root=opts.run)
    path = opts.input or DEMO
    with nullcontext(sys.stdin.buffer) if path == "-" else open(path, "rb") as source:
        count = 0
        for line in records(source, opts.jsonl):
            doc = predict(decode(line), bundle, amounts=opts.amounts, explanation=opts.explain)
            if opts.json or opts.jsonl:
                print(encode(doc, pretty=not opts.jsonl).decode().strip(), flush=True)
            else:
                show(doc)
            count += 1
        require(count, "No observations")
