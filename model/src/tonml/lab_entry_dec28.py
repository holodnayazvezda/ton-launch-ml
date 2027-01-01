"""Post-hoc integration on four closed disjoint Dec 28 windows."""

from __future__ import annotations

import argparse
from hashlib import sha256

from . import lab_entry_review as review
from .core import HOME, ROOT, digest, encode, read, require
from .inference import decode

BASE = HOME / "lab_entry_dec28"
PLAN = "727d827f59450c22ea9da81a293a82226e2f978aadaf0e1d3d54de610a78a52f"
EXAMPLES = ROOT / "data/ton_ml_windows"


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["policy"] == digest(review.policy.__file__)
        and spec["model_plan"] == review.m.PLAN
        and spec["version"] == review.VERSION
        and spec["post_hoc"] is True
        and spec["execution_allowed"] is False
        and spec["network_requests"] == 0
        and spec["n"] == 165,
        "Different day, rule or model",
    )
    return spec


def data(name, spec):
    buf = (EXAMPLES / name / "prefixes.jsonl").read_bytes()
    require(sha256(buf).hexdigest() == spec["windows"][name]["prefixes"], "Reference file changed")
    return buf


def forecast_archive(spec, kit):
    batches = {}
    for name in spec["windows"]:
        predictions = [review.predict(decode(raw), kit) for raw in data(name, spec).splitlines()]
        require(
            all(
                p["forecasts"]["60"]["status"] != "ok"
                or p["forecasts"]["60"]["history_sha256"] == review.m.people.mem.SEAL
                for p in predictions
            ),
            "Changed participant baseline",
        )
        batches[name] = predictions
    require(
        len({x["jetton"] for block in batches.values() for x in block})
        == sum(map(len, batches.values()))
        == spec["n"],
        "Lost or duplicated launch",
    )
    return batches


def summarize(rows, counts):
    return {
        "plan": PLAN,
        "execution_allowed": False,
        "post_hoc": True,
        "window_sizes": counts,
        "metrics": review.report(rows),
    }


def deliver(build):
    from . import lab_early_source as src

    spec = design()
    dest = BASE / "seal.json"
    require(not build or not dest.exists(), "Already sealed")
    require(
        digest(src.__file__) == spec["source_code"]
        and tuple(spec["windows"]) == src.WINDOWS
        and src.CLOCK_SEAL == spec["early_clock"],
        "Unregistered replay path",
    )
    blocks = forecast_archive(spec, review.m.load(review.VERSION))
    rows = []
    for name, batch in blocks.items():
        labels = src.compute(name)
        rows.extend(review.join(batch, labels))
    tape = b"".join(encode(r) for r in rows)
    result = summarize(rows, {k: len(v) for k, v in blocks.items()})
    data = encode(result, pretty=True)
    seal = {
        "plan": PLAN,
        "code": digest(__file__),
        "review": digest(review.__file__),
        "version": review.VERSION,
        "report": sha256(data).hexdigest(),
        "scores": sha256(tape).hexdigest(),
        "execution_allowed": False,
    }
    if build:
        from ton_ml_window import save

        save(BASE / "report.json", data)
        save(BASE / "scores.jsonl", tape)
        save(dest, encode(seal, pretty=True))
    require(
        read(dest) == seal
        and (BASE / "report.json").read_bytes() == data
        and (BASE / "scores.jsonl").read_bytes() == tape,
        "Dec28 evidence differs",
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for operation in ("build", "verify"):
        mode.add_argument("--" + operation, action="store_true")
    x = deliver(cli.parse_args().build)
    for age in review.AGES:
        t = x["metrics"]["conditional"][age]
        print(age, t["scores"], t["strict_signed"]["attempts"])
    print("seal", digest(BASE / "seal.json"))
