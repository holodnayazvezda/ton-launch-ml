"""End-to-end archived samples plus paired timing for repeated byte-identical reads."""

from __future__ import annotations

import json
import sys
from time import perf_counter_ns

import ton_final_batch as batch
from tonml.core import digest, encode, read, require

from . import api, evidence_pins, journal, latency, release, replay


def compare(tag, n=5):
    src = release.BASE / "runtime/samples" / tag
    spec = read(src / "manifest.json", evidence_pins.SAMPLE_PINS[tag])
    require(digest(src / "jobs.jsonl") == spec["jobs"], "Jobs changed")
    readings = [
        batch._parse(line, src)[1][0]
        for line in (src / "jobs.jsonl").read_bytes().splitlines()
    ]
    session = api.load()
    fast = []
    normal = []
    for turn in range(n + 1):
        for i, pair in enumerate(readings):
            repeated = [pair] * 3
            # Alternate to avoid a systematic first-run effect.
            actions = (0, 1) if (turn + i) % 2 else (1, 0)
            answers = [None, None]
            for idx in actions:
                begin = perf_counter_ns()
                if idx:
                    out = session._predict(repeated)
                else:
                    out = release.ton_lite.Predictor.__call__(
                        session._predict, repeated
                    )
                elapsed = perf_counter_ns() - begin
                answers[idx] = out
                if turn:
                    (fast if idx else normal).append(elapsed)
            require(
                answers[0] == answers[1] and answers[0]["distinct_file_pairs"] == 1,
                "Input optimization changed data",
            )
    return {
        "reference": journal.summary_ms(normal),
        "v2": journal.summary_ms(fast),
        "distinct_tokens": len(readings),
    }


def run():
    local = latency.local(100)
    doc = {
        "model": release.BUNDLE,
        "local": local,
        "execution_allowed": False,
        "measurement": digest(__file__),
        "reader": digest(release.ROOT / "ton_v2/reader.py"),
        "serving": digest(release.__file__),
        "raw_99": replay.verify("later", evidence_pins.SAMPLE_PINS["later"], repeat=20),
        "repeated_reads": compare("later"),
    }
    print(json.dumps(doc, sort_keys=True), flush=True)
    return doc


def offline(event, args):
    if event.startswith("socket."):
        raise RuntimeError("Offline benchmark only")


if __name__ == "__main__":
    sys.addaudithook(offline)
    report = run()
    if sys.argv[1:] == ["--stamp"]:
        target = release.BASE / "audit/cpu.json"
        with target.open("xb") as f:
            f.write(encode(report, pretty=True))
        print(digest(target))
