"""Report elapsed time, CPU time and GC pauses. No global GC settings changed."""

from __future__ import annotations

import gc
import json
import sys
from time import perf_counter_ns, thread_time_ns

import ton_final_batch
from tonml.core import digest, encode, require

from . import api, evidence_pins, journal, release


def record(repeat=40):
    session = api.load()
    root = release.BASE / "runtime/samples/later"
    data = release.read(root / "manifest.json", evidence_pins.SAMPLE_PINS["later"])
    jobs = root / "jobs.jsonl"
    require(digest(jobs) == data["jobs"], "Changed jobs")
    requests = [
        ton_final_batch._parse(line, root) for line in jobs.read_bytes().splitlines()
    ]
    timing = []
    pauses = []
    begin = 0

    def on_gc(stage, info):
        nonlocal begin
        if stage == "start":
            begin = perf_counter_ns()
        elif stage == "stop" and begin:
            pauses.append((info["generation"], perf_counter_ns() - begin))
            begin = 0

    gc.callbacks.append(on_gc)
    try:
        for r in range(repeat):
            for uid, job in requests:
                prev = len(pauses)
                tick = thread_time_ns()
                answer = session(job)
                cpu = thread_time_ns() - tick
                n = answer["local_inference_ns"]
                gc_ns = sum(v for _, v in pauses[prev:])
                timing.append((n, cpu, max(0, n - cpu), gc_ns, uid, r))
    finally:
        gc.callbacks.remove(on_gc)
    peak = sorted(timing, reverse=True)[:12]
    return {
        "model": release.BUNDLE,
        "schema": "latency-diagnostics-1",
        "execution_allowed": False,
        "version": digest(__file__),
        "jobs": len(requests),
        "repetitions": repeat,
        "elapsed": journal.summary_ms([r[0] for r in timing]),
        "thread_cpu": journal.summary_ms([r[1] for r in timing]),
        "estimated_off_cpu": journal.summary_ms([r[2] for r in timing]),
        "gc_by_generation": {
            str(i): journal.summary_ms([v for j, v in pauses if j == i])
            for i in range(3)
        },
        "over40_with_gc_ms": sum(
            n > 40_000_000 and duration >= 1_000_000
            for n, _, _, duration, *_rest in timing
        ),
        "slowest_ms": [
            {
                "wall": n / 1e6,
                "cpu": cpu / 1e6,
                "delta": gap / 1e6,
                "pause": g / 1e6,
                "job": uid,
                "pass": i + 1,
            }
            for n, cpu, gap, g, uid, i in peak
        ],
    }


if __name__ == "__main__":
    a = record()
    print(json.dumps(a, sort_keys=True))
    if sys.argv[1:] == ["--stamp"]:
        path = release.BASE / "audit/latency_breakdown.json"
        with path.open("xb") as f:
            f.write(encode(a, pretty=True))
        print(digest(path))
