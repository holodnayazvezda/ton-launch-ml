"""One-process benchmark. Run as a module in a fresh interpreter, not a server."""

from __future__ import annotations

import gzip
import json
import math
import platform
import resource
import sys
from time import perf_counter_ns

from ton_v2 import release

from . import local_api

# Verified prefixes. Example 07 predates a transaction inside [0,15), while
# 08 includes it. Only 04 and 10 also match the full archived [0,80) prefix.
CASES = {
    15: ((1, 1798630940), (4, 1798630998), (8, 1798631139), (10, 1798631909)),
    80: ((4, 1798630998), (10, 1798631909)),
}
N = 256


def materialize():
    pages = [item for group in release.rt.example_pairs() for item in group]
    work = {}
    for age, specs in CASES.items():
        work[age] = []
        for n, t0 in specs:
            factory, master, pins = pages[n - 1]
            data = factory.read_bytes(), master.read_bytes()
            count = len(json.loads(gzip.decompress(data[1]))["transactions"])
            kw = {"age": age, "covered_until_utc_exclusive": t0 + age, "expected_pages": pins}
            work[age].append((data, kw, n, count))
    return work


def stats(times):
    ordered = sorted(times)

    def percentile(p):
        return round(ordered[math.ceil(p * len(ordered)) - 1] / 1e6, 4)

    return {
        "n": len(ordered),
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "max_ms": percentile(1.0),
        "wall_over_40ms": sum(t > 40_000_000 for t in ordered),
    }


def main():
    active = False
    attempts = []

    def audit(event, _args):
        if event.startswith("socket.") or (
            active
            and event
            in {
                "open",
                "os.listdir",
                "os.scandir",
                "os.system",
                "subprocess.Popen",
                "sqlite3.connect",
            }
        ):
            attempts.append(event)
            raise RuntimeError("Unexpected I/O")

    sys.addaudithook(audit)
    work = materialize()
    t = perf_counter_ns()
    model = local_api.Session()
    startup = perf_counter_ns() - t
    summary = {}
    active = True
    for age, cases in work.items():
        refs, first = {}, []
        for pages, options, case, _ in cases:
            t = perf_counter_ns()
            response = model.forecast(*pages, **options)
            first.append(perf_counter_ns() - t)
            if not response.available or not all(q.available for q in response.profiles):
                raise RuntimeError("Unavailable reference")
            refs[case] = response
        total_times = []
        timeouts = 0
        for i in range(N):
            pages, options, case, _ = cases[i % len(cases)]
            t = perf_counter_ns()
            response = model.forecast(*pages, **options)
            total_times.append(perf_counter_ns() - t)
            if response.reason == "local_timeout":
                timeouts += 1
            elif response != refs[case]:
                raise RuntimeError("Non-deterministic forecast")
        summary[age] = {
            "examples": [n for _, _, n, _ in cases],
            "master_transactions": [v for _, _, _, v in cases],
            "first_ms": round(first[0] / 1e6, 4),
            "timed_out": timeouts,
            **stats(total_times),
        }
    active = False
    if attempts:
        raise RuntimeError("I/O detected, including caught exceptions")
    darwin = sys.platform == "darwin"
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if darwin else 1024)
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "machine": platform.machine(),
                "system": platform.system(),
                "init_ms": round(startup / 1e6, 4),
                "process_peak_mib": round(rss, 2),
                "forbidden_audit_events": len(attempts),
                "timed_component": "forecast including byte validation, omitting input read and JSON output",
                "runs": summary,
            },
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
