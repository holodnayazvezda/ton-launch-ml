"""Local request/response timing across a resident process with a real forecast journal.

Run from the repository: python -B -m ton_v2.pipe_test
"""

import json
import selectors
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from tonml.core import ROOT, digest, encode, require

from . import journal, release, replay
from .evidence_pins import SAMPLE_PINS


def bench(passes=10):
    require(type(passes) is int and 1 <= passes <= 20, "Invalid pass count")
    root, manifest, jobs = replay.sample("later", SAMPLE_PINS["later"])
    lines = jobs.read_bytes().splitlines(keepends=True)
    launcher = ROOT / "ton_v2_start.py"
    if not launcher.is_file() and ROOT.name == "model":
        launcher = ROOT.parent / "ton_v2_start.py"
    require(launcher.resolve() == launcher and launcher.is_file(), "Missing CLI")
    elapsed = []
    core = []
    count = 0
    with TemporaryDirectory() as d, selectors.DefaultSelector() as selector:
        log = Path(d) / "predictions.jsonl"
        before = perf_counter_ns()
        child = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-B",
                str(launcher),
                "--stdin",
                "--log",
                str(log),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=root,
        )
        try:
            selector.register(child.stdout, selectors.EVENT_READ)
            for cycle in range(passes + 1):
                for line in lines:
                    start = perf_counter_ns()
                    child.stdin.write(line)
                    child.stdin.flush()
                    require(selector.select(timeout=12), "No reply from resident model")
                    wire = child.stdout.readline(journal.MAX_BYTES)
                    result = json.loads(wire)
                    finish = perf_counter_ns()
                    if not count:
                        cold = finish - before
                    require(
                        result["status"] == "observed"
                        and result["matched_expected_sha256"]
                        and result["id"] == json.loads(line)["id"]
                        and not result["execution_allowed"]
                        and result["v2"]["sha256"] == release.BUNDLE,
                        "Nonmatching output",
                    )
                    count += 1
                    if cycle:
                        elapsed.append(finish - start)
                        core.append(result["local_inference_ns"])
            child.stdin.close()
            require(child.wait(timeout=10) in (0, 3), "Worker failed")
            receipt = child.stderr.read().decode("utf-8").strip().split()[-1]
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
            for f in (child.stdout, child.stderr, child.stdin):
                f.close()
        proof = journal.inspect(log, receipt)
        require(
            count == proof["records"]
            and proof["unique_launches"] == manifest["cases"] == len(lines)
            and proof["receipt_checked"],
            "Journal check failed",
        )
    return {
        "sample": "later",
        "model": release.BUNDLE,
        "execution_allowed": False,
        "timer": "perf_counter_ns",
        "script": digest(__file__),
        "includes": "one JSONL request, pipe I/O, raw file access, TON model, real checked journal flush, response and JSON decoding",
        "excludes": "upstream delivery, process start after warm-up, journal fsync on close",
        "receipt_checked": True,
        "history_records": count,
        "tokens": len(lines),
        "passes": passes,
        "warmup_passes": 1,
        "cold_process_and_first_ms": cold / 1e6,
        "round_trip": journal.summary_ms(elapsed),
        "prediction": journal.summary_ms(core),
    }


if __name__ == "__main__":
    print(encode(bench(), pretty=True).decode(), end="")
