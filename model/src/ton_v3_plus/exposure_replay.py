"""Isolated entry point for the frozen exposure_audit implementation.

The original module-level CLI reused its p alias for argparse. Import the
audited functions to keep the phase reports directory bound to p in later().
"""

import argparse
import sys

from threadpoolctl import threadpool_limits

from ton_v2 import corpus

from . import exposure_audit

if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", choices=("record", "first", "extra", "smoke"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        exposure_audit.run(args.sample, args.verify, args.refit)
