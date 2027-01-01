"""Reproduce the immutable count study through its JSON boundary."""

import argparse
import json
import sys

from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import count_audit, count_model, flow_fit


def verify(sample="record", refit=False):
    if refit:
        require(sample == "record", "Historical refit only")
        # In memory the documented levels are a tuple. Serializing the fit
        # renders a JSON array, just like the original frozen model.
        flow_fit.close(json.loads(encode(count_model.freeze())), count_audit.model())
    output, results = count_audit.evaluate(sample, False)
    flow_fit.close(results, read(output))
    return digest(output)


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    p = argparse.ArgumentParser()
    p.add_argument("sample", choices=("record", "future", "smoke"))
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        print("verified", verify(args.sample, args.refit))
