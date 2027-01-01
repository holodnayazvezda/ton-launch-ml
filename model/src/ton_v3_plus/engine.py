"""Initialize a resident session. Include the startup collection in initialization."""

import gc

from . import portable


def load():
    model = portable.load()
    # Parsing the tree bundles allocates many objects. Finish the initial
    # collection before accepting requests, without disabling the collector.
    gc.collect()
    return model
