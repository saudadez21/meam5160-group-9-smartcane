"""Compatibility entry for smartcane.client."""

import sys

import smartcane.client as implementation

if __name__ == "__main__":
    from demo_config import demo_args

    implementation.main(demo_args("client"))
else:
    sys.modules[__name__] = implementation
