"""Compatibility entry for smartcane.stream."""

import sys

import smartcane.stream as implementation

sys.modules[__name__] = implementation
