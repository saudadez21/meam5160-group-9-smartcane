"""Compatibility entry for smartcane.rendering."""

import sys

import smartcane.rendering as implementation

sys.modules[__name__] = implementation
