"""Compatibility entry for smartcane.preview."""

import sys

import smartcane.preview as implementation

sys.modules[__name__] = implementation
