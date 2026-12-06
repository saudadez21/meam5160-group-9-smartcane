"""Compatibility entry for smartcane.speech."""

import sys

import smartcane.speech as implementation

sys.modules[__name__] = implementation
