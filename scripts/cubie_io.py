"""Compatibility entry for smartcane.sensors.capture."""

import sys

import smartcane.sensors.capture as implementation

sys.modules[__name__] = implementation
