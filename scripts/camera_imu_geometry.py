"""Compatibility entry for smartcane.calibration.geometry."""

import sys

import smartcane.calibration.geometry as implementation

sys.modules[__name__] = implementation
