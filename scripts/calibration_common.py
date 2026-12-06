"""Compatibility entry for smartcane.calibration.common."""

import sys

import smartcane.calibration.common as implementation

sys.modules[__name__] = implementation
