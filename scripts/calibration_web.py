"""Compatibility entry for smartcane.calibration.web."""

import sys

import smartcane.calibration.web as implementation

sys.modules[__name__] = implementation
