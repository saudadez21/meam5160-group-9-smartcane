"""Compatibility entry for smartcane.serial_output."""

import sys

import smartcane.serial_output as implementation

sys.modules[__name__] = implementation
