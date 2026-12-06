"""Compatibility entry for smartcane.calibration.capture_mount."""

import sys

import smartcane.calibration.capture_mount as implementation

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
