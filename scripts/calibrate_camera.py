"""Compatibility entry for smartcane.calibration.fit_camera."""

import sys

import smartcane.calibration.fit_camera as implementation

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
