"""Compatibility entry for smartcane.recording.capture."""

import sys

import smartcane.recording.capture as implementation

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
