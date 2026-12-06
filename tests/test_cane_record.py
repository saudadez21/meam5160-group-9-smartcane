"""Check stream recovery and preservation of unaffected recording data."""

import json
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from smartcane.recording.capture import capture_session, count_sample
from smartcane.sensors.vl53l8cx import ToFFrame, VL53L8CXError


class RecorderRecoveryTest(unittest.TestCase):
    def run_with_tof(self, factory, *, seconds):
        observed = {}

        def other(name, args, stop, ready, stats, event, **kwargs):
            observed[name] = []
            while not stop.wait(0.015):
                stamp = time.monotonic_ns()
                observed[name].append(stamp)
                count_sample(stats, stamp)
                ready.set()

        with (
            TemporaryDirectory() as directory,
            patch("smartcane.recording.capture.STARTUP_GRACE_S", 0),
            patch("smartcane.recording.capture.VL53L8CX", side_effect=factory),
            patch(
                "smartcane.recording.capture.record_camera",
                lambda *a: other("camera", *a),
            ),
            patch(
                "smartcane.recording.capture.record_imu",
                lambda *a, **kw: other("imu", *a, **kw),
            ),
        ):
            output = Path(directory)
            args = SimpleNamespace(
                output=output, seconds=seconds, tof_bus="/dev/i2c-7", tof_hz=10
            )
            stats, failures, started_ns, offline = capture_session(args, {})
            events = [
                json.loads(line)
                for line in (output / "events.jsonl").read_text().splitlines()
            ]
            sequences = []
            for chunk in sorted((output / "tof").glob("chunk_*.npz")):
                with np.load(chunk, allow_pickle=False) as data:
                    sequences.extend(data["sequence"].tolist())
        self.assertGreater(time.monotonic_ns() - started_ns, seconds * 1e9)
        self.assertFalse(failures)
        self.assertEqual(sequences, list(range(stats["tof"]["count"])))
        return stats, offline, events, observed

    def test_tof_reopens_without_stopping_other_streams(self):
        def frame(**kwargs):
            time.sleep(0.025)
            grid = np.ones((8, 8), dtype=np.uint8)
            return ToFFrame(
                grid.astype(np.int16), 5 * grid, grid, time.monotonic_ns(), 1
            )

        first, second = Mock(), Mock()
        first.read_frame.side_effect = [frame(), VL53L8CXError("injected read error")]
        second.read_frame.side_effect = frame
        connections = iter([first, second])
        stats, offline, events, observed = self.run_with_tof(
            lambda **kwargs: nullcontext(next(connections)), seconds=0.8
        )
        self.assertFalse(offline)
        self.assertGreater(stats["tof"]["count"], 1)
        self.assertEqual(stats["tof"]["recoveries"], 1)
        error = next(row for row in events if row["event"] == "error")
        resumed = next(row for row in events if row["event"] == "recovered")
        self.assertEqual(error["stream"], "tof")
        self.assertEqual(error["next_sequence"], 1)
        self.assertLess(error["last_sample_ns"], resumed["sample_ns"])
        for timestamps in observed.values():
            self.assertTrue(
                any(
                    error["failure_ns"] < stamp < resumed["sample_ns"]
                    for stamp in timestamps
                )
            )

    def test_persistent_tof_failure_still_allows_timed_recording(self):
        factory = Mock(side_effect=OSError("injected unavailable ToF"))
        stats, offline, events, _ = self.run_with_tof(factory, seconds=0.8)
        self.assertEqual(offline, ["tof"])
        self.assertGreaterEqual(factory.call_count, 2)
        self.assertEqual(stats["tof"]["count"], 0)
        self.assertGreater(stats["camera"]["count"], 10)
        self.assertGreater(stats["imu"]["count"], 10)
        self.assertTrue(any(row["event"] == "recording" for row in events))
