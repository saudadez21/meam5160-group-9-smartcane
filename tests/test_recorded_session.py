"""Recorded playback preserves timestamps when it skips frames under load."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from smartcane.recording.reader import RecordedSession


class RecordedSessionTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        (self.directory / "metadata.json").write_text(
            json.dumps({"schema_version": 1, "recording_start_ns": 1_000_000_000}),
            encoding="utf-8",
        )
        _, jpeg = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))
        with (
            (self.directory / "camera.mjpg").open("wb") as data,
            (self.directory / "camera.csv").open("w", newline="") as index,
        ):
            writer = csv.writer(index)
            writer.writerow(("sequence", "timestamp_ns", "byte_offset", "byte_length"))
            for sequence in range(5):
                stamp = 1_000_000_000 + sequence * 100_000_000
                writer.writerow((sequence, stamp, data.tell(), len(jpeg)))
                data.write(jpeg.tobytes())
        self.recording = RecordedSession(self.directory)

    def test_render_keeps_all_camera_frames_in_range(self):
        stamps = [
            stamp for stamp, _ in self.recording.camera_frames(start=0.1, seconds=0.3)
        ]
        self.assertEqual(stamps, [1_100_000_000, 1_200_000_000, 1_300_000_000])

    def test_replay_catches_up_without_rewriting_recorded_timestamps(self):
        with (
            patch(
                "smartcane.recording.reader.time.monotonic_ns",
                side_effect=[0, 310_000_000, 330_000_000],
            ),
            patch("smartcane.recording.reader.time.sleep") as sleep,
        ):
            stamps = [stamp for stamp, _ in self.recording.camera_frames(realtime=True)]
        self.assertEqual(stamps, [1_000_000_000, 1_300_000_000, 1_400_000_000])
        sleep.assert_called_once_with(0.07)
