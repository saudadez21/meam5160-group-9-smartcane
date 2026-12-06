"""Read timestamped camera, IMU and ToF streams from a recorded session."""

import csv
import json
import time
from bisect import bisect_left, bisect_right
from pathlib import Path

import cv2
import numpy as np

from smartcane.preview import tof_status
from smartcane.sensors.bno085 import ImuSample, interpolate_orientation
from smartcane.sensors.vl53l8cx import ToFFrame
from smartcane.vision.tof_hazards import FRAME_WINDOW_NS


def decode_jpeg(data):
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode camera JPEG")
    return image


class RecordedSession:
    def __init__(self, directory: Path, *, tof=False):
        self.directory = directory
        self.intrinsics = directory / "calibration/camera_intrinsics.npz"
        self.mount = directory / "calibration/camera_imu.npz"
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("schema_version") != 1:
            raise ValueError(f"{directory}: expected recording schema version 1")
        with (directory / "camera.csv").open(newline="", encoding="ascii") as source:
            self.frames = [
                tuple(
                    int(row[key])
                    for key in ("timestamp_ns", "byte_offset", "byte_length")
                )
                for row in csv.DictReader(source)
            ]
        if not self.frames:
            raise ValueError(f"{directory}: no recorded camera frames")
        if any(
            a[0] >= b[0] for a, b in zip(self.frames, self.frames[1:], strict=False)
        ):
            raise ValueError(f"{directory}: camera timestamps must be increasing")
        self.origin_ns = metadata.get("recording_start_ns") or self.frames[0][0]
        self.camera_stamps = [frame[0] for frame in self.frames]
        self.imu = self.read_imu()
        self.tof = self.read_tof() if tof else []
        self.tof_stamps = [frame.timestamp_ns for frame in self.tof]
        self.frame_ns = self.origin_ns

    def read_imu(self):
        samples = {}
        path = self.directory / "imu_reports.jsonl"
        if path.is_file():
            with path.open(encoding="ascii") as source:
                for line in source:
                    row = json.loads(line)
                    if row["report_id"] == 0x08:
                        quat = np.asarray(row["values"], dtype=float)
                        norm = np.linalg.norm(quat)
                        if quat.shape == (4,) and 0.75 <= norm <= 1.25:
                            stamp = row["timestamp_ns"]
                            samples[stamp] = ImuSample(
                                stamp, quat / norm, row["status"]
                            )
        return [samples[stamp] for stamp in sorted(samples)]

    def read_tof(self):
        fields = (
            "distance_mm",
            "target_status",
            "target_count",
            "timestamp_ns",
            "streamcount",
        )
        frames = []
        for path in sorted((self.directory / "tof").glob("chunk_*.npz")):
            with np.load(path, allow_pickle=False) as chunk:
                for ranges, status, count, stamp, sequence in zip(
                    *(chunk[key] for key in fields), strict=True
                ):
                    frames.append(
                        ToFFrame(ranges, status, count, int(stamp), int(sequence))
                    )
        return sorted(frames, key=lambda frame: frame.timestamp_ns)

    def orientation_at(self, frame_ns):
        return interpolate_orientation(self.imu, frame_ns)

    def recent_frames(self):
        left = bisect_left(self.tof_stamps, self.frame_ns - FRAME_WINDOW_NS)
        right = bisect_right(self.tof_stamps, self.frame_ns)
        return self.tof[left:right]

    def status(self):
        end = bisect_right(self.tof_stamps, self.frame_ns)
        return tof_status(self.tof[end - 1] if end else None, self.frame_ns)

    def camera_frames(self, *, start=0.0, seconds=None, realtime=False):
        start_ns = self.origin_ns + round(start * 1e9)
        index = bisect_left(self.camera_stamps, start_ns)
        limit = len(self.frames)
        if seconds is not None:
            limit = bisect_left(self.camera_stamps, start_ns + round(seconds * 1e9))
        if index >= limit:
            return
        first = index
        recording_zero = self.camera_stamps[first]
        playback_zero = time.monotonic_ns()
        with (self.directory / "camera.mjpg").open("rb") as stream:
            while index < limit:
                if realtime and index > first:
                    # When inference falls behind, match the live camera's latest frame.
                    due = recording_zero + time.monotonic_ns() - playback_zero
                    index = max(
                        index, bisect_right(self.camera_stamps, due, index, limit) - 1
                    )
                    delay = self.camera_stamps[index] - due
                    if delay > 0:
                        time.sleep(delay / 1e9)
                stamp, offset, length = self.frames[index]
                index += 1
                if offset < 0 or length <= 0:
                    raise ValueError(f"Invalid camera index at {stamp}")
                stream.seek(offset)
                data = stream.read(length)
                if len(data) != length:
                    raise ValueError(f"Incomplete camera frame at {stamp}")
                self.frame_ns = stamp
                yield stamp, decode_jpeg(data)
