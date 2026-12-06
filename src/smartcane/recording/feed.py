"""Expose sensor samples from the recording workers to real-time inference."""

from collections import deque
from threading import Condition
from time import monotonic_ns

from smartcane.preview import tof_status
from smartcane.recording.reader import decode_jpeg
from smartcane.sensors.bno085 import interpolate_orientation


class CaptureFeed:
    def __init__(self):
        self.changed = Condition()
        self.latest_camera = None
        self.orientations = deque(maxlen=150)
        self.ranges = deque(maxlen=16)

    def camera(self, stamp, jpeg):
        with self.changed:
            self.latest_camera = stamp, jpeg
            self.changed.notify_all()

    def imu(self, sample):
        with self.changed:
            self.orientations.append(sample)
            self.changed.notify_all()

    def tof(self, frame):
        with self.changed:
            self.ranges.append(frame)

    def latest(self, after_ns):
        with self.changed:
            ready = self.changed.wait_for(
                lambda: self.latest_camera and self.latest_camera[0] > after_ns,
                timeout=0.25,
            )
            if not ready:
                return None
            stamp, jpeg = self.latest_camera
        return stamp, decode_jpeg(jpeg)

    def orientation_at(self, stamp):
        with self.changed:
            self.changed.wait_for(
                lambda: self.orientations and self.orientations[-1].host_ns >= stamp,
                timeout=0.05,
            )
            return interpolate_orientation(self.orientations, stamp)

    def recent_frames(self):
        with self.changed:
            return list(self.ranges)

    def status(self):
        with self.changed:
            frame = self.ranges[-1] if self.ranges else None
        return tof_status(frame, monotonic_ns())
