"""Background ToF readings and in-memory browser preview frames."""

import time
from collections import deque
from threading import Event, Lock, Thread

import cv2
import numpy as np

from smartcane.sensors.vl53l8cx import VL53L8CX
from smartcane.vision.tof_projection import camera_order

TOF_MAX_FRAME_GAP_NS = 150_000_000
# The sensor drops out on power dips or loose wires: start it again after a pause,
# and treat a long silence (no frame though ranging) as a dropout too.
TOF_RECONNECT_DELAY_S = 1.0
TOF_STALL_NS = 2_000_000_000


class ToFPreview:
    """Read ToF independently of the frame processing and preview requests.

    If the sensor fails or goes silent, it is closed and started again until the
    preview stops; while it is down, `recent_frames()` is empty, so the live
    decision falls back to the camera alone."""

    def __init__(self, bus):
        self.bus = bus
        self.lock = Lock()
        self.stopped = Event()
        self.thread = Thread(target=self.read, daemon=True)
        self.frames = deque(maxlen=16)
        self.error = None
        self.reconnects = 0

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stopped.set()
        self.thread.join()

    def read(self):
        while not self.stopped.is_set():
            try:
                with VL53L8CX(bus=self.bus) as sensor:
                    sensor.start()
                    with self.lock:
                        self.error = None
                    last = time.monotonic_ns()
                    while not self.stopped.is_set():
                        frame = sensor.read_frame(timeout_ms=250)
                        now = time.monotonic_ns()
                        if frame is not None:
                            last = now
                            with self.lock:
                                self.frames.append(frame)
                        elif now - last > TOF_STALL_NS:
                            raise RuntimeError("No ToF frame for 2 s")
            except (OSError, RuntimeError, ValueError) as exc:
                with self.lock:
                    self.error = str(exc)
                    self.reconnects += 1
                self.stopped.wait(TOF_RECONNECT_DELAY_S)

    def frame_at(self, frame_ns):
        with self.lock:
            if self.error is not None:
                return None
            frame = min(
                self.frames,
                key=lambda sample: abs(sample.timestamp_ns - frame_ns),
                default=None,
            )
        if frame is None or abs(frame.timestamp_ns - frame_ns) > TOF_MAX_FRAME_GAP_NS:
            return None
        return frame

    def recent_frames(self):
        """A copy of the buffered frames (about 1.6 s at 10 Hz), oldest first."""
        with self.lock:
            return [] if self.error is not None else list(self.frames)

    def snapshot(self):
        with self.lock:
            frame = self.frames[-1] if self.frames else None
            return frame, self.error

    def status(self):
        frame, error = self.snapshot()
        if error is not None:
            message = f"{error} (reconnecting, attempt {self.reconnects})"
            return {"state": "error", "message": message}
        if frame is None:
            return {"state": "waiting"}
        if time.monotonic_ns() - frame.timestamp_ns > 1_000_000_000:
            return {"state": "stale"}
        valid = frame.valid_mask
        tentative = frame.tentative_mask
        distances = np.where(valid | tentative, frame.distance_mm, None)
        return {
            "state": "ready",
            "valid_zones": int(np.count_nonzero(valid)),
            "distances_mm": camera_order(distances).tolist(),
            "tentative": camera_order(tentative).tolist(),
        }


class LivePreview:
    def __init__(self, tof=None, bev_frame=None):
        self.tof = tof
        # Where the ground view sits in the preview image and the ground area it covers,
        # so the page can draw paths over it.
        self.bev_frame = bev_frame
        self.frames = deque(maxlen=4)
        # The latest spoken phrase, so the page can say it on the viewing computer too.
        self.spoken = None
        self.spoken_count = 0
        self.lock = Lock()

    def announce(self, text):
        with self.lock:
            self.spoken_count += 1
            self.spoken = {
                "id": self.spoken_count,
                "text": text,
                "at_ns": time.monotonic_ns(),
            }

    def publish(self, sequence, image, row, waypoint=None):
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 65])
        if not ok:
            raise RuntimeError("Could not encode live preview")
        with self.lock:
            self.frames.append((sequence, encoded.tobytes(), row, waypoint))

    def status(self):
        with self.lock:
            status = {"sequence": None}
            if self.frames:
                sequence, _, row, waypoint = self.frames[-1]
                status = dict(row, sequence=sequence)
                if waypoint is not None:
                    status["waypoint"] = waypoint
            if self.spoken is not None:
                age_s = (time.monotonic_ns() - self.spoken["at_ns"]) / 1e9
                status["spoken"] = {
                    "id": self.spoken["id"],
                    "text": self.spoken["text"],
                    "age_s": round(age_s, 1),
                }
        if self.bev_frame is not None:
            status["bev_frame"] = self.bev_frame
        if self.tof is not None:
            status["tof"] = self.tof.status()
        return status

    def jpeg(self, sequence):
        with self.lock:
            return next(
                (jpeg for number, jpeg, *_ in self.frames if number == sequence), None
            )
