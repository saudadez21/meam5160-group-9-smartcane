"""Read BNO085 game rotation vectors over Linux SPI.

Samples contain a quaternion in (w, x, y, z) order and a host monotonic
timestamp recorded after reading the SPI packet.
"""

import math
import struct
import time
from bisect import bisect_left
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from operator import attrgetter
from threading import Condition, Event, Thread

import numpy as np

from smartcane.sensors.bno085_reports import motion_reports

PERIOD_MS = 20
WINDOW_NS = 200_000_000
MAX_NEAREST_NS = 60_000_000
MAX_SPREAD_DEG = 1.0
MAX_FRAME_GAP_NS = 3 * PERIOD_MS * 1_000_000
# The startup advertisement on this BNO085 is 276 bytes.
SPI_READ_SIZE = 280


def feature_packet(report_id=0x08, period_us=PERIOD_MS * 1000, sequence=0):
    payload = struct.pack("<BBBBBIII", 0xFD, report_id, 0, 0, 0, period_us, 0, 0)
    return struct.pack("<HBB", 4 + len(payload), 2, sequence) + payload


def decode_packet(wire):
    if len(wire) < 4:
        return None
    wire = bytes(wire)
    length_raw, channel, _ = struct.unpack_from("<HBB", wire)
    length = length_raw & 0x7FFF
    if not 4 <= length <= len(wire):
        return None
    return channel, bool(length_raw & 0x8000), wire[4:length]


def rotation_report(packet):
    for report, _ in motion_reports(packet):
        if report[0] == 0x08:
            x, y, z, w = struct.unpack_from("<4h", report, 4)
            quaternion = np.array([w, x, y, z], dtype=float) / (1 << 14)
            norm = np.linalg.norm(quaternion)
            if 0.75 <= norm <= 1.25:
                return quaternion / norm, report[2] & 0x03
    return None


def request_gpio(gpiod, location, direction, **kwargs):
    chip, offset = location
    settings = gpiod.LineSettings(direction=direction, **kwargs)
    return gpiod.request_lines(
        chip, consumer="smartcane-bno085", config={offset: settings}
    )


def wait_int_low(request, location, timeout, inactive):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if request.get_value(location[1]) == inactive:
            return True
        time.sleep(0.001)
    return False


@dataclass(frozen=True)
class ImuSample:
    host_ns: int
    quaternion: np.ndarray
    status: int


@dataclass(frozen=True)
class ImuMatch:
    quaternion: np.ndarray
    spread_deg: float
    samples: list[ImuSample]
    nearest_ns: int


@dataclass(frozen=True)
class FrameOrientation:
    quaternion: np.ndarray
    nearest_ns: int
    gap_ns: int


def interpolate_orientation(samples, frame_ns):
    """Interpolate between the host timestamps bracketing a camera frame."""
    index = bisect_left(samples, frame_ns, key=attrgetter("host_ns"))
    if index < len(samples) and samples[index].host_ns == frame_ns:
        return FrameOrientation(samples[index].quaternion, 0, 0)
    if index == 0 or index == len(samples):
        raise ValueError("No IMU samples bracket the camera frame")
    before, after = samples[index - 1], samples[index]
    gap = after.host_ns - before.host_ns
    if gap > MAX_FRAME_GAP_NS:
        raise ValueError("IMU sample gap exceeds 60 ms")
    elapsed = frame_ns - before.host_ns
    ratio = elapsed / gap
    first, last = before.quaternion, after.quaternion
    cosine = float(first @ last)
    if cosine < 0:
        last, cosine = -last, -cosine
    if cosine > 0.9995:
        orientation = first + ratio * (last - first)
    else:
        angle = math.acos(cosine)
        orientation = math.sin((1 - ratio) * angle) * first
        orientation += math.sin(ratio * angle) * last
    orientation /= np.linalg.norm(orientation)
    return FrameOrientation(orientation, min(elapsed, gap - elapsed), gap)


def match_samples(samples, frame_ns):
    nearby = [
        sample for sample in samples if abs(sample.host_ns - frame_ns) <= WINDOW_NS
    ]
    if len(nearby) < 8 or not nearby[0].host_ns < frame_ns < nearby[-1].host_ns:
        raise ValueError("Waiting for IMU samples around the camera frame")
    nearest_ns = min(abs(sample.host_ns - frame_ns) for sample in nearby)
    if nearest_ns > MAX_NEAREST_NS:
        raise ValueError("IMU samples are too far from the camera frame time")
    quaternions = np.stack([sample.quaternion for sample in nearby])
    quaternions[quaternions @ quaternions[0] < 0] *= -1
    mean = quaternions.mean(axis=0)
    mean /= np.linalg.norm(mean)
    farthest = np.min(np.abs(quaternions @ mean))
    spread = float(np.degrees(2 * np.arccos(np.clip(farthest, 0.0, 1.0))))
    if spread > MAX_SPREAD_DEG:
        raise ValueError(f"Hold the cane still. IMU spread is {spread:.2f} deg.")
    return ImuMatch(mean, spread, nearby, nearest_ns)


class Bno085Stream:
    """Own a BNO085 SPI connection and buffer timestamped orientation samples."""

    def __init__(
        self,
        device,
        int_line,
        rst_line,
        wake_line,
        *,
        periods_us=None,
        on_transfer=None,
        speed_hz=1_000_000,
    ):
        if len({int_line, rst_line, wake_line}) != 3:
            raise ValueError("INT, RST and WAKE need distinct GPIO lines")
        self.device = device
        self.int_line = int_line
        self.rst_line = rst_line
        self.wake_line = wake_line
        self.periods_us = {0x08: PERIOD_MS * 1000} if periods_us is None else periods_us
        self.on_transfer = on_transfer
        self.speed_hz = speed_hz
        self.samples = deque(maxlen=150)
        self.changed = Condition()
        self.stopped = Event()
        self.failure = None
        self.thread = Thread(target=self.read, daemon=True)

    def __enter__(self):
        self.thread.start()
        try:
            with self.changed:
                self.changed.wait_for(lambda: self.samples or self.failure, timeout=7)
                if self.failure:
                    raise RuntimeError(f"BNO085: {self.failure}") from self.failure
                if not self.samples:
                    raise RuntimeError("BNO085 supplied no game rotation vectors")
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.stopped.set()
        self.thread.join()

    def match(self, frame_ns):
        with self.changed:
            self.changed.wait_for(
                lambda: (
                    self.failure or self.samples[-1].host_ns >= frame_ns + WINDOW_NS
                ),
                timeout=0.45,
            )
            if self.failure:
                raise RuntimeError(f"BNO085: {self.failure}") from self.failure
            return match_samples(self.samples, frame_ns)

    def orientation_at(self, frame_ns):
        with self.changed:
            self.changed.wait_for(
                lambda: self.failure or self.samples[-1].host_ns >= frame_ns,
                timeout=0.05,
            )
            if self.failure:
                raise RuntimeError(f"BNO085: {self.failure}") from self.failure
            return interpolate_orientation(self.samples, frame_ns)

    def read(self):
        try:
            self.read_device()
        except Exception as exc:
            with self.changed:
                self.failure = exc
                self.changed.notify_all()

    def read_device(self):
        try:
            import gpiod
            import spidev
            from gpiod.line import Bias, Direction, Value
        except ImportError as exc:
            raise RuntimeError(
                "Install the IMU extra with uv sync --locked --extra imu"
            ) from exc

        if not self.device.startswith("/dev/spidev"):
            raise ValueError("Use a SPI device such as /dev/spidev1.0")
        try:
            bus, chip_select = map(
                int, self.device.removeprefix("/dev/spidev").split(".")
            )
        except ValueError as exc:
            raise ValueError("Use a SPI device such as /dev/spidev1.0") from exc

        with ExitStack() as stack:
            try:
                interrupt = request_gpio(
                    gpiod, self.int_line, Direction.INPUT, bias=Bias.PULL_UP
                )
            except OSError:
                interrupt = request_gpio(gpiod, self.int_line, Direction.INPUT)
            stack.enter_context(interrupt)
            wake = stack.enter_context(
                request_gpio(
                    gpiod, self.wake_line, Direction.OUTPUT, output_value=Value.ACTIVE
                )
            )
            reset = stack.enter_context(
                request_gpio(
                    gpiod, self.rst_line, Direction.OUTPUT, output_value=Value.ACTIVE
                )
            )
            spi = spidev.SpiDev()
            spi.open(bus, chip_select)
            stack.callback(spi.close)
            spi.mode, spi.bits_per_word = 3, 8
            spi.max_speed_hz = self.speed_hz

            def exchange(command=b""):
                # spidev can overwrite its transfer list with received bytes.
                transmit = list(command) if command else [0] * SPI_READ_SIZE
                wire = spi.xfer2(transmit)
                stamp = time.monotonic_ns()
                if self.on_transfer is not None:
                    self.on_transfer(stamp, command, bytes(wire))
                return stamp, decode_packet(wire)

            time.sleep(0.03)
            for value in (Value.ACTIVE, Value.INACTIVE, Value.ACTIVE):
                reset.set_value(self.rst_line[1], value)
                time.sleep(0.02)
            time.sleep(0.30)

            boot_packets = 0
            while boot_packets < 12 and not self.stopped.is_set():
                timeout = 0.04 if boot_packets else 1.0
                if not wait_int_low(interrupt, self.int_line, timeout, Value.INACTIVE):
                    break
                _, packet = exchange()
                if packet is None:
                    break
                boot_packets += 1
            if not boot_packets:
                raise RuntimeError(
                    "No SHTP packets after reset. Check SPI and GPIO wiring."
                )

            wake.set_value(self.wake_line[1], Value.INACTIVE)
            try:
                for sequence, (report_id, period_us) in enumerate(
                    self.periods_us.items()
                ):
                    if self.stopped.is_set():
                        return
                    if not wait_int_low(interrupt, self.int_line, 1.0, Value.INACTIVE):
                        raise RuntimeError("INT did not go low after asserting WAKE")
                    exchange(feature_packet(report_id, period_us, sequence))
                    # Drain replies and reports before sending the next command.
                    deadline = time.monotonic() + 0.055
                    while time.monotonic() < deadline and not self.stopped.is_set():
                        if not wait_int_low(
                            interrupt, self.int_line, 0.015, Value.INACTIVE
                        ):
                            break
                        exchange()
            finally:
                wake.set_value(self.wake_line[1], Value.ACTIVE)

            while not self.stopped.is_set():
                if not wait_int_low(interrupt, self.int_line, 0.1, Value.INACTIVE):
                    continue
                stamp, packet = exchange()
                report = rotation_report(packet)
                if report is not None:
                    with self.changed:
                        self.samples.append(ImuSample(stamp, *report))
                        self.changed.notify_all()
                if self.on_transfer is None:
                    time.sleep(0.001)
