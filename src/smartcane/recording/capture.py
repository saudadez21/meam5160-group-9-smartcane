#!/usr/bin/env python3
"""Record independent Camera, BNO085 and VL53L8CX streams to a local session."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import signal
import struct
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from threading import Event, Lock

import cv2
import numpy as np

from smartcane.calibration.geometry import (
    EXTRINSICS_PATH,
    INTRINSICS_PATH,
    load_intrinsics,
)
from smartcane.sensors.bno085 import (
    MOTION_REPORTS,
    Bno085Stream,
    ImuSample,
    decode_motion_report,
    decode_packet,
    motion_reports,
    rotation_report,
)
from smartcane.sensors.capture import FPS, add_imu_args, open_camera
from smartcane.sensors.vl53l8cx import VL53L8CX, VL53L8CXError
from smartcane.vision.bev import MountCalibration
from smartcane.vision.tof_projection import TOF_FOV_DEG, TOF_RIGHT_OFFSET_M

SHTP_HEADER = struct.Struct("<QHH")
DISK_RESERVE = 128 * 1024 * 1024
IMU_SPI_SPEED_HZ = 2_000_000
STARTUP_GRACE_S = 10


class SensorFailure(RuntimeError):
    """A device operation that can be retried with a fresh connection."""

    def __init__(self, message):
        super().__init__(message)
        self.timestamp_ns = time.monotonic_ns()


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def observed_rate(count, first_ns, last_ns):
    if count < 2 or last_ns <= first_ns:
        return None
    return round((count - 1) * 1e9 / (last_ns - first_ns), 2)


def count_sample(stats, stamp):
    stats.setdefault("first_ns", stamp)
    stats["last_ns"] = stamp
    stats["count"] += 1


def recover_stream(name, attempt, stop, ready, stats, event):
    delay = 0.5
    stats["sensor_errors"] = 0
    stats["recoveries"] = 0

    def online(sample_ns):
        nonlocal delay
        if ready.is_set():
            return
        delay = 0.5
        if stats["sensor_errors"]:
            stats["recoveries"] += 1
            event(name, "recovered", sample_ns=sample_ns)
            print(f"{name}: recording resumed", flush=True)
        else:
            event(name, "ready", sample_ns=sample_ns)
        ready.set()

    while not stop.is_set():
        try:
            attempt(online)
            return
        except SensorFailure as exc:
            ready.clear()
            stats["sensor_errors"] += 1
            stats["last_sensor_error"] = str(exc)
            event(
                name,
                "error",
                failure_ns=exc.timestamp_ns,
                last_sample_ns=stats.get("last_motion_ns", stats.get("last_ns")),
                next_sequence=stats["count"],
                message=str(exc),
                retry_after_s=delay,
            )
            print(
                f"{name}: {exc}. Reopening in {delay:g} s.",
                file=sys.stderr,
                flush=True,
            )
            stop.wait(delay)
            delay = min(2 * delay, 5)


def record_camera(args, stop, ready, stats, event):
    feed = getattr(args, "feed", None)
    with (
        (args.output / "camera.mjpg").open("wb") as stream,
        (args.output / "camera.csv").open("w", encoding="ascii", newline="") as index,
    ):
        writer = csv.writer(index)
        writer.writerow(("sequence", "timestamp_ns", "byte_offset", "byte_length"))
        stats["jpeg_bytes"] = 0

        def attempt(online):
            try:
                camera = open_camera(args.camera, native_mjpeg=True)
            except (OSError, RuntimeError, cv2.error) as exc:
                raise SensorFailure(f"open: {exc}") from exc
            try:
                stats["resolution"] = [
                    round(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    round(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                ]
                stats["fps_reported_by_driver"] = camera.get(cv2.CAP_PROP_FPS)
                next_flush = time.monotonic() + 1
                while not stop.is_set():
                    try:
                        ok, raw = camera.read()
                    except (OSError, cv2.error) as exc:
                        raise SensorFailure(f"read: {exc}") from exc
                    stamp = time.monotonic_ns()
                    if not ok or raw is None:
                        raise SensorFailure("Camera read failed")
                    data = raw.tobytes()
                    if not data.startswith(b"\xff\xd8"):
                        raise SensorFailure(
                            "Expected native JPEG frames from the camera"
                        )
                    offset = stream.tell()
                    stream.write(data)
                    stats["jpeg_bytes"] += len(data)
                    writer.writerow((stats["count"], stamp, offset, len(data)))
                    count_sample(stats, stamp)
                    if feed is not None:
                        feed.camera(stamp, data)
                    online(stamp)
                    now = time.monotonic()
                    if now >= next_flush:
                        stream.flush()
                        index.flush()
                        next_flush = now + 1
            finally:
                camera.release()
                stream.flush()
                index.flush()

        recover_stream("camera", attempt, stop, ready, stats, event)


def write_tof_chunk(directory, start, frames):
    path = directory / f"chunk_{start:08d}.npz"
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as stream:
        np.savez(
            stream,
            sequence=np.arange(start, start + len(frames), dtype=np.uint64),
            timestamp_ns=np.array([f.timestamp_ns for f in frames], dtype=np.uint64),
            streamcount=np.array([f.streamcount for f in frames], dtype=np.uint8),
            distance_mm=np.stack([f.distance_mm for f in frames]),
            target_status=np.stack([f.target_status for f in frames]),
            target_count=np.stack([f.target_count for f in frames]),
        )
    pending.replace(path)


def record_tof(args, stop, ready, stats, event):
    feed = getattr(args, "feed", None)
    directory = args.output / "tof"
    directory.mkdir()
    stats["read_timeouts"] = 0
    stats["init_retries"] = 0

    def attempt(online):
        frames = []
        with ExitStack() as hardware:
            try:
                sensor = hardware.enter_context(VL53L8CX(bus=args.tof_bus))
                sensor.start(frequency_hz=args.tof_hz)
            except (OSError, VL53L8CXError) as exc:
                stats["init_retries"] += 1
                raise SensorFailure(f"start: {exc}") from exc
            last_frame_ns = time.monotonic_ns()
            try:
                while not stop.is_set():
                    try:
                        frame = sensor.read_frame(
                            timeout_ms=max(300, 2000 // args.tof_hz)
                        )
                    except (OSError, VL53L8CXError) as exc:
                        raise SensorFailure(f"read: {exc}") from exc
                    if frame is None:
                        stats["read_timeouts"] += 1
                        if time.monotonic_ns() - last_frame_ns > 4e9:
                            raise SensorFailure("ToF stopped returning frames")
                        continue
                    last_frame_ns = frame.timestamp_ns
                    frames.append(frame)
                    if feed is not None:
                        feed.tof(frame)
                    count_sample(stats, last_frame_ns)
                    online(last_frame_ns)
                    if len(frames) >= args.tof_hz:
                        write_tof_chunk(directory, stats["count"] - len(frames), frames)
                        frames.clear()
            finally:
                if frames:
                    write_tof_chunk(directory, stats["count"] - len(frames), frames)

    recover_stream("tof", attempt, stop, ready, stats, event)


def record_imu(args, stop, ready, stats, event, periods):
    feed = getattr(args, "feed", None)
    stats["reports"] = {MOTION_REPORTS[key].name: {"count": 0} for key in periods}
    stats["shtp_channels"] = Counter()
    stats["continued_packets"] = 0
    stats["reported_period_us"] = {}
    previous = {}
    last_seen = {}
    output_error = None
    with (
        (args.output / "imu_shtp.bin").open("wb") as raw,
        (args.output / "imu_reports.jsonl").open("w", encoding="ascii") as decoded,
    ):
        next_flush = time.monotonic() + 1

        def save_transfer(stamp, command, received):
            nonlocal next_flush
            raw.write(SHTP_HEADER.pack(stamp, len(command), len(received)))
            raw.write(command)
            raw.write(received)
            transfer_id = stats["count"]
            count_sample(stats, stamp)
            packet = decode_packet(received)
            if feed is not None and (orientation := rotation_report(packet)):
                feed.imu(ImuSample(stamp, *orientation))
            if packet is not None:
                stats["shtp_channels"][packet[0]] += 1
                stats["continued_packets"] += packet[1]
                payload = packet[2]
                if packet[0] == 2 and len(payload) >= 17 and payload[0] == 0xFC:
                    stats["reported_period_us"][payload[1]] = struct.unpack_from(
                        "<I", payload, 5
                    )[0]
            for report, reference_us in motion_reports(packet):
                report_id = report[0]
                name = MOTION_REPORTS[report_id].name
                report_stats = stats["reports"].setdefault(name, {"count": 0})
                count_sample(report_stats, stamp)
                last_seen[name] = stamp
                stats["last_motion_ns"] = stamp
                sequence = report[1]
                if report_id in previous:
                    delta = (sequence - previous[report_id]) % 256
                    if delta > 1:
                        report_stats["sequence_gaps"] = (
                            report_stats.get("sequence_gaps", 0) + delta - 1
                        )
                previous[report_id] = sequence
                row = decode_motion_report(report, reference_us)
                row.update(timestamp_ns=stamp, transfer_id=transfer_id)
                decoded.write(json.dumps(row, separators=(",", ":")) + "\n")
            now = time.monotonic()
            if now >= next_flush:
                raw.flush()
                decoded.flush()
                next_flush = now + 1

        def capture_transfer(*args):
            nonlocal output_error
            try:
                save_transfer(*args)
            except Exception as exc:
                output_error = exc
                raise

        requested_names = [MOTION_REPORTS[key].name for key in periods]

        def attempt(online):
            # A reset restarts SH-2 sequence numbers. Keep session IDs continuous.
            previous.clear()
            last_seen.clear()
            try:
                with Bno085Stream(
                    args.spi_device,
                    args.int_line,
                    args.rst_line,
                    args.wake_line,
                    periods_us=periods,
                    on_transfer=capture_transfer,
                    speed_hz=IMU_SPI_SPEED_HZ,
                ) as imu:
                    started_ns = time.monotonic_ns()
                    while not stop.wait(0.1):
                        if imu.failure is not None:
                            raise RuntimeError(
                                f"BNO085: {imu.failure}"
                            ) from imu.failure
                        now = time.monotonic_ns()
                        stale = [
                            name
                            for name in requested_names
                            if now - last_seen.get(name, started_ns) > 4e9
                        ]
                        if stale:
                            raise RuntimeError(
                                f"BNO085 reports missing or stale: {', '.join(stale)}"
                            )
                        if all(name in last_seen for name in requested_names):
                            online(max(last_seen[name] for name in requested_names))
            except (OSError, RuntimeError) as exc:
                if output_error is not None:
                    raise output_error from None
                raise SensorFailure(str(exc)) from exc
            finally:
                raw.flush()
                decoded.flush()

        recover_stream("imu", attempt, stop, ready, stats, event)


def save_calibration(args):
    intrinsics = load_intrinsics(args.intrinsics)
    MountCalibration.load(args.mount, intrinsics.digest)
    directory = args.output / "calibration"
    directory.mkdir()
    shutil.copyfile(args.intrinsics, directory / "camera_intrinsics.npz")
    shutil.copyfile(args.mount, directory / "camera_imu.npz")
    write_json(
        directory / "tof_geometry.json",
        {
            "optical_axes": "assumed parallel",
            "translation_camera_m": [TOF_RIGHT_OFFSET_M, 0, 0],
            "nominal_fov_deg": [TOF_FOV_DEG, TOF_FOV_DEG],
            "reverse_raw_rows_and_columns": True,
            "distance_model": "axial depth",
        },
    )
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.iterdir())
    }


def git_source():
    root = Path(__file__).resolve().parents[3]
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        changes = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return {"revision": revision, "working_tree_modified": bool(changes)}


def capture_session(args, periods, stop=None):
    manage_signals = stop is None
    if stop is None:
        stop = Event()
    workers = {
        "camera": record_camera,
        "imu": partial(record_imu, periods=periods),
    }
    if getattr(args, "record_tof", True):
        workers["tof"] = record_tof
    ready = {name: Event() for name in workers}
    stats = {name: {"count": 0} for name in workers}
    failures = {}
    started_ns = None
    lock = Lock()

    def request_stop(_signal, _frame):
        stop.set()

    signals = (signal.SIGINT, signal.SIGTERM)
    previous_handlers = (
        {sig: signal.signal(sig, request_stop) for sig in signals}
        if manage_signals
        else {}
    )
    print(f"Opening sensors. Session: {args.output}", flush=True)
    try:
        with (
            (args.output / "events.jsonl").open("w", encoding="utf-8") as events,
            ThreadPoolExecutor(max_workers=len(workers)) as pool,
        ):

            def event(stream, kind, **fields):
                with lock:
                    row = {
                        "timestamp_ns": time.monotonic_ns(),
                        "stream": stream,
                        "event": kind,
                        **fields,
                    }
                    events.write(json.dumps(row, separators=(",", ":")) + "\n")
                    events.flush()

            def check_worker(name, future):
                try:
                    future.result()
                except Exception as exc:
                    ready[name].clear()
                    failures[name] = str(exc)
                    event(name, "worker_failed", message=str(exc))
                    print(
                        f"{name}: {exc}. Other streams continue.",
                        file=sys.stderr,
                        flush=True,
                    )

            futures = {}
            try:
                for name, worker in workers.items():
                    futures[name] = pool.submit(
                        worker, args, stop, ready[name], stats[name], event
                    )
                deadline_ns = time.monotonic_ns() + STARTUP_GRACE_S * 1_000_000_000
                next_disk_check_ns = 0
                while not stop.wait(0.2):
                    for name, future in list(futures.items()):
                        if future.done():
                            check_worker(name, futures.pop(name))
                    now = time.monotonic_ns()
                    if now >= next_disk_check_ns:
                        if shutil.disk_usage(args.output).free < DISK_RESERVE:
                            failures["disk"] = "Less than 128 MiB free"
                            event("session", "storage_error", message=failures["disk"])
                            break
                        next_disk_check_ns = now + 1_000_000_000
                    waiting = [
                        name for name, flag in ready.items() if not flag.is_set()
                    ]
                    if started_ns is None and (not waiting or now >= deadline_ns):
                        started_ns = now
                        event("session", "recording", unavailable=waiting)
                        if waiting:
                            missing = ", ".join(waiting)
                            print(
                                f"Recording with streams unavailable: {missing}.",
                                flush=True,
                            )
                        else:
                            print(
                                "Recording. Press Ctrl+C to stop and flush.", flush=True
                            )
                    if (
                        started_ns is not None
                        and args.seconds is not None
                        and now - started_ns >= args.seconds * 1e9
                    ):
                        break
            finally:
                stop.set()
            for name, future in futures.items():
                check_worker(name, future)
            offline = [name for name, flag in ready.items() if not flag.is_set()]
            event("session", "stopped", unavailable=offline)
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    return stats, failures, started_ns, offline


def run(args, *, stop=None):
    args.output.mkdir(parents=True, exist_ok=False)
    periods = {key: spec.period_us for key, spec in MOTION_REPORTS.items()}
    metadata = {
        "schema_version": 1,
        "status": "recording",
        "session_start_ns": time.monotonic_ns(),
        "session_start_utc": datetime.now(UTC).isoformat(),
        "time_base": "host monotonic ns at read completion",
        "software": {"git": git_source(), "opencv": cv2.__version__},
        "camera": {
            "device": args.camera,
            "fps_requested": FPS,
            "codec": "native MJPEG",
        },
        "tof": {"device": args.tof_bus, "requested_hz": args.tof_hz},
        "imu": {
            "device": args.spi_device,
            "spi_speed_hz": IMU_SPI_SPEED_HZ,
            "requested_reports": {
                key: {
                    "name": MOTION_REPORTS[key].name,
                    "period_us": period,
                    "units": MOTION_REPORTS[key].units,
                }
                for key, period in periods.items()
            },
        },
        "calibration_sha256": save_calibration(args),
    }
    metadata_path = args.output / "metadata.json"
    write_json(metadata_path, metadata)
    stats, failures, started_ns, offline = capture_session(args, periods, stop=stop)

    for group in [*stats.values(), *stats["imu"].get("reports", {}).values()]:
        group["observed_hz"] = observed_rate(
            group["count"], group.get("first_ns", 0), group.get("last_ns", 0)
        )
    imu_reports = stats["imu"].get("reports", {})
    missing = [
        MOTION_REPORTS[key].name
        for key in periods
        if not imu_reports.get(MOTION_REPORTS[key].name, {}).get("count")
    ]
    if "disk" in failures:
        status = "error"
    elif started_ns is None:
        status = "incomplete"
    elif offline or failures or missing:
        status = "partial"
    else:
        status = "complete"
    metadata.update(
        status=status,
        recording_start_ns=started_ns,
        session_end_ns=time.monotonic_ns(),
        session_end_utc=datetime.now(UTC).isoformat(),
        stats=stats,
        missing_imu_reports=missing,
        unavailable_at_stop=offline,
        errors=failures,
    )
    write_json(metadata_path, metadata)
    print(
        f"Saved {stats['camera']['count']} RGB frames, "
        f"{stats.get('tof', {}).get('count', 0)} ToF grids, "
        f"and {stats['imu']['count']} IMU transfers to {args.output}",
        flush=True,
    )
    if missing:
        print(f"Requested IMU reports with no data: {', '.join(missing)}", flush=True)
    if offline:
        print(f"Streams unavailable at stop: {', '.join(offline)}", flush=True)
    if failures:
        raise RuntimeError(
            " / ".join(f"{name}: {error}" for name, error in failures.items())
        )


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("expected a positive duration in seconds")
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="new session directory"
    )
    parser.add_argument(
        "--seconds", type=positive_seconds, help="stop after this duration"
    )
    parser.add_argument("--camera", default="/dev/video0")
    parser.add_argument("--tof-bus", default="/dev/i2c-7")
    parser.add_argument("--tof-hz", type=int, choices=range(1, 16), default=10)
    parser.add_argument("--intrinsics", type=Path, default=INTRINSICS_PATH)
    parser.add_argument("--mount", type=Path, default=EXTRINSICS_PATH)
    add_imu_args(parser)
    if sys.platform != "linux":
        parser.error("Record requires Linux on the Cubie")
    try:
        run(parser.parse_args())
    except (KeyError, OSError, RuntimeError, ValueError, cv2.error) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
