#!/usr/bin/env python3
"""Record a local ToF session or render it as a side-by-side GIF."""

import argparse
import math
import os
import time
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from preview_tof_ground import CAMERA_PANEL_SIZE, grid_background, render_ground_frame

from smartcane.calibration.geometry import (
    EXTRINSICS_PATH,
    INTRINSICS_PATH,
    load_intrinsics,
)
from smartcane.preview import ToFPreview
from smartcane.sensors.capture import CameraFrames, add_imu_args, imu_stream
from smartcane.sensors.vl53l8cx import ToFFrame
from smartcane.vision.bev import MountCalibration


def sync_directory(path):
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def save_record(path, **fields):
    """Write a complete sample before making it visible to the renderer."""
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez(stream, **fields)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def read_sample(camera, tof, imu, last_tof_ns):
    camera_ns, image = camera.latest()
    _, error = tof.snapshot()
    if error is not None:
        raise RuntimeError(f"ToF unavailable: {error}")
    frame = tof.frame_at(camera_ns)
    if frame is None or frame.timestamp_ns <= last_tof_ns:
        return None
    try:
        orientation = imu.orientation_at(frame.timestamp_ns)
    except ValueError:
        return None
    return camera_ns, image, frame, orientation


def record(args):
    intrinsics = load_intrinsics(args.intrinsics)
    mount = MountCalibration.load(args.mount, intrinsics.digest)
    args.session.mkdir(parents=True, exist_ok=False)
    sync_directory(args.session.parent)
    save_record(
        args.session / "session.npz",
        fps=args.fps,
        rotation=mount.camera_to_imu,
        tip_vector=mount.tip_to_camera_imu_m,
    )

    interval = 1 / args.fps
    count, last_tof_ns = 0, -1
    end = None
    print(f"Waiting for paired samples. Recording to {args.session}", flush=True)
    try:
        with (
            CameraFrames(args.camera) as camera,
            imu_stream(args) as imu,
            ToFPreview(args.tof_bus) as tof,
        ):
            startup_deadline = time.monotonic() + 10
            while end is None or time.monotonic() < end:
                started = time.monotonic()
                sample = read_sample(camera, tof, imu, last_tof_ns)
                if sample is not None:
                    if end is None:
                        end = started + args.seconds
                        print(f"Recording for {args.seconds:g} seconds.", flush=True)
                    camera_ns, image, frame, orientation = sample
                    ok, jpeg = cv2.imencode(
                        ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85]
                    )
                    if not ok:
                        raise RuntimeError("Could not encode camera frame")
                    save_record(
                        args.session / f"frame_{count:06d}.npz",
                        camera_ns=camera_ns,
                        jpeg=jpeg,
                        distance_mm=frame.distance_mm,
                        target_status=frame.target_status,
                        target_count=frame.target_count,
                        tof_ns=frame.timestamp_ns,
                        streamcount=frame.streamcount,
                        quaternion=orientation.quaternion,
                        imu_gap_ns=orientation.gap_ns,
                    )
                    last_tof_ns = frame.timestamp_ns
                    count += 1
                elif end is None and started >= startup_deadline:
                    raise RuntimeError("No camera, ToF and IMU samples could be paired")
                wait = interval if end is not None else 0.1
                time.sleep(max(0, wait - (time.monotonic() - started)))
    except KeyboardInterrupt:
        pass
    finally:
        print(f"Saved {count} frame pairs to {args.session}", flush=True)


def render(args):
    paths = sorted(args.session.glob("frame_*.npz"))
    if not paths:
        raise ValueError(f"No completed frame pairs in {args.session}")
    with np.load(args.session / "session.npz", allow_pickle=False) as session:
        mount = MountCalibration(session["rotation"], session["tip_vector"])
        nominal_ms = round(1000 / session["fps"].item())

    background = grid_background()
    frames, timestamps = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as sample:
            raw = cv2.imdecode(sample["jpeg"], cv2.IMREAD_COLOR)
            if raw is None:
                raise ValueError(f"Invalid camera JPEG in {path}")
            frame = ToFFrame(
                sample["distance_mm"],
                sample["target_status"],
                sample["target_count"],
                sample["tof_ns"].item(),
                sample["streamcount"].item(),
            )
            quaternion = sample["quaternion"]
            timestamps.append(sample["camera_ns"].item())
        grid = background.copy()
        try:
            render_ground_frame(
                frame, quaternion, mount, args.ground_band_cm / 100, grid
            )
        except ValueError as exc:
            cv2.putText(
                grid,
                str(exc),
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (207, 203, 199),
                1,
                cv2.LINE_AA,
            )
        camera = cv2.resize(raw, CAMERA_PANEL_SIZE, interpolation=cv2.INTER_AREA)
        frames.append(np.hstack((camera, grid)))

    animation = cv2.Animation()
    animation.frames = frames
    animation.durations = [
        max(10, round((later - earlier) / 1e6))
        for earlier, later in pairwise(timestamps)
    ] + [max(10, nominal_ms)]
    animation.loop_count = 0
    output = args.output or args.session / "preview.gif"
    if output.suffix.lower() != ".gif":
        raise ValueError("Use a .gif output filename")
    with NamedTemporaryFile(dir=output.parent, suffix=".gif", delete=False) as stream:
        pending = Path(stream.name)
    try:
        if not cv2.imwriteanimation(str(pending), animation):
            raise RuntimeError("OpenCV could not encode the GIF")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Rendered {len(frames)} frame pairs to {output}")


def positive_number(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("record", help="capture camera, ToF and IMU data")
    capture.add_argument("session", type=Path, help="new session directory")
    capture.add_argument("--camera", default="/dev/video0")
    capture.add_argument("--tof-bus", default="/dev/i2c-7")
    capture.add_argument("--seconds", type=positive_number, default=20.0)
    capture.add_argument("--fps", type=positive_number, default=3.0)
    capture.add_argument("--intrinsics", type=Path, default=INTRINSICS_PATH)
    capture.add_argument("--mount", type=Path, default=EXTRINSICS_PATH)
    add_imu_args(capture)
    offline = commands.add_parser("render", help="render a recorded session as a GIF")
    offline.add_argument("session", type=Path)
    offline.add_argument("--output", type=Path)
    offline.add_argument("--ground-band-cm", type=positive_number, default=5.0)
    args = parser.parse_args()
    try:
        if args.command == "record":
            record(args)
        else:
            render(args)
    except (KeyError, OSError, RuntimeError, ValueError, cv2.error) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
