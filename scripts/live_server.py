#!/usr/bin/env python3
"""Run SmartCane inference on the Cubie and serve frames over WebSocket."""

import sys
import time
from contextlib import ExitStack
from datetime import UTC, datetime

import cv2
import numpy as np
from calibration_common import IMAGE_SIZE
from camera_imu_geometry import load_intrinsics
from cane_live import process_frame
from cane_record import IMU_SPI_SPEED_HZ
from cubie_io import CameraFrames, imu_stream
from demo_config import DISPLAY_FAR_M, demo_args
from live_config import parse_live_args, settings_args
from live_preview import ToFPreview
from live_recording import record_live
from live_stream import StreamFrame, StreamServer, encode_frame
from speech_output import MAX_SPEECH_AGE_S, SpeechPolicy

from smartcane.sensors.bno085 import Bno085Stream
from smartcane.sensors.bno085_reports import MOTION_REPORTS
from smartcane.vision.bev import UNKNOWN, GroundGrid, MountCalibration
from smartcane.vision.segmentation_npu import NpuSegmenter
from smartcane.vision.waypoint import PLANNING_WIDTH_M, WaypointPlanner


def run(config):
    network, settings = config["network"], config["server"]
    tof_fusion = settings["tof_fusion"]
    inference = config["inference"]
    supported = {
        "camera",
        "model",
        "library",
        "intrinsics",
        "mount",
        "seconds",
        "policy",
        "threshold",
        "tof_bus",
        "spi_device",
        "int_line",
        "rst_line",
        "wake_line",
    }
    if unknown := inference.keys() - supported:
        raise ValueError(f"Unknown [inference] setting: {min(unknown)}")
    args = parse_live_args("NPU", settings_args(inference))
    started = datetime.now(UTC)
    session = started.strftime("%Y%m%dT%H%M%S.%fZ")
    intrinsics = load_intrinsics(args.intrinsics)
    mount = MountCalibration.load(args.mount, intrinsics.digest)
    grid = GroundGrid(
        intrinsics.matrix, intrinsics.distortion, IMAGE_SIZE, width_m=PLANNING_WIDTH_M
    )
    planner = WaypointPlanner(grid) if args.policy == "waypoint" else None
    display_grid = GroundGrid(
        intrinsics.matrix,
        intrinsics.distortion,
        IMAGE_SIZE,
        width_m=PLANNING_WIDTH_M,
        far_m=DISPLAY_FAR_M,
    )
    blank = np.full(display_grid.shape, UNKNOWN, dtype=np.uint8)
    record_tof = settings["record"] and settings["record_tof"]

    with ExitStack() as stack:
        segmenter = stack.enter_context(NpuSegmenter(args.model, args.library))
        recorder = None
        if settings["record"]:
            recorder = stack.enter_context(
                record_live(settings["output_dir"], session, args, record_tof)
            )
        try:
            with ExitStack() as capture:
                stream = imu_stream(args)
                on_jpeg = on_tof = None
                if recorder is not None:
                    on_jpeg = recorder.camera_frame
                    stream = Bno085Stream(
                        args.spi_device,
                        args.int_line,
                        args.rst_line,
                        args.wake_line,
                        periods_us={
                            key: spec.period_us for key, spec in MOTION_REPORTS.items()
                        },
                        on_transfer=recorder.imu_transfer,
                        speed_hz=IMU_SPI_SPEED_HZ,
                    )
                    if record_tof:
                        on_tof = recorder.tof_frame
                imu = capture.enter_context(stream)
                camera = capture.enter_context(
                    CameraFrames(args.camera, on_jpeg=on_jpeg)
                )
                tof = None
                if tof_fusion or record_tof:
                    tof = capture.enter_context(
                        ToFPreview(args.tof_bus, on_frame=on_tof)
                    )
                server = capture.enter_context(
                    StreamServer(network["bind"], network["port"])
                )
                print(
                    f"Listening on {network['bind']}:{network['port']}/live. "
                    f"Model {args.model.name}. Session {session}. "
                    f"ToF fusion: {tof_fusion}.",
                    flush=True,
                )
                start = next_preview = time.monotonic()
                preview_interval = 1 / settings["preview_fps"]
                frame_ns, frame_id = -1, 0
                speech_policy = SpeechPolicy()
                speech = None
                spoken_at = 0.0
                speech_id = 0
                while not args.seconds or time.monotonic() - start < args.seconds:
                    frame_ns, raw = camera.latest(after_ns=frame_ns)
                    extras = {} if time.monotonic() >= next_preview else None
                    row, image, labels, _ = process_frame(
                        frame_ns,
                        raw,
                        imu,
                        mount,
                        segmenter,
                        grid,
                        args.threshold,
                        tof=tof if tof_fusion else None,
                        extras=extras,
                        waypoint_planner=planner,
                        display_grid=display_grid,
                    )
                    now = time.monotonic()
                    words = speech_policy.update(row, now)
                    if words:
                        speech_id += 1
                        spoken_at = now
                        speech = {
                            "id": speech_id,
                            "text": words,
                            "decision": row["decision"],
                        }
                    elif speech is not None and (
                        speech["decision"] != row["decision"]
                        or now - spoken_at > MAX_SPEECH_AGE_S
                    ):
                        speech = None
                    if recorder is not None:
                        recorder.decision(frame_id, row)
                    if extras is not None:
                        metadata = {
                            "session_id": session,
                            "started_utc": started.isoformat(),
                            "frame_id": frame_id,
                            "frame_host_ns": frame_ns,
                            "preview_fps": settings["preview_fps"],
                            "decision": row["decision"],
                            "waypoint": extras.get("waypoint"),
                            "speech": dict(speech, age_s=now - spoken_at)
                            if speech
                            else None,
                        }
                        bev = extras.get("display_bev", blank)
                        server.publish(
                            encode_frame(
                                StreamFrame(metadata, image, labels, bev),
                                settings["jpeg_quality"],
                            )
                        )
                        next_preview = max(next_preview + preview_interval, now)
                    frame_id += 1
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    config = demo_args("server")
    if sys.platform != "linux":
        raise SystemExit("The server requires the Cubie Linux devices")
    try:
        run(config)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        raise SystemExit(str(exc)) from exc
