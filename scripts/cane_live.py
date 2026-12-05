"""Run frame-aligned semantic segmentation and BEV on the Cubie."""

import argparse
import csv
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from calibration_common import IMAGE_SIZE
from calibration_web import preview_server
from camera_imu_geometry import EXTRINSICS_PATH, INTRINSICS_PATH, load_intrinsics
from cubie_io import DEVICE, CameraFrames, add_imu_args, imu_stream
from live_preview import TOF_MAX_FRAME_GAP_NS, LivePreview, ToFPreview
from serial_output import SerialOutput, decision_line
from speech_output import SpeechOutput, SpeechPolicy

from smartcane.vision.bev import (
    GRID_CELL_M,
    GRID_FAR_M,
    UNKNOWN,
    GroundGrid,
    MountCalibration,
    lane_decision,
)
from smartcane.vision.segmentation_common import COLORS, MODEL_SIZE, overlay
from smartcane.vision.segmentation_cpu import CpuSegmenter
from smartcane.vision.segmentation_npu import NpuSegmenter
from smartcane.vision.tof_hazards import (
    LANES,
    classify_points,
    fused_decision,
    hazards_near,
)
from smartcane.vision.tof_projection import tof_ground_points
from smartcane.vision.waypoint import (
    CURVATURES,
    MIN_CLEAR_M,
    PLANNING_WIDTH_M,
    WaypointPlanner,
)

# BGR colors for ToF points on the BEV panel.
TOF_COLORS = {
    "floor": (170, 170, 170),
    "unsure": (90, 90, 90),
    "step": (0, 165, 255),
    "obstacle": (0, 0, 255),
    "drop": (255, 120, 0),
}

MODEL_PATH = Path(__file__).resolve().parents[1] / "models/cane_ppliteseg_640x352.onnx"


def waypoint_overlay(planner, plan):
    """The five candidate paths for the web preview: ground points in meters
    (x right, y forward from below the camera) and how far each one is clear."""
    paths = []
    for index, (points, score) in enumerate(
        zip(planner.centers, plan.paths, strict=True)
    ):
        paths.append(
            {
                "curvature": CURVATURES[index],
                "points": np.round(points, 3).tolist(),
                "start_m": score.start_m,
                "end_m": score.end_m,
                "clear_m": round(score.clear_m, 2),
                "limit": score.limit,
            }
        )
    return {
        "decision": plan.decision,
        "selected": plan.selected,
        "min_clear_m": MIN_CLEAR_M,
        "paths": paths,
    }


def bev_frame(grid, segmentation_width, bev_width):
    """Where the ground view is in the stitched preview and what it covers."""
    total = segmentation_width + bev_width
    return {
        "left": segmentation_width / total,
        "width": bev_width / total,
        "x_min_m": float(grid.x[0] - GRID_CELL_M / 2),
        "x_max_m": float(grid.x[-1] + GRID_CELL_M / 2),
        "near_m": float(grid.y[-1] - GRID_CELL_M / 2),
        "far_m": GRID_FAR_M,
    }


def process_frame(
    frame_ns,
    raw,
    imu,
    mount,
    segmenter,
    grid,
    threshold,
    tof=None,
    extras=None,
    *,
    waypoint_planner=None,
):
    """Segment a frame, match its IMU pose and decide on a direction."""
    row = {
        "frame_host_ns": frame_ns,
        "imu_nearest_ms": None,
        "imu_gap_ms": None,
        "pitch_deg": None,
        "roll_deg": None,
        "height_m": None,
        "visible_fraction": 0.0,
        "left": None,
        "center": None,
        "right": None,
        "camera_decision": "unknown",
        "decision": "unknown",
        "pose_status": "matched",
        "tof_frames": None,
        "tof_left": None,
        "tof_center": None,
        "tof_right": None,
    }
    if waypoint_planner is not None:
        row.update(waypoint_index=None, waypoint_clear_m=None)
    lookup = None
    try:
        orientation = imu.orientation_at(frame_ns)
        row["imu_nearest_ms"] = round(orientation.nearest_ns / 1e6, 2)
        row["imu_gap_ms"] = round(orientation.gap_ns / 1e6, 2)
        pose = mount.ground_pose(orientation.quaternion)
        row.update(
            pitch_deg=round(pose.pitch_deg, 2),
            roll_deg=round(pose.roll_deg, 2),
            height_m=round(pose.height_m, 3),
        )
        if pose.pitch_deg <= 0:
            raise ValueError("Camera is level or angled upward")
        lookup = grid.lookup(pose, MODEL_SIZE)
        row["visible_fraction"] = round(len(lookup.cells) / grid.points.shape[0], 3)
    except ValueError as exc:
        row["pose_status"] = str(exc)

    started = time.monotonic_ns()
    resized, labels = segmenter.predict(raw)
    row["infer_ms"] = round((time.monotonic_ns() - started) / 1e6, 1)
    hazards = None
    if tof is not None:
        frames = tof.recent_frames()
        hazards, row["tof_frames"] = hazards_near(frames, frame_ns, imu, mount)
        if hazards is not None:
            for (name, _, _), hazard in zip(LANES, hazards, strict=True):
                row[f"tof_{name}"] = hazard.label()
        if extras is not None and lookup is not None and frames:
            nearest = min(frames, key=lambda f: abs(f.timestamp_ns - frame_ns))
            if abs(nearest.timestamp_ns - frame_ns) <= TOF_MAX_FRAME_GAP_NS:
                try:
                    tof_orientation = imu.orientation_at(nearest.timestamp_ns)
                    tof_pose = mount.ground_pose(tof_orientation.quaternion)
                except ValueError:
                    pass
                else:
                    points, tentative = tof_ground_points(nearest, tof_pose)
                    extras["tof_points"] = points[~tentative]
    if lookup is not None:
        scores = grid.lane_scores(lookup.sample(labels, UNKNOWN))
        row["left"], row["center"], row["right"] = [
            round(score, 3) if score is not None else None for score in scores
        ]
        if waypoint_planner is None:
            row["camera_decision"] = lane_decision(scores, threshold)
            row["decision"] = (
                fused_decision(scores, threshold, hazards)
                if tof is not None
                else row["camera_decision"]
            )
        else:
            plan_lookup = waypoint_planner.grid.lookup(pose, MODEL_SIZE)
            plan_labels = plan_lookup.sample(labels, UNKNOWN)
            camera_plan = waypoint_planner.plan(plan_labels)
            plan = (
                waypoint_planner.plan(plan_labels, hazards)
                if hazards is not None and any(h.kind is not None for h in hazards)
                else camera_plan
            )
            row["camera_decision"] = camera_plan.decision
            row["decision"] = plan.decision
            row["waypoint_index"] = plan.selected
            if extras is not None:
                extras["waypoint"] = waypoint_overlay(waypoint_planner, plan)
            if plan.selected is not None:
                row["waypoint_clear_m"] = round(plan.paths[plan.selected].clear_m, 2)
    row["frame_age_ms"] = round((time.monotonic_ns() - frame_ns) / 1e6, 1)
    return row, resized, labels, lookup


def draw_tof(panel, grid, points):
    """Mark ToF zone centers on the BEV panel, colored by floor/step/obstacle/drop."""
    height, width = panel.shape[:2]
    sx = width / (grid.x[-1] - grid.x[0] + GRID_CELL_M)
    sy = height / grid.shape[0] / GRID_CELL_M
    for (x, y, _), kind in zip(points, classify_points(points), strict=True):
        col = round((x - grid.x[0] + GRID_CELL_M / 2) * sx)
        row = round((GRID_FAR_M - y) * sy)
        if 0 <= col < width and 0 <= row < height:
            cv2.circle(panel, (col, row), 4, (0, 0, 0), -1)
            cv2.circle(panel, (col, row), 3, TOF_COLORS[kind], -1)
    return panel


def bev_panel(grid, lookup, resized, labels, real_image):
    if lookup is None:
        colors = np.full((*grid.shape, 3), 50, dtype=np.uint8)
    elif real_image:
        colors = lookup.sample(resized, 50)
    else:
        projected = lookup.sample(labels, UNKNOWN)
        colors = np.full((*grid.shape, 3), 50, dtype=np.uint8)
        known = projected != UNKNOWN
        colors[known] = COLORS[projected[known]]
    panel = cv2.resize(colors, (320, MODEL_SIZE[1]), interpolation=cv2.INTER_NEAREST)
    height, width = panel.shape[:2]
    for distance in (0.5, 1.0, 1.5, 2.0, 2.5):
        row = round((GRID_FAR_M - distance) / GRID_CELL_M * height / grid.shape[0])
        cv2.line(panel, (0, row), (width - 1, row), (220, 220, 220), 1)
        cv2.putText(
            panel,
            f"{distance:g} m",
            (4, max(14, row - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )
    cv2.line(panel, (width // 2, 0), (width // 2, height - 1), (0, 255, 255), 1)
    return panel


def print_frame(number, row):
    line = (
        f"{number:05d} | infer {row['infer_ms']:.0f} ms | "
        f"age {row['frame_age_ms']:.0f} ms"
    )
    if row["pose_status"] != "matched":
        print(f"{line} | BEV unknown: {row['pose_status']}", flush=True)
        return
    scores = " / ".join(
        f"{row[key]:.2f}" if row[key] is not None else "-"
        for key in ("left", "center", "right")
    )
    tof = ""
    if row.get("tof_frames") is not None:
        tof = (
            " | ToF none"
            if row["tof_center"] is None
            else " | ToF "
            + " / ".join(row[f"tof_{name}"] for name, _, _ in LANES)
            + f" ({row['tof_frames']} fr)"
        )
    print(
        f"{line} | IMU {row['imu_nearest_ms']:.1f} ms | "
        f"pitch {row['pitch_deg']:+.1f} deg roll {row['roll_deg']:+.1f} deg "
        f"h {row['height_m']:.2f} m | L/C/R {scores}{tof} | {row['decision']}",
        flush=True,
    )


def main(backend):
    parser = argparse.ArgumentParser(
        description=f"Run {backend} segmentation and frame-aligned BEV on the Cubie."
    )
    parser.add_argument(
        "--camera", default=str(DEVICE), help="camera index or Linux device path"
    )
    if backend == "CPU":
        parser.add_argument("--model", type=Path, default=MODEL_PATH)
        parser.add_argument(
            "--threads", type=int, default=4, help="ONNX Runtime CPU threads"
        )
    else:
        parser.add_argument("--model", type=Path, required=True, help="A733 .nb model")
        parser.add_argument(
            "--library", type=Path, required=True, help="SmartCane VIPLite library"
        )
    parser.add_argument("--intrinsics", type=Path, default=INTRINSICS_PATH)
    parser.add_argument("--mount", type=Path, default=EXTRINSICS_PATH)
    parser.add_argument("--seconds", type=float, default=0, help="0 runs until Ctrl+C")
    parser.add_argument(
        "--policy",
        choices=("lanes", "waypoint"),
        default="lanes",
        help="choose between lane scores and five candidate paths (default: lanes)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="walkable fraction required for the lanes policy",
    )
    parser.add_argument(
        "--view", type=int, metavar="PORT", help="serve a browser preview"
    )
    parser.add_argument(
        "--host", default="0.0.0.0", help="IPv4 address for the browser preview"
    )
    parser.add_argument(
        "--bev-image",
        action="store_true",
        help="display projected RGB for checking floor marks",
    )
    parser.add_argument(
        "--tof",
        action="store_true",
        help="read the ToF and use confirmed hazards in the decision and preview",
    )
    parser.add_argument("--tof-bus", default="/dev/i2c-7", help="ToF I2C device")
    parser.add_argument("--log", type=Path, help="write metrics to this new CSV file")
    parser.add_argument(
        "--serial",
        metavar="DEVICE",
        help="also send each decision as a text line to this serial port",
    )
    parser.add_argument("--baud", type=int, default=115200, help="serial baud rate")
    parser.add_argument(
        "--speak",
        action="store_true",
        help="speak decision changes on the default audio output (espeak-ng)",
    )
    add_imu_args(parser)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Live BEV requires the Cubie Linux SPI IMU")
    if backend == "CPU" and args.threads < 1:
        parser.error("--threads must be positive")
    if not math.isfinite(args.seconds) or args.seconds < 0:
        parser.error("--seconds must be nonnegative")
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be greater than 0 and at most 1")
    if args.view is not None and not 0 <= args.view <= 65535:
        parser.error("--view must be a port between 0 and 65535")
    try:
        intrinsics = load_intrinsics(args.intrinsics)
        mount = MountCalibration.load(args.mount, intrinsics.digest)
        grid = GroundGrid(intrinsics.matrix, intrinsics.distortion, IMAGE_SIZE)
        waypoint_planner = None
        if args.policy == "waypoint":
            planning_grid = GroundGrid(
                intrinsics.matrix,
                intrinsics.distortion,
                IMAGE_SIZE,
                width_m=PLANNING_WIDTH_M,
            )
            waypoint_planner = WaypointPlanner(planning_grid)
        with ExitStack() as stack:
            if backend == "CPU":
                segmenter = CpuSegmenter(args.model, args.threads)
            else:
                segmenter = stack.enter_context(NpuSegmenter(args.model, args.library))
            imu = stack.enter_context(imu_stream(args))
            camera = stack.enter_context(CameraFrames(args.camera))
            stream = (
                stack.enter_context(args.log.open("x", encoding="utf-8", newline=""))
                if args.log
                else None
            )
            writer = None
            viewer = None
            tof = stack.enter_context(ToFPreview(args.tof_bus)) if args.tof else None
            serial = (
                stack.enter_context(SerialOutput(args.serial, args.baud))
                if args.serial
                else None
            )
            speech = stack.enter_context(SpeechOutput()) if args.speak else None
            speech_policy = SpeechPolicy()
            if args.view is not None:
                viewer = LivePreview(tof, bev_frame(grid, MODEL_SIZE[0], 320))
                page = Path(__file__).with_name("live_bev.html").read_bytes()
                stack.enter_context(
                    preview_server(
                        viewer, args.host, args.view, page, 1.0, allow_save=False
                    )
                )
            print(
                f"{backend} segmentation ready ({args.policy} policy). "
                "BEV assumes the cane tip is on the floor.",
                flush=True,
            )
            start, frame_ns, count = time.monotonic(), -1, 0
            while not args.seconds or time.monotonic() - start < args.seconds:
                frame_ns, raw = camera.latest(after_ns=frame_ns)
                extras = {} if viewer is not None else None
                row, resized, labels, lookup = process_frame(
                    frame_ns,
                    raw,
                    imu,
                    mount,
                    segmenter,
                    grid,
                    args.threshold,
                    tof=tof,
                    extras=extras,
                    waypoint_planner=waypoint_planner,
                )
                if stream is not None:
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                if viewer is not None:
                    bev = bev_panel(grid, lookup, resized, labels, args.bev_image)
                    if "tof_points" in extras:
                        bev = draw_tof(bev, grid, extras["tof_points"])
                    viewer.publish(
                        count,
                        np.hstack((overlay(resized, labels), bev)),
                        row,
                        extras.get("waypoint"),
                    )
                print_frame(count, row)
                if serial is not None:
                    serial.send(decision_line(count, row))
                # One phrase decision feeds both the earbuds (--speak) and the page,
                # which can say it on the viewing computer.
                if speech is not None or viewer is not None:
                    words = speech_policy.update(row, time.monotonic())
                    if words and speech is not None:
                        speech.say(words, interrupt=row["decision"] == "stop")
                    if words and viewer is not None:
                        viewer.announce(words)
                count += 1
    except KeyboardInterrupt:
        pass
    except (KeyError, OSError, RuntimeError, ValueError, cv2.error) as exc:
        raise SystemExit(str(exc)) from exc
