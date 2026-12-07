"""Shared segmentation, pose matching, and ground decisions."""

import time

import cv2
import numpy as np

from smartcane.calibration.common import IMAGE_SIZE
from smartcane.calibration.geometry import load_intrinsics
from smartcane.geometry import quaternion_rotation
from smartcane.preview import TOF_MAX_FRAME_GAP_NS, PreviewFrame
from smartcane.rendering import HORIZON_M, probability_colors
from smartcane.vision.bev import (
    GRID_CELL_M,
    GRID_NEAR_M,
    PROBABILITY_GRID_NEAR_M,
    UNKNOWN,
    GroundGrid,
    MountCalibration,
    lane_decision,
)
from smartcane.vision.probability_bev import ProbabilityBEV
from smartcane.vision.probability_waypoint import ProbabilityWaypointPlanner
from smartcane.vision.segmentation_common import COLORS, MODEL_SIZE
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
    STRAIGHT_PATH,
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


def waypoint_overlay(planner, plan):
    """The five candidate paths for the web preview: ground points in meters
    (x right, y forward from below the camera) and how far each one is clear."""
    paths = []
    for index, (points, score) in enumerate(
        zip(planner.centers, plan.paths, strict=True)
    ):
        count = planner.station_counts[index]
        paths.append(
            {
                "curvature": CURVATURES[index],
                "points": np.round(points[:count], 3).tolist(),
                "length_m": float(planner.stations_m[count - 1]),
                "start_m": score.start_m,
                "end_m": score.end_m,
                "clear_m": round(score.clear_m, 2),
                "limit": score.limit,
            }
        )
    return {
        "decision": plan.decision,
        "selected": plan.selected,
        "stop_reason": plan.stop_reason,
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
        "far_m": float(grid.y[0] + GRID_CELL_M / 2),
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
    display_grid=None,
    probability_bev=None,
    probability_planner=None,
    clock_ns=time.monotonic_ns,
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
    if waypoint_planner is not None or probability_planner is not None:
        row.update(
            waypoint_index=None, waypoint_clear_m=None, waypoint_straight_clear_m=None
        )
    if probability_planner is not None:
        row["waypoint_stop_reason"] = None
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
    need_probabilities = probability_bev is not None and (
        extras is not None or probability_planner is not None
    )
    if need_probabilities:
        resized, logits = segmenter.predict_logits(raw)
        labels = logits.argmax(axis=0).astype(np.uint8)
    else:
        resized, labels = segmenter.predict(raw)
    row["infer_ms"] = round((time.monotonic_ns() - started) / 1e6, 1)
    display_lookup = None
    if (
        lookup is not None
        and display_grid is not None
        and (extras is not None or need_probabilities)
    ):
        display_lookup = display_grid.lookup(pose, MODEL_SIZE)
        if extras is not None:
            extras["display_bev"] = display_lookup.sample(labels, UNKNOWN)
    evidence = None
    if need_probabilities:
        if display_lookup is None:
            evidence = probability_bev.reset()
        else:
            world_from_ground = (
                quaternion_rotation(orientation.quaternion)
                @ mount.camera_to_imu
                @ pose.rotation
            )
            evidence = probability_bev.update(
                frame_ns,
                resized,
                labels,
                logits,
                display_lookup,
                pose,
                world_from_ground[:2, :2],
            )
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
        if waypoint_planner is None and probability_planner is None:
            row["camera_decision"] = lane_decision(scores, threshold)
            row["decision"] = (
                fused_decision(scores, threshold, hazards)
                if tof is not None
                else row["camera_decision"]
            )
        elif waypoint_planner is not None:
            plan_lookup = lookup
            if waypoint_planner.grid is not grid:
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
            row["waypoint_straight_clear_m"] = round(
                plan.paths[STRAIGHT_PATH].clear_m, 2
            )
            if extras is not None:
                extras["waypoint"] = waypoint_overlay(waypoint_planner, plan)
            if plan.selected is not None:
                row["waypoint_clear_m"] = round(plan.paths[plan.selected].clear_m, 2)

    margin = None
    if probability_planner is not None:
        result = probability_planner.plan(evidence, frame_ns, hazards)
        plan = result.waypoint
        row.update(
            camera_decision=result.camera_decision,
            decision=plan.decision,
            waypoint_index=plan.selected,
            waypoint_straight_clear_m=round(plan.paths[STRAIGHT_PATH].clear_m, 2),
            waypoint_stop_reason=plan.stop_reason,
        )
        if plan.selected is not None:
            row["waypoint_clear_m"] = round(plan.paths[plan.selected].clear_m, 2)
        if extras is not None:
            extras["waypoint"] = waypoint_overlay(probability_planner, plan)
        margin = result.margin
    if evidence is not None and extras is not None:
        extras.update(
            bev_probabilities=evidence.preview(margin),
            bev_history_frames=evidence.history_frames,
        )
    row["frame_age_ms"] = round((clock_ns() - frame_ns) / 1e6, 1)
    return row, resized, labels, lookup


def draw_tof(panel, grid, points):
    """Mark ToF zone centers on the BEV panel, colored by floor/step/obstacle/drop."""
    height, width = panel.shape[:2]
    sx = width / (grid.x[-1] - grid.x[0] + GRID_CELL_M)
    sy = height / grid.shape[0] / GRID_CELL_M
    far = grid.y[0] + GRID_CELL_M / 2
    for (x, y, _), kind in zip(points, classify_points(points), strict=True):
        col = round((x - grid.x[0] + GRID_CELL_M / 2) * sx)
        row = round((far - y) * sy)
        if 0 <= col < width and 0 <= row < height:
            cv2.circle(panel, (col, row), 4, (0, 0, 0), -1)
            cv2.circle(panel, (col, row), 3, TOF_COLORS[kind], -1)
    return panel


def bev_panel(grid, lookup, resized, labels, real_image, *, probabilities=None):
    if probabilities is not None:
        colors = probability_colors(probabilities)
    elif lookup is None:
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
    far = grid.y[0] + GRID_CELL_M / 2
    for distance in np.arange(0.5, far + 1e-6, 0.5):
        row = round((far - distance) / GRID_CELL_M * height / grid.shape[0])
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


class Navigation:
    def __init__(self, stack, settings, intrinsics_path, mount_path):
        intrinsics = load_intrinsics(intrinsics_path)
        self.mount = MountCalibration.load(mount_path, intrinsics.digest)
        self.threshold = settings["threshold"]
        probability = settings.get("bev_mode") == "probability"
        self.grid = GroundGrid(
            intrinsics.matrix,
            intrinsics.distortion,
            IMAGE_SIZE,
            width_m=PLANNING_WIDTH_M,
        )
        self.display_grid = GroundGrid(
            intrinsics.matrix,
            intrinsics.distortion,
            IMAGE_SIZE,
            width_m=PLANNING_WIDTH_M,
            far_m=HORIZON_M,
            near_m=PROBABILITY_GRID_NEAR_M if probability else GRID_NEAR_M,
        )
        self.blank = np.full(self.display_grid.shape, UNKNOWN, dtype=np.uint8)
        self.probability_bev = (
            ProbabilityBEV(self.display_grid, settings["bev_history_s"])
            if probability
            else None
        )
        waypoint = settings["policy"] == "waypoint"
        self.planner = (
            WaypointPlanner(self.grid) if waypoint and not probability else None
        )
        self.probability_planner = (
            ProbabilityWaypointPlanner(self.display_grid)
            if waypoint and probability
            else None
        )
        if settings["backend"] == "cpu":
            from smartcane.vision.segmentation_cpu import CpuSegmenter

            self.model = CpuSegmenter(settings["cpu_model"], settings["cpu_threads"])
        else:
            from smartcane.vision.segmentation_npu import NpuSegmenter

            self.model = stack.enter_context(
                NpuSegmenter(
                    settings["npu_model"],
                    settings["npu_library"],
                    require_logits=probability,
                )
            )

    def process(self, stamp, image, imu, tof, *, preview, recorded=False):
        extras = {} if preview else None
        row, image, labels, lookup = process_frame(
            stamp,
            image,
            imu,
            self.mount,
            self.model,
            self.grid,
            self.threshold,
            tof=tof,
            extras=extras,
            waypoint_planner=self.planner,
            display_grid=self.display_grid,
            probability_bev=self.probability_bev,
            probability_planner=self.probability_planner,
            clock_ns=(lambda: stamp) if recorded else time.monotonic_ns,
        )
        return row, image, labels, lookup, extras


def preview_frame(nav, result, metadata):
    row, image, labels, _, extras = result
    meta = dict(metadata, decision=row["decision"], waypoint=extras.get("waypoint"))
    if "bev_history_frames" in extras:
        meta["bev_history_frames"] = extras["bev_history_frames"]
    return PreviewFrame(
        meta,
        image,
        labels,
        extras.get("display_bev", nav.blank),
        extras.get("bev_probabilities"),
    )
