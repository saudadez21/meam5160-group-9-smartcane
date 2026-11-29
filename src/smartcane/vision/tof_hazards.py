"""Find obstacles, steps and drop-offs in VL53L8CX zones and veto walking lanes.

The camera picks the walkable lane; the ToF can veto it. Each reliable ToF zone is put
in ground coordinates (x right, y forward, z height above the floor) with the IMU pose
at the ToF frame's own timestamp, then classified with the PDR thresholds:

    floor      |z| < 0.05 + 0.04 y            (tolerance grows with distance)
    drop-off   z < -(0.10 + 0.04 y)           (most dangerous)
    step       0.10 <= z < 0.30, above floor  (curb, stair up)
    obstacle   z >= 0.30

A lane has a hazard when at least MIN_ZONES zones of one kind fall inside it within
HAZARD_RANGE_M ahead. Across the ToF frames around one camera frame, a hazard counts
only if at least MIN_FRAMES frames report it (one noisy frame does not stop the user).
"""

from dataclasses import dataclass

import numpy as np

from smartcane.vision.tof_projection import tof_ground_points

LANES = (("left", -0.75, -0.25), ("center", -0.25, 0.25), ("right", 0.25, 0.75))
HAZARD_NEAR_M = 0.2
HAZARD_RANGE_M = 1.5
MIN_ZONES = 2
MIN_FRAMES = 2
FRAME_WINDOW_NS = 300_000_000
# Worst first: a drop-off outranks an obstacle, which outranks a step.
SEVERITY = {"drop": 3, "obstacle": 2, "step": 1}


@dataclass(frozen=True)
class LaneHazard:
    kind: str | None = None
    distance_m: float | None = None
    zones: int = 0

    def label(self):
        if self.kind is None:
            return "clear"
        return f"{self.kind} {self.distance_m:.2f} m"


def classify_points(points):
    """Return 'floor', 'drop', 'step', 'obstacle' or 'unsure' for each ground point."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    y, z = points[:, 1], points[:, 2]
    floor_tol = 0.05 + 0.04 * np.maximum(y, 0)
    kinds = np.full(len(points), "unsure", dtype=object)
    kinds[np.abs(z) < floor_tol] = "floor"
    kinds[z < -(0.10 + 0.04 * np.maximum(y, 0))] = "drop"
    kinds[(z >= np.maximum(0.10, floor_tol)) & (z < 0.30)] = "step"
    kinds[z >= 0.30] = "obstacle"
    return kinds


def lane_hazards(points, reliable=None):
    """Worst hazard per lane from one ToF frame's ground points."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if reliable is None:
        reliable = np.ones(len(points), dtype=bool)
    kinds = classify_points(points)
    ahead = (points[:, 1] >= HAZARD_NEAR_M) & (points[:, 1] <= HAZARD_RANGE_M)
    result = []
    for _, left, right in LANES:
        inside = reliable & ahead & (points[:, 0] >= left) & (points[:, 0] < right)
        worst = LaneHazard()
        for kind in sorted(SEVERITY, key=SEVERITY.get, reverse=True):
            hit = inside & (kinds == kind)
            if hit.sum() >= MIN_ZONES:
                worst = LaneHazard(kind, float(points[hit, 1].min()), int(hit.sum()))
                break
        result.append(worst)
    return result


def frame_hazards(frame, pose):
    """Lane hazards for one ToF frame seen from the given ground pose."""
    points, tentative = tof_ground_points(frame, pose)
    return lane_hazards(points, ~np.asarray(tentative, dtype=bool))


def confirm(per_frame):
    """Keep a lane hazard only if MIN_FRAMES frames (or the only frame) agree on it."""
    if not per_frame:
        return None
    need = min(MIN_FRAMES, len(per_frame))
    confirmed = []
    for lane in range(len(LANES)):
        seen = [frame[lane] for frame in per_frame if frame[lane].kind is not None]
        best = LaneHazard()
        for kind in sorted(SEVERITY, key=SEVERITY.get, reverse=True):
            same = [h for h in seen if h.kind == kind]
            if len(same) >= need:
                best = LaneHazard(
                    kind, min(h.distance_m for h in same), max(h.zones for h in same)
                )
                break
        confirmed.append(best)
    return confirmed


def hazards_near(tof_frames, frame_ns, imu, mount):
    """Confirmed lane hazards from the ToF frames within FRAME_WINDOW_NS of a camera
    frame, each projected with the IMU pose at its own time. None if no usable frame."""
    per_frame = []
    for frame in tof_frames:
        if abs(frame.timestamp_ns - frame_ns) > FRAME_WINDOW_NS:
            continue
        try:
            pose = mount.ground_pose(imu.orientation_at(frame.timestamp_ns).quaternion)
        except ValueError:
            continue
        per_frame.append(frame_hazards(frame, pose))
    return confirm(per_frame), len(per_frame)


def fused_decision(scores, threshold, hazards):
    """Camera picks the lane, ToF can veto it.

    hazards=None means no ToF data: the camera decides alone."""
    left, center, right = scores
    if left is None or center is None or right is None:
        return "unknown"
    if hazards is not None and hazards[1].kind == "drop":
        return "stop"  # never step toward a drop-off
    blocked = [h is not None and h.kind is not None for h in (hazards or [None] * 3)]
    walk = [s >= threshold and not b for s, b in zip(scores, blocked, strict=True)]
    if walk[1]:
        return "go straight"
    if walk[0] or walk[2]:
        if walk[0] and walk[2]:
            return "go left" if left >= right else "go right"
        return "go left" if walk[0] else "go right"
    return "stop"
