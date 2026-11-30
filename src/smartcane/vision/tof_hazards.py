"""Find obstacles, steps and drop-offs in VL53L8CX zones and veto walking lanes.

The camera picks the walkable lane; the ToF can veto it. Each reliable ToF zone is put
in ground coordinates (x right, y forward, z height above the floor) with the IMU pose
at the ToF frame's own timestamp, then classified with the PDR thresholds:

    floor      |z| < 0.05 + 0.04 y            (tolerance grows with distance)
    drop-off   z < -(0.10 + 0.04 y)           (most dangerous)
    step       0.10 <= z < 0.30, above floor  (curb, stair up)
    obstacle   z >= 0.30

A lane gets evidence from at least MIN_ZONES reliable zones of the same kind
within HAZARD_RANGE_M. A floor or hazard observation is confirmed after at
least MIN_FRAMES frames report it. Lanes without confirmed evidence are unknown.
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
    floor_observed: bool = False

    def label(self):
        if self.kind is None:
            return "floor" if self.floor_observed else "unknown"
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
    """Find floor or the strongest hazard in each lane for one ToF frame."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if reliable is None:
        reliable = np.ones(len(points), dtype=bool)
    kinds = classify_points(points)
    ahead = (points[:, 1] >= HAZARD_NEAR_M) & (points[:, 1] <= HAZARD_RANGE_M)
    result = []
    for _, left, right in LANES:
        inside = reliable & ahead & (points[:, 0] >= left) & (points[:, 0] < right)
        worst = LaneHazard(
            floor_observed=np.count_nonzero(inside & (kinds == "floor")) >= MIN_ZONES
        )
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
    """Confirm evidence only when MIN_FRAMES frames agree."""
    if not per_frame:
        return None
    confirmed = []
    for lane in range(len(LANES)):
        seen = [frame[lane] for frame in per_frame]
        best = LaneHazard(
            floor_observed=sum(sample.floor_observed for sample in seen) >= MIN_FRAMES
        )
        for kind in sorted(SEVERITY, key=SEVERITY.get, reverse=True):
            same = [h for h in seen if h.kind == kind]
            if len(same) >= MIN_FRAMES:
                best = LaneHazard(
                    kind, min(h.distance_m for h in same), max(h.zones for h in same)
                )
                break
        confirmed.append(best)
    return confirmed


def hazards_near(tof_frames, frame_ns, imu, mount):
    """Confirm nearby ToF evidence using each frame's IMU pose.

    If no frame matches the camera time, return no lane evidence and a count of zero.
    """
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

    Without confirmed ToF hazards, use the camera decision."""
    if hazards is not None and hazards[1].kind == "drop":
        return "stop"
    left, center, right = scores
    if left is None or center is None or right is None:
        return "unknown"
    blocked = [h is not None and h.kind is not None for h in (hazards or [None] * 3)]
    walk = [s >= threshold and not b for s, b in zip(scores, blocked, strict=True)]
    if walk[1]:
        return "go straight"
    if walk[0] or walk[2]:
        if walk[0] and walk[2]:
            return "go left" if left >= right else "go right"
        return "go left" if walk[0] else "go right"
    return "stop"
