"""Match recorded ToF zones to nearby camera labels."""

import json
from bisect import bisect_left
from dataclasses import dataclass
from operator import attrgetter

import cv2
import numpy as np
from camera_imu_geometry import load_intrinsics

from smartcane.geometry import quaternion_rotation
from smartcane.sensors.bno085 import interpolate_orientation
from smartcane.vision.bev import MountCalibration
from smartcane.vision.segmentation_common import MODEL_SIZE
from smartcane.vision.tof_projection import (
    TOF_FOV_DEG,
    TOF_RIGHT_OFFSET_M,
    tof_camera_points,
)

MAX_MATCH_NS = 60_000_000
MAX_OFFLINE_IMU_GAP_NS = 120_000_000
MASK_OFFSETS = np.array([(x, y) for x in (-5, 0, 5) for y in (-5, 0, 5)])


def calibration(session):
    calibration_dir = session / "calibration"
    intrinsics = load_intrinsics(calibration_dir / "camera_intrinsics.npz")
    mount = MountCalibration.load(calibration_dir / "camera_imu.npz", intrinsics.digest)
    return intrinsics, mount


def check_tof_geometry(session):
    path = session / "calibration/tof_geometry.json"
    if not path.exists():
        return
    expected = {
        "optical_axes": "assumed parallel",
        "translation_camera_m": [TOF_RIGHT_OFFSET_M, 0, 0],
        "nominal_fov_deg": [TOF_FOV_DEG, TOF_FOV_DEG],
        "reverse_raw_rows_and_columns": True,
        "distance_model": "axial depth",
    }
    geometry = json.loads(path.read_text(encoding="utf-8"))
    if any(geometry.get(key) != value for key, value in expected.items()):
        raise ValueError("Recorded ToF geometry differs from the supported projection")


def orientation_at(imu, stamp):
    try:
        return interpolate_orientation(imu, stamp).quaternion, 1
    except ValueError:
        pass
    index = bisect_left(imu, stamp, key=attrgetter("host_ns"))
    if not 0 < index < len(imu):
        return None, 0
    earlier, later = imu[index - 1 : index + 1]
    delta = later.host_ns - earlier.host_ns
    first, last = earlier.quaternion, later.quaternion
    dot = float(first @ last)
    if delta > MAX_OFFLINE_IMU_GAP_NS or abs(dot) < np.cos(np.deg2rad(11)):
        return None, 0
    if dot < 0:
        dot, last = -dot, -last
    amount = (stamp - earlier.host_ns) / delta
    if dot > 0.9995:
        quaternion = (1 - amount) * first + amount * last
    else:
        angle = np.arccos(np.clip(dot, -1, 1))
        quaternion = (
            np.sin((1 - amount) * angle) * first + np.sin(amount * angle) * last
        )
    return quaternion / np.linalg.norm(quaternion), 2


def nearest_frame(frames, stamp):
    index = bisect_left(frames, stamp, key=attrgetter("timestamp_ns"))
    candidates = frames[max(0, index - 1) : index + 1]
    if not candidates:
        return None
    closest = min(candidates, key=lambda frame: abs(frame.timestamp_ns - stamp))
    return closest if abs(closest.timestamp_ns - stamp) <= MAX_MATCH_NS else None


@dataclass(frozen=True)
class Returns:
    local: np.ndarray
    camera: np.ndarray
    depth_m: np.ndarray
    quaternion: np.ndarray
    nominal_height_m: float


def tof_returns(frame, imu, mount):
    try:
        q = interpolate_orientation(imu, frame.timestamp_ns).quaternion
        pose = mount.ground_pose(q)
    except ValueError:
        return None
    corners, depth, tentative = tof_camera_points(frame)
    centers = corners[~tentative, 0]
    return Returns(
        pose.camera_to_ground(centers),
        centers,
        depth[~tentative] / 1000,
        q,
        pose.height_m,
    )


def semantic_votes(returns, labels, rgb_q, intrinsics, mount, *, shift_xy=None):
    """Sample RGB labels near reprojected zone centers."""
    votes = np.zeros((len(returns.camera), 3))
    if labels is None or rgb_q is None or not len(returns.camera):
        return votes, np.full((len(votes), 2), np.nan)
    try:
        rgb_height = mount.ground_pose(rgb_q).height_m
    except ValueError:
        return votes, np.full((len(votes), 2), np.nan)
    rgb_rotation = quaternion_rotation(rgb_q) @ mount.camera_to_imu
    tof_rotation = quaternion_rotation(returns.quaternion) @ mount.camera_to_imu
    dx, dy = (0.0, 0.0) if shift_xy is None else shift_xy
    offset = np.array([dx, dy, returns.nominal_height_m - rgb_height])
    rgb_xyz = (returns.camera @ tof_rotation.T + offset) @ rgb_rotation
    raw = cv2.projectPoints(
        rgb_xyz, np.zeros(3), np.zeros(3), intrinsics.matrix, intrinsics.distortion
    )[0].reshape(-1, 2)
    pixels = np.floor((raw + 0.5) * np.asarray(MODEL_SIZE) / [1280, 720]).astype(int)
    visible = ((pixels >= 5) & (pixels < np.asarray(MODEL_SIZE) - 5)).all(axis=1) & (
        rgb_xyz[:, 2] > 0.1
    )
    window = pixels[visible, None, :] + MASK_OFFSETS[None, :, :]
    samples = labels[window[..., 1], window[..., 0]]
    for cls in range(3):
        votes[visible, cls] = np.mean(samples == cls, axis=1)
    return votes, raw
