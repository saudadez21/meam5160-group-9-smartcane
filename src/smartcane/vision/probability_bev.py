"""Accumulate recent, aligned semantic observations on the ground grid."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from smartcane.vision.bev import GRID_CELL_M, GroundPose
from smartcane.vision.segmentation_common import COLORS

OBSERVED = 1
HISTORY = 2
PREVIEW_CHANNELS = len(COLORS) + 1
MIN_TRACKS = 8
MAX_TRACK_ERROR_PX = 1.5
MAX_GROUND_ERROR_M = 0.08


def project_probabilities(logits, lookup):
    """Softmax after nearest-neighbor sampling; unobserved cells have no mass."""
    samples = logits[:, lookup.y, lookup.x].T
    likelihood = np.exp(samples - samples.max(axis=1, keepdims=True))
    probabilities = np.zeros((*lookup.shape, len(logits)), dtype=np.float32)
    probabilities.reshape(-1, len(logits))[lookup.cells] = likelihood / likelihood.sum(
        axis=1, keepdims=True
    )
    return probabilities


@dataclass(frozen=True)
class GroundView:
    gray: np.ndarray
    mask: np.ndarray
    pose: GroundPose
    world_from_ground: np.ndarray


def estimate_motion(grid, previous, current):
    """Map the previous ground grid to the current one using IMU yaw and RGB tracks."""
    points = cv2.goodFeaturesToTrack(previous.gray, 160, 0.01, 7, mask=previous.mask)
    if points is None or len(points) < MIN_TRACKS:
        return None
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        previous.gray, current.gray, points, None
    )
    found = status.ravel() == 1
    before, after = points[found], tracked[found]
    if len(after) < MIN_TRACKS:
        return None
    returned, status, _ = cv2.calcOpticalFlowPyrLK(
        current.gray, previous.gray, after, None
    )
    good = (status.ravel() == 1) & (
        np.linalg.norm((returned - before).reshape(-1, 2), axis=1) <= MAX_TRACK_ERROR_PX
    )
    uv = np.rint(after.reshape(-1, 2)).astype(int)
    width, height = current.gray.shape[::-1]
    good &= ((uv >= 0) & (uv < (width, height))).all(axis=1)
    good[good] = current.mask[uv[good, 1], uv[good, 0]] != 0
    if np.count_nonzero(good) < MIN_TRACKS:
        return None

    first = grid.unproject(before[good], previous.pose, (width, height))
    second = grid.unproject(after[good], current.pose, (width, height))
    rotation = current.world_from_ground.T @ previous.world_from_ground
    offsets = second - first @ rotation.T
    offsets = offsets[np.isfinite(offsets).all(axis=1)]
    if len(offsets) < MIN_TRACKS:
        return None
    center = np.median(offsets, axis=0)
    inliers = offsets[np.linalg.norm(offsets - center, axis=1) <= MAX_GROUND_ERROR_M]
    if len(inliers) < max(MIN_TRACKS, (len(offsets) + 1) // 2):
        return None
    motion = np.eye(3)
    motion[:2, :2] = rotation
    motion[:2, 2] = np.median(inliers, axis=0)
    return motion


@dataclass(frozen=True)
class Observation:
    timestamp_ns: int
    probabilities: np.ndarray
    reference_from_ground: np.ndarray


class ProbabilityHistory:
    def __init__(self, grid, seconds):
        self.window_ns = round(seconds * 1e9)
        self.ground_from_pixel = np.array(
            [[GRID_CELL_M, 0, grid.x[0]], [0, -GRID_CELL_M, grid.y[0]], [0, 0, 1]]
        )
        self.pixel_from_ground = np.linalg.inv(self.ground_from_pixel)
        self.current_from_reference = np.eye(3)
        self.observations = deque()

    def clear(self):
        self.observations.clear()
        self.current_from_reference = np.eye(3)

    def update(self, stamp, current, motion):
        if motion is None or (
            self.observations and stamp <= self.observations[-1].timestamp_ns
        ):
            self.clear()
        while self.observations and (
            stamp - self.observations[0].timestamp_ns >= self.window_ns
        ):
            self.observations.popleft()
        if self.observations:
            self.current_from_reference = motion @ self.current_from_reference
        else:
            self.current_from_reference = np.eye(3)

        accumulated = np.zeros_like(current)
        size = current.shape[1::-1]
        for observation in self.observations:
            pixel_transform = (
                self.pixel_from_ground
                @ self.current_from_reference
                @ observation.reference_from_ground
                @ self.ground_from_pixel
            )
            aligned = cv2.warpAffine(
                observation.probabilities,
                pixel_transform[:2],
                size,
                flags=cv2.INTER_NEAREST,
            )
            age = stamp - observation.timestamp_ns
            accumulated += aligned * (1 - age / self.window_ns)

        mass = accumulated.sum(axis=2)
        remembered = mass > 0
        observed = current.sum(axis=2) > 0
        accumulated[remembered] /= mass[remembered, None]
        # Give a new observation half the weight wherever there is supporting history.
        both = remembered & observed
        accumulated[both] = (current[both] + accumulated[both]) * 0.5
        accumulated[observed & ~remembered] = current[observed & ~remembered]
        preview = np.empty((*observed.shape, PREVIEW_CHANNELS), dtype=np.uint8)
        preview[..., :-1] = np.rint(np.clip(accumulated, 0, 1) * 255)
        preview[..., -1] = np.where(
            observed, OBSERVED, np.where(remembered, HISTORY, 0)
        )

        history_count = len(self.observations)
        if self.window_ns:
            self.observations.append(
                Observation(stamp, current, np.linalg.inv(self.current_from_reference))
            )
        return preview, history_count


class ProbabilityBEV:
    def __init__(self, grid, seconds):
        self.grid = grid
        self.history = ProbabilityHistory(grid, seconds)
        self.previous = None
        self.blank = np.zeros((*grid.shape, PREVIEW_CHANNELS), dtype=np.uint8)

    def reset(self):
        self.history.clear()
        self.previous = None
        return self.blank, 0

    def update(self, stamp, resized, labels, logits, lookup, pose, world_from_ground):
        probabilities = project_probabilities(logits, lookup)
        if not self.history.window_ns:
            return self.history.update(stamp, probabilities, None)

        mask = np.zeros_like(labels)
        mask[lookup.y, lookup.x] = 255
        mask = cv2.dilate(mask, np.ones((9, 9), dtype=np.uint8))
        mask[labels == 2] = 0
        current = GroundView(
            cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY), mask, pose, world_from_ground
        )
        motion = None
        if self.previous is not None and self.history.observations:
            age = stamp - self.history.observations[-1].timestamp_ns
            if 0 < age < self.history.window_ns:
                motion = estimate_motion(self.grid, self.previous, current)
        self.previous = current
        return self.history.update(stamp, probabilities, motion)
