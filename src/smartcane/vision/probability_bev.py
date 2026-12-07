"""Accumulate recent, aligned semantic observations on the ground grid."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from smartcane.vision.bev import GRID_CELL_M, GroundPose
from smartcane.vision.ground_occlusion import (
    GROUND_CONFIDENCE,
    OBSTACLE_CONFIDENCE,
    GroundOcclusion,
)
from smartcane.vision.segmentation_common import COLORS

OBSERVED = 1
HISTORY = 2
SOURCE_MASK = 0b11
MARGIN_SHIFT = 2
MARGIN_LEVELS = 63
PREVIEW_CHANNELS = len(COLORS) + 1
RECENT_HISTORY_NS = 800_000_000
MIN_HISTORY_OBSERVATIONS = 2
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


@dataclass(frozen=True)
class GroundEvidence:
    current: np.ndarray
    probabilities: np.ndarray
    planning: np.ndarray
    sources: np.ndarray
    history_frames: int
    trimmed: np.ndarray | None = None

    def preview(self, margin=None):
        tile = np.empty((*self.sources.shape, PREVIEW_CHANNELS), dtype=np.uint8)
        tile[..., :-1] = np.rint(np.clip(self.probabilities, 0, 1) * 255)
        tile[..., -1] = self.sources
        if margin is not None:
            # Keep provenance in the low bits and carry the margin in the same byte.
            levels = np.where(self.sources, np.rint(margin * MARGIN_LEVELS), 0)
            tile[..., -1] |= levels.astype(np.uint8) << MARGIN_SHIFT
        return tile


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

    def update(self, stamp, current, motion, *, trimmed=None, foreground=None):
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
        recent = np.zeros_like(current)
        recent_count = np.zeros(current.shape[:2], dtype=np.uint16)
        visible_ground = current[..., :2].sum(axis=2) >= GROUND_CONFIDENCE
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
            if trimmed is not None:
                aligned[trimmed] = 0
            if foreground is not None:
                aligned[foreground] = 0
            # Ground seen now supersedes an older obstacle at the same position.
            aligned[visible_ground & (aligned[..., 2] >= OBSTACLE_CONFIDENCE)] = 0
            age = stamp - observation.timestamp_ns
            weighted = aligned * (1 - age / self.window_ns)
            accumulated += weighted
            if age <= RECENT_HISTORY_NS:
                recent += weighted
                recent_count += aligned.sum(axis=2) > 0

        mass = accumulated.sum(axis=2)
        remembered = mass > 0
        observed = current.sum(axis=2) > 0
        accumulated[remembered] /= mass[remembered, None]
        # Give a new observation half the weight wherever there is supporting history.
        both = remembered & observed
        accumulated[both] = (current[both] + accumulated[both]) * 0.5
        accumulated[observed & ~remembered] = current[observed & ~remembered]
        sources = np.where(observed, OBSERVED, np.where(remembered, HISTORY, 0)).astype(
            np.uint8
        )

        trusted = recent_count >= MIN_HISTORY_OBSERVATIONS
        recent[trusted] /= recent[trusted].sum(axis=1, keepdims=True)
        planning = current.copy()
        planning[trusted] = recent[trusted]
        both_recent = trusted & observed
        planning[both_recent] = (current[both_recent] + recent[both_recent]) * 0.5
        history_count = len(self.observations)
        if self.window_ns:
            self.observations.append(
                Observation(stamp, current, np.linalg.inv(self.current_from_reference))
            )
        return GroundEvidence(
            current, accumulated, planning, sources, history_count, trimmed
        )


class ProbabilityBEV:
    def __init__(self, grid, seconds):
        self.grid = grid
        self.occlusion = GroundOcclusion(grid)
        self.history = ProbabilityHistory(grid, seconds)
        self.previous = None
        empty = np.zeros((*grid.shape, len(COLORS)), dtype=np.float32)
        sources = np.zeros(grid.shape, dtype=np.uint8)
        self.blank = GroundEvidence(empty, empty, empty, sources, 0)

    def reset(self):
        self.history.clear()
        self.previous = None
        return self.blank

    def update(self, stamp, resized, labels, logits, lookup, pose, world_from_ground):
        probabilities = project_probabilities(logits, lookup)
        observation = self.occlusion.apply(probabilities)
        trimmed = observation.trimmed
        foreground = observation.foreground
        if not self.history.window_ns:
            return self.history.update(
                stamp,
                observation.probabilities,
                None,
                trimmed=trimmed,
                foreground=foreground,
            )

        mask = np.zeros_like(labels)
        ground = ~(trimmed | foreground).ravel()[lookup.cells]
        mask[lookup.y[ground], lookup.x[ground]] = 255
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
        return self.history.update(
            stamp,
            observation.probabilities,
            motion,
            trimmed=trimmed,
            foreground=foreground,
        )
