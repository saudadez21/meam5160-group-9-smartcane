"""Choose a short path over camera-relative ground labels and confirmed ToF hazards."""

from dataclasses import dataclass

import numpy as np

from smartcane.vision.bev import GRID_CELL_M, UNKNOWN
from smartcane.vision.tof_hazards import LANES

PLANNING_WIDTH_M = 4.0
CURVATURES = (-0.50, -0.25, 0.0, 0.25, 0.50)
STRAIGHT_PATH = CURVATURES.index(0.0)
DIRECTIONS = ("go left", "go left", "go straight", "go right", "go right")
PATH_LENGTH_M = 2.0
FOOTPRINT_RADIUS_M = 0.28
LATEST_START_M = 0.95
MIN_CLEAR_M = 0.80
STRAIGHT_PREFERENCE_M = 0.10
EPSILON = 1e-9


@dataclass(frozen=True)
class PathScore:
    start_m: float | None
    end_m: float | None
    limit: str

    @property
    def clear_m(self):
        if self.start_m is None or self.end_m is None:
            return 0.0
        return self.end_m - self.start_m

    def clear_within(self, horizon_m):
        if self.start_m is None or self.end_m is None:
            return 0.0
        return max(0.0, min(self.end_m, horizon_m) - self.start_m)


@dataclass(frozen=True)
class WaypointPlan:
    decision: str
    selected: int | None
    paths: tuple[PathScore, ...]
    stop_reason: str | None = None


class WaypointPlanner:
    def __init__(self, grid, *, straight_length_m=PATH_LENGTH_M):
        self.grid = grid
        path_lengths = tuple(
            straight_length_m if curvature == 0 else PATH_LENGTH_M
            for curvature in CURVATURES
        )
        self.station_counts = tuple(
            round(length / GRID_CELL_M) + 1 for length in path_lengths
        )
        self.stations_m = GRID_CELL_M * np.arange(max(self.station_counts))
        self.centers = np.array([self._arc(k) for k in CURVATURES])

        half_cell = GRID_CELL_M / 2
        lower = self.centers - FOOTPRINT_RADIUS_M
        upper = self.centers + FOOTPRINT_RADIUS_M
        self.inside = (
            (lower[..., 0] >= grid.x[0] - half_cell - EPSILON)
            & (upper[..., 0] <= grid.x[-1] + half_cell + EPSILON)
            & (lower[..., 1] >= grid.y[-1] - half_cell - EPSILON)
            & (upper[..., 1] <= grid.y[0] + half_cell + EPSILON)
        )
        # Include each cell touched by the disk, even when its center is outside.
        offsets = np.abs(grid.points[None, None, :, :2] - self.centers[:, :, None])
        distance = np.maximum(offsets - half_cell, 0.0)
        touched = (distance**2).sum(axis=-1) <= FOOTPRINT_RADIUS_M**2 + EPSILON
        self.footprints = tuple(
            tuple(np.flatnonzero(station) for station in path) for path in touched
        )

    def _arc(self, curvature):
        s = self.stations_m
        if curvature == 0:
            return np.column_stack((np.zeros_like(s), s))
        angle = curvature * s
        return np.column_stack(
            ((1.0 - np.cos(angle)) / curvature, np.sin(angle) / curvature)
        )

    def _score(self, labels, path, tof_blocked):
        start = end = None
        limit = "end"
        for i, cells in enumerate(self.footprints[path][: self.station_counts[path]]):
            s = float(self.stations_m[i])
            values = labels[cells]
            if tof_blocked[i] or np.any((values == 1) | (values == 2)):
                limit = "blocked"
                break
            if not self.inside[path, i] or np.any(values == UNKNOWN):
                if start is None and s < LATEST_START_M - EPSILON:
                    continue
                limit = "coverage"
                break
            if start is None:
                start = s
            end = s
        return PathScore(start, end, limit)

    def hazard_stations(self, hazards):
        blocked = np.zeros(self.inside.shape, dtype=bool)
        x, y = np.moveaxis(self.centers, -1, 0)
        for (_, left, right), hazard in zip(LANES, hazards, strict=True):
            if hazard.kind is None:
                continue
            # A hazard has a forward distance and a lane. Check the full lane width.
            dx = np.maximum(np.maximum(left - x, x - right), 0.0)
            dy = y - hazard.distance_m
            blocked |= dx**2 + dy**2 <= FOOTPRINT_RADIUS_M**2 + EPSILON
        return blocked

    def plan(self, labels, hazards=None):
        """Score the first continuous observed segment of each camera-relative arc."""
        blocked = (
            self.hazard_stations(hazards)
            if hazards is not None
            else np.zeros(self.inside.shape, dtype=bool)
        )

        flat = labels.ravel()
        paths = tuple(self._score(flat, i, mask) for i, mask in enumerate(blocked))
        if hazards is not None and hazards[1].kind == "drop":
            return WaypointPlan("stop", None, paths)
        longest = max(path.clear_m for path in paths)
        if longest < MIN_CLEAR_M - EPSILON:
            decision = "stop" if all(p.limit == "blocked" for p in paths) else "unknown"
            return WaypointPlan(decision, None, paths)
        choices = [
            i
            for i, path in enumerate(paths)
            if path.clear_m
            >= max(MIN_CLEAR_M, longest - STRAIGHT_PREFERENCE_M) - EPSILON
        ]
        best = min(choices, key=lambda i: (abs(CURVATURES[i]), -paths[i].clear_m))
        return WaypointPlan(DIRECTIONS[best], best, paths)
