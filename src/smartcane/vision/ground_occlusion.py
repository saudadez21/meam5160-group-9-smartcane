"""Trim connected obstacle projections along camera-relative ground rays."""

from dataclasses import dataclass

import cv2
import numpy as np

from smartcane.vision.bev import GRID_CELL_M

OBSTACLE_THICKNESS_M = 0.15
OBSTACLE_CONFIDENCE = 0.60
GROUND_CONFIDENCE = 0.75


@dataclass(frozen=True)
class GroundObservation:
    probabilities: np.ndarray
    trimmed: np.ndarray
    foreground: np.ndarray


class GroundOcclusion:
    def __init__(self, grid):
        # The ground grid origin is directly below the camera. Sample azimuths
        # every degree and cache the cell intersections for subsequent frames.
        angles = np.deg2rad(np.arange(-90, 91))
        self.ray_count = len(angles)
        self.distances = np.arange(
            GRID_CELL_M / 2,
            np.hypot(np.abs(grid.x).max(), grid.y.max()) + GRID_CELL_M,
            GRID_CELL_M / 2,
        )
        ray_x = np.sin(angles[:, None]) * self.distances
        ray_y = np.cos(angles[:, None]) * self.distances
        height, width = grid.shape
        col = np.floor((ray_x - grid.x[0]) / GRID_CELL_M + 0.5).astype(int)
        row = np.floor((grid.y[0] - ray_y) / GRID_CELL_M + 0.5).astype(int)
        self.valid = (col >= 0) & (col < width) & (row >= 0) & (row < height)
        self.cells = np.where(self.valid, row * width + col, 0)
        x, y = np.moveaxis(grid.points[:, :2], -1, 0)
        self.cell_ranges = np.hypot(x, y)
        self.bearings = np.rint(np.rad2deg(np.arctan2(x, y))).astype(int) + 90

    def apply(self, probabilities):
        obstacles = probabilities[..., 2] >= OBSTACLE_CONFIDENCE
        count, components = cv2.connectedComponents(
            obstacles.astype(np.uint8), connectivity=8
        )
        component_by_cell = components.ravel()
        cells = np.flatnonzero(component_by_cell)
        closest = np.full((count, self.ray_count), np.inf)
        ray_components = np.where(self.valid, component_by_cell[self.cells], 0)
        rays, steps = np.nonzero(ray_components)
        np.minimum.at(
            closest, (ray_components[rays, steps], rays), self.distances[steps]
        )
        # Include cell centers where the ray samples missed an obstacle corner.
        indices = (component_by_cell[cells], self.bearings[cells])
        np.minimum.at(closest, indices, self.cell_ranges[cells])
        beyond_front = self.cell_ranges[cells] - closest[indices] >= (
            OBSTACLE_THICKNESS_M - 1e-9
        )
        trimmed = np.zeros(obstacles.shape, dtype=bool)
        trimmed.ravel()[cells[beyond_front]] = True
        current = probabilities.copy()
        current[trimmed] = 0
        return GroundObservation(current, trimmed, obstacles & ~trimmed)
