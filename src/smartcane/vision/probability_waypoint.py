"""Choose among the existing waypoint arcs using aligned semantic evidence."""

from dataclasses import dataclass

import cv2
import numpy as np

from smartcane.vision.bev import GRID_CELL_M
from smartcane.vision.probability_bev import HISTORY
from smartcane.vision.waypoint import (
    CURVATURES,
    DIRECTIONS,
    EPSILON,
    FOOTPRINT_RADIUS_M,
    LATEST_START_M,
    MIN_CLEAR_M,
    PATH_LENGTH_M,
    STRAIGHT_PREFERENCE_M,
    PathScore,
    WaypointPlan,
    WaypointPlanner,
)

BLOCKED_PROBABILITY = 0.78
MIN_COVERAGE = 0.85
MIN_WALKABLE_PROBABILITY = 0.50
MAX_LOW_CONFIDENCE_FRACTION = 0.20
SOFT_MARGIN_M = 0.13
SWITCH_MARGIN_M = 0.20
CONFIRM_NS = 200_000_000
MAX_FRAME_GAP_NS = 500_000_000
STRAIGHT_LOOKAHEAD_M = 2.50
STRAIGHT_PATH = CURVATURES.index(0.0)


@dataclass(frozen=True)
class ProbabilityPlan:
    waypoint: WaypointPlan
    camera_decision: str
    margin: np.ndarray


class ProbabilityWaypointPlanner(WaypointPlanner):
    def __init__(self, grid):
        super().__init__(grid, straight_length_m=STRAIGHT_LOOKAHEAD_M)
        cells_per_station = max(
            len(cells) for path in self.footprints for cells in path
        )
        self.cells = np.zeros((*self.inside.shape, cells_per_station), dtype=np.intp)
        self.footprint_cells = np.zeros_like(self.cells, dtype=bool)
        for path, footprints in enumerate(self.footprints):
            for station, cells in enumerate(footprints):
                self.cells[path, station, : len(cells)] = cells
                self.footprint_cells[path, station, : len(cells)] = True
        self.cell_counts = self.footprint_cells.sum(axis=2)
        self.columns = (
            np.rint((self.centers[..., 0] - grid.x[0]) / GRID_CELL_M)
            .astype(np.intp)
            .clip(0, len(grid.x) - 1)
        )
        self.rows = (
            np.rint((grid.y[0] - self.centers[..., 1]) / GRID_CELL_M)
            .astype(np.intp)
            .clip(0, len(grid.y) - 1)
        )
        self.previous = None
        self.pending = None
        self.pending_since = None
        self.resume_since = None
        self.last_stamp = None
        self.paused = False

    def _score_corridor(self, blocked, trimmed, covered, confident, station_cost):
        paths = []
        costs = []
        for i in range(len(CURVATURES)):
            start = end = None
            limit = "end"
            samples = []
            for j, station in enumerate(self.stations_m[: self.station_counts[i]]):
                if blocked[i, j]:
                    limit = "blocked"
                    break
                if trimmed[i, j]:
                    limit = "coverage"
                    break
                if not covered[i, j]:
                    if start is None and station < LATEST_START_M - EPSILON:
                        continue
                    limit = "coverage"
                    break
                if not confident[i, j]:
                    limit = "confidence"
                    break
                if start is None:
                    start = float(station)
                end = float(station)
                if station <= start + MIN_CLEAR_M + EPSILON:
                    samples.append(station_cost[i, j])
            paths.append(PathScore(start, end, limit))
            costs.append(float(np.mean(samples)) if samples else 1.0)
        return tuple(paths), costs

    def _choose(self, paths, costs):
        comparable = [path.clear_within(PATH_LENGTH_M) for path in paths]
        longest = max(comparable)
        if longest < MIN_CLEAR_M - EPSILON:
            limits = {path.limit for path in paths}
            if limits == {"blocked"}:
                return WaypointPlan("stop", None, paths, "blocked")
            reason = "coverage" if "coverage" in limits else "confidence"
            return WaypointPlan("stop", None, paths, reason)
        eligible = [
            i
            for i, clear_m in enumerate(comparable)
            if clear_m >= max(MIN_CLEAR_M, longest - STRAIGHT_PREFERENCE_M) - EPSILON
        ]
        straight_end = paths[STRAIGHT_PATH].end_m
        if (
            STRAIGHT_PATH in eligible
            and straight_end is not None
            and straight_end >= STRAIGHT_LOOKAHEAD_M - EPSILON
        ):
            return WaypointPlan("go straight", STRAIGHT_PATH, paths)
        chosen = min(
            eligible,
            key=lambda i: (costs[i] + 0.06 * abs(CURVATURES[i]), abs(CURVATURES[i])),
        )
        return WaypointPlan(DIRECTIONS[chosen], chosen, paths)

    def _pause(self):
        self.previous = self.pending = self.pending_since = self.resume_since = None
        self.paused = True

    def _stabilize(self, stamp, plan):
        if (
            self.last_stamp is not None
            and not 0 < stamp - self.last_stamp <= MAX_FRAME_GAP_NS
        ):
            self._pause()
        self.last_stamp = stamp
        selected = plan.selected
        if selected is None:
            self._pause()
            return plan
        if self.paused:
            if self.resume_since is None:
                self.resume_since = stamp
            if stamp - self.resume_since < CONFIRM_NS:
                return WaypointPlan("stop", None, plan.paths, "confirming")
            self.paused = False
            self.resume_since = None

        previous = self.previous
        longest = max(path.clear_within(PATH_LENGTH_M) for path in plan.paths)
        if (
            previous is not None
            and DIRECTIONS[previous] != DIRECTIONS[selected]
            and plan.paths[previous].clear_within(PATH_LENGTH_M)
            >= max(MIN_CLEAR_M, longest - SWITCH_MARGIN_M) - EPSILON
        ):
            if self.pending != selected:
                self.pending, self.pending_since = selected, stamp
            if stamp - self.pending_since < CONFIRM_NS:
                return WaypointPlan(DIRECTIONS[previous], previous, plan.paths)
        self.pending = self.pending_since = None
        self.previous = selected
        return plan

    def plan(self, evidence, stamp, hazards=None):
        planning = evidence.planning
        known = planning.sum(axis=2) > 0
        hard = evidence.current[..., 1:].sum(axis=2) >= BLOCKED_PROBABILITY
        hard |= (evidence.sources == HISTORY) & (
            planning[..., 1:].sum(axis=2) >= BLOCKED_PROBABILITY
        )
        # Exact footprint intersections enforce the hard limit. The distance map
        # adds a soft cost just beyond the footprint.
        distance = cv2.distanceTransform((~hard).astype(np.uint8), cv2.DIST_L2, 5)
        distance *= GRID_CELL_M
        outer_radius = FOOTPRINT_RADIUS_M + SOFT_MARGIN_M
        edge = np.clip((outer_radius - distance) / SOFT_MARGIN_M, 0, 1)
        margin = np.where(
            ~hard & (distance <= outer_radius),
            0.08 + 0.39 * np.clip((outer_radius - distance) / outer_radius, 0, 1),
            0,
        )

        footprint_known = self.footprint_cells & known.ravel()[self.cells]
        observed = footprint_known.sum(axis=2)
        covered = self.inside & (observed >= MIN_COVERAGE * self.cell_counts)
        walkable = planning[..., 0].ravel()[self.cells]
        low = footprint_known & (walkable < MIN_WALKABLE_PROBABILITY)
        confident = low.sum(axis=2) <= MAX_LOW_CONFIDENCE_FRACTION * observed
        cost = np.sum((1 - walkable) * footprint_known, axis=2) / np.maximum(
            observed, 1
        )
        cost += 0.30 * edge[self.rows, self.columns]
        blocked = np.any(self.footprint_cells & hard.ravel()[self.cells], axis=2)
        trimmed = (
            evidence.trimmed[self.rows, self.columns]
            if evidence.trimmed is not None
            else np.zeros_like(blocked)
        )

        paths, costs = self._score_corridor(blocked, trimmed, covered, confident, cost)
        camera_plan = plan = self._choose(paths, costs)
        use_tof = hazards is not None and any(
            hazard.kind is not None for hazard in hazards
        )
        if use_tof:
            paths, costs = self._score_corridor(
                blocked | self.hazard_stations(hazards),
                trimmed,
                covered,
                confident,
                cost,
            )
            plan = (
                WaypointPlan("stop", None, paths, "drop")
                if hazards[1].kind == "drop"
                else self._choose(paths, costs)
            )
        plan = self._stabilize(stamp, plan)
        camera_decision = camera_plan.decision if use_tof else plan.decision
        return ProbabilityPlan(plan, camera_decision, margin)
