"""Exercise the probability planner's hard limits and timed recovery."""

import unittest

import numpy as np

from smartcane.vision.bev import GroundGrid
from smartcane.vision.probability_bev import OBSERVED, GroundEvidence
from smartcane.vision.probability_waypoint import (
    CONFIRM_NS,
    STRAIGHT_LOOKAHEAD_M,
    STRAIGHT_PATH,
    ProbabilityWaypointPlanner,
)
from smartcane.vision.tof_hazards import LaneHazard
from smartcane.vision.waypoint import PATH_LENGTH_M, PathScore


class ProbabilityWaypointTest(unittest.TestCase):
    def setUp(self):
        self.grid = GroundGrid(
            np.eye(3), np.zeros(5), (128, 96), width_m=4, far_m=4, near_m=0
        )
        self.planner = ProbabilityWaypointPlanner(self.grid)
        self.open = np.zeros((*self.grid.shape, 3), dtype=np.float32)
        self.open[..., 0] = 1.0
        self.sources = np.full(self.grid.shape, OBSERVED, dtype=np.uint8)
        self.clear = GroundEvidence(self.open, self.open, self.open, self.sources, 0)

    def test_current_barrier_vetoes_clear_history_and_recovery_waits(self):
        row = np.argmin(abs(self.grid.y - 0.95))
        current = self.open.copy()
        current[row, :] = (0.06, 0.93, 0.01)
        conflict = GroundEvidence(current, self.open, self.open, self.sources, 2)

        self.assertEqual(
            self.planner.plan(self.clear, 0).waypoint.decision, "go straight"
        )
        stop = self.planner.plan(conflict, 100_000_000)
        self.assertEqual(stop.waypoint.stop_reason, "blocked")
        self.assertGreater(stop.margin[row - 2, 40], 0)
        self.assertEqual(stop.margin[row, 40], 0)
        self.assertEqual(stop.margin[row - 12, 40], 0)

        for stamp in (200_000_000, 300_000_000):
            self.assertEqual(
                self.planner.plan(self.clear, stamp).waypoint.stop_reason, "confirming"
            )
        resumed = self.planner.plan(self.clear, 200_000_000 + CONFIRM_NS)
        self.assertEqual(resumed.waypoint.decision, "go straight")

    def test_missing_observations_are_reported_separately(self):
        empty = np.zeros_like(self.open)
        evidence = GroundEvidence(empty, empty, empty, np.zeros_like(self.sources), 0)
        plan = self.planner.plan(evidence, 0).waypoint
        self.assertEqual(plan.decision, "stop")
        self.assertEqual(plan.stop_reason, "coverage")

    def test_confirmed_tof_drop_overrides_clear_camera(self):
        hazards = (LaneHazard(), LaneHazard("drop", 0.9), LaneHazard())
        result = self.planner.plan(self.clear, 0, hazards)
        self.assertEqual(result.waypoint.decision, "stop")
        self.assertEqual(result.waypoint.stop_reason, "drop")
        self.assertEqual(result.camera_decision, "go straight")

    def test_only_straight_extends_beyond_the_common_horizon(self):
        plan = self.planner.plan(self.clear, 0).waypoint
        self.assertEqual(plan.selected, STRAIGHT_PATH)
        self.assertEqual(
            [path.end_m for path in plan.paths],
            [
                PATH_LENGTH_M,
                PATH_LENGTH_M,
                STRAIGHT_LOOKAHEAD_M,
                PATH_LENGTH_M,
                PATH_LENGTH_M,
            ],
        )

    def test_confirmed_distant_barrier_limits_straight_extension(self):
        barrier = self.open.copy()
        row = np.argmin(abs(self.grid.y - 2.45))
        barrier[row] = (0, 0, 1)
        evidence = GroundEvidence(barrier, barrier, barrier, self.sources, 0)
        straight = self.planner.plan(evidence, 0).waypoint.paths[STRAIGHT_PATH]
        self.assertEqual(straight.limit, "blocked")
        self.assertGreater(straight.end_m, PATH_LENGTH_M)
        self.assertLess(straight.end_m, STRAIGHT_LOOKAHEAD_M)

    def test_clear_extension_breaks_near_tie_but_cannot_skip_weak_near_coverage(self):
        left = PathScore(0.30, 2.0, "end")
        unavailable = PathScore(None, None, "coverage")
        costs = [0.1, 1.0, 0.2, 1.0, 1.0]
        for start, expected in ((0.35, "go straight"), (0.60, "go left")):
            with self.subTest(start=start):
                straight = PathScore(start, STRAIGHT_LOOKAHEAD_M, "end")
                paths = (left, unavailable, straight, unavailable, unavailable)
                self.assertEqual(self.planner._choose(paths, costs).decision, expected)
