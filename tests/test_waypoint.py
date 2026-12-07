"""Check path selection on synthetic ground maps and confirmed ToF evidence."""

import unittest

import numpy as np

from smartcane.vision.bev import UNKNOWN, GroundGrid
from smartcane.vision.tof_hazards import LaneHazard
from smartcane.vision.waypoint import (
    PATH_LENGTH_M,
    PLANNING_WIDTH_M,
    STRAIGHT_LOOKAHEAD_M,
    WaypointPlanner,
)


class WaypointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = GroundGrid(
            np.eye(3), np.zeros(5), (1280, 720), width_m=PLANNING_WIDTH_M
        )
        cls.planner = WaypointPlanner(cls.grid)

    def setUp(self):
        self.labels = np.zeros(self.grid.shape, dtype=np.uint8)

    def test_open_floor_prefers_straight_and_excludes_blind_prefix(self):
        plan = self.planner.plan(self.labels)
        self.assertEqual(plan.decision, "go straight")
        self.assertEqual(plan.selected, 2)
        straight = plan.paths[2]
        self.assertAlmostEqual(straight.start_m, 0.60)
        self.assertAlmostEqual(straight.clear_m, 1.40)

    def test_label_grid_extends_only_straight_and_keeps_a_distant_barrier(self):
        grid = GroundGrid(
            np.eye(3), np.zeros(5), (1280, 720), width_m=PLANNING_WIDTH_M, far_m=4.0
        )
        planner = WaypointPlanner(grid, straight_length_m=STRAIGHT_LOOKAHEAD_M)
        labels = np.zeros(grid.shape, dtype=np.uint8)
        plan = planner.plan(labels)
        self.assertEqual(plan.decision, "go straight")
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
        labels[np.argmin(abs(grid.y - 2.45))] = 2
        straight = planner.plan(labels).paths[2]
        self.assertEqual(straight.limit, "blocked")
        self.assertGreater(straight.end_m, PATH_LENGTH_M)
        self.assertLess(straight.end_m, STRAIGHT_LOOKAHEAD_M)

    def test_selects_longer_arc_around_obstacle(self):
        self.labels[
            np.ix_((self.grid.y > 1.37) & (self.grid.y < 1.50), self.grid.x < 0.15)
        ] = 2
        plan = self.planner.plan(self.labels)
        self.assertEqual(plan.decision, "go right")
        self.assertEqual(plan.selected, 4)
        self.assertGreater(plan.paths[4].clear_m, plan.paths[2].clear_m)

    def test_thin_barrier_blocks_even_when_all_lane_scores_pass(self):
        for label in (1, 2):
            with self.subTest(label=label):
                self.labels[abs(self.grid.y - 1.025) < 0.01] = label
                self.assertTrue(
                    all(score > 0.9 for score in self.grid.lane_scores(self.labels))
                )
                plan = self.planner.plan(self.labels)
                self.assertEqual(plan.decision, "stop")
                self.assertTrue(all(path.limit == "blocked" for path in plan.paths))

    def test_unknown_gap_ends_path_even_with_walkable_ground_beyond(self):
        self.labels[abs(self.grid.y - 1.025) < 0.01] = UNKNOWN
        plan = self.planner.plan(self.labels)
        self.assertEqual(plan.decision, "unknown")
        self.assertIsNone(plan.selected)
        self.assertTrue(all(path.limit == "coverage" for path in plan.paths))

    def test_known_nearby_obstacle_blocks_before_first_visible_footprint(self):
        self.labels[self.grid.y < 0.35] = 2
        plan = self.planner.plan(self.labels)
        self.assertEqual(plan.decision, "stop")
        self.assertTrue(all(path.start_m is None for path in plan.paths))

    def test_late_coverage_cannot_start_a_path(self):
        self.labels[self.grid.y < 0.80] = UNKNOWN
        plan = self.planner.plan(self.labels)
        self.assertEqual(plan.decision, "unknown")
        self.assertTrue(all(path.start_m is None for path in plan.paths))

    def test_confirmed_center_obstacle_shortens_intersecting_paths(self):
        hazards = [LaneHazard(), LaneHazard("obstacle", 1.50, 2), LaneHazard()]
        plan = self.planner.plan(self.labels, hazards)
        self.assertEqual(plan.paths[2].limit, "blocked")
        self.assertLess(plan.paths[2].clear_m, 0.8)
        self.assertEqual(plan.decision, "go left")

    def test_confirmed_center_drop_overrides_available_side_paths(self):
        hazards = [LaneHazard(), LaneHazard("drop", 1.50, 2), LaneHazard()]
        plan = self.planner.plan(self.labels, hazards)
        self.assertGreaterEqual(plan.paths[0].clear_m, 0.8)
        self.assertEqual(plan.decision, "stop")
        self.assertIsNone(plan.selected)

    def test_floor_returns_do_not_fill_unknown_camera_cells(self):
        self.labels.fill(UNKNOWN)
        plan = self.planner.plan(self.labels, [LaneHazard(floor_observed=True)] * 3)
        self.assertEqual(plan.decision, "unknown")
