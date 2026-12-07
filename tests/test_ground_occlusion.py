"""Check clipped obstacle fronts and evidence behind them."""

import unittest

import numpy as np

from smartcane.vision.bev import GroundGrid
from smartcane.vision.ground_occlusion import GroundOcclusion
from smartcane.vision.probability_bev import HISTORY, OBSERVED, ProbabilityHistory
from smartcane.vision.probability_waypoint import ProbabilityWaypointPlanner


class GroundOcclusionTest(unittest.TestCase):
    def setUp(self):
        self.grid = GroundGrid(
            np.eye(3), np.zeros(5), (128, 96), width_m=4, far_m=4, near_m=0
        )
        self.caster = GroundOcclusion(self.grid)
        self.ground = np.zeros((*self.grid.shape, 3), dtype=np.float32)
        self.ground[:, :, 0] = 1
        x, y = np.moveaxis(self.grid.points.reshape(*self.grid.shape, 3), -1, 0)[:2]
        self.projected = (abs(x) < 0.12) & (y >= 1) & (y < 2.5)
        self.front = self.index(0.025, 1.025)
        self.behind = self.index(0.025, 1.975)
        self.side = self.index(0.725, 1.975)
        self.far_floor = self.index(0.025, 2.975)

    def index(self, x, y):
        return (np.argmin(abs(self.grid.y - y)), np.argmin(abs(self.grid.x - x)))

    def test_trims_projection_and_preserves_floor_beside_and_behind_it(self):
        probabilities = self.ground.copy()
        probabilities[self.projected] = (0, 0, 1)
        front = self.caster.apply(probabilities)
        self.assertTrue(front.foreground[self.front])
        self.assertEqual(front.probabilities[self.front][2], 1)
        self.assertTrue(front.trimmed[self.behind])
        np.testing.assert_array_equal(front.probabilities[self.behind], 0)
        self.assertFalse(front.trimmed[self.side])
        self.assertEqual(front.probabilities[self.side][0], 1)
        self.assertFalse(front.trimmed[self.far_floor])
        np.testing.assert_array_equal(
            front.probabilities[~self.projected], probabilities[~self.projected]
        )

    def test_preserves_a_separate_obstacle_at_a_greater_distance(self):
        probabilities = self.ground.copy()
        probabilities[self.projected] = (0, 0, 1)
        probabilities[self.far_floor] = (0, 0, 1)
        observation = self.caster.apply(probabilities)
        self.assertTrue(observation.trimmed[self.behind])
        self.assertTrue(observation.foreground[self.far_floor])
        self.assertEqual(observation.probabilities[self.far_floor][2], 1)

    def test_thin_obstacle_keeps_local_evidence_without_a_long_shadow(self):
        probabilities = self.ground.copy()
        probabilities[self.front[0], :] = (0, 0, 1)
        observation = self.caster.apply(probabilities)
        self.assertFalse(observation.trimmed[self.behind])
        self.assertEqual(observation.probabilities[self.front][2], 1)

    def test_thin_mark_along_a_ray_only_trims_obstacle_cells(self):
        probabilities = self.ground.copy()
        col = self.front[1]
        probabilities[(self.grid.y >= 1) & (self.grid.y < 2), col] = (0, 0, 1)
        observation = self.caster.apply(probabilities)
        self.assertTrue(observation.trimmed[self.behind])
        self.assertFalse(observation.trimmed[self.far_floor])
        self.assertFalse(observation.trimmed[self.side])
        self.assertEqual(observation.probabilities[self.front][2], 1)

    def test_shadow_hides_history_and_visible_ground_clears_old_foreground(self):
        history = ProbabilityHistory(self.grid, 3)
        identity = np.eye(3)
        history.update(0, self.ground, None)
        history.update(100_000_000, self.ground, identity)
        probabilities = self.ground.copy()
        probabilities[self.projected] = (0, 0, 1)
        observation = self.caster.apply(probabilities)
        shadowed = history.update(
            200_000_000,
            observation.probabilities,
            identity,
            trimmed=observation.trimmed,
            foreground=observation.foreground,
        )
        self.assertEqual(shadowed.sources[self.behind], 0)
        np.testing.assert_array_equal(shadowed.planning[self.behind], 0)
        self.assertEqual(shadowed.probabilities[self.front][2], 1)
        self.assertEqual(history.observations[-1].probabilities[self.behind].sum(), 0)

        # Old ground remains in the cache and is available after the shadow lifts.
        partly_visible = self.ground.copy()
        partly_visible[self.behind] = 0
        clear = history.update(300_000_000, partly_visible, identity)
        self.assertEqual(clear.sources[self.behind], HISTORY)
        self.assertEqual(clear.probabilities[self.behind][0], 1)
        self.assertEqual(clear.sources[self.front], OBSERVED)
        self.assertEqual(clear.probabilities[self.front][2], 0)

    def test_planner_cannot_skip_a_trimmed_start_to_a_later_clear_segment(self):
        planner = ProbabilityWaypointPlanner(self.grid)
        history = ProbabilityHistory(self.grid, 3)
        ground = self.ground.copy()
        near_shadow = np.zeros(self.grid.shape, dtype=bool)
        near_shadow[
            (self.grid.y[:, None] < 0.4) & np.ones(self.grid.shape[1], bool)
        ] = True
        ground[near_shadow] = 0
        evidence = history.update(0, ground, None, trimmed=near_shadow)
        plan = planner.plan(evidence, 0).waypoint
        self.assertEqual(plan.decision, "stop")
        self.assertEqual(plan.stop_reason, "coverage")
