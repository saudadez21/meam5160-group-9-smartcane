"""Check ground registration and finite-window probability fusion."""

import unittest

import cv2
import numpy as np

from smartcane.vision.bev import GRID_CELL_M, GridSamples, GroundGrid, GroundPose
from smartcane.vision.probability_bev import (
    HISTORY,
    OBSERVED,
    GroundView,
    ProbabilityHistory,
    estimate_motion,
    project_probabilities,
)


class ProbabilityBEVTest(unittest.TestCase):
    def setUp(self):
        self.grid = GroundGrid(
            np.eye(3), np.zeros(5), (128, 96), width_m=0.2, far_m=0.5
        )
        self.empty = np.zeros((*self.grid.shape, 3), dtype=np.float32)
        self.history = ProbabilityHistory(self.grid, 3)

    def test_projects_soft_probabilities_only_to_visible_cells(self):
        samples = GridSamples((2, 2), np.array([1]), np.array([0]), np.array([0]))
        logits = np.log(np.array([0.2, 0.3, 0.5], dtype=np.float32))[:, None, None]
        observed = project_probabilities(logits, samples)
        np.testing.assert_allclose(observed[0, 1], [0.2, 0.3, 0.5])
        np.testing.assert_array_equal(observed[1, :], 0)

    def test_history_moves_into_current_grid_and_expires_at_three_seconds(self):
        observation = self.empty.copy()
        observation[1, 1] = (1, 0, 0)
        initial = self.history.update(0, observation, None)
        self.assertEqual(initial.history_frames, 0)
        self.assertEqual(initial.sources[1, 1], OBSERVED)
        motion = np.eye(3)
        motion[0, 2] = GRID_CELL_M
        view = self.history.update(1_000_000_000, self.empty, motion)
        self.assertEqual(view.history_frames, 1)
        np.testing.assert_array_equal(view.preview()[1, 2], [255, 0, 0, HISTORY])
        np.testing.assert_array_equal(view.sources[1, 1], 0)
        expired = self.history.update(3_000_000_000, self.empty, np.eye(3))
        np.testing.assert_array_equal(expired.preview(), 0)

    def test_blend_and_lost_registration(self):
        old = self.empty.copy()
        old[1, 1] = (1, 0, 0)
        current = self.empty.copy()
        current[1, 1] = (0, 1, 0)
        self.history.update(0, old, None)
        view = self.history.update(200_000_000, current, np.eye(3))
        np.testing.assert_array_equal(view.preview()[1, 1], [128, 128, 0, OBSERVED])
        view = self.history.update(400_000_000, self.empty, None)
        self.assertEqual(view.history_frames, 0)
        np.testing.assert_array_equal(view.preview(), 0)

    def test_aligned_history_can_reach_the_extended_near_edge(self):
        grid = GroundGrid(
            np.eye(3), np.zeros(5), (128, 96), width_m=0.2, far_m=0.5, near_m=0
        )
        history = ProbabilityHistory(grid, 3)
        empty = np.zeros((*grid.shape, 3), dtype=np.float32)
        current = empty.copy()
        current[2, 1] = (1, 0, 0)
        history.update(0, current, None)
        move = np.eye(3)
        move[1, 2] = -0.30
        view = history.update(200_000_000, empty, move)
        self.assertEqual(view.history_frames, 1)
        self.assertAlmostEqual(grid.y[8], 0.075)
        np.testing.assert_array_equal(view.preview()[8, 1], [255, 0, 0, HISTORY])
        np.testing.assert_array_equal(view.sources[9, 1], 0)

    def test_planning_rejects_unconfirmed_or_stale_display_history(self):
        current = self.empty.copy()
        current[1, 1, 0] = 1
        self.history.update(0, current, None)
        single = self.history.update(100_000_000, self.empty, np.eye(3))
        self.assertEqual(single.sources[1, 1], HISTORY)
        self.assertEqual(single.planning[1, 1, 0], 0)
        self.history.update(200_000_000, current, np.eye(3))
        repeated = self.history.update(300_000_000, self.empty, np.eye(3))
        self.assertEqual(repeated.sources[1, 1], HISTORY)
        self.assertEqual(repeated.planning[1, 1, 0], 1)
        stale = self.history.update(1_000_000_000, self.empty, np.eye(3))
        self.assertEqual(stale.sources[1, 1], HISTORY)
        self.assertEqual(stale.planning[1, 1, 0], 0)

    def test_ground_tracks_measure_horizontal_translation(self):
        matrix = np.array([[100.0, 0, 64], [0, 100, 68], [0, 0, 1]])
        grid = GroundGrid(matrix, np.zeros(5), (128, 96), width_m=1.2, far_m=1)
        pose = GroundPose(np.diag([1, -1, -1]), np.array([0, 0, 1]), 90, 0, 1)
        rng = np.random.default_rng(42)
        gray = rng.integers(0, 256, (96, 128), dtype=np.uint8)
        mask = np.zeros_like(gray)
        mask[12:35, 18:105] = 255
        shifted = cv2.warpAffine(gray, np.float32([[1, 0, 5], [0, 1, 0]]), (128, 96))
        before = GroundView(gray, mask, pose, np.eye(2))
        after = GroundView(shifted, mask, pose, np.eye(2))
        motion = estimate_motion(grid, before, after)
        self.assertIsNotNone(motion)
        np.testing.assert_allclose(motion[:2, 2], [GRID_CELL_M, 0], atol=0.006)
