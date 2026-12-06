import unittest
from collections import deque

import numpy as np
from offline_replay.cache import pack_labels, unpack_labels
from offline_replay.height import floor_fit, update_height
from offline_replay.walls import fit_window, occupied_band


class OfflineReplayTests(unittest.TestCase):
    def test_label_cache_round_trip(self):
        labels = np.tile(np.arange(640, dtype=np.uint8) % 3, (352, 1))
        packed = pack_labels(labels)
        np.testing.assert_array_equal(unpack_labels(packed), labels)

    def test_ground_votes_and_lower_only_plane(self):
        near = np.array(
            [[x, y, -0.05] for x in (-0.2, 0.0, 0.2) for y in (0.45, 0.65, 0.85)]
        )
        lower = near + [0, 0.82, -0.20]
        all_points = np.vstack((near, lower))
        selected = np.r_[np.ones(len(near), bool), np.zeros(len(lower), bool)]
        estimate, label = floor_fit(all_points, selected)
        self.assertEqual(label, "near plane")
        recent = deque()
        for stamp in (0, 100_000_000):
            self.assertIsNone(update_height(recent, stamp, estimate))
        self.assertAlmostEqual(update_height(recent, 200_000_000, estimate), 0.05)
        self.assertIsNone(update_height(recent, 300_000_000, None))
        self.assertIsNone(floor_fit(lower, np.ones(len(lower), bool))[0])

    def test_nearby_wall_repeats_but_moving_cluster_does_not(self):
        rng = np.random.default_rng(98)
        t = np.repeat(np.arange(0, 1.9, 0.10), 12)
        along = np.tile(np.linspace(-0.68, 0.68, 12), 19)
        z = 0.38 + np.tile(np.linspace(-0.18, 0.20, 12), 19)
        fixed = np.column_stack((along, np.ones(len(t)), z))
        observer = np.column_stack((t * 0.5, t * 0, t * 0 + 0.6))
        depth = np.full(len(t), 1.2)
        accepted = fit_window(fixed, t, observer, depth, rng)
        cells, confirmed = occupied_band(accepted)
        self.assertGreater(len(cells), 5)
        self.assertEqual(cells.keys(), confirmed.keys())
        self.assertTrue(all(len(votes) >= 3 for votes in cells.values()))
        moving = fixed.copy()
        moving[:, 0] = along * 0.20 + 1.25 * t
        self.assertFalse(fit_window(moving, t, observer, depth, rng))


if __name__ == "__main__":
    unittest.main()
