import unittest
from types import SimpleNamespace

import numpy as np

from smartcane.pipeline import bev_frame, waypoint_overlay
from smartcane.preview import LivePreview
from smartcane.vision.waypoint import PathScore, WaypointPlan


def planner(straight_count=41):
    s = 0.05 * np.arange(straight_count)
    centers = np.stack([np.column_stack((np.full_like(s, k), s)) for k in range(5)])
    return SimpleNamespace(
        centers=centers,
        station_counts=(41, 41, straight_count, 41, 41),
        stations_m=s,
    )


PLAN = WaypointPlan(
    "go straight",
    2,
    (
        PathScore(None, None, "blocked"),
        PathScore(0.95, 1.2, "coverage"),
        PathScore(0.4, 2.0, "end"),
        PathScore(0.4, 1.5, "blocked"),
        PathScore(None, None, "coverage"),
    ),
)


class WaypointOverlayTest(unittest.TestCase):
    def test_five_paths_with_scores(self):
        data = waypoint_overlay(planner(), PLAN)
        self.assertEqual(data["selected"], 2)
        self.assertEqual(data["decision"], "go straight")
        self.assertEqual(len(data["paths"]), 5)
        straight = data["paths"][2]
        self.assertEqual(straight["curvature"], 0.0)
        self.assertEqual(straight["clear_m"], 1.6)
        self.assertEqual(straight["limit"], "end")
        self.assertEqual(len(straight["points"]), 41)
        self.assertEqual(data["paths"][0]["clear_m"], 0.0)
        self.assertIsNone(data["paths"][0]["start_m"])

    def test_overlay_carries_different_straight_and_turn_lengths(self):
        paths = waypoint_overlay(planner(straight_count=51), PLAN)["paths"]
        self.assertEqual(
            [path["length_m"] for path in paths], [2.0, 2.0, 2.5, 2.0, 2.0]
        )
        self.assertEqual([len(path["points"]) for path in paths], [41, 41, 51, 41, 41])

    def test_bev_frame(self):
        x = -1 + (np.arange(40) + 0.5) * 0.05
        y = 2.5 - (np.arange(44) + 0.5) * 0.05
        frame = bev_frame(SimpleNamespace(x=x, y=y), 640, 320)
        self.assertAlmostEqual(frame["left"], 2 / 3)
        self.assertAlmostEqual(frame["x_min_m"], -1.0)
        self.assertAlmostEqual(frame["x_max_m"], 1.0)
        self.assertAlmostEqual(frame["near_m"], 0.3)
        self.assertEqual(frame["far_m"], 2.5)

    def test_preview_status_carries_the_paths(self):
        preview = LivePreview(bev_frame={"left": 0.5})
        image = np.zeros((8, 8, 3), np.uint8)
        preview.publish(3, image, {"decision": "go straight"}, {"selected": 2})
        status = preview.status()
        self.assertEqual(status["waypoint"], {"selected": 2})
        self.assertEqual(status["bev_frame"], {"left": 0.5})
        self.assertIsNotNone(preview.jpeg(3))

    def test_lanes_policy_has_no_paths(self):
        preview = LivePreview()
        preview.publish(1, np.zeros((8, 8, 3), np.uint8), {"decision": "stop"})
        self.assertNotIn("waypoint", preview.status())


if __name__ == "__main__":
    unittest.main()
