"""Check ToF hazard classification, frame confirmation and the camera+ToF decision."""

import unittest
from unittest.mock import Mock

import numpy as np

from smartcane.pipeline import process_frame
from smartcane.sensors.bno085 import FrameOrientation
from smartcane.sensors.vl53l8cx import ToFFrame
from smartcane.vision.bev import GroundGrid, GroundPose, MountCalibration, lane_decision
from smartcane.vision.segmentation_common import MODEL_SIZE
from smartcane.vision.tof_hazards import (
    LaneHazard,
    classify_points,
    confirm,
    frame_hazards,
    fused_decision,
    hazards_near,
    lane_hazards,
)
from smartcane.vision.tof_projection import (
    TOF_FOV_DEG,
    TOF_RIGHT_OFFSET_M,
    camera_order,
)

NO_EVIDENCE = LaneHazard()
FLOOR = LaneHazard(floor_observed=True)


def wall_frame(distance_mm, timestamp_ns=0, status=5):
    """Every zone sees a surface at the same axial distance."""
    distance = np.full((8, 8), distance_mm, dtype=np.int16)
    return ToFFrame(
        distance,
        np.full((8, 8), status, dtype=np.uint8),
        np.ones((8, 8), dtype=np.uint8),
        timestamp_ns=timestamp_ns,
        streamcount=0,
    )


# Camera looking straight ahead (level), 0.7 m above the floor: camera x right,
# y down, z forward map to ground x right, y forward, z up.
LEVEL_POSE = GroundPose(
    np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), np.array([0, 0.7, 0]), 0, 0, 0.7
)


class ClassifyTest(unittest.TestCase):
    def test_pdr_thresholds(self):
        points = np.array(
            [
                [0, 1.0, 0.02],  # floor (tolerance 0.09 m at 1 m)
                [0, 1.0, 0.20],  # step / curb
                [0, 1.0, 0.45],  # obstacle
                [0, 1.0, -0.20],  # drop-off (below -0.14 m at 1 m)
                [0, 1.0, 0.095],  # between floor and step: unsure
                [0, 0.5, -0.10],  # below floor tolerance but above drop line: unsure
            ]
        )
        self.assertEqual(
            list(classify_points(points)),
            ["floor", "step", "obstacle", "drop", "unsure", "unsure"],
        )

    def test_floor_tolerance_grows_with_distance(self):
        far_bump = np.array([[0, 2.0, 0.12]])  # tolerance at 2 m is 0.13 m
        self.assertEqual(classify_points(far_bump)[0], "floor")


class LaneTest(unittest.TestCase):
    def test_two_zones_make_a_hazard_one_does_not(self):
        one = np.array([[0.0, 0.8, 0.5], [0.0, 1.0, 0.0]])
        self.assertEqual(lane_hazards(one)[1], NO_EVIDENCE)
        two = np.array([[0.0, 0.8, 0.5], [0.1, 0.9, 0.6], [0.5, 1.0, 0.0]])
        hazards = lane_hazards(two)
        self.assertEqual(hazards[1].kind, "obstacle")
        self.assertAlmostEqual(hazards[1].distance_m, 0.8)
        self.assertEqual(hazards[0], NO_EVIDENCE)
        self.assertEqual(hazards[2], NO_EVIDENCE)

    def test_floor_evidence_is_local_to_its_lane(self):
        points = np.array([[-0.50, 0.8, 0.0], [-0.40, 0.9, 0.0], [0.0, 1.0, 0.0]])
        self.assertEqual(lane_hazards(points), [FLOOR, NO_EVIDENCE, NO_EVIDENCE])

    def test_worst_kind_wins_and_tentative_zones_are_ignored(self):
        points = np.array(
            [[0.5, 0.6, 0.2], [0.6, 0.7, 0.2], [0.4, 1.0, -0.3], [0.5, 1.1, -0.3]]
        )
        self.assertEqual(lane_hazards(points)[2].kind, "drop")
        reliable = np.array([True, True, False, False])
        self.assertEqual(lane_hazards(points, reliable)[2].kind, "step")

    def test_hazards_beyond_range_or_outside_lanes_are_ignored(self):
        points = np.array(
            [[0, 2.0, 0.5], [0, 2.1, 0.5], [1.2, 0.8, 0.5], [1.3, 0.9, 0.5]]
        )
        self.assertEqual(lane_hazards(points), [NO_EVIDENCE] * 3)


class ConfirmTest(unittest.TestCase):
    def test_needs_two_frames_when_two_are_available(self):
        hit = [NO_EVIDENCE, LaneHazard("obstacle", 0.9, 3), NO_EVIDENCE]
        self.assertEqual(confirm([hit, [NO_EVIDENCE] * 3])[1], NO_EVIDENCE)
        near = [NO_EVIDENCE, LaneHazard("obstacle", 0.8, 2), NO_EVIDENCE]
        both = confirm([hit, near])
        self.assertEqual(both[1].kind, "obstacle")
        self.assertAlmostEqual(both[1].distance_m, 0.8)

    def test_single_frame_evidence_is_unconfirmed(self):
        hit = [LaneHazard("step", 0.7, 2), FLOOR, NO_EVIDENCE]
        self.assertEqual(confirm([hit]), [NO_EVIDENCE] * 3)
        self.assertIsNone(confirm([]))

    def test_confirmed_floor_and_empty_lanes_are_distinct(self):
        frame = [NO_EVIDENCE, FLOOR, NO_EVIDENCE]
        lanes = confirm([frame, frame])
        self.assertEqual(
            [lane.label() for lane in lanes], ["unknown", "floor", "unknown"]
        )


class DecisionTest(unittest.TestCase):
    def test_tof_vetoes_a_walkable_center(self):
        scores = [0.9, 0.9, 0.6]
        blocked = [NO_EVIDENCE, LaneHazard("obstacle", 0.8, 4), NO_EVIDENCE]
        self.assertEqual(fused_decision(scores, 0.5, [FLOOR] * 3), "go straight")
        self.assertEqual(fused_decision(scores, 0.5, blocked), "go left")
        blocked[0] = LaneHazard("step", 0.6, 2)
        self.assertEqual(fused_decision(scores, 0.5, blocked), "go right")
        blocked[2] = LaneHazard("obstacle", 1.0, 2)
        self.assertEqual(fused_decision(scores, 0.5, blocked), "stop")

    def test_drop_ahead_always_stops(self):
        drop = [NO_EVIDENCE, LaneHazard("drop", 0.7, 3), NO_EVIDENCE]
        self.assertEqual(fused_decision([1.0, 1.0, 1.0], 0.5, drop), "stop")
        self.assertEqual(fused_decision([None, 1.0, 1.0], 0.5, drop), "stop")

    def test_without_tof_it_matches_the_camera_decision(self):
        for scores in (
            [0.9, 0.2, 0.1],
            [0.1, 0.8, 0.9],
            [0.1, 0.2, 0.3],
            [0.6, 0.4, 0.9],
        ):
            self.assertEqual(
                fused_decision(scores, 0.5, None), lane_decision(scores, 0.5)
            )
        self.assertEqual(fused_decision([None, 0.9, 0.9], 0.5, None), "unknown")


class WallTest(unittest.TestCase):
    def test_level_camera_sees_wall_as_center_obstacle(self):
        hazards = frame_hazards(wall_frame(800), LEVEL_POSE)
        self.assertEqual(hazards[1].kind, "obstacle")
        self.assertAlmostEqual(hazards[1].distance_m, 0.8)

    def test_hazards_near_uses_each_frames_own_pose_and_time_window(self):
        imu, mount = Mock(), Mock()
        imu.orientation_at.return_value = FrameOrientation(
            np.array([1.0, 0, 0, 0]), 0, 0
        )
        mount.ground_pose.return_value = LEVEL_POSE
        frames = [
            wall_frame(800, 0),
            wall_frame(800, 100_000_000),
            wall_frame(800, 10**9),
        ]
        hazards, used = hazards_near(frames, 50_000_000, imu, mount)
        self.assertEqual(used, 2)  # the frame 950 ms away is outside the window
        self.assertEqual(hazards[1].kind, "obstacle")
        called = [c.args[0] for c in imu.orientation_at.call_args_list]
        self.assertEqual(called, [0, 100_000_000])
        self.assertEqual(hazards_near([], 0, imu, mount), (None, 0))


class LiveFusionTest(unittest.TestCase):
    def setUp(self):
        pitch = np.radians(35)
        s, c = np.sin(pitch), np.cos(pitch)
        camera_to_imu = np.array([[1.0, 0, 0], [0, -s, c], [0, -c, -s]])
        self.mount = MountCalibration(camera_to_imu, np.array([0.4, 0, 0.65]))
        matrix = np.array([[700.0, 0, 640], [0, 700, 360], [0, 0, 1]])
        self.grid = GroundGrid(matrix, np.zeros(5), (1280, 720))
        self.imu, self.segmenter = Mock(), Mock()
        self.imu.orientation_at.return_value = FrameOrientation(
            np.array([1.0, 0, 0, 0]), 0, 0
        )
        self.segmenter.predict.side_effect = lambda raw: (
            raw[:352, :640],
            np.zeros(MODEL_SIZE[::-1], dtype=np.uint8),  # camera: all walkable
        )
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    def run_frame(self, tof):
        extras = {}
        row, _, _, _ = process_frame(
            0,
            self.frame,
            self.imu,
            self.mount,
            self.segmenter,
            self.grid,
            0.5,
            tof=tof,
            extras=extras,
        )
        return row, extras

    def test_wall_ahead_turns_go_straight_into_stop(self):
        tof = Mock()
        # The camera looks 35 deg down; a wall 0.8 m along its axis fills the ToF.
        tof.recent_frames.return_value = [wall_frame(800, 0), wall_frame(800, 50)]
        row, extras = self.run_frame(tof)
        self.assertEqual(row["tof_frames"], 2)
        self.assertTrue(row["tof_center"].startswith("obstacle"))
        self.assertEqual(row["camera_decision"], "go straight")
        self.assertEqual(row["decision"], "stop")
        self.assertEqual(extras["tof_points"].shape[1], 3)

    def floor_frame(self, timestamp_ns):
        """Every zone's ray ends exactly on the floor (no false hazards allowed)."""
        pose = self.mount.ground_pose(np.array([1.0, 0, 0, 0]))
        step = np.tan(np.radians(TOF_FOV_DEG / 2)) / 4
        depth = np.zeros((8, 8))
        for row in range(8):
            for col in range(8):
                ray = np.array([(col - 3.5) * step, (row - 3.5) * step, 1.0])
                # camera point = ray * z + offset; ground height (z) must be 0
                up = pose.rotation[:, 2]
                offset = np.array([TOF_RIGHT_OFFSET_M, 0, 0])
                z = -((offset - pose.translation) @ up) / (ray @ up)
                depth[row, col] = z * 1000 if z > 0 else 4000
        frame = wall_frame(0, timestamp_ns)
        frame.distance_mm[:] = camera_order(np.round(depth).astype(np.int16))
        return frame

    def test_floor_only_tof_keeps_go_straight(self):
        tof = Mock()
        tof.recent_frames.return_value = [self.floor_frame(0), self.floor_frame(50)]
        row, extras = self.run_frame(tof)
        self.assertEqual(row["tof_frames"], 2)
        self.assertEqual(
            [row["tof_left"], row["tof_center"], row["tof_right"]], ["floor"] * 3
        )
        self.assertEqual(row["decision"], "go straight")
        heights = extras["tof_points"][:, 2]
        np.testing.assert_allclose(heights[np.abs(heights) < 1], 0, atol=0.005)

    def test_no_tof_frames_falls_back_to_camera(self):
        tof = Mock()
        tof.recent_frames.return_value = []
        row, _ = self.run_frame(tof)
        self.assertEqual(row["tof_frames"], 0)
        self.assertIsNone(row["tof_center"])
        self.assertEqual(row["decision"], "go straight")  # no ToF data: camera only

    def test_frames_with_only_tentative_returns_leave_lanes_unknown(self):
        tof = Mock()
        tof.recent_frames.return_value = [
            wall_frame(800, 0, status=9),
            wall_frame(800, 50, status=6),
        ]
        row, extras = self.run_frame(tof)
        self.assertEqual(row["tof_frames"], 2)
        self.assertEqual(
            [row["tof_left"], row["tof_center"], row["tof_right"]], ["unknown"] * 3
        )
        self.assertEqual(row["decision"], row["camera_decision"])
        self.assertEqual(len(extras["tof_points"]), 0)

    def test_overlay_uses_fresh_tof_and_its_own_pose(self):
        tof = Mock()
        tof.recent_frames.return_value = [wall_frame(900, 250_000_000)]
        _, extras = self.run_frame(tof)
        self.assertNotIn("tof_points", extras)

        self.imu.reset_mock()
        tof.recent_frames.return_value = [wall_frame(900, 100_000_000)]
        row, extras = self.run_frame(tof)
        self.assertIn("tof_points", extras)
        self.assertEqual(row["tof_center"], "unknown")
        self.assertEqual(self.imu.orientation_at.call_args.args, (100_000_000,))

    def test_no_tof_argument_keeps_the_old_row(self):
        row, extras = self.run_frame(None)
        self.assertIsNone(row["tof_frames"])
        self.assertEqual(row["decision"], "go straight")
        self.assertEqual(extras, {})


if __name__ == "__main__":
    unittest.main()
