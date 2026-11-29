"""Hardware-free checks for the mount fit, PnP geometry, and timestamp pairing."""

import struct
import unittest

import cv2
import numpy as np
from calibrate_camera_imu import fit_extrinsics
from calibration_common import checkerboard_points
from camera_imu_geometry import Intrinsics, measure_board_pose

from smartcane.geometry import quaternion_rotation
from smartcane.sensors.bno085 import (
    ImuSample,
    decode_packet,
    feature_packet,
    match_samples,
    rotation_report,
)
from smartcane.sensors.bno085_reports import decode_motion_report, motion_reports


def roll_pitch_quaternion(roll, pitch):
    half_roll, half_pitch = np.radians([roll, pitch]) / 2
    cr, sr = np.cos(half_roll), np.sin(half_roll)
    cp, sp = np.cos(half_pitch), np.sin(half_pitch)
    return np.array([cp * cr, cp * sr, sp * cr, -sp * sr])


class MountFitTest(unittest.TestCase):
    def test_recovers_rotation_and_tip_vector_with_both_axes_varied(self):
        rotation = cv2.Rodrigues(np.array([0.37, -0.24, 0.41]))[0]
        tip = np.array([0.04, -0.12, 0.785])
        tip *= 0.795 / np.linalg.norm(tip)
        pairs = []
        for roll in (-25, -8, 10, 28):
            for pitch in (-35, -22, 3, 25):
                q = roll_pitch_quaternion(roll, pitch)
                up = quaternion_rotation(q)[2]
                pairs.append(
                    (
                        str(len(pairs)),
                        {
                            "q_wxyz": q.tolist(),
                            "up_camera": (rotation.T @ up).tolist(),
                            "height_m": float(up @ tip),
                        },
                    )
                )
        fit = fit_extrinsics(pairs)
        np.testing.assert_allclose(fit["R_ic"], rotation, atol=1e-12)
        np.testing.assert_allclose(fit["tip_to_camera_imu_m"], tip, atol=1e-12)
        self.assertLess(np.max(fit["loo_rotation_deg"]), 1e-5)
        self.assertLess(np.max(np.abs(fit["loo_height_m"])), 1e-12)

    def test_rejects_single_axis_tilt(self):
        pairs = []
        for pitch in np.linspace(-40, 15, 12):
            q = roll_pitch_quaternion(0, pitch)
            up = quaternion_rotation(q)[2]
            pairs.append(
                (
                    str(len(pairs)),
                    {
                        "q_wxyz": q.tolist(),
                        "up_camera": up.tolist(),
                        "height_m": 0.65,
                    },
                )
            )
        with self.assertRaisesRegex(ValueError, "diversity"):
            fit_extrinsics(pairs)

    def test_board_pose_returns_upward_normal_and_optical_center_height(self):
        matrix = np.array([[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]])
        intrinsics = Intrinsics(matrix, np.zeros(5), "synthetic")
        pitch = np.radians(35.0)
        s, c = np.sin(pitch), np.cos(pitch)
        rotation = np.array([[1.0, 0.0, 0.0], [0.0, -s, -c], [0.0, c, -s]])
        rvec = cv2.Rodrigues(rotation)[0]
        translation = rotation @ [-0.1, 1.0, -0.65]
        corners = cv2.projectPoints(
            checkerboard_points(), rvec, translation, matrix, intrinsics.distortion
        )[0]
        pose = measure_board_pose(corners, intrinsics)
        np.testing.assert_allclose(pose.up_camera, rotation[:, 2], atol=1e-5)
        self.assertAlmostEqual(pose.height_m, 0.65, places=5)


class ImuMatchTest(unittest.TestCase):
    def test_recording_reads_multiple_motion_reports_and_retains_raw_ticks(self):
        payload = (
            b"\xfb"
            + struct.pack("<i", 10)
            + struct.pack("<4B3h", 0x01, 8, 3, 4, 256, -512, 0)
            + b"\xfa"
            + struct.pack("<i", 2)
            + struct.pack("<4B4h", 0x08, 9, 3, 1, 0, 0, 0, 16384)
            + struct.pack("<4B4hI", 0x15, 10, 3, 0, 1, 2, 3, 9, 0xFFFFFFFF)
            + bytes([0x02, 0])
        )
        packet = decode_packet(struct.pack("<HBB", len(payload) + 4, 3, 7) + payload)
        decoded = [
            decode_motion_report(report, ref) for report, ref in motion_reports(packet)
        ]
        self.assertEqual([row["report_id"] for row in decoded], [0x01, 0x08, 0x15])
        self.assertEqual(decoded[0]["values"], [1.0, -2.0, 0.0])
        self.assertEqual(decoded[0]["reference_us"], -1000)
        self.assertEqual(decoded[1]["reference_us"], -800)
        self.assertEqual(decoded[2]["device_timestamp_raw"], 0xFFFFFFFF)
        self.assertEqual(decoded[2]["temperature_raw"], 9)
        quaternion, status = rotation_report(packet)
        np.testing.assert_array_equal(quaternion, [1, 0, 0, 0])
        self.assertEqual(status, 3)

    def test_feature_packet_uses_requested_report_rate_and_control_sequence(self):
        wire = feature_packet(0x15, 10_000, 9)
        self.assertEqual(wire[:6], bytes([21, 0, 2, 9, 0xFD, 0x15]))
        self.assertEqual(struct.unpack_from("<I", wire, 9)[0], 10_000)

    def test_decode_spidev_list(self):
        payload = bytes([0xFB, 0, 0, 0, 0, 0x08, 0, 3, 0])
        payload += struct.pack("<hhhh", 0, 0, 0, 16384)
        wire = list(struct.pack("<HBB", len(payload) + 4, 3, 0) + payload)
        quaternion, status = rotation_report(decode_packet(wire))
        np.testing.assert_array_equal(quaternion, [1, 0, 0, 0])
        self.assertEqual(status, 3)

    def test_average_resolves_quaternion_sign(self):
        center = 1_000_000_000
        q = roll_pitch_quaternion(-15, 30)
        samples = [
            ImuSample(center + i * 20_000_000, (-1) ** i * q, 3) for i in range(-8, 9)
        ]
        match = match_samples(samples, center)
        self.assertAlmostEqual(abs(match.quaternion @ q), 1.0)
        self.assertEqual(match.nearest_ns, 0)
        with self.assertRaisesRegex(ValueError, "around the camera frame"):
            match_samples(samples[:8], center)

    def test_rejects_movement_during_frame_window(self):
        center = 1_000_000_000
        samples = [
            ImuSample(center + i * 20_000_000, roll_pitch_quaternion(i, 0), 3)
            for i in range(-8, 9)
        ]
        with self.assertRaisesRegex(ValueError, "Hold the cane still"):
            match_samples(samples, center)


if __name__ == "__main__":
    unittest.main()
