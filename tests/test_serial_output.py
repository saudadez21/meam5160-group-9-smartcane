import os
import pty
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from serial_output import SerialOutput, decision_line  # noqa: E402

ROW = {"left": 0.125, "center": 0.84, "right": None, "decision": "go straight"}


class DecisionLineTest(unittest.TestCase):
    def test_camera_only(self):
        line = decision_line(214, dict(ROW, tof_frames=None))
        self.assertEqual(line, "00214,go straight,L0.12,C0.84,R-\r\n")

    def test_with_tof(self):
        row = dict(
            ROW,
            decision="stop",
            tof_frames=4,
            tof_left="clear",
            tof_center="obstacle 0.46 m",
            tof_right="step 0.98 m",
        )
        self.assertEqual(
            decision_line(7, row),
            "00007,stop,L0.12,C0.84,R-,ToF clear/obstacle 0.46 m/step 0.98 m\r\n",
        )

    def test_tof_down(self):
        row = dict(ROW, tof_frames=0, tof_center=None)
        self.assertTrue(decision_line(1, row).endswith(",ToF none\r\n"))


class SerialOutputTest(unittest.TestCase):
    def test_lines_reach_the_other_end(self):
        controller, device = pty.openpty()
        try:
            with SerialOutput(os.ttyname(device), 115200) as port:
                port.send("00001,stop,L-,C-,R-\r\n")
            self.assertEqual(os.read(controller, 100), b"00001,stop,L-,C-,R-\r\n")
        finally:
            os.close(controller)
            os.close(device)

    def test_rejects_unknown_baud(self):
        with self.assertRaises(ValueError):
            SerialOutput("/dev/null", 12345)

    def test_full_buffer_drops_instead_of_blocking(self):
        port = SerialOutput("/dev/null")
        with (
            port,
            mock.patch("serial_output.os.write", side_effect=BlockingIOError),
        ):
            port.send("00001,stop\r\n")
        self.assertEqual(port.dropped, 1)


if __name__ == "__main__":
    unittest.main()
