"""Check the live runners' defaults and TOML/CLI override behavior."""

import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from live_config import ROOT, parse_live_args


class LiveConfigTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.override = Path(directory) / "demo.toml"

    def test_backends_use_their_default_files(self):
        cpu = parse_live_args("CPU", [])
        npu = parse_live_args("NPU", [])
        self.assertEqual(cpu.model, ROOT / "models/cane_ppliteseg_640x352.onnx")
        self.assertEqual(
            npu.model, ROOT / "models/cane_ppliteseg_640x352_night_pcq_a733.nb"
        )
        self.assertEqual(npu.library, ROOT / "third_party/viplite/smartcane-viplite.so")
        self.assertIsNone(npu.view)
        self.assertFalse(npu.tof)

    def test_custom_file_overrides_defaults_and_resolves_paths_from_repo(self):
        self.override.write_text(
            'model = "models/day.nb"\nview = 8080\npolicy = "waypoint"\n'
            'tof = true\nint_line = "/dev/gpiochip0:16"\n',
            encoding="utf-8",
        )
        args = parse_live_args("NPU", ["--config", str(self.override)])
        self.assertEqual(args.model, ROOT / "models/day.nb")
        self.assertEqual(args.mount, ROOT / "results/calibration/camera_imu.npz")
        self.assertEqual(args.int_line, ("/dev/gpiochip0", 16))
        self.assertEqual(args.view, 8080)
        self.assertEqual(args.policy, "waypoint")
        self.assertTrue(args.tof)

    def test_cli_options_override_configuration(self):
        self.override.write_text("view = 8080\ntof = true\n", encoding="utf-8")
        args = parse_live_args(
            "NPU",
            [
                "--config",
                str(self.override),
                "--view",
                "8081",
                "--no-tof",
                "--model",
                "models/other.nb",
            ],
        )
        self.assertEqual(args.view, 8081)
        self.assertFalse(args.tof)
        self.assertEqual(args.model, Path("models/other.nb"))

    def test_reports_config_errors(self):
        for contents, error in (
            ("toff = true\n", "unknown setting"),
            ('model = ["model.nb"]\n', "must be a string"),
            ("view = 80000\n", "must be a port"),
            ("policy =\n", "Invalid value"),
        ):
            with self.subTest(contents=contents):
                self.override.write_text(contents, encoding="utf-8")
                with (
                    redirect_stderr(StringIO()) as output,
                    self.assertRaises(SystemExit),
                ):
                    parse_live_args("NPU", ["--config", str(self.override)])
                self.assertIn(error, output.getvalue())
