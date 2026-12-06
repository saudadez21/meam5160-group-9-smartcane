"""Check TOML layers and command-line overrides for the unified entry point."""

import importlib.util
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from smartcane.cli import main
from smartcane.config import DEFAULT_CONFIG, load_config


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.override = self.directory / "smartcane.toml"

    def test_default_profile(self):
        config = load_config()
        self.assertEqual(config["inference"]["backend"], "npu")
        self.assertEqual(config["inference"]["policy"], "waypoint")
        self.assertEqual(config["preview"]["mode"], "websocket")
        self.assertEqual(config["preview"]["fps"], 5)
        self.assertFalse(config["tof"]["fusion"])
        self.assertFalse(config["recording"]["enabled"])

    def test_override_paths_are_relative_to_their_respective_documents(self):
        self.override.write_text(
            '[inference]\nbackend = "cpu"\ncpu_model = "other.onnx"\n',
            encoding="utf-8",
        )
        settings = load_config(self.override)["inference"]
        self.assertEqual(settings["backend"], "cpu")
        self.assertEqual(settings["cpu_model"], self.directory / "other.onnx")
        self.assertEqual(
            settings["npu_model"],
            DEFAULT_CONFIG.parents[1]
            / "models/cane_ppliteseg_640x352_night_pcq_a733.nb",
        )

    def test_reports_config_errors(self):
        for contents, error in (
            ("[unknown]\n", "unknown configuration table"),
            ("[tof]\nunknown = true\n", "unknown setting"),
            ('[inference]\ncpu_model = ["model.onnx"]\n', "invalid value"),
            ("[preview]\nport = 80000\n", "port from 1 to 65535"),
            ("[inference]\npolicy =\n", "Invalid value"),
        ):
            with self.subTest(contents=contents):
                self.override.write_text(contents, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    load_config(self.override)

    @unittest.skipUnless(
        sys.platform == "linux" and importlib.util.find_spec("websockets"),
        "The demo uses a Linux server and the stream extra",
    )
    def test_cli_overrides_keep_server_and_client_recording_independent(self):
        self.override.write_text(
            '[preview]\nhost = "192.0.2.20"\nport = 8766\n'
            '[recording]\nenabled = true\n[outputs]\nspeech = "none"\n',
            encoding="utf-8",
        )
        config_args = ["--config", str(self.override)]
        with (
            patch("smartcane.runtime.start") as start,
            patch("smartcane.client.main") as connect,
        ):
            self.assertEqual(main(["start", *config_args, "--no-record"]), 0)
            self.assertEqual(main(["connect", *config_args, "--record"]), 0)
        server_config = start.call_args.args[0]
        client_config = connect.call_args.args[0]
        self.assertEqual(server_config["preview"], client_config["network"])
        self.assertFalse(server_config["recording"]["enabled"])
        self.assertTrue(client_config["client"]["record"])
        self.assertFalse(client_config["client"]["speak"])
