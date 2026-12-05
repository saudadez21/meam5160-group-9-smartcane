import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from live_preview import LivePreview  # noqa: E402


class PreviewSpeechTest(unittest.TestCase):
    def test_nothing_spoken_yet(self):
        preview = LivePreview()
        preview.publish(1, np.zeros((8, 8, 3), np.uint8), {"decision": "unknown"})
        self.assertNotIn("spoken", preview.status())

    def test_latest_phrase_with_increasing_id(self):
        preview = LivePreview()
        preview.announce("Straight")
        preview.announce("Stop. Obstacle, 0.5 meters")
        spoken = preview.status()["spoken"]
        self.assertEqual(spoken["id"], 2)
        self.assertEqual(spoken["text"], "Stop. Obstacle, 0.5 meters")
        self.assertGreaterEqual(spoken["age_s"], 0.0)
        self.assertLess(spoken["age_s"], 1.0)

    def test_phrase_shown_before_the_first_frame(self):
        preview = LivePreview()
        preview.announce("Left")
        status = preview.status()
        self.assertIsNone(status["sequence"])
        self.assertEqual(status["spoken"]["text"], "Left")


if __name__ == "__main__":
    unittest.main()
