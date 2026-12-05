import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from speech_output import SpeechOutput, SpeechPolicy, phrase_for  # noqa: E402


def feed(policy, decisions, start=0.0, step=0.1, **extra):
    said = []
    for i, decision in enumerate(decisions):
        words = policy.update(dict(extra, decision=decision), start + i * step)
        if words:
            said.append(words)
    return said


class PhraseTest(unittest.TestCase):
    def test_directions(self):
        self.assertEqual(phrase_for({"decision": "go left"}), "Left")
        self.assertIsNone(phrase_for({"decision": "unknown"}))

    def test_stop_with_tof_obstacle(self):
        row = {"decision": "stop", "tof_center": "obstacle 0.46 m"}
        self.assertEqual(phrase_for(row), "Stop. Obstacle, 0.5 meters")

    def test_stop_with_drop(self):
        row = {"decision": "stop", "tof_center": "drop 1.20 m"}
        self.assertEqual(phrase_for(row), "Stop. Drop off, 1.2 meters")

    def test_stop_with_clear_tof(self):
        row = {"decision": "stop", "tof_center": "clear"}
        self.assertEqual(phrase_for(row), "Stop")


class PolicyTest(unittest.TestCase):
    def test_flicker_is_silent(self):
        policy = SpeechPolicy()
        self.assertEqual(feed(policy, ["go right", "stop"] * 10), [])

    def test_speaks_once_when_stable(self):
        policy = SpeechPolicy()
        self.assertEqual(feed(policy, ["go straight"] * 30), ["Straight"])

    def test_change_is_spoken(self):
        policy = SpeechPolicy()
        said = feed(policy, ["go straight"] * 5 + ["go left"] * 5)
        self.assertEqual(said, ["Straight", "Left"])

    def test_held_stop_repeats(self):
        policy = SpeechPolicy(stop_repeat_s=4.0)
        said = feed(policy, ["stop"] * 100)  # 10 s at 10 FPS
        self.assertEqual(said, ["Stop", "Stop", "Stop"])

    def test_unknown_never_spoken(self):
        policy = SpeechPolicy()
        self.assertEqual(feed(policy, ["unknown"] * 20), [])


class OutputTest(unittest.TestCase):
    def test_busy_skips_and_interrupt_replaces(self):
        with SpeechOutput(command=["sleep"]) as out:
            self.assertTrue(out.say("2"))
            self.assertFalse(out.say("2"))
            self.assertTrue(out.say("0", interrupt=True))


if __name__ == "__main__":
    unittest.main()
