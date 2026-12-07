import unittest

from smartcane.speech import (
    SpeechCue,
    SpeechOutput,
    SpeechPolicy,
    fresh_announcement,
    phrase_for,
)


def feed(policy, decisions, start=0.0, step=0.1, **extra):
    said = []
    for i, decision in enumerate(decisions):
        cue = policy.update(dict(extra, decision=decision), start + i * step)
        if cue is not None:
            said.append(cue.text)
    return said


class PhraseTest(unittest.TestCase):
    def test_directions(self):
        self.assertEqual(phrase_for({"decision": "go left"}), "Left")
        self.assertIsNone(phrase_for({"decision": "unknown"}))

    def test_direction_includes_selected_clear_distance(self):
        self.assertEqual(
            phrase_for({"decision": "go left", "waypoint_clear_m": 1.29}),
            "Left. 1.2 meters clear",
        )
        self.assertEqual(
            phrase_for({"decision": "go straight", "waypoint_clear_m": 1.0}),
            "Straight. 1 meter clear",
        )

    def test_clear_distance_is_omitted_for_stop_or_missing_measurement(self):
        self.assertEqual(
            phrase_for({"decision": "stop", "waypoint_clear_m": 1.2}), "Stop"
        )
        self.assertEqual(
            phrase_for({"decision": "go right", "waypoint_clear_m": float("nan")}),
            "Right",
        )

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

    def test_return_to_straight_reports_distance_after_two_frames(self):
        for turn in ("go left", "go right"):
            with self.subTest(turn=turn):
                policy = SpeechPolicy()
                feed(policy, [turn] * 3, waypoint_clear_m=1.2)
                row = {"decision": "go straight", "waypoint_clear_m": 1.5}
                self.assertIsNone(policy.update(row, 0.3))
                self.assertIsNone(policy.update({"decision": turn}, 0.4))
                self.assertIsNone(policy.update(row, 0.5))
                self.assertEqual(
                    policy.update(row, 0.6),
                    SpeechCue("Straight. 1.5 meters clear", True),
                )
                self.assertIsNone(policy.update(row, 0.7))

    def test_stable_turn_only_interrupts_straight_with_limited_clearance(self):
        for clear_m, interrupt in ((1.2, True), (1.21, False), (None, False)):
            with self.subTest(clear_m=clear_m):
                policy = SpeechPolicy()
                feed(policy, ["go straight"] * 3)
                row = {
                    "decision": "go right",
                    "waypoint_clear_m": 1.5,
                    "waypoint_straight_clear_m": clear_m,
                }
                self.assertIsNone(policy.update(row, 0.3))
                self.assertIsNone(policy.update(row, 0.4))
                self.assertEqual(
                    policy.update(row, 0.5),
                    SpeechCue("Right. 1.5 meters clear", interrupt),
                )

    def test_clearance_changes_do_not_repeat_the_same_direction(self):
        policy = SpeechPolicy()
        self.assertEqual(
            feed(policy, ["go left"] * 4, waypoint_clear_m=1.2),
            ["Left. 1.2 meters clear"],
        )
        self.assertEqual(
            feed(policy, ["go left"] * 8, start=1.0, waypoint_clear_m=1.4), []
        )

    def test_held_stop_repeats(self):
        policy = SpeechPolicy(stop_repeat_s=4.0)
        said = feed(policy, ["stop"] * 100)  # 10 s at 10 FPS
        self.assertEqual(said, ["Stop", "Stop", "Stop"])

    def test_unknown_never_spoken(self):
        policy = SpeechPolicy()
        self.assertEqual(feed(policy, ["unknown"] * 20), [])


class AnnouncementTest(unittest.TestCase):
    def test_expiration_includes_time_spent_waiting_on_client(self):
        event = {"id": 1, "text": "Left", "decision": "go left", "age_s": 2.75}
        self.assertEqual(fresh_announcement(event, queued_s=0.20), event)
        self.assertIsNone(fresh_announcement(event, queued_s=0.35))
        self.assertIsNone(fresh_announcement(dict(event, age_s=float("nan"))))
        self.assertIsNone(fresh_announcement(dict(event, decision=[])))


class OutputTest(unittest.TestCase):
    def test_busy_skips_and_interrupt_replaces(self):
        with SpeechOutput(command=["sleep"]) as out:
            self.assertTrue(out.say("2"))
            self.assertFalse(out.say("2"))
            self.assertTrue(out.say("0", interrupt=True))

    def test_correction_interrupts_turn_and_stop_has_priority(self):
        with SpeechOutput(command=["sleep"]) as out:
            turn = {"decision": "go left", "text": "2"}
            straight = {"decision": "go straight", "text": "2", "interrupt": True}
            stop = {"decision": "stop", "text": "2"}
            self.assertTrue(out.announce(turn))
            self.assertTrue(out.announce(straight))
            self.assertTrue(out.announce(stop))
            stop_process = out.process
            self.assertFalse(out.announce(straight))
            self.assertIs(out.process, stop_process)

    def test_priority_turn_interrupts_straight_but_waits_for_other_turn_or_stop(self):
        with SpeechOutput(command=["sleep"]) as out:
            straight = {"decision": "go straight", "text": "2"}
            left = {"decision": "go left", "text": "2", "interrupt": True}
            right = dict(left, decision="go right")
            self.assertTrue(out.announce(straight))
            self.assertTrue(out.announce(left))
            self.assertFalse(out.announce(right))
            self.assertTrue(out.announce({"decision": "stop", "text": "2"}))
            self.assertFalse(out.announce(right))


if __name__ == "__main__":
    unittest.main()
