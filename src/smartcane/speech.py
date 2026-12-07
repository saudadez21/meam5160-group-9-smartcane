"""Speak live decisions through the default audio output (e.g. Bluetooth AirPods).

A decision is spoken after it has held for a few frames. A return to straight
after a turn gets a priority confirmation. A held "stop" repeats every few seconds.
"""

import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass

PHRASES = {
    "go straight": "Straight",
    "go left": "Left",
    "go right": "Right",
    "stop": "Stop",
}
HAZARD = re.compile(r"^(obstacle|step|drop)\b\s*([0-9.]+)?")
MAX_SPEECH_AGE_S = 3.0
TURN_DECISIONS = {"go left", "go right"}
STRAIGHT_CONFIRM_FRAMES = 2
TURN_INTERRUPT_CLEAR_M = 1.2


def phrase_for(row):
    """The words to say for this frame's decision, or None for no announcement."""
    decision = row.get("decision")
    words = PHRASES.get(decision)
    if words is None:
        return None
    if decision != "stop":
        clear_m = row.get("waypoint_clear_m")
        if type(clear_m) in (int, float) and math.isfinite(clear_m) and clear_m >= 0.1:
            distance = math.floor(clear_m * 10) / 10
            unit = "meter" if distance == 1.0 else "meters"
            return f"{words}. {distance:g} {unit} clear"
        return words

    center = row.get("tof_center")
    if center:
        match = HAZARD.match(center)
        if match:
            kind = {"drop": "Drop off"}.get(match.group(1), match.group(1).capitalize())
            words += f". {kind}"
            if match.group(2):
                words += f", {float(match.group(2)):.1f} meters"
    return words


def fresh_announcement(speech, queued_s=0.0):
    """Return a usable announcement from a live frame, including local queue time."""
    if not isinstance(speech, dict):
        return None
    age = speech.get("age_s")
    event_id = speech.get("id")
    text = speech.get("text")
    decision = speech.get("decision")
    if (
        type(age) in (int, float)
        and 0 <= age <= MAX_SPEECH_AGE_S - queued_s
        and type(event_id) is int
        and event_id > 0
        and isinstance(text, str)
        and 0 < len(text) <= 256
        and isinstance(decision, str)
        and decision in PHRASES
    ):
        return speech
    return None


@dataclass(frozen=True)
class SpeechCue:
    text: str
    interrupt: bool = False


class SpeechPolicy:
    """Decide when to speak. Pure logic: feed it one row per frame."""

    def __init__(self, stable_frames=3, stop_repeat_s=4.0):
        self.stable_frames = stable_frames
        self.stop_repeat_s = stop_repeat_s
        self.candidate = None
        self.count = 0
        self.spoken = None
        self.spoken_at = None

    def update(self, row, now_s):
        decision = row.get("decision")
        if decision == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = decision, 1
        corrected = decision == "go straight" and self.spoken in TURN_DECISIONS
        required_frames = (
            min(STRAIGHT_CONFIRM_FRAMES, self.stable_frames)
            if corrected
            else self.stable_frames
        )
        if decision not in PHRASES or self.count < required_frames:
            return None
        repeat = (
            decision == "stop"
            and self.spoken == "stop"
            and now_s - self.spoken_at >= self.stop_repeat_s
        )
        if decision != self.spoken or repeat:
            straight_clear_m = row.get("waypoint_straight_clear_m")
            near_turn = (
                self.spoken == "go straight"
                and decision in TURN_DECISIONS
                and type(straight_clear_m) in (float, int)
                and 0 <= straight_clear_m <= TURN_INTERRUPT_CLEAR_M
            )
            self.spoken, self.spoken_at = decision, now_s
            return SpeechCue(phrase_for(row), interrupt=corrected or near_turn)
        return None


class SpeechOutput:
    """Run the text-to-speech command in the background; never blocks the loop."""

    def __init__(self, command=None):
        self.windows_voice = command is None and sys.platform == "win32"
        self.command = list(
            command if command is not None else ("espeak-ng", "-s", "165")
        )
        self.process = None
        self.speaking_stop = False
        self.speaking_decision = None
        env = dict(os.environ)
        if sys.platform != "win32":
            env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        self.env = env

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._stop()

    def busy(self):
        return self.process is not None and self.process.poll() is None

    def _stop(self):
        if self.busy():
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def announce(self, event):
        decision = event["decision"]
        changes_direction = (
            decision == "go straight" and self.speaking_decision in TURN_DECISIONS
        ) or (decision in TURN_DECISIONS and self.speaking_decision == "go straight")
        started = self.say(
            event["text"],
            interrupt=changes_direction and event.get("interrupt") is True,
            stop=decision == "stop",
        )
        if started:
            self.speaking_decision = decision
        return started

    def say(self, text, interrupt=False, *, stop=False):
        """Start speaking text. Returns False when skipped because speech is busy."""
        if self.busy():
            if not (stop or (interrupt and not self.speaking_stop)):
                return False
            self._stop()
        command, env = [*self.command, text], self.env
        flags = 0
        if self.windows_voice:
            # Pass network text as data, outside the PowerShell command string.
            env = dict(env, SMARTCANE_SPEECH_TEXT=text)
            command = [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Add-Type -AssemblyName System.Speech; "
                "(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak("
                "$env:SMARTCANE_SPEECH_TEXT)",
            ]
            flags = subprocess.CREATE_NO_WINDOW
        self.process = subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        self.speaking_stop = stop
        return True
