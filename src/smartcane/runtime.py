"""Connect frame sources, navigation, and real-time outputs."""

import csv
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from importlib.resources import files
from threading import Event

import numpy as np

from smartcane.calibration.web import preview_server
from smartcane.config import device_args
from smartcane.pipeline import (
    Navigation,
    bev_frame,
    bev_panel,
    draw_tof,
    preview_frame,
    print_frame,
)
from smartcane.preview import LivePreview, ToFPreview
from smartcane.recording.capture import run as record
from smartcane.recording.feed import CaptureFeed
from smartcane.recording.reader import RecordedSession
from smartcane.sensors.capture import CameraFrames, imu_stream
from smartcane.serial_output import SerialOutput, decision_line
from smartcane.speech import MAX_SPEECH_AGE_S, SpeechOutput, SpeechPolicy
from smartcane.vision.segmentation_common import MODEL_SIZE, overlay


class Presenter:
    def __init__(self, stack, config, nav, tof, started, *, replay=False):
        self.nav = nav
        self.preview = config["preview"]
        self.output = config["outputs"]
        self.started = started
        self.replay = replay
        self.session_id = started.strftime("%Y%m%dT%H%M%S.%fZ")
        self.next_preview = 0
        self.web = self.socket = self.serial = self.voice = None
        self.speech = None
        self.speech_id = 0
        self.board_spoken_id = 0
        self.spoken_at = 0.0
        self.policy = SpeechPolicy()
        self.encoder = None
        if self.preview["mode"] == "websocket":
            from smartcane.stream import StreamServer, encode_frame

            self.encoder = encode_frame
            self.socket = stack.enter_context(
                StreamServer(self.preview["bind"], self.preview["port"])
            )
            host, port = self.preview["bind"], self.preview["port"]
            print(f"Listening on {host}:{port}/live", flush=True)
        elif self.preview["mode"] == "web":
            self.web_grid = nav.display_grid if nav.probability_bev else nav.grid
            self.web = LivePreview(tof, bev_frame(self.web_grid, MODEL_SIZE[0], 320))
            page = files("smartcane").joinpath("live_bev.html").read_bytes()
            stack.enter_context(
                preview_server(
                    self.web,
                    self.preview["bind"],
                    self.preview["port"],
                    page,
                    1 / self.preview["fps"],
                    allow_save=False,
                )
            )
        if self.output["speech"] == "board":
            self.voice = stack.enter_context(SpeechOutput())
        if self.output["serial"] and not replay:
            self.serial = stack.enter_context(
                SerialOutput(self.output["serial"], self.output["baud"])
            )

    def wants_frame(self, stamp):
        return (
            self.web is not None or self.socket is not None
        ) and stamp >= self.next_preview

    def present(self, number, stamp, result):
        row, image, labels, lookup, extras = result
        if self.serial is not None:
            self.serial.send(decision_line(number, row))
        if self.socket is None and self.web is None:
            print_frame(number, row)
        now = time.monotonic()
        if self.output["speech"] != "none":
            cue = self.policy.update(row, now)
            if cue is not None:
                self.speech_id += 1
                self.spoken_at = now
                self.speech = {
                    "id": self.speech_id,
                    "text": cue.text,
                    "decision": row["decision"],
                    "interrupt": cue.interrupt,
                }
            elif self.speech is not None and (
                self.speech["decision"] != row["decision"]
                or now - self.spoken_at > MAX_SPEECH_AGE_S
            ):
                self.speech = None
            if (
                self.voice is not None
                and self.speech is not None
                and self.speech_id != self.board_spoken_id
                and self.voice.announce(self.speech)
            ):
                self.board_spoken_id = self.speech_id

        if extras is None:
            return
        interval = round(1e9 / self.preview["fps"])
        self.next_preview = (
            max(self.next_preview + interval, stamp)
            if self.next_preview
            else stamp + interval
        )
        if self.socket is not None:
            frame = preview_frame(
                self.nav,
                result,
                {
                    "session_id": self.session_id,
                    "started_utc": self.started.isoformat(),
                    "frame_id": number,
                    "frame_host_ns": stamp,
                    "preview_fps": self.preview["fps"],
                    "replay": self.replay,
                    "speech": (
                        dict(self.speech, age_s=now - self.spoken_at)
                        if self.speech is not None and self.output["speech"] == "client"
                        else None
                    ),
                },
            )
            self.socket.publish(self.encoder(frame, self.preview["jpeg_quality"]))
        elif self.web is not None:
            probabilities = extras.get("bev_probabilities")
            bev = bev_panel(
                self.web_grid,
                lookup,
                image,
                labels,
                self.preview["bev_image"],
                probabilities=probabilities,
            )
            if "tof_points" in extras:
                draw_tof(bev, self.web_grid, extras["tof_points"])
            if probabilities is not None:
                row = dict(row, bev_history_frames=extras["bev_history_frames"])
            self.web.publish(
                number,
                np.hstack((overlay(image, labels), bev)),
                row,
                extras.get("waypoint"),
            )


@contextmanager
def capture_with_recording(args):
    stop = Event()
    args.feed = CaptureFeed()
    with ThreadPoolExecutor(max_workers=1) as worker:
        recording = worker.submit(record, args, stop=stop)
        try:
            yield args.feed, recording
        finally:
            stop.set()
            recording.result()


def start(config, *, seconds=None):
    args = device_args(config)
    args.seconds = seconds
    args.record_tof = config["tof"]["record"]
    started = datetime.now(UTC)
    record_session = config["recording"]["enabled"]
    fusion = config["tof"]["fusion"]
    with ExitStack() as stack:
        nav = Navigation(stack, config["inference"], args.intrinsics, args.mount)
        recording = None
        if record_session:
            args.output = config["recording"]["output_dir"] / started.strftime(
                "%Y%m%dT%H%M%S.%fZ"
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            camera, recording = stack.enter_context(capture_with_recording(args))
            imu = camera
        else:
            imu = stack.enter_context(imu_stream(args))
            camera = stack.enter_context(CameraFrames(args.camera))

        tof = None
        if fusion:
            if record_session and args.record_tof:
                tof = camera
            else:
                tof = stack.enter_context(
                    ToFPreview(args.tof_bus, frequency_hz=args.tof_hz)
                )
        presenter = Presenter(stack, config, nav, tof, started)
        log = config["outputs"]["log"]
        log_file = (
            stack.enter_context(log.open("x", encoding="utf-8", newline=""))
            if log
            else None
        )
        logger = None
        deadline = None if seconds is None else time.monotonic() + seconds
        stamp, number = -1, 0
        decisions = None
        while True:
            if recording is not None:
                if recording.done():
                    break
            elif deadline is not None and time.monotonic() >= deadline:
                break
            captured = camera.latest(after_ns=stamp)
            if captured is None:
                continue
            stamp, image = captured
            result = nav.process(
                stamp, image, imu, tof, preview=presenter.wants_frame(stamp)
            )
            row = result[0]
            if log_file is not None:
                if logger is None:
                    logger = csv.DictWriter(log_file, fieldnames=list(row))
                    logger.writeheader()
                logger.writerow(row)
                log_file.flush()
            if record_session:
                if decisions is None:
                    output = stack.enter_context(
                        (args.output / "decisions.csv").open(
                            "x", encoding="utf-8", newline=""
                        )
                    )
                    decisions = csv.DictWriter(output, fieldnames=["frame_id", *row])
                    decisions.writeheader()
                decisions.writerow(dict(row, frame_id=number))
            presenter.present(number, stamp, result)
            number += 1


def replay(config, directory, *, start_at=0.0, seconds=None):
    fusion = config["tof"]["fusion"]
    source = RecordedSession(directory, tof=fusion)
    with ExitStack() as stack:
        nav = Navigation(stack, config["inference"], source.intrinsics, source.mount)
        presenter = Presenter(
            stack,
            config,
            nav,
            source if fusion else None,
            datetime.now(UTC),
            replay=True,
        )
        if presenter.socket is not None:
            print("Waiting for a WebSocket viewer. Press Ctrl+C to stop.", flush=True)
            while not presenter.socket.viewer_ready.wait(0.25):
                pass
        played = False
        for number, (stamp, image) in enumerate(
            source.camera_frames(start=start_at, seconds=seconds, realtime=True)
        ):
            played = True
            result = nav.process(
                stamp,
                image,
                source,
                source if fusion else None,
                preview=presenter.wants_frame(stamp),
                recorded=True,
            )
            presenter.present(number, stamp, result)
        if not played:
            raise ValueError("No camera frames in the requested replay range")
        if presenter.socket is not None:
            # Give the client time to request the final frame before ending the session.
            time.sleep(1 / presenter.preview["fps"])
