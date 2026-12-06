#!/usr/bin/env python3
"""View and optionally record SmartCane frames on the local computer."""

import csv
import time
from contextlib import suppress
from datetime import UTC, datetime
from queue import Empty, Queue
from threading import Event, Thread

import cv2
import numpy as np
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from smartcane.rendering import BACKGROUND, CANVAS_SIZE, render
from smartcane.speech import SpeechOutput, fresh_announcement
from smartcane.stream import MAX_MESSAGE, decode_frame

WINDOW = "SmartCane"


def receive(uri, stopped, pending):
    def publish(frame):
        with suppress(Empty):
            pending.get_nowait()
        pending.put_nowait(frame)

    while not stopped.is_set():
        try:
            with connect(
                uri,
                compression=None,
                proxy=None,
                max_size=MAX_MESSAGE,
                open_timeout=3,
                close_timeout=1,
            ) as connection:
                first_frame = True
                initial_speech_id = None
                while not stopped.is_set():
                    connection.send("next")
                    message = connection.recv(timeout=2)
                    if message != "":
                        received_at = time.monotonic()
                        frame = decode_frame(message)
                        speech = fresh_announcement(frame.metadata.get("speech"))
                        if first_frame:
                            initial_speech_id = None if speech is None else speech["id"]
                            first_frame = False
                        if speech is None or speech["id"] == initial_speech_id:
                            frame.metadata["speech"] = None
                        publish((frame, received_at))
                    else:
                        publish(None)
        except (OSError, ValueError, cv2.error, WebSocketException) as exc:
            publish(None)
            if not stopped.is_set():
                print(f"Connection to {uri} interrupted: {exc}", flush=True)
            stopped.wait(1)


class VideoRecording:
    """Store rendered frames and their original server timestamps."""

    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.session = None
        self.video = None
        self.index = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.video is not None:
            self.video.release()
            self.video = None
        if self.index is not None:
            self.index.close()
            self.index = None

    def write(self, canvas, metadata):
        session = metadata["session_id"]
        if self.session != session:
            self.close()
            started = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
            directory = self.output_dir / f"{session}_{started}"
            directory.mkdir(parents=True)
            path = directory / "demo.mp4"
            self.video = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                metadata["preview_fps"],
                CANVAS_SIZE,
            )
            if not self.video.isOpened():
                raise RuntimeError(f"Could not create {path}")
            self.index = (directory / "frames.csv").open(
                "x", newline="", encoding="utf-8"
            )
            self.writer = csv.writer(self.index)
            self.writer.writerow(
                ("video_frame", "frame_id", "frame_host_ns", "client_utc")
            )
            self.session = session
            self.count = 0
            print(f"Recording rendered video to {path}", flush=True)

        self.video.write(canvas)
        self.writer.writerow(
            (
                self.count,
                metadata["frame_id"],
                metadata["frame_host_ns"],
                datetime.now(UTC).isoformat(),
            )
        )
        self.count += 1


def run(config):
    network, settings = config["network"], config["client"]
    address = network["host"]
    if ":" in address and not address.startswith("["):
        address = f"[{address}]"
    uri = f"ws://{address}:{network['port']}/live"
    print(f"Connecting to {uri}. Press Q or Esc to quit.", flush=True)
    blank = np.full((CANVAS_SIZE[1], CANVAS_SIZE[0], 3), BACKGROUND, dtype=np.uint8)
    cv2.putText(
        blank,
        "Waiting for SmartCane",
        (310, 264),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
    pending = Queue(maxsize=1)
    stopped = Event()
    worker = Thread(target=receive, args=(uri, stopped, pending), daemon=True)
    cv2.imshow(WINDOW, blank)
    worker.start()
    speaking = settings["speak"]
    last_spoken = None
    last_frame = None
    try:
        with (
            VideoRecording(settings["output_dir"]) as recorder,
            SpeechOutput() as voice,
        ):
            while True:
                key = cv2.waitKey(15) & 0xFF
                if (
                    key in (27, ord("q"))
                    or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                ):
                    break
                try:
                    latest = pending.get_nowait()
                except Empty:
                    continue
                if latest is None:
                    cv2.imshow(WINDOW, blank)
                    continue
                frame, received_at = latest
                identity = (frame.metadata["session_id"], frame.metadata["frame_id"])
                if identity == last_frame:
                    continue
                last_frame = identity
                canvas = render(frame)
                cv2.imshow(WINDOW, canvas)
                if settings["record"] and not frame.metadata.get("replay", False):
                    recorder.write(canvas, frame.metadata)
                if speaking and (
                    speech := fresh_announcement(
                        frame.metadata.get("speech"), time.monotonic() - received_at
                    )
                ):
                    identity = (frame.metadata["session_id"], speech["id"])
                    if identity != last_spoken:
                        try:
                            if voice.say(
                                speech["text"], interrupt=speech["decision"] == "stop"
                            ):
                                last_spoken = identity
                        except OSError as exc:
                            print(f"Speech unavailable: {exc}", flush=True)
                            speaking = False
    finally:
        stopped.set()
        worker.join(timeout=5)
        cv2.destroyAllWindows()


def main(config):
    try:
        run(config)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        raise SystemExit(str(exc)) from exc
