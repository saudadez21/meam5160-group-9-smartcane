"""Check demo configuration, frame transfer and local rendering."""

import importlib.util
import unittest
from dataclasses import replace
from queue import Queue
from threading import Event, Thread

import numpy as np

from smartcane.rendering import CANVAS_SIZE, render

if importlib.util.find_spec("websockets") is None:
    raise unittest.SkipTest("Install the stream extra for WebSocket tests")

from websockets.sync.client import connect  # noqa: E402

from smartcane.client import receive  # noqa: E402
from smartcane.stream import (  # noqa: E402
    BEV_SHAPE,
    HEADER,
    LABEL_SHAPE,
    LEGACY_BEV_SHAPE,
    PROBABILITY_BEV_SHAPE,
    StreamFrame,
    StreamServer,
    decode_frame,
    encode_frame,
)


def demo_frame():
    labels = np.arange(np.prod(LABEL_SHAPE)).reshape(LABEL_SHAPE) % 3
    return StreamFrame(
        {
            "session_id": "20261205T190000.000000Z",
            "preview_fps": 5,
            "frame_id": 42,
            "frame_host_ns": 12345,
            "decision": "go straight",
        },
        np.full((*LABEL_SHAPE, 3), 70, dtype=np.uint8),
        labels.astype(np.uint8),
        np.full(BEV_SHAPE, 255, dtype=np.uint8),
    )


class DemoTest(unittest.TestCase):
    def test_wire_frame_keeps_model_resolution_and_lossless_labels(self):
        frame = demo_frame()
        extra_rows = BEV_SHAPE[0] - LEGACY_BEV_SHAPE[0]
        frame.bev[:extra_rows] = 0
        payload = encode_frame(frame, 70)
        decoded = decode_frame(payload)
        self.assertEqual(decoded.image.shape, (*LABEL_SHAPE, 3))
        np.testing.assert_array_equal(decoded.labels, frame.labels)
        np.testing.assert_array_equal(decoded.bev, frame.bev)
        self.assertEqual(decoded.metadata["frame_id"], 42)
        canvas = render(decoded)
        self.assertEqual(canvas.shape, (*CANVAS_SIZE[::-1], 3))
        self.assertGreater(int(canvas[64, 600, 1]), int(canvas[64, 600, 0]))
        with self.assertRaises(ValueError):
            decode_frame(payload[:-1])

    def test_client_displays_the_old_projection_extent_as_unknown_above_it(self):
        frame = demo_frame()
        frame.bev.fill(0)
        message = encode_frame(frame, 70)
        header_size, jpeg_size, label_size = HEADER.unpack_from(message)
        header_end = HEADER.size + header_size
        header = message[HEADER.size : header_end].replace(
            b'"version":2', b'"version":1'
        )
        bev_start = header_end + jpeg_size + label_size
        legacy_size = LEGACY_BEV_SHAPE[0] * LEGACY_BEV_SHAPE[1]
        legacy = (
            message[: HEADER.size]
            + header
            + message[header_end:bev_start]
            + message[-legacy_size:]
        )

        restored = decode_frame(legacy).bev
        np.testing.assert_array_equal(restored[-LEGACY_BEV_SHAPE[0] :], 0)
        np.testing.assert_array_equal(restored[: -LEGACY_BEV_SHAPE[0]], 255)

    def test_wire_frame_preserves_probability_and_visibility(self):
        probabilities = np.zeros(PROBABILITY_BEV_SHAPE, dtype=np.uint8)
        probabilities[3, 4] = [229, 16, 10, 2]
        frame = replace(demo_frame(), bev_probabilities=probabilities)
        payload = encode_frame(frame, 70)
        decoded = decode_frame(payload)
        np.testing.assert_array_equal(decoded.bev, frame.bev)
        np.testing.assert_array_equal(decoded.bev_probabilities, probabilities)
        self.assertEqual(render(decoded).shape, (*CANVAS_SIZE[::-1], 3))
        with self.assertRaises(ValueError):
            decode_frame(payload[:-1])

    def test_slow_viewer_receives_only_the_latest_frame(self):
        try:
            server = StreamServer("127.0.0.1", 0)
        except PermissionError as exc:
            self.skipTest(f"Loopback listener unavailable: {exc}")
        with server:
            port = server.server.socket.getsockname()[1]
            with connect(
                f"ws://127.0.0.1:{port}/live", proxy=None, close_timeout=1
            ) as ws:
                server.publish(b"first")
                server.publish(b"latest")
                ws.send("next")
                self.assertEqual(ws.recv(timeout=2), b"latest")
                server.publish(b"next frame")
                ws.send("next")
                self.assertEqual(ws.recv(timeout=2), b"next frame")

    def test_client_skips_speech_from_first_snapshot_and_accepts_new_event(self):
        try:
            server = StreamServer("127.0.0.1", 0)
        except PermissionError as exc:
            self.skipTest(f"Loopback listener unavailable: {exc}")
        port = server.server.socket.getsockname()[1]
        stopped = Event()
        pending = Queue(maxsize=1)
        worker = Thread(
            target=receive, args=(f"ws://127.0.0.1:{port}/live", stopped, pending)
        )
        with server:
            frame = demo_frame()
            frame.metadata["decision"] = "go left"
            event = {
                "id": 1,
                "text": "Left. 1.2 meters clear",
                "decision": "go left",
                "age_s": 0.1,
            }
            frame.metadata["speech"] = event
            server.publish(encode_frame(frame, 70))
            worker.start()
            try:
                received, _ = pending.get(timeout=3)
                self.assertIsNone(received.metadata["speech"])
                frame.metadata["frame_id"] += 1
                event["id"] += 1
                server.publish(encode_frame(frame, 70))
                received, _ = pending.get(timeout=3)
                self.assertEqual(received.metadata["speech"], event)
            finally:
                stopped.set()
                worker.join(timeout=5)
            self.assertFalse(worker.is_alive())
