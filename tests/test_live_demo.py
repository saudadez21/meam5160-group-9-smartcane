"""Check demo configuration, frame transfer and local rendering."""

import importlib.util
import unittest
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event, Thread

import numpy as np
from demo_config import demo_args
from demo_render import CANVAS_SIZE, render

if importlib.util.find_spec("websockets") is None:
    raise unittest.SkipTest("Install the demo extra for WebSocket tests")

from live_client import receive  # noqa: E402
from live_stream import (  # noqa: E402
    BEV_SHAPE,
    HEADER,
    LABEL_SHAPE,
    LEGACY_BEV_SHAPE,
    StreamFrame,
    StreamServer,
    decode_frame,
    encode_frame,
)
from websockets.sync.client import connect  # noqa: E402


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
    def test_configuration_is_shared_but_recording_flags_are_independent(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "demo.toml"
            path.write_text(
                '[network]\nhost = "192.0.2.100"\nport = 8766\n'
                "[server]\nrecord = true\n[client]\nspeak = false\n",
                encoding="utf-8",
            )
            server = demo_args("server", ["--config", str(path), "--no-record"])
            client = demo_args("client", ["--config", str(path), "--record"])
        self.assertEqual(server["network"], client["network"])
        self.assertFalse(server["server"]["tof_fusion"])
        self.assertFalse(server["server"]["record"])
        self.assertTrue(client["client"]["record"])
        self.assertFalse(client["client"]["speak"])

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
