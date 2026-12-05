"""Check demo configuration, frame transfer and local rendering."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from demo_config import demo_args
from demo_render import CANVAS_SIZE, render

if importlib.util.find_spec("websockets") is None:
    raise unittest.SkipTest("Install the demo extra for WebSocket tests")

from live_stream import (  # noqa: E402
    BEV_SHAPE,
    LABEL_SHAPE,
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
        payload = encode_frame(frame, 70)
        decoded = decode_frame(payload)
        self.assertEqual(decoded.image.shape, (*LABEL_SHAPE, 3))
        np.testing.assert_array_equal(decoded.labels, frame.labels)
        np.testing.assert_array_equal(decoded.bev, frame.bev)
        self.assertEqual(decoded.metadata["frame_id"], 42)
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
