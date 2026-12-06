"""Encode one frame per WebSocket message and serve the latest frame on demand."""

import json
import re
import struct
import zlib
from dataclasses import dataclass
from threading import Condition, Thread

import cv2
import numpy as np
from demo_config import DISPLAY_FAR_M
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from smartcane.vision.bev import GRID_CELL_M, GRID_FAR_M, GRID_NEAR_M, UNKNOWN
from smartcane.vision.segmentation_common import MODEL_SIZE
from smartcane.vision.waypoint import PLANNING_WIDTH_M

VERSION = 2
MAX_MESSAGE = 1024 * 1024
LABEL_SHAPE = MODEL_SIZE[::-1]
BEV_SHAPE = (
    round((DISPLAY_FAR_M - GRID_NEAR_M) / GRID_CELL_M),
    round(PLANNING_WIDTH_M / GRID_CELL_M),
)
LEGACY_BEV_SHAPE = (round((GRID_FAR_M - GRID_NEAR_M) / GRID_CELL_M), BEV_SHAPE[1])
SESSION_ID = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z", re.ASCII)
HEADER = struct.Struct("!III")


@dataclass(frozen=True)
class StreamFrame:
    metadata: dict
    image: np.ndarray
    labels: np.ndarray
    bev: np.ndarray


def encode_frame(frame, quality):
    if frame.bev.shape != BEV_SHAPE:
        raise ValueError("Unexpected display BEV shape")
    ok, jpeg = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode the display camera frame")
    meta = json.dumps(dict(frame.metadata, version=VERSION), separators=(",", ":"))
    header = meta.encode("utf-8")
    labels = zlib.compress(frame.labels.tobytes(), level=1)
    return b"".join(
        (
            HEADER.pack(len(header), jpeg.nbytes, len(labels)),
            header,
            jpeg.tobytes(),
            labels,
            frame.bev.tobytes(),
        )
    )


def decode_frame(message):
    if not isinstance(message, bytes) or not HEADER.size <= len(message) <= MAX_MESSAGE:
        raise ValueError("Expected a binary frame within the message size limit")
    meta_size, jpeg_size, label_size = HEADER.unpack_from(message)
    jpeg_start = HEADER.size + meta_size
    label_start = jpeg_start + jpeg_size
    bev_start = label_start + label_size
    if not all((meta_size, jpeg_size, label_size)) or bev_start >= len(message):
        raise ValueError("Invalid frame payload lengths")
    meta = json.loads(message[HEADER.size : jpeg_start])
    if not isinstance(meta, dict) or meta.get("version") not in (1, VERSION):
        raise ValueError("Unsupported frame metadata version")
    bev_shape = BEV_SHAPE if meta["version"] == VERSION else LEGACY_BEV_SHAPE
    if len(message) - bev_start != bev_shape[0] * bev_shape[1]:
        raise ValueError("Unexpected display BEV size")
    session = meta.get("session_id")
    if not isinstance(session, str) or not SESSION_ID.fullmatch(session):
        raise ValueError("Invalid session ID")
    for key in ("frame_id", "frame_host_ns"):
        if type(meta.get(key)) is not int or meta[key] < 0:
            raise ValueError(f"Invalid {key}")
    fps = meta.get("preview_fps")
    if type(fps) not in (int, float) or not 0 < fps <= 25:
        raise ValueError("Invalid preview rate")
    if meta.get("decision") not in (
        "go left",
        "go right",
        "go straight",
        "stop",
        "unknown",
    ):
        raise ValueError("Invalid frame decision")

    size = LABEL_SHAPE[0] * LABEL_SHAPE[1]
    inflater = zlib.decompressobj()
    try:
        labels = inflater.decompress(message[label_start:bev_start], size + 1)
    except zlib.error as exc:
        raise ValueError("Could not decode the label map") from exc
    if len(labels) != size or not inflater.eof or inflater.unused_data:
        raise ValueError("Unexpected label map size")
    image = cv2.imdecode(
        np.frombuffer(message[jpeg_start:label_start], np.uint8), cv2.IMREAD_COLOR
    )
    if image is None or image.shape[:2] != LABEL_SHAPE:
        raise ValueError("Unexpected display image size")
    bev = np.frombuffer(message, np.uint8, offset=bev_start).reshape(bev_shape)
    if bev_shape != BEV_SHAPE:
        padded = np.full(BEV_SHAPE, UNKNOWN, dtype=np.uint8)
        padded[-bev_shape[0] :] = bev
        bev = padded
    return StreamFrame(
        meta,
        image,
        np.frombuffer(labels, np.uint8).reshape(LABEL_SHAPE),
        bev,
    )


class StreamServer:
    """Hold one encoded frame and deliver it when a viewer requests an update."""

    def __init__(self, host, port):
        self.changed = Condition()
        self.message = None
        self.generation = 0
        self.closed = False
        self.server = serve(
            self.handle,
            host,
            port,
            compression=None,
            origins=[None],
            max_size=64,
            open_timeout=3,
            close_timeout=1,
        )
        self.thread = Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        with self.changed:
            self.closed = True
            self.changed.notify_all()
        self.server.shutdown()
        self.thread.join()

    def publish(self, message):
        with self.changed:
            self.message = message
            self.generation += 1
            self.changed.notify_all()

    def handle(self, connection):
        if connection.request.path != "/live":
            connection.close(1008, "Use /live")
            return
        seen = 0
        try:
            while not self.closed:
                try:
                    request = connection.recv(timeout=1)
                except TimeoutError:
                    continue
                if request != "next":
                    connection.close(1008, "Expected next")
                    return
                with self.changed:
                    self.changed.wait_for(
                        lambda seen=seen: self.closed or self.generation > seen,
                        timeout=1,
                    )
                    if self.closed:
                        return
                    message = self.message if self.generation > seen else ""
                    seen = self.generation
                connection.send(message)
        except ConnectionClosed:
            pass
