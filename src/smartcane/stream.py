"""Encode one frame per WebSocket message and serve the latest frame on demand."""

import json
import re
import struct
import zlib
from math import prod
from threading import Condition, Event, Thread

import cv2
import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from smartcane.preview import PreviewFrame as StreamFrame
from smartcane.rendering import HORIZON_M
from smartcane.vision.bev import (
    GRID_CELL_M,
    GRID_FAR_M,
    GRID_NEAR_M,
    PROBABILITY_GRID_NEAR_M,
    UNKNOWN,
)
from smartcane.vision.probability_bev import PREVIEW_CHANNELS
from smartcane.vision.segmentation_common import MODEL_SIZE
from smartcane.vision.waypoint import PLANNING_WIDTH_M

VERSION = 2
LEGACY_PROBABILITY_VERSION = 3
PROBABILITY_VERSION = 4
MAX_MESSAGE = 1024 * 1024
LABEL_SHAPE = MODEL_SIZE[::-1]
BEV_SHAPE = (
    round((HORIZON_M - GRID_NEAR_M) / GRID_CELL_M),
    round(PLANNING_WIDTH_M / GRID_CELL_M),
)
LEGACY_BEV_SHAPE = (round((GRID_FAR_M - GRID_NEAR_M) / GRID_CELL_M), BEV_SHAPE[1])
PROBABILITY_BEV_SHAPE = (
    round((HORIZON_M - PROBABILITY_GRID_NEAR_M) / GRID_CELL_M),
    BEV_SHAPE[1],
    PREVIEW_CHANNELS,
)
WIRE_SHAPES = {
    1: (LEGACY_BEV_SHAPE, None),
    VERSION: (BEV_SHAPE, None),
    LEGACY_PROBABILITY_VERSION: (BEV_SHAPE, (*BEV_SHAPE, PREVIEW_CHANNELS)),
    PROBABILITY_VERSION: (PROBABILITY_BEV_SHAPE[:2], PROBABILITY_BEV_SHAPE),
}
SESSION_ID = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z", re.ASCII)
HEADER = struct.Struct("!III")


def encode_frame(frame, quality):
    probabilities = frame.bev_probabilities
    version = PROBABILITY_VERSION if probabilities is not None else VERSION
    bev_shape, probability_shape = WIRE_SHAPES[version]
    if frame.bev.shape != bev_shape:
        raise ValueError("Unexpected display BEV shape")
    ok, jpeg = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode the display camera frame")
    if probabilities is not None and (
        probabilities.shape != probability_shape or probabilities.dtype != np.uint8
    ):
        raise ValueError("Unexpected probability BEV shape or type")
    meta = json.dumps(dict(frame.metadata, version=version), separators=(",", ":"))
    header = meta.encode("utf-8")
    labels = zlib.compress(frame.labels.tobytes(), level=1)
    return b"".join(
        (
            HEADER.pack(len(header), jpeg.nbytes, len(labels)),
            header,
            jpeg.tobytes(),
            labels,
            frame.bev.tobytes(),
            probabilities.tobytes() if probabilities is not None else b"",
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
    version = meta.get("version") if isinstance(meta, dict) else None
    if type(version) is not int or version not in WIRE_SHAPES:
        raise ValueError("Unsupported frame metadata version")
    bev_shape, probability_shape = WIRE_SHAPES[version]
    probability_start = bev_start + prod(bev_shape)
    probability_size = prod(probability_shape) if probability_shape is not None else 0
    if len(message) != probability_start + probability_size:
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
    bev = np.frombuffer(
        message, np.uint8, offset=bev_start, count=prod(bev_shape)
    ).reshape(bev_shape)
    if version == 1:
        padded = np.full(BEV_SHAPE, UNKNOWN, dtype=np.uint8)
        padded[-bev_shape[0] :] = bev
        bev = padded
    probabilities = (
        np.frombuffer(message, np.uint8, offset=probability_start).reshape(
            probability_shape
        )
        if probability_size
        else None
    )
    return StreamFrame(
        meta,
        image,
        np.frombuffer(labels, np.uint8).reshape(LABEL_SHAPE),
        bev,
        probabilities,
    )


class StreamServer:
    """Hold one encoded frame and deliver it when a viewer requests an update."""

    def __init__(self, host, port):
        self.changed = Condition()
        self.viewer_ready = Event()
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
                self.viewer_ready.set()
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
