"""Lossless PP-LiteSeg and nominal BEV cache for a recording bundle."""

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from time import monotonic
from zipfile import BadZipFile

import cv2
import numpy as np

from smartcane.vision.bev import UNKNOWN, GroundGrid
from smartcane.vision.segmentation_common import MODEL_SIZE

from .association import calibration, orientation_at
from .recording import jpeg_bytes, read_imu, read_index
from .segmenter import open_segmenter

CHUNK = 150


def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def grid_for(intrinsics, width=4.0, far=4.0, cell=0.05):
    grid = GroundGrid(
        intrinsics.matrix, intrinsics.distortion, (1280, 720), width_m=width, far_m=far
    )
    if cell != 0.05:
        cols = round(width / cell)
        rows = round(far / cell)
        grid.x = (np.arange(cols) + 0.5) * cell - cols * cell / 2
        grid.y = far - (np.arange(rows) + 0.5) * cell
        x, y = np.meshgrid(grid.x, grid.y)
        grid.shape = x.shape
        grid.points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    return grid


def decode_frame(stream, frame):
    image = cv2.imdecode(
        np.frombuffer(jpeg_bytes(stream, frame), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if image is None:
        raise ValueError(f"Could not decode camera frame {frame.sequence}")
    return image


def pack_labels(mask):
    return np.packbits(
        np.stack(((mask & 1) != 0, (mask & 2) != 0)), axis=-1, bitorder="little"
    )


def unpack_labels(packed):
    planes = np.unpackbits(packed, axis=-1, bitorder="little")
    return planes[..., 0, :, :] | (planes[..., 1, :, :] << 1)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_signature(session):
    return {
        name: digest(session / name)
        for name in (
            "metadata.json",
            "camera.csv",
            "calibration/camera_intrinsics.npz",
            "calibration/camera_imu.npz",
        )
    }


def matching_chunk(path, frames):
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return (
                np.array_equal(data["seq"], [frame.sequence for frame in frames])
                and np.array_equal(
                    data["stamps"], [frame.timestamp_ns for frame in frames]
                )
                and data["bevs"].shape == (len(frames), 74, 80)
            )
    except (OSError, ValueError, EOFError, KeyError, BadZipFile):
        return False


def infer(session, directory, model, backend, threads, library):
    metadata, frames = read_index(session)
    start = metadata["recording_start_ns"]
    frames = [f for f in frames if f.timestamp_ns >= start]
    if not frames:
        raise ValueError("The recording contains no camera frames after its start")
    directory.mkdir(parents=True, exist_ok=True)
    info = {
        "input_signature": input_signature(session),
        "model_sha256": digest(model),
        "backend": backend,
        "first_sequence": frames[0].sequence,
        "last_sequence": frames[-1].sequence,
        "frames": len(frames),
        "recording_start_ns": start,
    }
    manifest = directory / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if old != info:
            raise ValueError(
                "The cache was built with a different input, model or backend"
            )
    write_json(manifest, info)
    chunks = (
        (directory / f"raw_{i:05}.npz", frames[i : i + CHUNK])
        for i in range(0, len(frames), CHUNK)
    )
    remaining = [
        (path, part) for path, part in chunks if not matching_chunk(path, part)
    ]
    if not remaining:
        return
    intrinsics, mount = calibration(session)
    grid = grid_for(intrinsics)
    imu = read_imu(session)
    started = monotonic()
    done = len(frames) - sum(len(part) for _, part in remaining)
    with (
        (session / "camera.mjpg").open("rb") as stream,
        open_segmenter(model, backend, threads, library) as segmenter,
    ):
        for path, part in remaining:
            labels, bevs, states, quats, pitches = [], [], [], [], []
            for frame in part:
                _, mask = segmenter.predict(decode_frame(stream, frame))
                labels.append(pack_labels(mask))
                q, code = orientation_at(imu, frame.timestamp_ns)
                bev = np.full(grid.shape, UNKNOWN, dtype=np.uint8)
                pitch = np.nan
                if q is not None:
                    try:
                        pose = mount.ground_pose(q)
                    except ValueError:
                        code = 0
                    else:
                        pitch = pose.pitch_deg
                        bev = grid.lookup(pose, MODEL_SIZE).sample(mask, UNKNOWN)
                states.append(code)
                bevs.append(bev)
                pitches.append(pitch)
                quats.append(q if code else np.full(4, np.nan))
            save_npz(
                path,
                seq=[frame.sequence for frame in part],
                stamps=[frame.timestamp_ns for frame in part],
                labels=labels,
                pose_state=states,
                bevs=bevs,
                q=quats,
                pitch=pitches,
            )
            done += len(part)
            print(
                f"Segmentation and BEV: {done}/{len(frames)} "
                f"frames saved ({monotonic() - started:.0f}s)",
                flush=True,
            )


class LabelCache:
    def __init__(self, session, directory):
        self.directory = Path(directory)
        self.info = json.loads(
            (self.directory / "manifest.json").read_text(encoding="utf-8")
        )
        if self.info["input_signature"] != input_signature(session):
            raise ValueError("The label cache does not match the recording")
        self.first = self.info["first_sequence"]
        self.end = self.first + self.info["frames"]
        self.recent = OrderedDict()

    @property
    def files(self):
        paths = [
            self.directory / f"raw_{i:05}.npz"
            for i in range(0, self.info["frames"], CHUNK)
        ]
        absent = [path for path in paths if not path.is_file()]
        if absent:
            raise ValueError(f"Incomplete label cache. Missing {absent[0].name}")
        return paths

    def label(self, sequence):
        if not self.first <= sequence < self.end:
            return None
        offset = sequence - self.first
        start = offset // CHUNK * CHUNK
        if start not in self.recent:
            path = self.directory / f"raw_{start:05}.npz"
            if not path.is_file():
                return None
            with np.load(path, allow_pickle=False) as data:
                self.recent[start] = data["labels"]
            if len(self.recent) > 3:
                self.recent.popitem(last=False)
        else:
            self.recent.move_to_end(start)
        return unpack_labels(self.recent[start][offset - start])
