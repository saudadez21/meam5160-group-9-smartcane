"""Read schema-1 SmartCane recordings without starting the Cubie drivers."""

import csv
import json
from bisect import bisect_left
from dataclasses import dataclass


@dataclass(frozen=True)
class CameraFrame:
    sequence: int
    timestamp_ns: int
    byte_offset: int
    byte_length: int


def read_index(session):
    metadata = json.loads((session / "metadata.json").read_text(encoding="utf-8"))
    if metadata["schema_version"] != 1:
        raise ValueError(f"Unsupported recording schema {metadata['schema_version']}")
    with (session / "camera.csv").open(newline="", encoding="utf-8") as index:
        frames = [
            CameraFrame(*(int(row[key]) for key in CameraFrame.__annotations__))
            for row in csv.DictReader(index)
        ]
    if not frames:
        raise ValueError("The recording has no camera frames")
    end_offset = 0
    last_time = -1
    for sequence, frame in enumerate(frames):
        if (
            frame.sequence != sequence
            or frame.timestamp_ns <= last_time
            or frame.byte_offset != end_offset
            or frame.byte_length <= 0
        ):
            raise ValueError(f"Invalid camera index at sequence {frame.sequence}")
        last_time = frame.timestamp_ns
        end_offset += frame.byte_length
    if end_offset != (session / "camera.mjpg").stat().st_size:
        raise ValueError(
            f"Camera index ends at byte {end_offset}, outside the file boundary"
        )
    return metadata, frames


def sample_frames(frames, origin_ns, start_s, end_s, fps):
    """Sample a regular time grid, choosing the nearest frame inside the clip."""
    stamps = [frame.timestamp_ns for frame in frames]
    start = origin_ns + round(start_s * 1e9)
    end = origin_ns + round(end_s * 1e9)
    first = bisect_left(stamps, start)
    stop = bisect_left(stamps, end)
    if first == stop:
        raise ValueError(f"No camera frames in range {start_s:g}–{end_s:g} s")
    slot = 0
    while (target := start + round(slot * 1e9 / fps)) < end:
        right = bisect_left(stamps, target, first, stop)
        candidates = (max(first, right - 1), min(right, stop - 1))
        closest = min(candidates, key=lambda index: abs(stamps[index] - target))
        yield frames[closest]
        slot += 1


def jpeg_bytes(stream, frame):
    stream.seek(frame.byte_offset)
    data = stream.read(frame.byte_length)
    if len(data) != frame.byte_length or not (
        data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")
    ):
        raise ValueError(f"Invalid JPEG payload for camera frame {frame.sequence}")
    return data


def read_imu(session):
    import numpy as np

    from smartcane.sensors.bno085 import ImuSample

    samples = []
    with (session / "imu_reports.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["report_id"] != 8:
                continue
            quat = np.asarray(row["values"], dtype=float)
            norm = np.linalg.norm(quat)
            if 0.75 <= norm <= 1.25:
                samples.append(
                    ImuSample(row["timestamp_ns"], quat / norm, row["status"])
                )
    return samples


def read_tof(session):
    import numpy as np

    from smartcane.sensors.vl53l8cx import ToFFrame

    frames = []
    names = (
        "distance_mm",
        "target_status",
        "target_count",
        "timestamp_ns",
        "streamcount",
    )
    for path in sorted((session / "tof").glob("chunk_*.npz")):
        with np.load(path, allow_pickle=False) as chunk:
            for ranges, statuses, counts, stamp, stream in zip(
                *(chunk[name] for name in names),
                strict=True,
            ):
                frames.append(
                    ToFFrame(ranges, statuses, counts, int(stamp), int(stream))
                )
    return frames
