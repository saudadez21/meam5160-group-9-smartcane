"""Replay the IMU-only, ToF-only and camera-gated height hypotheses."""

import csv
import json
from collections import Counter, deque
from time import monotonic

import cv2
import numpy as np

from smartcane.vision.tof_hazards import LANES, confirm, lane_hazards

from .association import (
    calibration,
    check_tof_geometry,
    nearest_frame,
    orientation_at,
    semantic_votes,
    tof_returns,
)
from .recording import jpeg_bytes, read_imu, read_index, read_tof

WINDOW_NS = 450_000_000
HAZARD_WINDOW_NS = 300_000_000
RESIDUAL_M = 0.035


def floor_fit(points, ground_vote=None):
    """Fit a horizontal near plane, with optional camera floor evidence."""
    x, y, z = points.T
    visible = (abs(x) <= 0.55) & (y >= 0.20) & (y <= 1.90)
    if ground_vote is not None:
        visible &= ground_vote
    if not visible.any():
        return None, "no supported ground"
    near = visible & (y <= 1.10)
    if np.count_nonzero(near) < 6:
        return None, "insufficient near returns"
    z_visible = z[visible]
    inliers = np.abs(z_visible[:, None] - z_visible) <= RESIDUAL_M
    mode = z_visible[np.argmax(inliers.sum(axis=1))]
    seed = float(np.median(z_visible[np.abs(z_visible - mode) <= RESIDUAL_M]))
    expected = near & (y <= 0.85) & (np.abs(z) <= 0.045)
    if expected.sum() >= 3 and np.ptp(x[expected]) >= 0.15:
        seed = float(np.median(z[expected]))
    support = near & (np.abs(z - seed) <= RESIDUAL_M)
    if support.sum() < 6 or np.ptp(x[support]) < 0.16 or np.ptp(y[support]) < 0.10:
        return None, "insufficient near plane support"
    estimate = float(np.median(z[support]))
    if not -0.12 <= estimate <= 0.06:
        return None, "height shift outside trial bounds"
    return estimate, "near plane"


def update_height(history, stamp, measurement):
    while history and stamp - history[0][0] > WINDOW_NS:
        history.popleft()
    if measurement is None:
        return None
    history.append((stamp, measurement))
    values = np.array([value for _, value in history])
    if len(values) >= 3 and np.ptp(values) <= 0.06:
        return -float(np.median(values))
    return None


def label_for(hazard):
    return hazard.kind or ("floor" if hazard.floor_observed else "unknown")


def corrected_hazards(points, correction):
    if correction is None:
        return lane_hazards(points)
    adjusted = points.copy()
    adjusted[:, 2] += correction
    return lane_hazards(adjusted)


def summarize(rows):
    def quantiles(values):
        return np.percentile(values, [10, 50, 90]).round(3).tolist() if values else []

    methods = ("tof", "fused")
    return {
        "frames": len(rows),
        "frames_with_matched_pose": sum(
            row["nominal_height_m"] is not None for row in rows
        ),
        "frames_with_camera_labels": sum(
            row["camera_frame"] is not None for row in rows
        ),
        "frames_with_reliable_returns": sum(row["reliable_zones"] > 0 for row in rows),
        "nominal_center_drop_frames": sum(
            row["nominal_center"] == "drop" for row in rows
        ),
        "estimates": {
            method: {
                "near_plane_frames": sum(
                    row[f"{method}_fit"] == "near plane" for row in rows
                ),
                "stable_frames": sum(
                    row[f"{method}_correction_m"] is not None for row in rows
                ),
                "correction_p10_p50_p90_m": quantiles(
                    [
                        row[f"{method}_correction_m"]
                        for row in rows
                        if row[f"{method}_correction_m"] is not None
                    ]
                ),
                "simulated_center_drop_frames": sum(
                    row[f"{method}_center"] == "drop" for row in rows
                ),
                "changed_center_labels": sum(
                    row[f"{method}_center"] != row["nominal_center"] for row in rows
                ),
                "fit_status": dict(Counter(row[f"{method}_fit"] for row in rows)),
            }
            for method in methods
        },
        "both_estimate_frames": sum(
            row["tof_correction_m"] is not None
            and row["fused_correction_m"] is not None
            for row in rows
        ),
        "fused_only_frames": sum(
            row["tof_correction_m"] is None and row["fused_correction_m"] is not None
            for row in rows
        ),
    }


def replay_height(
    session,
    output,
    *,
    label_reader=None,
    segmenter=None,
    start_s=0,
    end_s=float("inf"),
    synthetic_lift_m=0,
):
    """Evaluate height correction without changing the live hazard policy."""
    check_tof_geometry(session)
    meta, frames = read_index(session)
    start = meta["recording_start_ns"]
    intrinsics, mount = calibration(session)
    imu = read_imu(session)
    histories = (deque(), deque())
    hazards = deque()
    rows = []
    last_sequence, last_labels = None, None
    began = monotonic()
    warmup_s = max(0, start_s - WINDOW_NS / 1e9)
    with (session / "camera.mjpg").open("rb") as stream:
        for frame in read_tof(session):
            stamp = frame.timestamp_ns
            seconds = (stamp - start) / 1e9
            if not warmup_s <= seconds < end_s:
                continue
            returns = tof_returns(frame, imu, mount)
            points = np.empty((0, 3))
            floor_votes = np.zeros(0, dtype=bool)
            rgb = None
            tof_measurement = fused_measurement = None
            tof_status = fused_status = "no matched pose"
            if returns is not None:
                points = returns.local.copy()
                points[:, 2] -= synthetic_lift_m
                tof_measurement, tof_status = floor_fit(points)
                fused_status = "no matched RGB labels"
                candidate = nearest_frame(frames, stamp) if len(points) else None
                if candidate is not None:
                    if candidate.sequence != last_sequence:
                        last_sequence = candidate.sequence
                        last_labels = (
                            label_reader(candidate.sequence) if label_reader else None
                        )
                        if last_labels is None and segmenter is not None:
                            image = cv2.imdecode(
                                np.frombuffer(jpeg_bytes(stream, candidate), np.uint8),
                                cv2.IMREAD_COLOR,
                            )
                            if image is None:
                                raise ValueError(
                                    f"Invalid RGB frame {candidate.sequence}"
                                )
                            _, last_labels = segmenter.predict(image)
                    if last_labels is not None:
                        q, _ = orientation_at(imu, candidate.timestamp_ns)
                        if q is not None:
                            rgb = candidate.sequence
                            votes, _ = semantic_votes(
                                returns, last_labels, q, intrinsics, mount
                            )
                            floor_votes = votes[:, 0] >= 5 / 9
                            fused_measurement, fused_status = floor_fit(
                                points, floor_votes
                            )
            corrections = tuple(
                update_height(history, stamp, value)
                for history, value in zip(
                    histories, (tof_measurement, fused_measurement), strict=True
                )
            )
            while hazards and stamp - hazards[0][0] > HAZARD_WINDOW_NS:
                hazards.popleft()
            hazards.append(
                (
                    stamp,
                    lane_hazards(points),
                    corrected_hazards(points, corrections[0]),
                    corrected_hazards(points, corrections[1]),
                )
            )
            if seconds < start_s:
                continue
            row = {
                "timestamp_ns": stamp,
                "elapsed_s": round(seconds, 4),
                "camera_frame": rgb,
                "nominal_height_m": returns.nominal_height_m
                if returns is not None
                else None,
                "reliable_zones": len(points),
                "camera_ground_zones": int(floor_votes.sum()),
                "tof_fit": tof_status,
                "fused_fit": fused_status,
                "tof_correction_m": corrections[0],
                "fused_correction_m": corrections[1],
            }
            for i, method in enumerate(("nominal", "tof", "fused"), 1):
                for (lane, _, _), hazard in zip(
                    LANES, confirm([item[i] for item in hazards]), strict=True
                ):
                    row[f"{method}_{lane}"] = label_for(hazard)
            rows.append(row)
            if len(rows) % 500 == 0:
                elapsed = monotonic() - began
                print(
                    f"Height replay: {len(rows)} ToF frames in {elapsed:.0f}s",
                    flush=True,
                )
    if not rows:
        raise ValueError("The selected interval has no ToF recordings")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "height_frames.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, row.keys())
        writer.writeheader()
        writer.writerows(rows)
    result = summarize(rows)
    result["synthetic_lift_m"] = synthetic_lift_m
    (output / "height_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
