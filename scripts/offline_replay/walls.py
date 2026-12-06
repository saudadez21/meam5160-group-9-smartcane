"""Find repeatedly observed vertical surface bands in offline replay."""

import csv
from dataclasses import dataclass

import numpy as np

from smartcane.geometry import quaternion_rotation

from .association import (
    calibration,
    check_tof_geometry,
    nearest_frame,
    orientation_at,
    semantic_votes,
    tof_returns,
)
from .cache import write_json
from .recording import read_imu, read_index, read_tof

WINDOW_S = 2.4
STRIDE_S = 0.4
BUCKET_S = 0.25
CELL_M = 0.12
BIN_M = 0.24
LINE_HALF_M = 0.12
MIN_SCANS = 4
MIN_BINS = 2
MIN_REVISITS = 3


@dataclass
class Patch:
    origin: np.ndarray
    along: np.ndarray
    bins: dict
    first_t: float
    last_t: float
    residual_m: float
    vertical_span_m: float


def supports(xyz, times, locations, keep):
    if keep.sum() < 12 or keep.mean() < 0.38:
        return False
    t = times[keep]
    if np.ptp(t) < 0.65 or len(np.unique(np.floor(t / BUCKET_S))) < MIN_SCANS:
        return False
    if np.linalg.norm(np.ptp(locations[keep], axis=0)) < 0.26:
        return False
    return np.ptp(np.percentile(xyz[keep, 2], [10, 90])) >= 0.17


def split_line(xyz, times, keep, origin, along):
    tested = {}
    ids = np.flatnonzero(keep)
    length = (xyz[ids, :2] - origin) @ along
    scan_bucket = np.floor(times[ids] / BUCKET_S).astype(int)
    cells = np.floor(length / BIN_M).astype(int)
    for idx, cell, bucket in zip(ids, cells, scan_bucket, strict=True):
        tested.setdefault(int(cell), {}).setdefault(int(bucket), []).append(idx)
    stable = {}
    for cell, by_bucket in tested.items():
        buckets = sorted(by_bucket)
        if len(buckets) < MIN_REVISITS or buckets[-1] - buckets[0] < 2:
            continue
        all_ids = np.array([i for values in by_bucket.values() for i in values])
        if np.ptp(times[all_ids]) < 0.43:
            continue
        # Keep only the part of a bin reached by actual returns.
        stations = (xyz[all_ids, :2] - origin) @ along
        lo = max(cell * BIN_M, float(stations.min()) - 0.042)
        hi = min((cell + 1) * BIN_M, float(stations.max()) + 0.042)
        stable[cell] = (lo, hi, buckets)
    joined = []
    group = []
    for cell in sorted(stable):
        if group and cell != group[-1] + 1:
            joined.append(group)
            group = []
        group.append(cell)
    if group:
        joined.append(group)
    segments = []
    error = np.abs((xyz[ids, :2] - origin) @ np.array([-along[1], along[0]]))
    for group in joined:
        selected = {cell: stable[cell] for cell in group}
        if (
            len(group) < MIN_BINS
            or selected[group[-1]][1] - selected[group[0]][0] < 0.33
        ):
            continue
        grouped_data = np.isin(cells, group)
        segment_times = times[ids[grouped_data]]
        segment_error = error[grouped_data]
        z = xyz[ids[grouped_data], 2]
        span = float(np.ptp(np.percentile(z, [10, 90])))
        if span < 0.155 or np.median(segment_error) > 0.09:
            continue
        segments.append(
            Patch(
                origin,
                along,
                selected,
                float(segment_times.min()),
                float(segment_times.max()),
                float(np.median(segment_error)),
                span,
            )
        )
    return segments


def fit_window(xyz, times, locations, ranges, rng):
    if len(xyz) < 12:
        return []
    xy = xyz[:, :2]
    threshold = 0.080 + 0.036 * ranges
    pair_indices = rng.integers(0, len(xy), size=(320, 2))
    weight_bins = np.floor(times / BUCKET_S).astype(int)
    candidates = []
    for ia, ib in pair_indices:
        change = xy[ib] - xy[ia]
        distance = np.linalg.norm(change)
        if distance < 0.4:
            continue
        normal = np.array([-change[1], change[0]]) / distance
        residual = np.abs((xy - xy[ia]) @ normal)
        inliers = residual <= threshold
        if not supports(xyz, times, locations, inliers):
            continue
        count = len(np.unique(weight_bins[inliers]))
        score = (
            count + 0.025 * int(inliers.sum()) - 2 * float(np.median(residual[inliers]))
        )
        candidates.append((score, inliers))
    if not candidates:
        return []
    best = []
    for _, keep in sorted(candidates, key=lambda candidate: candidate[0], reverse=True)[
        :10
    ]:
        origin = np.mean(xy[keep], axis=0)
        _, _, vh = np.linalg.svd(xy[keep] - origin, full_matrices=False)
        axis = vh[0]
        if axis[0] < 0:
            axis = -axis
        normal = np.array([-axis[1], axis[0]])
        inliers = np.abs((xy - origin) @ normal) <= threshold
        if not supports(xyz, times, locations, inliers):
            continue
        discovered = split_line(xyz, times, inliers, origin, axis)
        if len(discovered) > len(best):
            best = discovered
        if best:
            break
    return best


def occupied_band(patches):
    """One piece of evidence per grid cell per disjoint time bucket."""
    cells = {}
    confirmed = {}
    for patch in patches:
        normal = np.array([-patch.along[1], patch.along[0]])
        for lo, hi, buckets in patch.bins.values():
            corners = np.array(
                [
                    patch.origin + lo * patch.along + side * normal
                    for side in (-LINE_HALF_M, LINE_HALF_M)
                ]
                + [
                    patch.origin + hi * patch.along + side * normal
                    for side in (-LINE_HALF_M, LINE_HALF_M)
                ]
            )
            a, b = np.floor(corners.min(axis=0) / CELL_M).astype(int)
            c, d = np.floor(corners.max(axis=0) / CELL_M).astype(int)
            for iy in range(b, d + 1):
                for ix in range(a, c + 1):
                    center = (np.array([ix, iy]) + 0.5) * CELL_M - patch.origin
                    if (
                        lo - 0.03 <= center @ patch.along <= hi + 0.03
                        and abs(center @ normal) <= LINE_HALF_M
                    ):
                        cell = (ix, iy)
                        cells.setdefault(cell, set()).update(buckets)
                        confirmed[cell] = min(
                            confirmed.get(cell, patch.last_t), patch.last_t
                        )
    return cells, confirmed


def surface_returns(session, cache, trajectory, intervals):
    check_tof_geometry(session)
    intrinsics, mount = calibration(session)
    metadata, frames = read_index(session)
    start = metadata["recording_start_ns"]
    imu = read_imu(session)
    times, locations, direct = (trajectory[key] for key in ("times", "xy", "direct"))
    points, stamps, origins, ranges = [], [], [], []
    matched_frames = 0
    for frame in read_tof(session):
        t = (frame.timestamp_ns - start) / 1e9
        if intervals and not any(lo <= t < hi for lo, hi in intervals):
            continue
        following = int(np.searchsorted(times, t))
        if not 0 < following < len(times):
            continue
        i = following - 1
        gap = times[i + 1] - times[i]
        if gap > 0.17 or not (direct[i] and direct[i + 1]):
            continue
        rgb = nearest_frame(frames, frame.timestamp_ns)
        if rgb is None:
            continue
        rgb_labels = cache.label(rgb.sequence)
        if rgb_labels is None:
            continue
        q_rgb, _ = orientation_at(imu, rgb.timestamp_ns)
        returns = tof_returns(frame, imu, mount)
        if q_rgb is None or returns is None:
            continue
        matched_frames += 1
        alpha = (t - times[i]) / gap
        xy = (1 - alpha) * locations[i] + alpha * locations[i + 1]
        rgb_t = (rgb.timestamp_ns - start) / 1e9
        rgb_xy = np.array([np.interp(rgb_t, times, locations[:, j]) for j in range(2)])
        origin = np.r_[xy, returns.nominal_height_m]
        world = (
            returns.camera
            @ (quaternion_rotation(returns.quaternion) @ mount.camera_to_imu).T
            + origin
        )
        votes, _ = semantic_votes(
            returns, rgb_labels, q_rgb, intrinsics, mount, shift_xy=xy - rgb_xy
        )
        use = (
            (returns.depth_m >= 0.22)
            & (returns.depth_m <= 3.2)
            & (returns.local[:, 1] > 0.20)
            & (world[:, 2] > 0.13 + 0.032 * returns.depth_m)
            & (world[:, 2] < 1.65)
            & (votes[:, 2] >= 5 / 9)
        )
        if use.any():
            points.extend(world[use])
            ranges.extend(returns.depth_m[use])
            stamps.extend([t] * int(use.sum()))
            origins.extend([origin] * int(use.sum()))
    return (
        np.asarray(points).reshape(-1, 3),
        np.asarray(stamps),
        np.asarray(origins).reshape(-1, 3),
        np.asarray(ranges),
        matched_frames,
    )


def replay_walls(session, cache, output, windows=()):
    with np.load(output / "trajectory.npz", allow_pickle=False) as trajectory:
        points, times, locations, ranges, matched = surface_returns(
            session, cache, trajectory, windows
        )
    rng = np.random.default_rng(222)
    patches = []
    if len(times):
        intervals = windows or [(float(times.min()), float(times.max()))]
        for begin, end in intervals:
            for t in np.arange(begin, end - WINDOW_S + 0.01, STRIDE_S):
                subset = (times >= t) & (times < t + WINDOW_S)
                patches.extend(
                    fit_window(
                        points[subset],
                        times[subset],
                        locations[subset],
                        ranges[subset],
                        rng,
                    )
                )
    evidence, confirmation = occupied_band(patches)
    with (output / "wall_cells.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ("x_m", "y_m", "observation_groups", "occupancy_score", "confirmed_at_s")
        )
        for (x, y), buckets in sorted(evidence.items()):
            score = 1 / (1 + np.exp(-0.52 * min(len(buckets), 7)))
            writer.writerow(
                (
                    (x + 0.5) * CELL_M,
                    (y + 0.5) * CELL_M,
                    len(buckets),
                    score,
                    confirmation[(x, y)],
                )
            )
    write_json(
        output / "wall_summary.json",
        {
            "matched_scans": matched,
            "above_ground_returns_with_rgb_support": len(points),
            "supported_cells": len(evidence),
            "display_band_m": 2 * LINE_HALF_M,
            "windows_s": list(windows),
            "surface_patches": [
                {
                    "from_s": patch.first_t,
                    "to_s": patch.last_t,
                    "span_m": max(v[1] for v in patch.bins.values())
                    - min(v[0] for v in patch.bins.values()),
                    "median_residual_m": patch.residual_m,
                }
                for patch in patches
            ],
        },
    )
    print(f"ToF wall map: {len(evidence)} supported cells", flush=True)
