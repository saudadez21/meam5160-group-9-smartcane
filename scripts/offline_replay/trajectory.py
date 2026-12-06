"""Estimate a dense relative route and preserve gaps in visual support."""

import csv
from collections import Counter

import cv2
import numpy as np

from .association import calibration
from .cache import save_npz, write_json
from .pose_graph import (
    contiguous_gaps,
    find_loops,
    initial_displacements,
    solve_positions,
)


def interpolate_heading(forward):
    ids = np.flatnonzero(np.isfinite(forward).all(axis=1))
    if not len(ids):
        raise RuntimeError("No IMU headings in the route")
    yaw = np.unwrap(np.arctan2(forward[ids, 1], forward[ids, 0]))
    return np.interp(np.arange(len(forward)), ids, yaw)


def walking_prior(edges, times, forward, fps):
    step, support = initial_displacements(edges, len(times), fps)
    yaw = interpolate_heading(forward)
    heading = np.column_stack((np.cos(yaw), np.sin(yaw)))
    if len(heading) >= 5:
        kernel = np.array([0.10, 0.20, 0.40, 0.20, 0.10])
        heading = np.column_stack(
            [
                np.convolve(np.pad(heading[:, j], 2, mode="edge"), kernel, mode="valid")
                for j in range(2)
            ]
        )
        heading /= np.linalg.norm(heading, axis=1, keepdims=True).clip(min=0.1)
    heading = heading[:-1]
    dt = np.diff(times).clip(0.025, 0.35)
    speed = step / dt[:, None]
    longitudinal = np.sum(speed * heading, axis=1)
    lateral = np.column_stack((heading[:, 1], -heading[:, 0]))
    lateral_speed = np.sum(speed * lateral, axis=1)
    known = np.flatnonzero(support)
    adjusted = np.zeros(len(support), dtype=bool)
    for index in np.flatnonzero(~support):
        candidates = known[np.abs(times[known] - times[index]) <= 1.8]
        if len(candidates) < 5:
            continue
        along = float(np.median(longitudinal[candidates]))
        across = float(np.median(lateral_speed[candidates]))
        if not 0.24 <= along <= 2.0 or abs(across) > along * 0.6:
            continue
        # If the optical links say the camera was walking forwards before/
        # after a gap, steer the short extrapolation with IMU heading.
        turn_velocity = heading[index] * along + lateral[index] * across
        step[index] = (0.8 * turn_velocity + 0.2 * speed[index]) * dt[index]
        adjusted[index] = True
    return step, support, adjusted, yaw


def pose_metrics(session, output, raw, keys, support, position, seed_turn, yaw):
    count = len(raw["seq"])
    uid = keys["raw_indices"]
    stamps = raw["stamps"]
    kt = keys["stamps"]
    key_right = np.searchsorted(kt, stamps, side="right").clip(1, len(kt) - 1)
    key_left = key_right - 1
    amount = np.divide(stamps - kt[key_left], kt[key_right] - kt[key_left])
    amount = amount.clip(0, 1)
    xy = position[key_left] + amount[:, None] * (
        position[key_right] - position[key_left]
    )
    direct = support[key_left] & ((kt[key_right] - kt[key_left]) <= 450_000_000)
    has_both = np.r_[False, support] & np.r_[support, False]
    direct[uid[has_both]] = True
    fallback = seed_turn[key_left] & ~direct
    angle = yaw[key_left] + amount * (yaw[key_right] - yaw[key_left])
    facing = np.column_stack((np.cos(angle), np.sin(angle)))
    # Draw the direction from the timestamped attitude even when the camera
    # alone supplies too little information to advance the ground position.
    _, mount = calibration(session)
    q = raw["q"]
    valid_q = np.isfinite(q).all(axis=1)
    w, x, y, z = q[valid_q].T
    a, b, c = mount.camera_to_imu[:, 2]
    headings = np.column_stack(
        (
            (1 - 2 * (y * y + z * z)) * a
            + 2 * (x * y - z * w) * b
            + 2 * (x * z + y * w) * c,
            2 * (x * y + z * w) * a
            + (1 - 2 * (x * x + z * z)) * b
            + 2 * (y * z - x * w) * c,
        )
    )
    norms = np.linalg.norm(headings, axis=1)
    good_indices = np.flatnonzero(valid_q)[norms >= 0.05]
    facing[good_indices] = headings[norms >= 0.05] / norms[norms >= 0.05, None]
    times = (stamps - raw["start"]) / 1e9
    usable = (raw["pose_state"] > 0) & (raw["known"] > 0)
    write = usable & direct
    frame_states = np.full(count, "visual_gap", dtype="<U25")
    frame_states[fallback] = "imu_steered_estimate"
    frame_states[direct] = "visual"
    frame_states[raw["known"] == 0] = "no_ground_visible"
    frame_states[raw["pose_state"] == 0] = "no_usable_pose"
    save_npz(
        output / "trajectory.npz",
        xy=xy,
        focal=facing,
        direct=direct,
        usable=usable,
        write=write,
        fallback=fallback,
        times=times,
        status=frame_states,
        seq=raw["seq"],
        pitch=raw["pitch"],
    )
    with (output / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "recording_s",
                "raw_sequence",
                "x_m",
                "y_m",
                "motion_state",
                "contributes_to_map",
                "pitch_deg",
                "visible_bev_cells",
            )
        )
        for t, seq, (x, y), state, included, pitch, known in zip(
            times,
            raw["seq"],
            xy,
            frame_states,
            write,
            raw["pitch"],
            raw["known"],
            strict=True,
        ):
            writer.writerow(
                (
                    round(t, 4),
                    int(seq),
                    round(x, 4),
                    round(y, 4),
                    state,
                    bool(included),
                    round(pitch, 2) if np.isfinite(pitch) else "",
                    int(known),
                )
            )
    return xy, frame_states, usable, write


def load_arrays(paths, fields):
    parts = {field: [] for field in fields}
    for path in paths:
        with np.load(path, allow_pickle=False) as saved:
            for field in fields:
                parts[field].append(saved[field])
    return {field: np.concatenate(values) for field, values in parts.items()}


def solve(session, labels, motion, output, door_times):
    raw_paths = labels.files
    paths = sorted(motion.glob("motion_*.npz"))
    if not paths or len(paths) != len(raw_paths):
        raise ValueError("Run the complete motion stage before solving the route")
    keys = load_arrays(
        paths,
        (
            "raw_indices",
            "stamps",
            "forward",
            "edges",
            "orb_indices",
            "orb_ground",
            "orb_descriptors",
        ),
    )
    raw = load_arrays(raw_paths, ("seq", "stamps", "pose_state", "pitch", "q"))
    coverage = []
    for path in raw_paths:
        with np.load(path, allow_pickle=False) as data:
            coverage.append(np.count_nonzero(data["bevs"][:, 9:72] != 255, axis=(1, 2)))
    raw["known"] = np.concatenate(coverage)
    raw["start"] = labels.info["recording_start_ns"]
    if not np.array_equal(raw["stamps"][keys["raw_indices"]], keys["stamps"]):
        raise ValueError("Motion checkpoints do not match the current label cache")
    times = (keys["stamps"] - raw["start"]) / 1e9
    n = len(times)
    if n < 4 or not len(keys["edges"]):
        raise ValueError("There is too little tracked ground motion to solve a route")
    fps = (n - 1) / (times[-1] - times[0])
    edges = keys["edges"][:, :7]
    seed, support, turned, yaw = walking_prior(edges, times, keys["forward"], fps)
    base = solve_positions(edges, n, seed, support)
    cv2.setRNGSeed(911)
    loops, tried = find_loops(keys, base, support, fps)
    anchors = [
        [i, j, *shift, min(0.65, count / 55), count, err]
        for i, j, shift, count, err, _ in loops
    ]
    door = None
    if door_times:
        if not times[0] <= door_times[0] < door_times[1] <= times[-1]:
            raise ValueError(
                "Door-anchor times must be in recording order and within its bounds"
            )
        door = [int(np.argmin(abs(times - t))) for t in door_times]
        anchors.append([*door, 0, 0, 0.12, 0, 0])
    final = (
        solve_positions(
            np.vstack((edges, np.asarray(anchors))), n, seed, support, start=base
        )
        if anchors
        else base
    )
    xy, states, usable, included = pose_metrics(
        session, output, raw, keys, support, final, turned, yaw
    )
    result = {
        "raw_frames_inferred": len(raw["seq"]),
        "frames_with_usable_ground_bev": int(usable.sum()),
        "frames_added_to_map": int(included.sum()),
        "motion_status_by_frame": dict(Counter(states.tolist())),
        "visual_coverage_fraction_by_time": float(
            np.diff(times)[support].sum() / np.diff(times).sum()
        ),
        "motion_gaps": contiguous_gaps(support, times),
        "revisit_candidates": tried,
        "verified_revisits_s": [
            [float(times[i]), float(times[j])] for i, j, *_ in loops
        ],
        "manual_door_anchor_times_s": list(door_times),
        "final_displacement_m": float(np.linalg.norm(xy[-1] - xy[0])),
    }
    if door is not None:
        i, j = door
        result["door_separation_before_m"] = float(np.linalg.norm(base[j] - base[i]))
        result["door_separation_after_m"] = float(np.linalg.norm(final[j] - final[i]))
    write_json(output / "route_summary.json", result)
    print(f"Trajectory solved using {len(edges)} visual links", flush=True)
