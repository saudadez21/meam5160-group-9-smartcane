"""Estimate recorded frame-to-frame ground-plane motion."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from smartcane.geometry import quaternion_rotation

from .association import calibration
from .cache import CHUNK, decode_frame, grid_for, save_npz, unpack_labels
from .recording import read_index

SIZE = (416, 234)
STEP = 3
MAX_SPAN = 7
LK = {"winSize": (21, 21), "maxLevel": 3}
ENLARGE = np.ones((7, 7), dtype=np.uint8)


@dataclass
class Keyframe:
    key: int
    stamp: int
    gray: np.ndarray
    floor: np.ndarray
    allowed: np.ndarray
    pose: object
    basis: np.ndarray
    features: np.ndarray
    feature_ground: np.ndarray
    orb_px: np.ndarray | None
    orb_ground: np.ndarray | None
    descriptors: np.ndarray | None


def floor_positions(pixels, grid, pose):
    if not len(pixels):
        return np.empty((0, 2)), np.zeros(0, dtype=bool)
    raw = (pixels + 0.5) * np.asarray(grid.raw_size) / SIZE - 0.5
    unit = cv2.undistortPoints(raw, grid.matrix, grid.distortion).reshape(-1, 2)
    rays = np.column_stack((unit, np.ones(len(pixels)))) @ pose.rotation
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = -pose.height_m * rays[:, :2] / rays[:, 2, None]
    valid = (rays[:, 2] < -0.08) & (np.abs(xy[:, 0]) < 2.1)
    valid &= (xy[:, 1] > 0.36) & (xy[:, 1] < 4.3)
    valid &= np.sum(unit**2, axis=1) < grid.max_radius_sq
    return xy, valid


def predict_pixels(world, after, grid):
    xy = world @ after.basis
    ground = np.column_stack((xy, np.zeros(len(xy))))
    camera = ground @ after.pose.rotation.T + after.pose.translation
    raw = cv2.projectPoints(
        camera,
        np.zeros(3),
        np.zeros(3),
        grid.matrix,
        grid.distortion,
    )[0].reshape(-1, 2)
    pixels = (raw + 0.5) * np.asarray(SIZE) / grid.raw_size - 0.5
    inside = ((pixels >= 0) & (pixels < SIZE)).all(axis=1) & (camera[:, 2] > 0.08)
    return pixels, inside


def point_mask(mask, pixels):
    rounded = np.rint(pixels).astype(int)
    valid = ((rounded >= 0) & (rounded < SIZE)).all(axis=1)
    x, y = rounded[valid].T
    valid[valid.copy()] = mask[y, x]
    return valid


def make_key(key, stamp, image, labels, q, mount, grid, clahe, orb):
    pose = mount.ground_pose(q)
    basis = (quaternion_rotation(q) @ mount.camera_to_imu @ pose.rotation)[:2, :2]
    gray = cv2.cvtColor(
        cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    gray = clahe.apply(gray)
    floor = cv2.resize(
        (labels == 0).astype(np.uint8), SIZE, interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    allowed = cv2.dilate(floor.astype(np.uint8), ENLARGE).astype(bool)
    candidates = cv2.goodFeaturesToTrack(
        gray,
        140,
        0.006,
        5.5,
        mask=allowed.astype(np.uint8) * 255,
    )
    points = (
        candidates.reshape(-1, 2)
        if candidates is not None
        else np.empty((0, 2), np.float32)
    )
    ground, usable = floor_positions(points, grid, pose)
    points, ground = points[usable], ground[usable] @ basis.T
    orb_px = orbit = desc = None
    # The local fallback and the revisit check share these descriptors.
    if key % 3 == 0:
        kps, raw_desc = orb.detectAndCompute(gray, allowed.astype(np.uint8) * 255)
        if raw_desc is not None:
            pixels = np.asarray([kp.pt for kp in kps], dtype=np.float32)
            local, ok = floor_positions(pixels, grid, pose)
            if ok.sum() >= 15:
                orb_px, orbit, desc = pixels[ok], local[ok] @ basis.T, raw_desc[ok]
    return Keyframe(
        key,
        stamp,
        gray,
        floor,
        allowed,
        pose,
        basis,
        points,
        ground,
        orb_px,
        orbit,
        desc,
    )


def estimate_shift(old, new, strong, dt, allow_scale=True):
    if len(old) < 12:
        return None
    offset = old - new
    tol = 0.070 + 0.052 * dt
    center = np.median(offset, axis=0)
    close = np.linalg.norm(offset - center, axis=1) <= tol
    if close.sum() < 12 or close.mean() < 0.52:
        cluster = np.linalg.norm(offset[:, None] - offset[None, :], axis=2) <= tol
        close = cluster[cluster.sum(axis=1).argmax()]
    if supports(old, close, strong):
        shift = np.median(offset[close], axis=0)
        err = np.linalg.norm(offset[close] - shift, axis=1)
        quality = (
            min(1, close.sum() / 36) * close.mean() * 0.030 / max(0.010, np.median(err))
        )
        method = 0
    elif allow_scale:
        model, inlier = cv2.estimateAffinePartial2D(
            new,
            old,
            method=cv2.RANSAC,
            ransacReprojThreshold=tol,
            maxIters=400,
        )
        if model is None:
            return None
        close = inlier.ravel().astype(bool)
        scale = np.linalg.norm(model[:, 0])
        yaw = np.degrees(np.arctan2(model[1, 0], model[0, 0]))
        if (
            not 0.82 <= scale <= 1.20
            or abs(yaw) >= 6.5
            or not supports(old, close, strong)
        ):
            return None
        shift = model[:, 2]
        err = np.linalg.norm(old[close] - new[close] @ model[:, :2].T - shift, axis=1)
        quality = (
            0.62
            * min(1.0, close.sum() / 36)
            * close.mean()
            * 0.033
            / max(0.012, np.median(err))
        )
        method = 1
    else:
        return None
    if np.linalg.norm(shift) > 2.65 * dt + 0.09:
        return None
    return *shift, float(quality), int(close.sum()), float(np.median(err)), method


def supports(points, keep, strong):
    return (
        keep.sum() >= 12
        and keep.mean() >= 0.48
        and (strong & keep).sum() >= 5
        and np.ptp(points[keep], axis=0).min() >= 0.155
    )


def flow(before, after, grid):
    dt = (after.stamp - before.stamp) / 1e9
    points = before.features
    if len(points) < 12 or not 0.024 <= dt <= 0.78:
        return None
    initial, ok = predict_pixels(before.feature_ground, after, grid)
    initial[~ok] = points[~ok]
    initial = initial.astype(np.float32).reshape(-1, 1, 2)
    next_, status, _ = cv2.calcOpticalFlowPyrLK(
        before.gray,
        after.gray,
        points.reshape(-1, 1, 2),
        initial,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        **LK,
    )
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(
        after.gray,
        before.gray,
        next_,
        points.copy().reshape(-1, 1, 2),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        **LK,
    )
    next_, back = next_.reshape(-1, 2), back.reshape(-1, 2)
    consistent = (status.ravel() == 1) & (reverse.ravel() == 1)
    consistent &= np.linalg.norm(back - points, axis=1) <= 1.0
    consistent &= np.isfinite(next_).all(axis=1)
    ids = np.flatnonzero(consistent)
    ids = ids[point_mask(after.allowed, next_[ids])]
    after_xy, ground_ok = floor_positions(next_[ids], grid, after.pose)
    ids, after_xy = ids[ground_ok], after_xy[ground_ok]
    strong = point_mask(before.floor, points[ids]) & point_mask(after.floor, next_[ids])
    result = estimate_shift(
        before.feature_ground[ids],
        after_xy @ after.basis.T,
        strong,
        dt,
    )
    return None if result is None else (before.key, after.key, *result)


def orb_motion(before, after, matcher):
    dt = (after.stamp - before.stamp) / 1e9
    if before.descriptors is None or after.descriptors is None or not 0.06 < dt <= 0.78:
        return None
    best = {}
    for first, second in matcher.knnMatch(before.descriptors, after.descriptors, k=2):
        if first.distance >= 0.78 * second.distance or first.distance > 72:
            continue
        previous = best.get(first.trainIdx)
        if previous is None or previous.distance > first.distance:
            best[first.trainIdx] = first
    if len(best) < 12:
        return None
    a = [m.queryIdx for m in best.values()]
    b = [m.trainIdx for m in best.values()]
    strong = point_mask(before.floor, before.orb_px[a]) & point_mask(
        after.floor, after.orb_px[b]
    )
    result = estimate_shift(before.orb_ground[a], after.orb_ground[b], strong, dt)
    if result is not None:
        dx, dy, confidence, count, error, _ = result
        return before.key, after.key, dx, dy, 0.63 * confidence, count, error, 2
    return None


def build_keys(
    stream, frames, selected, first, saved, key_index, grid, mount, clahe, orb
):
    packed, quaternions = saved["labels"], saved["q"]
    keys = []
    for i in selected:
        q = quaternions[i - first]
        if not np.isfinite(q).all():
            keys.append(None)
            continue
        source = frames[i]
        raw = decode_frame(stream, source)
        labels = unpack_labels(packed[i - first])
        keys.append(
            make_key(
                key_index[i],
                source.timestamp_ns,
                raw,
                labels,
                q,
                mount,
                grid,
                clahe,
                orb,
            )
        )
    return keys


def track_recording(session, cache, output):
    cv2.setRNGSeed(401)
    _, camera = read_index(session)
    frames = camera[cache.first : cache.end]
    positions = list(range(0, len(frames), STEP))
    if positions[-1] != len(frames) - 1:
        positions.append(len(frames) - 1)
    key_index = {index: key for key, index in enumerate(positions)}
    intrinsics, mount = calibration(session)
    grid = grid_for(intrinsics)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(7, 5))
    orb = cv2.ORB_create(
        nfeatures=280, edgeThreshold=11, patchSize=21, fastThreshold=11
    )
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    history = deque(maxlen=MAX_SPAN)
    output.mkdir(parents=True, exist_ok=True)
    with (session / "camera.mjpg").open("rb") as stream:
        for chunk_number, path in enumerate(cache.files):
            start = chunk_number * CHUNK
            end = min(start + CHUNK, len(frames))
            selected = [index for index in range(start, end) if index in key_index]
            with np.load(path, allow_pickle=False) as data:
                keys = build_keys(
                    stream,
                    frames,
                    selected,
                    start,
                    data,
                    key_index,
                    grid,
                    mount,
                    clahe,
                    orb,
                )
            directions, edges = [], []
            orb_ids, orb_xy, orb_features = [], [], []
            for current in keys:
                if current is None:
                    directions.append(np.full(2, np.nan))
                    continue
                directions.append(current.basis[:, 1])
                strong = False
                for earlier in reversed(history):
                    gap = current.key - earlier.key
                    if gap not in (1, 2, 3, 5, 7) or (
                        gap >= 3 and strong and current.key % 4
                    ):
                        continue
                    result = flow(earlier, current, grid)
                    if result is not None:
                        edges.append(result)
                        if gap <= 2 and result[4] >= 0.42:
                            strong = True
                if not strong and current.descriptors is not None:
                    for earlier in reversed(history):
                        result = orb_motion(earlier, current, matcher)
                        if result is not None:
                            edges.append(result)
                            break
                if current.key % 15 == 0 and current.descriptors is not None:
                    orb_ids.extend([current.key] * len(current.descriptors))
                    orb_xy.extend(current.orb_ground)
                    orb_features.extend(current.descriptors)
                history.append(current)
            save_npz(
                output / f"motion_{start:05}.npz",
                raw_indices=selected,
                stamps=[frames[i].timestamp_ns for i in selected],
                forward=directions,
                edges=np.asarray(edges).reshape(-1, 8),
                orb_indices=np.asarray(orb_ids, dtype=np.int32),
                orb_ground=np.asarray(orb_xy, dtype=np.float32).reshape(-1, 2),
                orb_descriptors=np.asarray(orb_features, dtype=np.uint8).reshape(
                    -1, 32
                ),
            )
            if chunk_number % 10 == 0 or end == len(frames):
                print(
                    f"Ground motion: processed {end}/{len(frames)} raw frames",
                    flush=True,
                )
