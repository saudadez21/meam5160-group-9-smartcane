"""Robust ground-motion smoothing and optional repeated-place constraints."""

import cv2
import numpy as np


def initial_displacements(edges, n, fps):
    first, last = edges[:, :2].astype(int).T
    lo = np.zeros((n, 2))
    weights = np.zeros(n)
    average = edges[:, 2:4] / (last - first)[:, None]
    weight = np.clip(edges[:, 4], 0.12, 3) / (last - first)
    np.add.at(lo, first, average * weight[:, None])
    np.add.at(lo, last, -average * weight[:, None])
    weights += np.bincount(first, weight, minlength=n)
    weights -= np.bincount(last, weight, minlength=n)
    lo = np.cumsum(lo, axis=0)[:-1]
    weights = np.cumsum(weights)[:-1]
    support = weights > 1e-5
    speed = np.divide(
        lo, weights[:, None], out=np.zeros_like(lo), where=support[:, None]
    )
    known = np.flatnonzero(support)
    if known.size < n // 3:
        raise ValueError("Too little visual support for a route preview")
    t = np.arange(n - 1)
    interpolated = np.column_stack(
        [np.interp(t, known, speed[known, axis]) for axis in range(2)]
    )
    # Short gaps receive an interpolated velocity. Fade long gaps toward zero
    # without treating those positions as visually registered.
    next_index = np.minimum(np.searchsorted(known, t), len(known) - 1)
    distance = np.minimum(
        abs(known[next_index] - t), abs(known[np.maximum(0, next_index - 1)] - t)
    )
    interpolated *= np.exp(-np.maximum(0, distance - 3) / fps)[:, None]
    speed[~support] = interpolated[~support]
    return speed, support


def solve_positions(edges, n, seed, support, start=None):
    first, last = edges[:, :2].astype(int).T
    observed = edges[:, 2:4]
    quality = np.clip(edges[:, 4], 0.12, 3)
    long_range = last - first > 3
    fallback = np.where(support, 0.08, 0.60)
    smooth = 0.12
    estimate = seed.copy() if start is None else np.diff(start, axis=0)

    def project(x):
        prefix = np.concatenate((np.zeros((1, 2)), np.cumsum(x, axis=0)))
        return prefix[last] - prefix[first]

    def backproject(x):
        columns = [
            np.bincount(first, x[:, i], minlength=n)
            - np.bincount(last, x[:, i], minlength=n)
            for i in range(2)
        ]
        return np.cumsum(np.stack(columns, axis=1), axis=0)[:-1]

    for _ in range(5):
        residual = np.linalg.norm(project(estimate) - observed, axis=1)
        robust_scale = np.where(long_range, 1.0, 0.078)
        weights = quality / np.maximum(1.0, residual / robust_scale)
        magnitude = (
            np.cumsum(
                np.bincount(first, weights, minlength=n)
                - np.bincount(last, weights, minlength=n)
            )[:-1]
            + 2 * smooth
            + fallback
        )

        def normal(v, edge_weights=weights):
            change = np.diff(v, axis=0)
            result = (
                backproject(project(v) * edge_weights[:, None]) + fallback[:, None] * v
            )
            result[:-1] -= smooth * change
            result[1:] += smooth * change
            return result

        target = backproject(observed * weights[:, None]) + fallback[:, None] * seed
        remainder = target - normal(estimate)
        z = remainder / magnitude[:, None]
        direction = z.copy()
        error = float(np.sum(remainder * z))
        for _ in range(240):
            if error <= 1e-12:
                break
            trial = normal(direction)
            step = error / float(np.sum(direction * trial))
            estimate += step * direction
            remainder -= step * trial
            z = remainder / magnitude[:, None]
            after = float(np.sum(remainder * z))
            direction = z + (after / error) * direction
            error = after
    return np.vstack((np.zeros((1, 2)), np.cumsum(estimate, axis=0)))


def keyframes(data):
    ids, starts = np.unique(data["orb_indices"], return_index=True)
    results = {}
    for index, first, stop in zip(
        ids, starts, np.r_[starts[1:], len(data["orb_indices"])], strict=True
    ):
        results[int(index)] = (
            data["orb_descriptors"][first:stop],
            data["orb_ground"][first:stop],
        )
    return results


def closure(matcher, a, b):
    desc_old, xy_old = a
    desc_new, xy_new = b
    best = {}
    for first, second in matcher.knnMatch(desc_old, desc_new, k=2):
        if first.distance > 68 or first.distance >= 0.73 * second.distance:
            continue
        previous = best.get(first.trainIdx)
        if previous is None or previous.distance > first.distance:
            best[first.trainIdx] = first
    if len(best) < 18:
        return None
    old = xy_old[[m.queryIdx for m in best.values()]]
    new = xy_new[[m.trainIdx for m in best.values()]]
    transform, mask = cv2.estimateAffinePartial2D(
        old,
        new,
        method=cv2.RANSAC,
        ransacReprojThreshold=0.09,
        maxIters=1000,
    )
    if transform is None:
        return None
    keep = mask.ravel().astype(bool)
    angle = np.degrees(np.arctan2(transform[1, 0], transform[0, 0]))
    scale = np.linalg.norm(transform[:, 0])
    if (
        keep.sum() < 17
        or keep.mean() < 0.66
        or abs(angle) > 11
        or not 0.85 <= scale <= 1.17
    ):
        return None
    if np.ptp(old[keep], axis=0).min() < 0.27:
        return None
    offsets = old[keep] - new[keep]
    shift = np.median(offsets, axis=0)
    error = np.linalg.norm(offsets - shift, axis=1)
    if np.median(error) > 0.095 or np.linalg.norm(shift) > 5:
        return None
    return shift, int(keep.sum()), float(np.median(error))


def find_loops(data, positions, support, fps):
    frames = keyframes(data)
    ids = np.asarray(list(frames))
    if len(ids) < 8:
        return [], 0
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    found = []
    tested = 0
    for old in ids:
        nearby = ids[ids > old + 12 * fps]
        if not len(nearby):
            continue
        distance = np.linalg.norm(positions[nearby] - positions[old], axis=1)
        likely = nearby[np.argsort(distance)[:14]]
        likely = likely[
            np.linalg.norm(positions[likely] - positions[old], axis=1) <= 16
        ]
        if old <= 45 * fps:
            end = nearby[nearby >= (len(positions) - 70 * fps)]
            likely = np.union1d(likely, end)
        # Floor features at a long standstill contribute no new loop geometry.
        for new in likely:
            tested += 1
            result = closure(matcher, frames[int(old)], frames[int(new)])
            if result is None:
                continue
            shift, count, error = result
            correction = shift - (positions[new] - positions[old])
            found.append((int(old), int(new), shift, count, error, correction))

    # Demand repeat evidence on a distinct pair before deforming the route.
    verified = []
    for a in found:
        old, new, shift, count, error, correction = a
        witnesses = [
            b
            for b in found
            if b is not a
            and 0 < abs(b[0] - old) <= 4 * fps
            and 0 < abs(b[1] - new) <= 4 * fps
            and np.linalg.norm(b[-1] - correction) <= 1.1
        ]
        if witnesses:
            verified.append(a)
    picked = []
    for a in sorted(verified, key=lambda e: e[3] / (0.04 + e[4]), reverse=True):
        if any(
            abs(a[0] - b[0]) < 5 * fps and abs(a[1] - b[1]) < 5 * fps for b in picked
        ):
            continue
        # Ignore links that provide no baseline over estimated motion.
        if (
            np.linalg.norm(positions[a[1]] - positions[a[0]]) < 0.34
            and np.linalg.norm(a[2]) < 0.34
        ):
            continue
        if np.count_nonzero(support[a[0] : a[1]]) < 4:
            continue
        picked.append(a)
    return sorted(picked[:30]), tested


def contiguous_gaps(good, time):
    starts = np.flatnonzero(~good & np.r_[True, good[:-1]])
    stops = np.flatnonzero(~good & np.r_[good[1:], True])
    return [
        {"from_s": round(float(time[a]), 2), "to_s": round(float(time[b + 1]), 2)}
        for a, b in zip(starts, stops, strict=True)
        if time[b + 1] - time[a] >= 1.2
    ]
