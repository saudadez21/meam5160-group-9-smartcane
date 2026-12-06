"""Render a relative semantic route from offline BEV observations."""

import csv

import cv2
import numpy as np

from smartcane.vision.bev import UNKNOWN
from smartcane.vision.segmentation_common import MODEL_SIZE

from .association import calibration
from .cache import decode_frame, grid_for, unpack_labels, write_json
from .recording import read_index

WIDTH, HEIGHT = 1280, 720
VIDEO_FPS = 12
FINAL_HOLD_FRAMES = VIDEO_FPS * 4
CELL_M = 0.12
FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (21, 26, 31)
PAPER = (29, 36, 43)
FOREGROUND = (238, 243, 245)
SECONDARY = (164, 177, 186)
FLOOR = (108, 165, 102)
ROAD = (105, 129, 191)
OBSTACLE = (151, 93, 151)
ROUTE = (237, 205, 83)
ESTIMATED = (87, 166, 248)
CURRENT = (255, 244, 186)
START_END = (235, 238, 244)
SEMANTIC = np.full((256, 3), PAPER, dtype=np.uint8)
SEMANTIC[:3] = [FLOOR, ROAD, OBSTACLE]


def label(image, words, x, y, size=0.53, color=FOREGROUND, thickness=1):
    cv2.putText(
        image, words, (int(x), int(y)), FONT, size, color, thickness, cv2.LINE_AA
    )


def clock(t):
    seconds = int(t)
    return f"{seconds // 60:02}:{seconds % 60:02}"


def frame_transform(positions, directions):
    centered = positions - positions.mean(axis=0)
    _, vectors = np.linalg.eigh(centered.T @ centered)
    x = vectors[:, -1]
    if x @ (positions[len(positions) // 3] - positions[0]) < 0:
        x = -x
    rotation = np.column_stack((x, [-x[1], x[0]]))
    position = positions @ rotation
    forwards = directions @ rotation
    return position, forwards, rotation


class Atlas:
    def __init__(self, grid, positions, forwards, rotation, valid):
        self.positions = positions
        self.forwards = forwards
        self.valid = valid
        self.rotation = rotation
        self.min_xy = positions.min(axis=0) - 4.6
        self.max_xy = positions.max(axis=0) + 4.6
        self.dims = tuple(np.ceil((self.max_xy - self.min_xy) / CELL_M).astype(int))
        self.votes = np.zeros((self.dims[1] * self.dims[0], 3), np.float32)
        self.colors = np.full((self.dims[1] * self.dims[0], 3), PAPER, dtype=np.uint8)
        self.centers = grid.points[:, :2]
        self.near = (grid.points[:, 1] < 3.55) & (grid.points[:, 1] >= 0.40)
        self.range_weight = np.maximum(0.30, 1 - 0.19 * grid.points[:, 1])
        self.latest = -1
        self.landmarks = ()

    def include(self, index, labels):
        self.latest = index
        if not self.valid[index] or not np.all(np.isfinite(self.forwards[index])):
            return
        flat = labels.ravel()
        observed = (flat <= 2) & self.near
        if not observed.any():
            return
        forward = self.forwards[index]
        right = np.array([forward[1], -forward[0]])
        pose = np.column_stack((right, forward))
        points = self.centers[observed] @ pose.T + self.positions[index]
        cells = np.floor((points - self.min_xy) / CELL_M).astype(int)
        flat_cell = (self.dims[1] - 1 - cells[:, 1]) * self.dims[0] + cells[:, 0]
        unique, indices = np.unique(flat_cell, return_inverse=True)
        counts = np.bincount(indices)
        classes = flat[observed]
        weights = self.range_weight[observed]
        for klass in range(3):
            evidence = np.bincount(
                indices, weights * (classes == klass), minlength=len(unique)
            )
            self.votes[unique, klass] += evidence / counts
        evidence = self.votes[unique]
        dominant = evidence.argmax(axis=1).astype(np.uint8)
        dominant[evidence.sum(axis=1) < 0.24] = 255
        self.colors[unique] = SEMANTIC[dominant]

    def fit(self, size):
        full_w, full_h = size
        px_per_m = min(
            (full_w - 50) / (self.dims[0] * CELL_M),
            (full_h - 44) / (self.dims[1] * CELL_M),
        )
        extent = np.rint(np.asarray(self.dims) * CELL_M * px_per_m).astype(int)
        left, top = ((np.asarray(size) - extent) // 2).tolist()
        return px_per_m, left, top, int(extent[0]), int(extent[1])

    def canvas(self, size, include_end=False):
        px_per_m, left, top, map_w, map_h = self.fit(size)
        image = np.full((size[1], size[0], 3), PAPER, dtype=np.uint8)
        raster = self.colors.reshape(self.dims[1], self.dims[0], 3)
        image[top : top + map_h, left : left + map_w] = cv2.resize(
            raster, (map_w, map_h), interpolation=cv2.INTER_AREA
        )

        def pixel(points):
            points = (np.asarray(points) - self.min_xy) * px_per_m
            points = points.copy()
            points[..., 0] += left
            points[..., 1] = top + map_h - points[..., 1]
            return np.rint(points).astype(np.int32)

        # Dots indicate local 10 m spacing.
        low = np.ceil(self.min_xy / 10) * 10
        high = self.max_xy
        xg, yg = np.meshgrid(
            np.arange(low[0], high[0], 10), np.arange(low[1], high[1], 10)
        )
        for point in pixel(np.column_stack((xg.ravel(), yg.ravel()))):
            if np.all(image[point[1], point[0]] == PAPER):
                cv2.circle(image, tuple(point), 1, (51, 60, 69), -1)

        route = pixel(self.positions[: self.latest + 1])
        mask = self.valid[1 : self.latest + 1] & self.valid[: self.latest]
        cuts = np.r_[0, np.flatnonzero(np.diff(mask.astype(np.int8))) + 1, len(mask)]
        lw = 2 if size[0] > 1000 else 1
        for first, last in zip(cuts[:-1], cuts[1:], strict=True):
            if first == last:
                continue
            if mask[first]:
                cv2.polylines(
                    image, [route[first : last + 1]], False, ROUTE, lw, cv2.LINE_AA
                )
            else:
                for i in range(first, last, 5):
                    cv2.polylines(
                        image,
                        [route[i : min(last, i + 2) + 1]],
                        False,
                        ESTIMATED,
                        lw,
                        cv2.LINE_AA,
                    )
        if len(route):
            origin = tuple(route[0])
            cv2.circle(image, origin, 5, PAPER, -1, cv2.LINE_AA)
            cv2.circle(image, origin, 4, START_END, 1, cv2.LINE_AA)
            label(image, "START", origin[0] + 8, origin[1] - 7, 0.39, SECONDARY)
            latest = tuple(route[-1])
            cv2.circle(image, latest, 7, PAPER, -1, cv2.LINE_AA)
            cv2.circle(
                image,
                latest,
                5,
                CURRENT if self.valid[self.latest] else ESTIMATED,
                -1,
                cv2.LINE_AA,
            )
            forward = self.forwards[self.latest]
            if np.isfinite(forward).all() and not include_end:
                tip = tuple(
                    pixel(self.positions[self.latest] + (13 / px_per_m) * forward)
                )
                cv2.arrowedLine(
                    image, latest, tip, CURRENT, 2, cv2.LINE_AA, tipLength=0.4
                )
            if include_end:
                label(image, "END", latest[0] + 8, latest[1] + 14, 0.45, START_END)
        for number, (i, key) in enumerate(self.landmarks):
            if i <= self.latest:
                px, py = pixel(self.positions[i])
                cv2.circle(image, (px, py), 3, FOREGROUND, 1, cv2.LINE_AA)
                label(
                    image,
                    key,
                    px + 6,
                    py - 8 if number == 0 else py + 13,
                    0.38,
                    SECONDARY,
                )
        scale = 10 if px_per_m * 10 >= 25 else 20
        x = size[0] - 124
        y = size[1] - 24
        span = round(scale * px_per_m)
        if span > 82:
            scale = 5
            span = round(scale * px_per_m)
        cv2.line(image, (x, y), (x + span, y), FOREGROUND, 2, cv2.LINE_AA)
        cv2.line(image, (x, y - 4), (x, y + 4), FOREGROUND, 1, cv2.LINE_AA)
        cv2.line(
            image, (x + span, y - 4), (x + span, y + 4), FOREGROUND, 1, cv2.LINE_AA
        )
        label(image, f"{scale} m approx.", x, y - 9, 0.41, SECONDARY)
        return image


def legend(image, x, y):
    items = (
        ("Walkable", FLOOR),
        ("Road / risky", ROAD),
        ("Obstacle", OBSTACLE),
        ("Visual route", ROUTE),
        ("Estimated gap", ESTIMATED),
    )
    for title, color in items:
        cv2.rectangle(image, (x, y - 10), (x + 13, y + 2), color, -1)
        label(image, title, x + 19, y + 1, 0.44, SECONDARY)
        x += 31 + cv2.getTextSize(title, FONT, 0.44, 1)[0][0]


def same_extent_atlas(grid, trajectory, origin, basis, padding):
    points = trajectory["xy"] @ basis
    forwards = trajectory["focal"] @ basis
    # Account for the widest possible projection from any fitted position.
    bounds = np.vstack(
        (points, points.min(axis=0) - padding, points.max(axis=0) + padding)
    )
    atlas = Atlas(grid, bounds, forwards, basis, trajectory["write"])
    atlas.positions = points
    for timed, title in origin:
        index = int(np.argmin(abs(trajectory["times"] - timed)))
        atlas.landmarks = (*atlas.landmarks, (index, title))
    return atlas


def load_walls(output):
    path = output / "wall_cells.csv"
    if not path.exists():
        return np.empty((0, 4))
    with path.open(newline="", encoding="utf-8") as stream:
        return np.asarray(
            [
                (
                    float(row["x_m"]),
                    float(row["y_m"]),
                    float(row["occupancy_score"]),
                    float(row["confirmed_at_s"]),
                )
                for row in csv.DictReader(stream)
            ]
        ).reshape(-1, 4)


def paint_walls(panel, atlas, walls, basis):
    if not len(walls):
        return
    rate, left, top, _, map_h = atlas.fit((panel.shape[1], panel.shape[0]))
    pixels = (walls[:, :2] @ basis - atlas.min_xy) * rate
    pixels[:, 0] += left
    pixels[:, 1] = top + map_h - pixels[:, 1]
    for point, score in zip(np.rint(pixels).astype(int), walls[:, 2], strict=True):
        thickness = max(1, round(CELL_M * rate))
        color = tuple(int(v) for v in (np.array([225, 120, 232]) * (0.8 + 0.2 * score)))
        cv2.rectangle(
            panel,
            point - thickness // 2,
            point + thickness // 2,
            color,
            -1,
            cv2.LINE_AA,
        )


def combined_canvas(near, far, size, walls, basis, *, final=False):
    if far is None:
        panel = near.canvas(size, include_end=final)
    else:
        # Current near observations always win over distant ground evidence.
        known = near.votes.sum(axis=1) >= 0.24
        old = far.colors[known].copy()
        far.colors[known] = near.colors[known]
        panel = far.canvas(size, include_end=final)
        far.colors[known] = old
    paint_walls(panel, near, walls, basis)
    return panel


def layout(frame, local, atlas, data_time, end_time, state):
    canvas = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
    label(canvas, "SmartCane   /   Offline semantic map", 20, 31, 0.67, FOREGROUND, 2)
    label(canvas, f"{clock(data_time)} / {clock(end_time)}", 1117, 30, 0.56)
    label(canvas, "Camera", 20, 64, 0.49, SECONDARY)
    label(canvas, "Local BEV", 20, 317, 0.49, SECONDARY)
    label(canvas, "Accumulated observations", 408, 64, 0.52, SECONDARY)
    canvas[78:290, 20:396] = cv2.resize(frame, (376, 212), interpolation=cv2.INTER_AREA)
    canvas[332:644, 20:357] = cv2.resize(
        SEMANTIC[local], (337, 312), interpolation=cv2.INTER_NEAREST
    )
    canvas[78:642, 408:1260] = atlas
    legend(canvas, 408, 670)
    title = (
        "Current observation"
        if state == "visual"
        else state.replace("_", " ").capitalize()
    )
    label(canvas, title, 20, 668, 0.46, SECONDARY if state == "visual" else ESTIMATED)
    label(canvas, "Relative position from camera and IMU", 408, 698, 0.46, SECONDARY)
    return canvas


def render(session, cache, output, side, far_m, doors, speed, still_only=False):
    with np.load(output / "trajectory.npz", allow_pickle=False) as data:
        trajectory = dict(data)
    intrinsics, mount = calibration(session)
    near_grid = grid_for(intrinsics)
    far_grid = grid_for(intrinsics, width=2 * side, far=far_m, cell=0.12)
    _, _, basis = frame_transform(trajectory["xy"], trajectory["focal"])
    landmarks = zip(doors, ("EXIT AREA", "RETURN DOOR"), strict=False)
    padding = np.hypot(side, far_m) if far_m > 3.55 or side > 2 else 0
    near = same_extent_atlas(near_grid, trajectory, list(landmarks), basis, padding)
    far = None
    if padding:
        far = same_extent_atlas(
            far_grid,
            trajectory,
            list(
                zip(
                    doors,
                    ("EXIT AREA", "RETURN DOOR"),
                    strict=False,
                )
            ),
            basis,
            padding,
        )
        x, y = far_grid.points[:, :2].T
        far.near = (y >= 0.40) & ((abs(x) >= 2) | (y >= 3.55))
    walls = load_walls(output)
    _, indexed = read_index(session)
    times = trajectory["times"]
    targets = np.arange(0, times[-1], speed / VIDEO_FPS)
    after = np.searchsorted(times, targets).clip(1, len(times) - 1)
    nearest = np.where(
        targets - times[after - 1] <= times[after] - targets, after - 1, after
    )
    picks = {}
    for t, index in zip(targets, nearest, strict=True):
        picks.setdefault(int(index), []).append(t)
    pending = output / "route.pending.mp4"
    writer = (
        None
        if still_only
        else cv2.VideoWriter(
            str(pending), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (WIDTH, HEIGHT)
        )
    )
    if writer is not None and not writer.isOpened():
        raise RuntimeError("MP4 writer unavailable")
    n = 0
    try:
        with (session / "camera.mjpg").open("rb") as stream:
            for path in cache.files:
                with np.load(path, allow_pickle=False) as data:
                    masks = data["bevs"]
                    packed = data["labels"] if far is not None else None
                    attitudes = data["q"] if far is not None else None
                for offset, labels in enumerate(masks):
                    near.include(n, labels)
                    if far is not None:
                        if trajectory["write"][n]:
                            mask = unpack_labels(packed[offset])
                            mask[mask == 2] = UNKNOWN
                            more = far_grid.lookup(
                                mount.ground_pose(attitudes[offset]), MODEL_SIZE
                            ).sample(mask, UNKNOWN)
                            far.include(n, more)
                        else:
                            far.latest = n
                    if writer is not None and n in picks:
                        selected = indexed[int(trajectory["seq"][n])]
                        frame = decode_frame(stream, selected)
                        for tick in picks[n]:
                            preview = combined_canvas(
                                near,
                                far,
                                (852, 564),
                                walls[walls[:, 3] <= tick],
                                basis,
                                final=n == len(times) - 1,
                            )
                            writer.write(
                                layout(
                                    frame,
                                    labels,
                                    preview,
                                    tick,
                                    times[-1],
                                    trajectory["status"][n],
                                )
                            )
                    n += 1
        if n != len(times):
            raise ValueError("The trajectory and BEV cache have different frame counts")
        final = combined_canvas(near, far, (1700, 930), walls, basis, final=True)
        canvas = np.full((1050, 1760, 3), BG, dtype=np.uint8)
        label(
            canvas, "SmartCane   /   Offline semantic map", 30, 43, 0.91, FOREGROUND, 2
        )
        canvas[64:994, 30:1730] = final
        legend(canvas, 30, 1025)
        if not cv2.imwrite(str(output / "full_route_map.png"), canvas):
            raise RuntimeError("Could not write the map image")
        if writer is not None:
            slide = cv2.resize(canvas, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            for _ in range(FINAL_HOLD_FRAMES):
                writer.write(slide)
    finally:
        if writer is not None:
            writer.release()
    video_frames = len(targets) + FINAL_HOLD_FRAMES if writer is not None else 0
    if writer is not None:
        reader = cv2.VideoCapture(str(pending))
        try:
            if (
                not reader.isOpened()
                or int(reader.get(cv2.CAP_PROP_FRAME_COUNT)) != video_frames
            ):
                raise RuntimeError(
                    "The encoded video frame count differs from the replay"
                )
        finally:
            reader.release()
        pending.replace(output / "route.mp4")
    write_json(
        output / "render_summary.json",
        {
            "estimated_route": True,
            "side_m": side,
            "far_m": far_m,
            "merged_observations": int(trajectory["write"].sum()),
            "video_speed": speed,
            "video_frames": video_frames,
        },
    )
