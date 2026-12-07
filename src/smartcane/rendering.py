"""Render the camera, segmentation and waypoint panels on the viewing computer."""

import cv2
import numpy as np

from smartcane.vision.bev import GRID_CELL_M
from smartcane.vision.probability_bev import MARGIN_LEVELS, MARGIN_SHIFT, SOURCE_MASK
from smartcane.vision.segmentation_common import COLORS
from smartcane.vision.waypoint import PATH_LENGTH_M, PLANNING_WIDTH_M

CANVAS_SIZE = (848, 528)
MAP_SIZE = 384
BACKGROUND = (20, 23, 28)
UNKNOWN_COLOR = (56, 56, 56)
PALETTE = np.full((256, 3), UNKNOWN_COLOR, dtype=np.uint8)
PALETTE[: len(COLORS)] = COLORS
FONT = cv2.FONT_HERSHEY_SIMPLEX
CHOICES = (("LEFT", "go left"), ("FRONT", "go straight"), ("RIGHT", "go right"))
HORIZON_M = 4.0
STOP_REASONS = {
    "blocked": "Blocked",
    "coverage": "Out of view",
    "confidence": "Low confidence",
    "confirming": "Confirming",
    "drop": "Drop",
}


def probability_colors(cells):
    """Color observed cells by walkable score and unobserved cells gray."""
    walkable = cells[..., :1].astype(np.float32) / 255
    low = np.array([52, 66, 218], dtype=np.float32)
    high = np.array([74, 210, 55], dtype=np.float32)
    colors = low + walkable * (high - low)
    flags = cells[..., -1]
    margin = (flags[..., None] >> MARGIN_SHIFT).astype(np.float32) / MARGIN_LEVELS
    colors += margin * (np.array([88, 153, 249], dtype=np.float32) - colors)
    colors[(flags & SOURCE_MASK) == 0] = UNKNOWN_COLOR
    return colors.astype(np.uint8)


def to_pixels(points):
    scaled = (points + [PLANNING_WIDTH_M / 2, -HORIZON_M]) * [
        MAP_SIZE / PLANNING_WIDTH_M,
        -MAP_SIZE / HORIZON_M,
    ]
    return np.rint(scaled).astype(np.int32)


def draw_paths(panel, plan):
    paths = plan["paths"]
    selected = plan["selected"]
    order = [i for i in range(len(paths)) if i != selected]
    if selected is not None:
        order.append(selected)
    for index in order:
        path = paths[index]
        points = to_pixels(np.asarray(path["points"], dtype=float))
        stations = np.linspace(0, path.get("length_m", PATH_LENGTH_M), len(points))
        for begin in range(0, len(points) - 2, 4):
            polyline = points[begin : begin + 3]
            cv2.polylines(panel, [polyline], False, (213, 183, 151), 1, cv2.LINE_AA)
        start, end = path["start_m"], path["end_m"]
        if start is None or end is None:
            continue
        clear = points[(stations >= start - 1e-6) & (stations <= end + 1e-6)]
        if not len(clear):
            continue
        color = (240, 230, 92) if index == selected else (230, 105, 50)
        cv2.polylines(panel, [clear], False, (18, 24, 29), 4, cv2.LINE_AA)
        cv2.polylines(panel, [clear], False, color, 2, cv2.LINE_AA)
        cv2.circle(panel, clear[-1], 4, color, 1, cv2.LINE_AA)


def button(canvas, label, x, y, active, *, stop=False):
    color = (75, 93, 255) if stop else (240, 230, 92)
    cv2.rectangle(
        canvas, (x, y), (x + 121, y + 27), color if active else (44, 48, 58), -1
    )
    width = cv2.getTextSize(label, FONT, 0.51, 1)[0][0]
    cv2.putText(
        canvas,
        label,
        (x + (122 - width) // 2, y + 19),
        FONT,
        0.51,
        BACKGROUND if active else (191, 198, 208),
        1,
        cv2.LINE_AA,
    )


def render(frame):
    canvas = np.full((CANVAS_SIZE[1], CANVAS_SIZE[0], 3), BACKGROUND, dtype=np.uint8)
    top = cv2.resize(frame.image, (416, 234), interpolation=cv2.INTER_AREA)
    labels = cv2.resize(frame.labels, (416, 234), interpolation=cv2.INTER_NEAREST)
    canvas[16:250, 16:432] = top
    canvas[266:500, 16:432] = cv2.addWeighted(top, 0.5, PALETTE[labels], 0.5, 0)

    panel = canvas[16:400, 448:832]
    panel[:] = UNKNOWN_COLOR
    ground = (
        probability_colors(frame.bev_probabilities)
        if frame.bev_probabilities is not None
        else PALETTE[frame.bev]
    )
    near_row = round(MAP_SIZE * ground.shape[0] * GRID_CELL_M / HORIZON_M)
    panel[:near_row] = cv2.resize(
        ground,
        (MAP_SIZE, near_row),
        interpolation=cv2.INTER_NEAREST,
    )
    for meter in (1, 2, 3, 4):
        y = round((1 - meter / HORIZON_M) * MAP_SIZE)
        cv2.line(panel, (0, y), (MAP_SIZE - 1, y), (89, 89, 89), 1)
        cv2.putText(
            panel,
            f"{meter} m",
            (341, max(15, y - 3)),
            FONT,
            0.42,
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )
    if plan := frame.metadata.get("waypoint"):
        draw_paths(panel, plan)

    decision = frame.metadata["decision"]
    for index, (label, action) in enumerate(CHOICES):
        button(canvas, label, 448 + 131 * index, 412, decision == action)
    button(canvas, "STOP", 579, 448, decision == "stop", stop=True)
    if decision == "unknown":
        cv2.putText(
            canvas, "Unknown", (603, 497), FONT, 0.48, (191, 198, 208), 1, cv2.LINE_AA
        )
    if (
        plan
        and decision == "stop"
        and (reason := STOP_REASONS.get(plan.get("stop_reason")))
    ):
        cv2.putText(
            canvas, reason, (711, 466), FONT, 0.43, (191, 198, 208), 1, cv2.LINE_AA
        )
    if frame.bev_probabilities is not None:
        cv2.putText(
            canvas,
            "P(walkable)   Shaded: margin   Gray: unobserved",
            (454, 518),
            FONT,
            0.43,
            (191, 198, 208),
            1,
            cv2.LINE_AA,
        )
    return canvas
