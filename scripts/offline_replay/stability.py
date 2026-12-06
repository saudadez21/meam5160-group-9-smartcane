"""Compare frame-by-frame guidance, an occupancy history and hysteresis."""

import csv
from collections import deque

import cv2
import numpy as np

from smartcane.vision.bev import GRID_CELL_M
from smartcane.vision.tof_hazards import FRAME_WINDOW_NS, confirm, lane_hazards
from smartcane.vision.waypoint import DIRECTIONS, MIN_CLEAR_M, WaypointPlanner

from .association import calibration, check_tof_geometry, tof_returns
from .cache import grid_for, write_json
from .recording import read_imu, read_tof

MAX_PAIR_GAP_S = 0.24
VARIANTS = ("single_frame", "probability_map", "hysteresis", "combined")
GO = frozenset(DIRECTIONS)
HALF_LIFE_S = 0.50
OCCUPIED_VOTE = 1.50
CLEAR_VOTE = 1.0
LOG_ODDS_LIMIT = 2.4
SWITCH_MARGIN_M = 0.15
SWITCH_HOLD_S = 0.25
CAMERA_MODE = "camera_only"
TOF_MODE = "nominal_tof"


class ProbabilityMap:
    def __init__(self):
        self.log_odds = None

    def update(self, labels, matrix, dt):
        if (
            self.log_odds is None
            or not np.isfinite(matrix).all()
            or dt > MAX_PAIR_GAP_S
        ):
            self.log_odds = np.zeros(labels.shape, dtype=np.float32)
        else:
            self.log_odds = cv2.warpAffine(
                self.log_odds,
                matrix,
                labels.shape[::-1],
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            self.log_odds *= 2 ** (-dt / HALF_LIFE_S)

        clear = labels == 0
        occupied = (labels == 1) | (labels == 2)
        self.log_odds[clear] -= CLEAR_VOTE
        self.log_odds[occupied] += OCCUPIED_VOTE
        np.clip(self.log_odds, -LOG_ODDS_LIMIT, LOG_ODDS_LIMIT, out=self.log_odds)

        # Require a current observation before using history to classify a cell.
        stable = labels.copy()
        stable[clear & (self.log_odds > 0)] = 1
        stable[occupied & (self.log_odds < 0)] = 0
        return stable


class DirectionHysteresis:
    def __init__(self):
        self.direction = None
        self.challenger = None
        self.challenger_since = None

    def update(self, plan, time_s):
        if plan.decision not in GO:
            self.direction = self.challenger = self.challenger_since = None
            return plan.decision, plan.selected
        if self.direction is None or plan.decision == self.direction:
            self.direction = plan.decision
            self.challenger = None
            return plan.decision, plan.selected

        incumbent = max(
            (
                i
                for i, direction in enumerate(DIRECTIONS)
                if direction == self.direction
            ),
            key=lambda i: plan.paths[i].clear_m,
        )
        distance = plan.paths[incumbent].clear_m
        if distance + 1e-9 < MIN_CLEAR_M:
            self.direction = plan.decision
            self.challenger = None
            return plan.decision, plan.selected
        advantage = plan.paths[plan.selected].clear_m - distance
        if advantage + 1e-9 < SWITCH_MARGIN_M:
            self.challenger = None
            return self.direction, incumbent
        if self.challenger != plan.decision:
            self.challenger = plan.decision
            self.challenger_since = time_s
            return self.direction, incumbent
        if time_s - self.challenger_since + 1e-9 < SWITCH_HOLD_S:
            return self.direction, incumbent
        self.direction = plan.decision
        self.challenger = None
        return plan.decision, plan.selected


def decision_set(planner, labels, stable, hazards, time_s, filters):
    raw = planner.plan(labels, hazards)
    mapped = planner.plan(stable, hazards)
    specs = (
        (raw, (raw.decision, raw.selected)),
        (mapped, (mapped.decision, mapped.selected)),
        (raw, filters[0].update(raw, time_s)),
        (mapped, filters[1].update(mapped, time_s)),
    )
    results = {}
    for name, (plan, (decision, selected)) in zip(VARIANTS, specs, strict=True):
        clear = plan.paths[selected].clear_m if selected is not None else None
        raw_path = raw.paths[selected] if selected is not None else None
        conflicts_with_raw_obstacle = bool(
            raw_path is not None
            and raw_path.limit == "blocked"
            and raw_path.clear_m + 1e-9 < MIN_CLEAR_M
        )
        results[name] = (decision, clear, conflicts_with_raw_obstacle)
    return results


def ground_warp(grid, old_xy, old_forward, new_xy, new_forward):
    def basis(forward):
        return np.column_stack(((forward[1], -forward[0]), forward))

    old_axes, new_axes = basis(old_forward), basis(new_forward)
    camera_transform = np.eye(3)
    camera_transform[:2, :2] = new_axes.T @ old_axes
    camera_transform[:2, 2] = new_axes.T @ (old_xy - new_xy)
    coordinates = np.array(
        (
            (GRID_CELL_M, 0, grid.x[0]),
            (0, -GRID_CELL_M, grid.y[0]),
            (0, 0, 1),
        )
    )
    return (np.linalg.inv(coordinates) @ camera_transform @ coordinates)[:2]


def replay_stability(session, cache, output, start=None, end=None):
    check_tof_geometry(session)
    intrinsics, mount = calibration(session)
    grid = grid_for(intrinsics)
    planner = WaypointPlanner(grid)
    imu = read_imu(session)
    evidence = []
    for frame in read_tof(session):
        returns = tof_returns(frame, imu, mount)
        if returns is not None:
            evidence.append((frame.timestamp_ns, lane_hazards(returns.local)))
    with np.load(output / "trajectory.npz", allow_pickle=False) as file:
        trajectory = dict(file)
    begin = trajectory["times"][0] if start is None else start
    finish = trajectory["times"][-1] if end is None else end
    if finish <= begin:
        raise ValueError("The stability interval is empty")
    times = trajectory["times"]
    targets = np.arange(begin, finish, 1 / 8)
    idx = np.searchsorted(times, targets).clip(1, len(times) - 1)
    picks = set(
        np.where(targets - times[idx - 1] <= times[idx] - targets, idx - 1, idx)
    )
    masks = []
    for path in cache.files:
        with np.load(path, allow_pickle=False) as data:
            masks.extend(data["bevs"])
    if len(masks) != len(times):
        raise ValueError("Trajectory and BEV cache do not match")

    origin = cache.info["recording_start_ns"]
    history = ProbabilityMap()
    modes = ("camera", "camera_tof")
    switches = {mode: dict.fromkeys(VARIANTS, (0, 0)) for mode in modes}
    filters = {mode: [DirectionHysteresis(), DirectionHysteresis()] for mode in modes}
    previous = {mode: {} for mode in modes}
    newest = 0
    active = deque()
    rows = []
    old = None
    for i in sorted(picks):
        time = times[i]
        stamp = origin + round(time * 1e9)
        while newest < len(evidence) and evidence[newest][0] <= stamp:
            active.append(evidence[newest])
            newest += 1
        while active and active[0][0] < stamp - FRAME_WINDOW_NS:
            active.popleft()
        dt = 0 if old is None else time - times[old]
        valid = trajectory["usable"][i]
        continuous = old is not None and dt <= MAX_PAIR_GAP_S and valid
        if not continuous:
            history = ProbabilityMap()
            filters = {
                mode: [DirectionHysteresis(), DirectionHysteresis()] for mode in modes
            }
            previous = {mode: {} for mode in modes}
        matrix = np.full((2, 3), np.nan)
        if continuous and trajectory["direct"][old : i + 1].all():
            xy, heading = trajectory["xy"], trajectory["focal"]
            matrix = ground_warp(grid, xy[old], heading[old], xy[i], heading[i])
        mask = masks[i]
        stable = history.update(mask, matrix, dt)
        row = {"seconds": round(float(time), 4), "usable": bool(valid)}
        for mode, hazards in (
            ("camera", None),
            ("camera_tof", confirm([item[1] for item in active])),
        ):
            result = decision_set(planner, mask, stable, hazards, time, filters[mode])
            for name, (decision, _, conflict) in result.items():
                row[f"{mode}_{name}"] = decision
                row[f"{mode}_{name}_raw_block_conflict"] = conflict
                last = previous[mode].get(name)
                if last is not None:
                    any_change, moving_change = switches[mode][name]
                    changed = decision != last
                    both_moving = decision in GO and last in GO
                    switches[mode][name] = (
                        any_change + changed,
                        moving_change + (changed and both_moving),
                    )
                previous[mode][name] = decision
        rows.append(row)
        old = i if valid else None
    if not rows:
        raise ValueError("No camera frames in the requested stability interval")
    with (output / "stability_frames.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write_json(
        output / "stability_summary.json",
        {
            "frames": len(rows),
            "source_interval_s": [float(begin), float(finish)],
            "changes": {
                mode: {
                    name: {
                        "all_states": int(changes[0]),
                        "while_moving": int(changes[1]),
                        "raw_obstacle_conflicts": sum(
                            row[f"{mode}_{name}_raw_block_conflict"] for row in rows
                        ),
                    }
                    for name, changes in variants.items()
                }
                for mode, variants in switches.items()
            },
        },
    )
    print(f"Stability comparison: {len(rows)} frames replayed", flush=True)
