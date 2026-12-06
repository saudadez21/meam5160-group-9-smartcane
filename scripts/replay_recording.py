"""Replay a self-contained SmartCane recording package."""

import argparse
import math
import tomllib
from pathlib import Path

import cv2
from offline_replay.cache import LabelCache, infer
from offline_replay.height import replay_height
from offline_replay.motion import track_recording
from offline_replay.render import render
from offline_replay.segmenter import open_segmenter
from offline_replay.stability import replay_stability
from offline_replay.trajectory import solve
from offline_replay.walls import replay_walls

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "config/offline-replay.toml"
STAGES = ("infer", "motion", "route", "height", "walls", "stability", "render")


def config_from(path):
    with DEFAULT_CONFIG.open("rb") as stream:
        config = tomllib.load(stream)
    if path != DEFAULT_CONFIG:
        with path.open("rb") as stream:
            config.update(tomllib.load(stream))
    door = config["door_anchor_s"]
    intervals = config["wall_windows_s"]
    if (
        config["backend"] not in ("cpu", "cuda", "npu")
        or config["threads"] < 1
        or not 2 <= config["map_side_m"] <= 12
        or not 3.55 <= config["map_far_m"] <= 20
        or not math.isfinite(config["video_speed"])
        or config["video_speed"] <= 0
        or (door and (len(door) != 2 or not 0 <= door[0] < door[1]))
        or any(
            len(window) != 2 or not 0 <= window[0] < window[1] for window in intervals
        )
        or not 0 <= config.get("start_s", 0) < config.get("end_s", math.inf)
    ):
        raise ValueError("Invalid backend, replay interval or map settings")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config = config_from(args.config)
    session = args.recording.resolve()
    output = (args.output or REPO / "temp/offline-replay" / session.name).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stages = STAGES if args.stage == "all" else (args.stage,)
    label_directory = output / "labels"
    motion_directory = output / "motion"
    model = REPO / config["model"]
    library = REPO / config["library"]
    backend, threads = config["backend"], config["threads"]
    for stage in stages:
        if stage == "infer":
            infer(session, label_directory, model, backend, threads, library)
            continue
        if stage == "height":
            interval = {
                "start_s": config.get("start_s", 0),
                "end_s": config.get("end_s", math.inf),
            }
            if (label_directory / "manifest.json").exists():
                cache = LabelCache(session, label_directory)
                result = replay_height(
                    session, output, label_reader=cache.label, **interval
                )
            else:
                with open_segmenter(model, backend, threads, library) as segmenter:
                    result = replay_height(
                        session, output, segmenter=segmenter, **interval
                    )
            print(
                f"Height comparison: {result['estimates']['tof']['stable_frames']} "
                f"ToF-only and {result['estimates']['fused']['stable_frames']} "
                "camera-gated estimates",
                flush=True,
            )
            continue
        cache = LabelCache(session, label_directory)
        if stage == "motion":
            track_recording(session, cache, motion_directory)
        elif stage == "route":
            solve(session, cache, motion_directory, output, config["door_anchor_s"])
        elif stage == "walls":
            replay_walls(session, cache, output, config["wall_windows_s"])
        elif stage == "stability":
            replay_stability(
                session, cache, output, config.get("start_s"), config.get("end_s")
            )
        elif stage == "render":
            render(
                session,
                cache,
                output,
                config["map_side_m"],
                config["map_far_m"],
                config["door_anchor_s"],
                config["video_speed"],
                config["still_only"],
            )
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
