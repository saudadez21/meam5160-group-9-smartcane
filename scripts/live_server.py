#!/usr/bin/env python3
"""Compatibility launcher for the previous WebSocket demo command."""

import sys

import cv2
from demo_config import demo_args
from live_config import parse_live_args, settings_args, unified_config

from smartcane.runtime import start


def run(config):
    network, server = config["network"], config["server"]
    inference = config["inference"]
    supported = {
        "camera",
        "model",
        "library",
        "intrinsics",
        "mount",
        "seconds",
        "policy",
        "threshold",
        "tof_bus",
        "spi_device",
        "int_line",
        "rst_line",
        "wake_line",
    }
    if unknown := inference.keys() - supported:
        raise ValueError(f"Unknown [inference] setting: {min(unknown)}")
    args = parse_live_args("NPU", settings_args(inference))
    shared = unified_config(args, "NPU")
    shared["preview"].update(
        bind=network["bind"],
        host=network["host"],
        port=network["port"],
        fps=server["preview_fps"],
        jpeg_quality=server["jpeg_quality"],
    )
    shared["recording"].update(
        enabled=server["record"], output_dir=server["output_dir"]
    )
    shared["tof"].update(fusion=server["tof_fusion"], record=server["record_tof"])
    start(shared, seconds=args.seconds or None)


if __name__ == "__main__":
    config = demo_args("server")
    if sys.platform != "linux":
        raise SystemExit("The server requires the Cubie Linux devices")
    try:
        run(config)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        raise SystemExit(str(exc)) from exc
