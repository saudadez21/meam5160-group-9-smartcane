"""Compatibility launcher for the previous CPU and NPU preview scripts."""

import sys

import cv2
from live_config import parse_live_args, unified_config

from smartcane.pipeline import (
    bev_frame as bev_frame,
)
from smartcane.pipeline import (
    process_frame as process_frame,
)
from smartcane.pipeline import (
    waypoint_overlay as waypoint_overlay,
)
from smartcane.runtime import start
from smartcane.vision.segmentation_common import COLORS as COLORS


def main(backend):
    args = parse_live_args(backend)
    if sys.platform != "linux":
        raise SystemExit("Live BEV requires the Cubie Linux SPI IMU")
    config = unified_config(args, backend)
    config["preview"].update(
        mode="none" if args.view is None else "web",
        bind=args.host,
        port=args.view,
    )
    config["outputs"]["speech"] = "board" if args.speak else "none"
    try:
        start(config, seconds=args.seconds or None)
    except KeyboardInterrupt:
        pass
    except (KeyError, OSError, RuntimeError, ValueError, cv2.error) as exc:
        raise SystemExit(str(exc)) from exc
