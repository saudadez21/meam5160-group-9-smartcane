"""Command-line entry point for SmartCane."""

import argparse
import importlib
import math
import sys
from pathlib import Path

from smartcane.config import device_args, load_config, validate_config


def duration(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a positive, finite number")
    return value


def offset(text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative, finite number")
    return value


def build_parser():
    parser = argparse.ArgumentParser(prog="smartcane", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help_text):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument(
            "--config", type=Path, help="override settings from config/smartcane.toml"
        )
        return sub

    start = command("start", "run inference and preview on the Cubie")
    start.add_argument("--seconds", type=duration)
    start.add_argument("--record", action=argparse.BooleanOptionalAction)

    record = command("record", "capture raw camera, IMU, and ToF data")
    record.add_argument("output", type=Path, help="new recording directory")
    record.add_argument("--seconds", type=duration)

    replay = command("replay", "serve real-time playback of a recording")
    render = command("render", "export a recording to a video, GIF, or image")
    for tool in (replay, render):
        tool.add_argument("session", type=Path, help="recorded session directory")
        tool.add_argument("--start", type=offset, default=0, metavar="SECONDS")
        tool.add_argument("--seconds", type=duration, help="length of the clip")
    render.add_argument("--output", type=Path, required=True)
    render.add_argument("--fps", type=duration, help="output frame rate")

    connect = command("connect", "view a SmartCane WebSocket stream")
    connect.add_argument("--host", help="address of the machine serving the stream")
    connect.add_argument("--port", type=int)
    connect.add_argument("--record", action=argparse.BooleanOptionalAction)
    connect.add_argument("--speak", action=argparse.BooleanOptionalAction)

    calibrate = command("calibrate", "capture or fit camera and mount calibration")
    targets = calibrate.add_subparsers(dest="target", required=True)
    for target in ("camera", "mount"):
        actions = targets.add_parser(target).add_subparsers(
            dest="action", required=True
        )
        for action in ("capture", "fit"):
            leaf = actions.add_parser(action, add_help=False)
            leaf.add_argument("--config", type=Path, default=argparse.SUPPRESS)
    return parser


def calibrate(args, extra, config):
    module = importlib.import_module(
        f"smartcane.calibration.{args.action}_{args.target}"
    )
    settings = config["calibration"]
    defaults = []
    if args.action == "capture":
        defaults.extend(("--camera", config["devices"]["camera"]))
        defaults.extend(("--host", settings["bind"], "--port", str(settings["port"])))
        defaults.extend(("--preview-fps", str(settings["preview_fps"])))
    if args.target == "mount":
        defaults.extend(("--intrinsics", str(settings["intrinsics"])))
        if args.action == "capture":
            for key in ("spi_device", "int_line", "rst_line", "wake_line"):
                defaults.extend(("--" + key.replace("_", "-"), config["devices"][key]))
            defaults.extend(("--output", str(settings["pairs"])))
        else:
            defaults.extend(
                ("--pairs", str(settings["pairs"]), "--output", str(settings["mount"]))
            )
    elif args.action == "capture":
        defaults.extend(("--output", str(settings["images"])))
    else:
        defaults.extend(("--images", str(settings["images"])))
        defaults.extend(("--output-dir", str(settings["intrinsics"].parent)))
    module.main([*defaults, *extra])


def main(argv=None):
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if extra and args.command != "calibrate":
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    try:
        config = load_config(args.config)
        run_command(args, extra, config)
    except KeyboardInterrupt:
        return 0
    except (
        argparse.ArgumentTypeError,
        ImportError,
        KeyError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        parser.exit(1, f"smartcane: {exc}\n")
    return 0


def run_command(args, extra, config):
    if args.command == "calibrate":
        calibrate(args, extra, config)
    elif args.command == "connect":
        from smartcane.client import main as connect

        preview = config["preview"]
        for key in ("host", "port"):
            if getattr(args, key) is not None:
                preview[key] = getattr(args, key)
        validate_config(config)
        if args.record is not None:
            config["client"]["record"] = args.record
        config["client"]["speak"] = (
            config["outputs"]["speech"] == "client"
            if args.speak is None
            else args.speak
        )
        connect({"network": preview, "client": config["client"]})
    elif args.command in ("start", "record"):
        if sys.platform != "linux":
            raise RuntimeError(f"{args.command} requires Cubie Linux devices")
        if args.command == "record":
            from smartcane.recording.capture import run as record

            devices = device_args(config)
            devices.output, devices.seconds = args.output, args.seconds
            record(devices)
        else:
            from smartcane.runtime import start

            if args.record is not None:
                config["recording"]["enabled"] = args.record
            start(config, seconds=args.seconds)
    elif args.command == "replay":
        from smartcane.runtime import replay

        replay(config, args.session, start_at=args.start, seconds=args.seconds)
    else:
        from smartcane.export import export

        fps = config["preview"]["fps"] if args.fps is None else args.fps
        export(
            config,
            args.session,
            args.output,
            start_at=args.start,
            seconds=args.seconds,
            fps=fps,
        )


if __name__ == "__main__":
    raise SystemExit(main())
