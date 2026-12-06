"""Load the live runner's TOML settings and command-line overrides."""

import argparse
import math
import sys
import tomllib
from pathlib import Path

from smartcane.calibration.geometry import EXTRINSICS_PATH, INTRINSICS_PATH
from smartcane.sensors.capture import DEVICE, add_imu_args

ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = {"model", "library", "intrinsics", "mount", "log"}


def toml_args(path):
    with path.open("rb") as source:
        return settings_args(tomllib.load(source))


def settings_args(settings):
    """Turn flat TOML settings into arguments for the CLI's regular validation."""
    args = []
    for key, value in settings.items():
        if key in {"help", "config"} or not key.isidentifier():
            raise ValueError(f"invalid setting name: {key!r}")
        option = key.replace("_", "-")
        if isinstance(value, bool):
            args.append(f"--{option}" if value else f"--no-{option}")
        elif isinstance(value, (str, int, float)):
            if key in PATH_KEYS:
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{key} must be a nonempty path string")
                value = ROOT / Path(value).expanduser()
            args.append(f"--{option}={value}")
        else:
            raise ValueError(f"{key} must be a string, number or boolean")
    return args


def parse_live_args(backend, argv=None):
    default_config = ROOT / "config" / f"live_{backend.lower()}.toml"
    parser = argparse.ArgumentParser(
        description=f"Run {backend} segmentation and frame-aligned BEV on the Cubie.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--config",
        type=Path,
        help=f"TOML overrides for config/{default_config.name}",
    )
    parser.add_argument(
        "--camera", default=str(DEVICE), help="camera index or Linux device path"
    )
    parser.add_argument("--model", type=Path, help="segmentation model path")
    if backend == "CPU":
        parser.add_argument(
            "--threads", type=int, default=4, help="ONNX Runtime CPU threads"
        )
    else:
        parser.add_argument("--library", type=Path, help="SmartCane VIPLite library")
    parser.add_argument("--intrinsics", type=Path, default=INTRINSICS_PATH)
    parser.add_argument("--mount", type=Path, default=EXTRINSICS_PATH)
    parser.add_argument("--seconds", type=float, default=0, help="0 runs until Ctrl+C")
    parser.add_argument(
        "--policy",
        choices=("lanes", "waypoint"),
        default="lanes",
        help="choose between lane scores and five candidate paths",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="walkable fraction required for the lanes policy",
    )
    parser.add_argument(
        "--view", type=int, metavar="PORT", help="serve a browser preview"
    )
    parser.add_argument(
        "--host", default="0.0.0.0", help="IPv4 address for the preview"
    )
    parser.add_argument(
        "--bev-image",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="display projected RGB for checking floor marks",
    )
    parser.add_argument(
        "--tof",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="read the ToF and use confirmed hazards in the decision and preview",
    )
    parser.add_argument("--tof-bus", default="/dev/i2c-7", help="ToF I2C device")
    parser.add_argument("--log", type=Path, help="write metrics to this new CSV file")
    parser.add_argument(
        "--serial",
        metavar="DEVICE",
        help="also send each decision as a text line to this serial port",
    )
    parser.add_argument("--baud", type=int, default=115200, help="serial baud rate")
    parser.add_argument(
        "--speak",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="speak decision changes on the default audio output (espeak-ng)",
    )
    add_imu_args(parser)

    cli = sys.argv[1:] if argv is None else argv
    selection = parser.parse_args(cli)
    files = [default_config]
    if selection.config is not None:
        files.append(selection.config)
    configured = []
    for path in files:
        try:
            flags = toml_args(path)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(f"{path}: {exc}")
        _, unknown = parser.parse_known_args(flags)
        if unknown:
            parser.error(f"{path}: unknown setting or wrong value type: {unknown[0]}")
        configured.extend(flags)
    args = parser.parse_args([*configured, *cli])
    if args.model is None:
        parser.error("set model in the configuration or pass --model")
    if backend == "NPU" and args.library is None:
        parser.error("set library in the configuration or pass --library")
    if backend == "CPU" and args.threads < 1:
        parser.error("--threads must be positive")
    if not math.isfinite(args.seconds) or args.seconds < 0:
        parser.error("--seconds must be nonnegative")
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be greater than 0 and at most 1")
    if args.view is not None and not 0 <= args.view <= 65535:
        parser.error("--view must be a port between 0 and 65535")
    return args


def unified_config(args, backend):
    """Translate legacy runner options for the shared runtime."""
    from smartcane.config import load_config

    config = load_config()
    backend = backend.lower()
    config["inference"].update(
        {
            "backend": backend,
            f"{backend}_model": args.model,
            "policy": args.policy,
            "threshold": args.threshold,
        }
    )
    if backend == "npu":
        config["inference"]["npu_library"] = args.library
    else:
        config["inference"]["cpu_threads"] = args.threads
    config["devices"].update(
        camera=args.camera, tof_bus=args.tof_bus, spi_device=args.spi_device
    )
    for key in ("int_line", "rst_line", "wake_line"):
        chip, offset = getattr(args, key)
        config["devices"][key] = f"{chip}:{offset}"
    config["calibration"].update(intrinsics=args.intrinsics, mount=args.mount)
    config["tof"]["fusion"] = args.tof
    config["preview"]["bev_image"] = args.bev_image
    config["outputs"].update(log=args.log, serial=args.serial, baud=args.baud)
    return config
