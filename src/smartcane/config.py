"""Load and validate the shared SmartCane TOML configuration."""

import argparse
import math
import tomllib
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config/smartcane.toml"
PATH_FIELDS = {
    "images",
    "pairs",
    "intrinsics",
    "mount",
    "cpu_model",
    "npu_model",
    "npu_library",
    "output_dir",
    "log",
}


def load_config(path=None):
    with DEFAULT_CONFIG.open("rb") as source:
        defaults = tomllib.load(source)
    config = {section: {} for section in defaults}

    def merge(settings, source):
        for section, values in settings.items():
            if section not in defaults or not isinstance(values, dict):
                raise ValueError(f"{source}: unknown configuration table {section}")
            for key, value in values.items():
                if key not in defaults[section]:
                    raise ValueError(f"{source}: unknown setting {section}.{key}")
                expected = type(defaults[section][key])
                matches = type(value) is expected
                if expected is float:
                    matches = type(value) in (int, float) and math.isfinite(value)
                if not matches:
                    raise ValueError(f"{source}: invalid value for {section}.{key}")
                if key in PATH_FIELDS:
                    if not value and key != "log":
                        raise ValueError(f"{source}: {section}.{key} needs a path")
                    if value:
                        value = (source.parent / Path(value).expanduser()).resolve()
                config[section][key] = value

    merge(defaults, DEFAULT_CONFIG)
    if path is not None:
        path = path.expanduser().resolve()
        if path != DEFAULT_CONFIG:
            with path.open("rb") as source:
                merge(tomllib.load(source), path)
    validate_config(config)
    return config


def validate_config(config):
    inference = config["inference"]
    preview = config["preview"]
    if inference["backend"] not in ("cpu", "npu"):
        raise ValueError("inference.backend must be cpu or npu")
    if inference["policy"] not in ("lanes", "waypoint"):
        raise ValueError("inference.policy must be lanes or waypoint")
    if inference["bev_mode"] not in ("labels", "probability"):
        raise ValueError("inference.bev_mode must be labels or probability")
    if not 0 <= inference["bev_history_s"] <= 10:
        raise ValueError("inference.bev_history_s must be between 0 and 10")
    if inference["bev_mode"] == "probability" and inference["backend"] != "cpu":
        raise ValueError("Probability BEV requires the CPU ONNX backend")
    if not 0 < inference["threshold"] <= 1 or inference["cpu_threads"] < 1:
        raise ValueError("Check inference.threshold and inference.cpu_threads")
    if preview["mode"] not in ("web", "websocket", "none"):
        raise ValueError("preview.mode must be web, websocket, or none")
    if not 1 <= preview["port"] <= 65535 or not preview["host"] or not preview["bind"]:
        raise ValueError("Set a preview host, bind address, and port from 1 to 65535")
    if not 0 < preview["fps"] <= 25 or not 1 <= preview["jpeg_quality"] <= 100:
        raise ValueError("Check preview.fps (0-25) and preview.jpeg_quality (1-100)")
    if config["outputs"]["speech"] not in ("board", "client", "none"):
        raise ValueError("outputs.speech must be board, client, or none")
    if config["outputs"]["baud"] <= 0 or not 1 <= config["devices"]["tof_hz"] <= 15:
        raise ValueError("Check outputs.baud and devices.tof_hz (1-15)")


def device_args(config):
    from smartcane.sensors.capture import gpio_location

    fields = {**config["devices"], **config["calibration"]}
    for key in ("int_line", "rst_line", "wake_line"):
        fields[key] = gpio_location(fields[key])
    return argparse.Namespace(**fields)
