"""Load the shared configuration for the WebSocket server and client."""

import argparse
import math
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config/demo.toml"
DISPLAY_FAR_M = 4.0


def load_config(path):
    with DEFAULT_CONFIG.open("rb") as source:
        config = tomllib.load(source)
    if path is not None:
        path = path.expanduser()
        with path.open("rb") as source:
            overrides = tomllib.load(source)
        for section, settings in overrides.items():
            if section not in config or not isinstance(settings, dict):
                raise ValueError(f"{path}: expected a known table, got {section}")
            if section != "inference":
                for key, value in settings.items():
                    if key not in config[section]:
                        raise ValueError(f"{path}: unknown setting {section}.{key}")
                    default = config[section][key]
                    valid = type(value) is type(default) or (
                        key == "preview_fps" and type(value) is float
                    )
                    if not valid:
                        raise ValueError(
                            f"{path}: invalid value type for {section}.{key}"
                        )
            config[section].update(settings)
    return config


def demo_args(role, argv=None):
    parser = argparse.ArgumentParser(description=f"SmartCane WebSocket {role}")
    parser.add_argument(
        "--config", type=Path, help="TOML overrides for config/demo.toml"
    )
    parser.add_argument("--port", type=int)
    address = "bind" if role == "server" else "host"
    parser.add_argument(f"--{address}")
    parser.add_argument("--record", action=argparse.BooleanOptionalAction)
    if role == "client":
        parser.add_argument("--speak", action=argparse.BooleanOptionalAction)
    options = vars(parser.parse_args(argv))
    try:
        config = load_config(options.pop("config"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    network = config["network"]
    settings = config[role]
    for key in (address, "port"):
        if options[key] is not None:
            network[key] = options[key]
    for key in ("record", "speak"):
        if options.get(key) is not None:
            settings[key] = options[key]

    if not 1 <= network["port"] <= 65535:
        parser.error("network.port must be between 1 and 65535")
    if not network["bind"] or not network["host"]:
        parser.error("network.bind and network.host must be nonempty")
    rate = config["server"]["preview_fps"]
    if not math.isfinite(rate) or not 0 < rate <= 25:
        parser.error("server.preview_fps must be greater than 0 and at most 25")
    if not 1 <= config["server"]["jpeg_quality"] <= 100:
        parser.error("server.jpeg_quality must be between 1 and 100")
    if not settings["output_dir"]:
        parser.error(f"{role}.output_dir must be nonempty")
    settings["output_dir"] = ROOT / Path(settings["output_dir"]).expanduser()
    return config
