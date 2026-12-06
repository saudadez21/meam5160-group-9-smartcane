# SmartCane

A MEAM 5160 project for detecting obstacles and evaluating nearby walking paths
on the Radxa Cubie A7S. SmartCane uses PP-LiteSeg, a BNO085 IMU, and optional
VL53L8CX ranging. The IMU aligns the segmentation to a bird's-eye view of the
ground, where the planner evaluates five candidate paths.

## Run from the repository root

1. Prepare the camera, IMU and A733 library using the [hardware guide](docs/hardware.md).
2. On the Cubie, start the NPU run using the settings in [config/smartcane.toml](config/smartcane.toml).
3. On the viewing computer, connect to the Cubie's IP address or hostname.

```sh
# Cubie
export LD_LIBRARY_PATH="$PWD/third_party/viplite${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
uv run --locked --extra board --extra stream smartcane start

# Viewing computer
uv run --locked --extra stream smartcane connect --host 192.0.2.20
```

Replace `192.0.2.20` with the Cubie's address. For CPU inference, add
`--extra cpu` to the Cubie command and pass `--config config/cpu.toml` to
`smartcane start`. See the [run guide](docs/live-demo.md) for the browser preview,
speech, replay and video export.

## Project guides

- [Hardware and native libraries](docs/hardware.md)
- [Raw recording and session format](docs/recording.md)
- [Camera calibration](calibration/rgb_1280x720/README.md) and
  [camera–IMU mount calibration](calibration/camera_imu/README.md)
- [VL53L8CX driver and development previews](docs/vl53l8cx.md)
- [A733 model conversion](docs/npu-wsl.md) and [night model](docs/night-model.md)
- [中文操作指南](docs/guide-zh.md)

## Development

The package is under `src/smartcane/`. Use the locked environment from the
repository root.

```sh
uv sync --locked --extra all --group dev
uv run --no-sync ruff check src scripts tests
PYTHONPATH=scripts uv run --no-sync python -m unittest discover -s tests
```
