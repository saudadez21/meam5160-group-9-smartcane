# meam5160-group-9-smartcane

AI-powered smart cane for obstacle detection and local environmental mapping, integrating semantic segmentation, ToF ranging, and IMU-based sensor fusion on the Radxa Cubie A7S.

See the [camera calibration dataset guide](calibration/rgb_1280x720/README.md) to download the project's checkerboard photos or capture your own.

Use the [camera–IMU calibration guide](calibration/camera_imu/README.md) to measure the mounted camera and IMU together on the Cubie.

Use the [dataset recording guide](docs/recording.md) to collect camera, IMU, and ToF data on the Cubie.

See the [VL53L8CX ranging guide](docs/vl53l8cx.md) to build the ToF driver, read distance frames, and enable the live panel with `--tof`.

中文操作指南（启动、输出、ToF 规则、故障排除）：[docs/guide-zh.md](docs/guide-zh.md).

## ToF hazard veto

With `--tof`, the live runners also use the ToF in the decision. Each ToF zone is put in ground coordinates with the IMU pose at the ToF frame's own time, then classified as floor, step (0.10–0.30 m), obstacle (≥ 0.30 m) or drop-off, using the PDR thresholds in `src/smartcane/vision/tof_hazards.py`. A lane is vetoed when at least 2 zones of one hazard fall in it 0.2–1.5 m ahead, in at least 2 ToF frames within 0.3 s of the camera frame. A drop-off in the center lane always means `stop`. When no ToF frame is usable (for example while the sensor reconnects after a dropout), the camera decides alone. The log adds `tof_frames`, `tof_left`, `tof_center` and `tof_right`.

## Waypoint policy

Add `--policy waypoint` to either live runner to evaluate five camera-relative paths
up to 2 m long, including straight and two turns on each side. The planner samples
a 0.56 m wide corridor along each path in the projected segmentation. A path needs
at least 0.8 m of continuous observed walkable ground. The search can skip the
initial blind area before 0.95 m. Obstacles and road pixels block the path, and a
gap in coverage ends the observed segment. Paths within 0.10 m of the longest
qualifying path favor a gentler turn. With `--tof`, a confirmed hazard limits paths
crossing its lane at that distance. A confirmed center drop-off forces `stop`.
With no qualifying path, the result is `stop` if every path was blocked and
`unknown` if coverage was insufficient.

With `--view`, the live page draws the five paths over the ground view: the
selected path in bold green, other long-enough paths in light green, short ones
in amber, unobserved parts dashed and a red cross where a path is blocked. A
table below lists each path's clear length and why it ended.

The default `--policy lanes` uses `--threshold`. With waypoint mode and `--log`,
`waypoint_index` identifies the selected path from left to right (0 through 4) and
`waypoint_clear_m` reports its observed walkable length.

## Serial decision output

Add `--serial DEVICE` (and optionally `--baud`, default 115200) to either live runner to send one ASCII line per frame, 8N1 with `\r\n` endings, such as `00214,stop,L0.13,C0.84,R0.55,ToF clear/obstacle 0.46 m/clear`. Lines are dropped rather than blocking when nothing reads the port. Try it with `--serial /dev/tty` to see the lines in the current terminal; a USB serial adapter appears as `/dev/ttyUSB0`, and the user needs to be in the `dialout` group.
## Spoken decisions

Add `--speak` to either live runner to say the decision out loud on the default audio output, for example Bluetooth AirPods. It uses `espeak-ng` in the background, so it never slows the frame loop.

- A decision is spoken after it holds for 3 frames and differs from the last spoken one, so frame-to-frame flicker stays silent.
- In waypoint mode, a direction includes the selected path's continuous observed walkable distance, for example "Left. 1.2 meters clear".
- A held `stop` is repeated every 4 s and interrupts anything being said. With `--tof`, a center hazard adds its distance, for example "Stop. Obstacle, 0.5 meters".
- `unknown` is never spoken.

### One-time setup on the Cubie

Install the speech engine:

```sh
sudo apt install -y espeak-ng
```

The Cubie logs in on the HDMI login screen (`sddm`), and by default PipeWire only gives Bluetooth audio to that seat session. Let the `radxa` user (SSH, no seat) use Bluetooth audio:

```sh
mkdir -p ~/.config/wireplumber/wireplumber.conf.d
printf 'wireplumber.profiles = {\n  main = {\n    monitor.bluez.seat-monitoring = disabled\n  }\n}\n' \
  > ~/.config/wireplumber/wireplumber.conf.d/80-bluez-no-seat.conf
systemctl --user restart wireplumber
```

Pair the earbuds once. Put AirPods in pairing mode (case lid open, hold the case button until the light flashes white) and turn off Bluetooth on nearby phones and laptops that know them, then run:

```sh
scripts/pair_airpods.sh AA:BB:CC:DD:EE:FF
```

Find the address with `bluetoothctl --timeout 30 scan on` and `bluetoothctl devices`. The script keeps scanning until the earbuds appear, then pairs, trusts and connects them.

### After every boot

The login screen starts again on every boot and takes the Bluetooth audio. Stop it, connect the earbuds, then start the live runner:

```sh
sudo systemctl stop sddm
scripts/connect_airpods.sh
~/run_npu_tof.sh --policy waypoint --speak
```

`connect_airpods.sh` takes the earbuds' address as an optional argument. It retries the connection, makes the earbuds the default output and says "AirPods connected". To skip the first step for good, disable the login screen with `sudo systemctl disable --now sddm` (`sudo systemctl enable --now sddm` brings it back).

## Live CPU segmentation and BEV

The live runners load [config/live_cpu.toml](config/live_cpu.toml) or
[config/live_npu.toml](config/live_npu.toml). Use `--config FILE` to load a TOML
file that overrides the selected runner's defaults. Command-line options take
precedence. For example, `--no-tof` disables `tof = true` for one run.
TOML keys use underscores, and relative model, library, calibration, and log
paths in TOML are resolved from the repository root.

On the Cubie, run from the repository root:

```sh
uv run --locked --extra cpu --extra imu python scripts/cane_live_cpu.py --view 8080
```

Open the printed URL to see the segmentation overlay and ground grid. Add `--bev-image` to check the projection against tape marks on the floor. Use `--log /tmp/smartcane-live.csv` to save frame timing and pose measurements to a new file.

The live script uses the repository's ONNX model, camera intrinsics, and `camera_imu.npz` by default. It interpolates IMU orientation at each camera frame's host timestamp and projects onto a flat floor, assuming the cane tip is on the floor. The grid stays unknown when the frame cannot be paired with nearby IMU samples. The log's IMU timing fields use host arrival times.

## Live A733 NPU segmentation and BEV

For a presentation with local rendering and speech on the viewing computer,
use the [two-computer WebSocket demo](docs/live-demo.md).

The NPU runner defaults to `models/cane_ppliteseg_640x352_night_pcq_a733.nb`.
To run the day model, add `--model models/cane_ppliteseg_640x352_pcq_a733.nb`.
See the conversion workflow and night model inputs in the [WSL guide](docs/npu-wsl.md) and [night model notes](https://github.com/saudadez21/meam5160-group-9-smartcane/blob/68bd95b/docs/night-model.md).

The Cubie A7S uses the A733 VIPLite v2.0 SDK. Copy the files shown below from `viplite-tina/lib/aarch64-none-linux-gnu/v2.0/` in the SDK repository. [SDK files](https://github.com/ZIFENG278/ai-sdk/tree/main/viplite-tina/lib/aarch64-none-linux-gnu/v2.0) · [Radxa setup guide](https://docs.radxa.com/en/cubie/a7s/app-dev/npu-dev/cubie-acuity-usage#download-example-repository)

```text
third_party/viplite/
|-- inc/
|   |-- vip_lite.h
|   `-- vip_lite_common.h
|-- libNBGlinker.so
`-- libVIPhal.so
```

Build the SmartCane library once from the repository root on the Cubie. Rebuild it after changing the C source or the VIPLite SDK.

```sh
VIPLITE_DIR="$PWD/third_party/viplite"

cc -O2 -std=c11 -fPIC -shared -I"$VIPLITE_DIR/inc" \
  src/smartcane/vision/viplite_segmenter.c -L"$VIPLITE_DIR" -lNBGlinker \
  -o "$VIPLITE_DIR/smartcane-viplite.so"
```

Start the live preview from the repository root using the compiled library.

```sh
VIPLITE_DIR="$PWD/third_party/viplite"

LD_LIBRARY_PATH="$VIPLITE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  uv run --locked --extra imu python scripts/cane_live_npu.py --view 8080
```

For repeated demo runs, save these settings in a TOML file and pass just
`--config FILE` to the NPU runner.

```toml
view = 8080
policy = "waypoint"
tof = true
```

The NPU runner expects a three-class PP-LiteSeg model with signed INT8 input and output tensors of shape `1 x 3 x 352 x 640`. Export for A733 with preprocessing outside the graph. The runner reads input quantization parameters from the model and applies the same RGB normalization used by the CPU runner.
