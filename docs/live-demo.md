# Run and view SmartCane

## Configure a run

Use [config/smartcane.toml](../config/smartcane.toml) on both machines. Pass
`--config FILE` to apply a TOML override. Paths in a TOML file are relative
to that file. Use `preview.host` for the reachable address of the machine
running the server and `preview.bind` for the server's listening address.
Set [Wi-Fi preferences](demo-network.md) on the Cubie when using a hotspot.

The default runs the night A733 model, the five-path policy and a WebSocket
preview at 5 FPS. To use CPU inference and a browser preview, save the
following in a local TOML file.

```toml
[inference]
backend = "cpu"

[preview]
mode = "web"
port = 8080
```

```sh
uv run --locked --extra board --extra cpu smartcane start --config local.toml
```

Open the URL printed on the Cubie. Set `preview.mode = "none"` for terminal
output without a preview. Python extras cover device I/O (`board`), CPU
inference (`cpu`) and WebSocket connections (`stream`). The
[hardware guide](hardware.md) covers the native libraries.

## Use the WebSocket viewer

```sh
uv run --locked --extra stream smartcane connect --host 192.0.2.20
```

The viewer can start before the server and reconnects after a lost connection.
Press Q or Esc to exit. It shows the camera, segmentation and ground grid,
with the selected route highlighted. Gray cells are unobserved. The display
extends 4 m and the candidate paths extend up to 2 m. The server sends the
640 × 352 model-size image and the matching labels, BEV and path data.

Set `outputs.speech` to `"client"`, `"board"`, or `"none"`. The speech output
uses that machine's selected audio device. A stable direction can include
the observed walkable distance. A stop announcement can interrupt current
speech. Use `smartcane connect --no-speak` to mute a viewer for one run.

For a serial receiver, set `outputs.serial` to the device and
`outputs.baud` to its baud rate, which defaults to 115200. The sender uses
8N1 with CRLF-terminated ASCII decision lines. Writes skip frames when
the receiver cannot keep up.

Set `tof.fusion = true` to include confirmed ToF hazards in the decision.
The projection assumes the cane tip is on the floor. See the
[ToF guide](vl53l8cx.md) for the sensor orientation, confidence rules and
development previews.

The waypoint policy evaluates a 0.56 m wide corridor along each candidate.
It requires at least 0.8 m of continuous observed walkable ground. Paths
within 0.10 m of the longest qualifying path favor gentler turns. When ToF
fusion is enabled, a confirmed center drop-off forces `stop`.

## Replay or export a recording

Use CPU ONNX on the workstation. Start the viewer first and use
`--host 127.0.0.1` if both programs run on the same computer.

```sh
uv run --locked --extra cpu --extra stream smartcane replay recordings/outdoor_004 \
  --config config/cpu.toml --start 40 --seconds 15
```

The replay begins when the WebSocket viewer requests its first frame. It
follows the recorded clock and uses the latest available frame when inference
falls behind. The viewer returns to waiting when the clip ends. It can stay
open for the next session on the same address and port.

For local export, choose MP4, GIF, PNG or JPEG by output suffix. GIF requires
`ffmpeg` on PATH. A still image uses the first camera frame at or after
`--start`.

```sh
uv run --locked --extra cpu smartcane render recordings/outdoor_004 \
  --config config/cpu.toml --start 40 --seconds 15 --fps 5 --output demo.mp4
```

### Probability BEV experiment

Use `--config config/probability-bev.toml` with `replay` or `render`. The BEV
displays walkable probability from the existing three-class ONNX model. Faded
cells use aligned history and gray cells lack observations. The waypoint
overlay shows the decision from the current frame's label map.

The default `inference.bev_history_s` is 3 seconds of recorded time. Set it to
0 for a single-frame probability view. IMU orientation and tracked ground
features align the history. An invalid pose or failed alignment clears it.

## Record while running

Pass `--record` to `start` or set `recording.enabled = true`. It saves a
sensor session in the [recording format](recording.md) with an additional
`decisions.csv`. Choose `tof.record` independently of `tof.fusion`.

For a live run, `connect --record` saves the viewer's rendered MP4 and
frame index. Match those rows to `decisions.csv` by frame ID. Replay leaves
the session and output directories untouched.
