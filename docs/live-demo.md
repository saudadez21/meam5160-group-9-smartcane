# Two-computer live demo

Check out the same SmartCane revision on both machines. Use the Cubie A7S for
NPU inference and the viewing computer for rendering and speech. Both runners
load [config/demo.toml](../config/demo.toml). Use `--config FILE` on both machines
to load the same overrides. Set `network.host` to the Cubie's reachable IP
address or hostname. `--host` on the client also accepts a one-time override.
Use the demo on the local network shared by both machines.

```toml
[network]
host = "192.0.2.20" # Replace with the Cubie's address.

[server]
record = true

[client]
record = true
```

## Start the Cubie server

Build the VIPLite library using the [NPU setup](../README.md#live-a733-npu-segmentation-and-bev).
From the repository root on the Cubie, run the server.

```sh
VIPLITE_DIR="$PWD/third_party/viplite"
LD_LIBRARY_PATH="$VIPLITE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  uv run --locked --extra demo --extra imu python scripts/live_server.py
```

The server defaults to the night NPU model and waypoint decisions. Use
`model`, `library`, `intrinsics`, or `mount` under `[inference]` to override
those paths. With the default `server.tof_fusion = false`, camera
segmentation and IMU pose determine the direction. The server sends a
640 × 352 JPEG at the model input size, the matching lossless segmentation
labels, the BEV grid and path data. `server.preview_fps` defaults to 5 for the
stream. The inference loop runs at its usual rate.

## Open the Windows client

Run in native Windows PowerShell to display the OpenCV window and use the
computer's default audio device.

```powershell
uv run --locked --extra demo python scripts/live_client.py
```

The client shows RGB and the segmentation overlay on the left. The right side
shows the observed ground grid up to 4 m and five candidate paths up to 2 m.
Unobserved cells are gray and the selected route is highlighted. The client
reconnects automatically. Press Q or
Esc to exit. `--no-speak` mutes the client for a run.

Direction announcements include the selected waypoint's observed, continuous
walkable distance when available, for example "Left. 1.2 meters clear".
The distance excludes the initial blind area and is rounded down to 0.1 m.
Announcements are sent on stable direction changes, so small distance changes
do not repeat the same direction. A new connection uses the first frame to
skip previously published speech. Speech older than 3 seconds is discarded.
A new stop announcement can interrupt speech already playing.

## Record a session

Set `record = true` under `[server]`, `[client]`, or both. Each runner also
accepts `--record` and `--no-record` for a one-time override. Relative output
directories are resolved from the repository root.

- The Cubie saves camera MJPEG, IMU SPI transfers and decoded reports, decision
  timestamps, and a calibration snapshot under `recordings/demo-server/`.
  The camera files contain original full-resolution frames. Set
  `server.record_tof = true` to include raw ToF measurements independently of
  the fusion setting.
- The client saves the rendered `demo.mp4` and a `frames.csv` index under
  `recordings/demo-client/`. The MP4 contains the received frames at the
  configured preview rate. The CSV maps each MP4 frame to the server frame ID
  and monotonic timestamp and preserves any gaps in the displayed sequence.

Both output folders include the server's UTC session ID. Match the client
index to the server's `decisions.csv` by frame ID, or to `camera.csv` by
timestamp. The video contains the rendered frames and direction labels.
