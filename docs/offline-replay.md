# Offline sensor fusion experiments

Run these experiments on an unpacked recording from the [recording guide](recording.md).
The replay reads the original camera JPEGs, their index, the timestamped IMU and ToF
streams, and the calibration saved with the recording. It runs on a workstation
without a camera, IMU, or ToF device attached.

From the repository root, pass the recording directory to the replay script.

```sh
uv sync --locked --extra cpu
uv run --locked --extra cpu python scripts/replay_recording.py recordings/outdoor_004
```

The default model is the repository's PP-LiteSeg ONNX export. Results go to
`temp/offline-replay/<recording-name>/`. The completed segmentation chunks
are reused when the recording, model and backend match. Use `--output` to
run another configuration without replacing previous results.

## Choose an experiment

Use `--stage` to run one stage. The default runs all stages in order.

| Stage | Output |
| --- | --- |
| `infer` | One lossless label mask per recorded camera frame and its nominal BEV |
| `motion` | Timestamped ground-feature matches from the raw images and IMU |
| `route` | An estimated trajectory, visual coverage and estimated gaps |
| `height` | Per-ToF-scan estimates, nominal and simulated hazard labels, and a summary |
| `walls` | Repeatedly supported surface bands and their occupancy scores |
| `stability` | Single-frame, occupancy history, direction hysteresis and combined decisions |
| `render` | A full-route image and MP4 showing the current frame and cumulative map |

The height stage can also run directly on a short recording before generating a
label cache. In that case it segments the nearest camera images on demand.

```sh
uv run --locked --extra cpu python scripts/replay_recording.py \
  recordings/outdoor_004 --stage height
```

[Default settings](../config/offline-replay.toml) can be overridden with
`--config`. For example, this profile uses a known doorway on the Outdoor_004
route, tests two ToF surface intervals, and renders ground farther ahead.

```toml
start_s = 40
end_s = 420
door_anchor_s = [36.0, 461.0]
wall_windows_s = [[184.0, 209.0], [300.0, 317.0]]
map_side_m = 6.0
map_far_m = 12.0
```

`start_s` and `end_s` select the height and stability evaluation window.
`wall_windows_s` selects windows for fitting surface bands. Trajectory solving
and rendering use the full recording. Set `still_only = true` for a map image.

To use the A733 NPU, set `backend = "npu"` and
`model = "models/cane_ppliteseg_640x352_pcq_a733.nb"` with the VIPLite library
installed. Include `third_party/viplite` in `LD_LIBRARY_PATH` as in the
[live NPU setup](../README.md#live-a733-npu-segmentation-and-bev).
To run on a CUDA workstation, set `backend = "cuda"` and use a Python
environment with NumPy, OpenCV and a compatible GPU build of ONNX Runtime.
[CUDA runtime requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

## What the playback measures

- The map accumulates nominal BEVs at the fitted relative poses. Frames without
  visual motion support remain visible in the camera panel, with uncertain
  trajectory segments marked separately. Distant ground observations fill cells
  that lack nearer evidence. Near observations retain their labels.
- ToF height uses the nearby horizontal plane supported by gravity and the range
  returns. The camera-gated variant requires walkable RGB labels near the ToF zone
  centers. When close ground is missing, the experiment keeps the estimated
  correction unknown. Simulated height corrections and their effects on hazard
  labels are reported alongside the nominal policy.
- ToF wall bands require above-ground returns that agree with camera obstacle
  labels and repeat at the same map location. The 24 cm band width and occupancy
  scores describe rendering and evidence, respectively. The pose solver currently
  uses the visual motion and optional same-door constraint.
- The position estimate and metric scale are approximate. An artificial loop
  constraint requires two manually checked times at the same doorway. This
  experiment has no surveyed position or measured cane height during the walk.

## Outdoor_004 observations

The raw-frame run processed 14,297 camera frames. Of those, 13,683 contributed to
the route map. Visual motion supported 95.8% of the recording time, compared with
84.9% in the earlier sampled replay. The glassy floor after entering the building
still created a gap. The unanchored door-to-door discrepancy was about 54 m.

With the experimental wider map, adding only distant ground reduced the large
obstacle projections outside the original local footprint. In the brick-wall
segment, repeated ToF observations supported local surface patches up to about
1.2 m. The pedestrian and vehicle comparison interval produced isolated returns
and no supported surface band.

Between 40 and 420 seconds, ToF-only fitting gave 530 stable estimates in 3,794
scans, and camera gating gave 506. Both methods preserved 34 center drop labels.
The flat and synthetic 5 cm lift trials gave the same median corrections with
and without camera gating. In the recorded raised-cane and staircase controls,
near-ground evidence was too sparse to resolve the height. The staircase kept
its nominal drop detections.
