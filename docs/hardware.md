# Cubie A7S hardware and libraries

## Devices

The default [TOML](../config/smartcane.toml) describes the wiring used by the
project. Adjust the paths and GPIO lines if you use a different mount or PCB.

| Device | Interface | Default |
| --- | --- | --- |
| RGB camera | USB MJPEG | `/dev/video0`, calibration at 1280 × 720 |
| BNO085 | SPI | `/dev/spidev1.0`, INT 16, RST 18, WAKE 22 on the Cubie header |
| VL53L8CX | I2C | `/dev/i2c-7`, device address `0x29` |

The BNO085 SPI pins are MOSI 19, MISO 21, CLK 23 and CS 24, with the BNO085
mode-select pin P1 tied to 3.3 V. The ToF uses SDA 3, SCL 5, LP 13 and INT 15,
with its SPI/I2C mode selection tied to ground. The numbered connections
refer to physical Cubie header pins. See the [ToF driver setup](vl53l8cx.md)
to build its C shim.

## A733 VIPLite

Copy the A733 VIPLite v2.0 headers and libraries from
`viplite-tina/lib/aarch64-none-linux-gnu/v2.0/` in the SDK repository.
[SDK files](https://github.com/ZIFENG278/ai-sdk/tree/main/viplite-tina/lib/aarch64-none-linux-gnu/v2.0) ·
[Radxa setup guide](https://docs.radxa.com/en/cubie/a7s/app-dev/npu-dev/cubie-acuity-usage#download-example-repository)

```text
third_party/viplite/
|-- inc/
|   |-- vip_lite.h
|   `-- vip_lite_common.h
|-- libNBGlinker.so
`-- libVIPhal.so
```

Build the SmartCane shim from the repository root.

```sh
VIPLITE_DIR="$PWD/third_party/viplite"
cc -O2 -std=c11 -fPIC -shared -I"$VIPLITE_DIR/inc" \
  src/smartcane/vision/viplite_segmenter.c -L"$VIPLITE_DIR" -lNBGlinker \
  -o "$VIPLITE_DIR/smartcane-viplite.so"
export LD_LIBRARY_PATH="$VIPLITE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The default model is the night INT8 `.nb` under `models/`. Choose another
model with `inference.npu_model` in TOML. The runner expects three output
classes and a 640 × 352 input with preprocessing outside the graph.
[Model conversion in WSL](npu-wsl.md) · [Night ONNX and evaluation](night-model.md)

## Optional audio on the board

Install `espeak-ng` for Linux speech. Pair the headset with
`scripts/pair_airpods.sh AA:BB:CC:DD:EE:FF`, then use
`scripts/connect_airpods.sh` and select it as the default audio output.
Set `outputs.speech = "board"` in the run configuration.
