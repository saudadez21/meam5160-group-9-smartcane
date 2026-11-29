# Record a SmartCane dataset

On the Cubie, build the [VL53L8CX library](vl53l8cx.md) after checking out
the code and install the IMU dependencies with `uv sync --locked --extra imu`.
Close the live runner and any sensor previews before recording. From the
repository root, choose a new directory for each session.

```sh
uv run --locked --extra imu python scripts/cane_record.py \
  --output recordings/outdoor_001
```

Wait for `Recording. Press Ctrl+C to stop and flush.` before starting a
route that needs all three sensors. If a sensor is still unavailable after
10 seconds, the recorder starts with the available streams and names the
missing ones in the log. Press Ctrl+C to stop and flush the files.

Recording runs without a model, web server, or network connection. For a
five-minute run that continues through an SSH disconnect, start it in the
background and check the local log for the startup status.

```sh
mkdir -p recordings
nohup uv run --locked --extra imu python scripts/cane_record.py \
  --output recordings/outdoor_001 --seconds 300 \
  >recordings/outdoor_001.log 2>&1 </dev/null &
```

## Session contents

| File | Contents |
| --- | --- |
| `metadata.json` | Format version, requested and observed rates, sample counts, recording status, errors, and calibration checksums |
| `camera.mjpg` | Original JPEG payloads from the camera in capture order |
| `camera.csv` | Camera frame index, host timestamp, byte offset and length in `camera.mjpg` |
| `tof/chunk_*.npz` | Timestamp, recorder sequence, sensor stream count, 8 x 8 distance, target status and target count |
| `imu_shtp.bin` | Timestamped SPI transactions with received bytes and any transmitted command |
| `imu_reports.jsonl` | Decoded motion reports linked to their SPI transaction index |
| `events.jsonl` | Sensor errors, last good sample timestamps, and recovery events |
| `calibration/` | Intrinsics, camera-IMU mount calibration, and the ToF geometry used for interpretation |

The streams have independent timestamps from the Cubie's monotonic clock.
These timestamps describe host read completion. The camera index maps
to actual recorded bytes, and the ToF chunks retain invalid zones.
Check the metadata for missing IMU reports and actual sensor rates.
Measure storage use on a short session before a longer recording.

When a sensor read fails, the recorder closes and reopens just that sensor
with increasing delays between attempts. The other streams continue to
write their data and keep their own timestamps. A ToF transport read
failure releases the I2C handle directly so the recorder can retry promptly.
Normal shutdown stops ranging before closing the handle. To trim a section with
missing data, use the last good sample timestamp and the recovery timestamp
in `events.jsonl`. A session whose sensor is still unavailable at the end
has status `partial` in `metadata.json`. Sessions marked `complete` can
contain gaps from earlier read failures followed by recovery.

The recorder requests 15 motion reports, including raw acceleration, angular
velocity and magnetic field counts, calibrated values, uncalibrated gyro and
magnetometer with bias, linear acceleration, gravity, and multiple rotation
vectors. The IMU is marked ready after it sends all requested reports.

Each binary IMU record begins with a little-endian `<QHH` header
containing host nanoseconds, command byte count, and receive byte count.
Command and receive bytes follow in that order. A zero command count
identifies a zero-filled SPI read. The receive payload includes the
SHTP header and any padding clocked from the device. Transaction IDs are
zero-based file order. Keep this binary even if the JSONL can already
decode the reports you need.

In the decoded reports, quaternion values are WXYZ. Six-element vectors
contain XYZ followed by XYZ bias. Raw sensor reports keep ADC counts and
the device timestamp field. SH-2 reference and delay fields are preserved
in microseconds alongside the host timestamp.
[CEVA SH-2 reference manual](https://www.ceva-ip.com/wp-content/uploads/SH-2-Reference-Manual.pdf)
