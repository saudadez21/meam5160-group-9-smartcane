"""SH-2 motion reports used by the BNO085 recorder."""

import struct
from dataclasses import dataclass


@dataclass(frozen=True)
class ReportFormat:
    name: str
    length: int
    period_us: int
    q: int
    units: str


# SH-2 report IDs, lengths and Q points. Keep the request rates distinct
# from the rates measured on the host.
MOTION_REPORTS = {
    0x08: ReportFormat("game_rotation_vector", 12, 20_000, 14, "unitless"),
    0x01: ReportFormat("accelerometer", 10, 20_000, 8, "m/s^2"),
    0x02: ReportFormat("gyroscope", 10, 20_000, 9, "rad/s"),
    0x03: ReportFormat("magnetic_field", 10, 100_000, 4, "uT"),
    0x04: ReportFormat("linear_acceleration", 10, 40_000, 8, "m/s^2"),
    0x05: ReportFormat("rotation_vector", 14, 50_000, 14, "unitless"),
    0x06: ReportFormat("gravity", 10, 100_000, 8, "m/s^2"),
    0x07: ReportFormat("gyroscope_uncalibrated", 16, 40_000, 9, "rad/s"),
    0x09: ReportFormat("geomagnetic_rotation_vector", 14, 100_000, 14, "unitless"),
    0x0F: ReportFormat("magnetic_field_uncalibrated", 16, 100_000, 4, "uT"),
    0x14: ReportFormat("raw_accelerometer", 16, 40_000, 0, "counts"),
    0x15: ReportFormat("raw_gyroscope", 16, 40_000, 0, "counts"),
    0x16: ReportFormat("raw_magnetometer", 16, 40_000, 0, "counts"),
    0x28: ReportFormat("arvr_rotation_vector", 14, 100_000, 14, "unitless"),
    0x29: ReportFormat("arvr_game_rotation_vector", 12, 100_000, 14, "unitless"),
}

ROTATION_IDS = {0x05, 0x08, 0x09, 0x28, 0x29}
RAW_IDS = {0x14, 0x15, 0x16}
TIMESTAMP_REPORTS = {0xFB, 0xFA}


def motion_reports(packet):
    """Iterate complete motion records in a normal or wake input payload."""
    if packet is None:
        return
    channel, continuation, payload = packet
    if channel not in (3, 4) or continuation:
        return
    offset, reference = 0, 0
    while offset < len(payload):
        report_id = payload[offset]
        if report_id in TIMESTAMP_REPORTS:
            if offset + 5 > len(payload):
                return
            delta = struct.unpack_from("<i", payload, offset + 1)[0]
            reference = -delta if report_id == 0xFB else reference + delta
            offset += 5
            continue
        spec = MOTION_REPORTS.get(report_id)
        if spec is None or offset + spec.length > len(payload):
            # Unknown or partial bytes remain available in the SHTP log.
            return
        end = offset + spec.length
        yield payload[offset:end], reference * 100
        offset = end


def decode_motion_report(report, reference_us):
    """Preserve raw values and decode their documented units for convenience."""
    report_id, sequence, flags, delay = report[:4]
    spec = MOTION_REPORTS[report_id]
    row = {
        "report_id": report_id,
        "report_sequence": sequence,
        "status": flags & 3,
        "delay_us": (((flags & 0xFC) << 6) + delay) * 100,
        "reference_us": reference_us,
    }
    if report_id in ROTATION_IDS:
        x, y, z, w = struct.unpack_from("<4h", report, 4)
        raw = (w, x, y, z)
        if len(report) == 14:
            accuracy = struct.unpack_from("<h", report, 12)[0]
            row["accuracy_raw"] = accuracy
            row["accuracy_rad"] = accuracy / (1 << 12)
    elif report_id in RAW_IDS:
        raw = struct.unpack_from("<3h", report, 4)
        row["device_timestamp_raw"] = struct.unpack_from("<I", report, 12)[0]
        if report_id == 0x15:
            row["temperature_raw"] = struct.unpack_from("<h", report, 10)[0]
    else:
        raw = struct.unpack_from("<6h" if len(report) == 16 else "<3h", report, 4)
    row["raw"] = raw
    if report_id not in RAW_IDS:
        row["values"] = [value / (1 << spec.q) for value in raw]
    return row
