"""Record the server's existing live sensor streams on the Cubie."""

import csv
import json
import time
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

from cane_record import SHTP_HEADER, save_calibration, write_json, write_tof_chunk

from smartcane.sensors.bno085 import decode_packet
from smartcane.sensors.bno085_reports import decode_motion_report, motion_reports


class LiveRecording:
    decision_fields = (
        "frame_id",
        "frame_host_ns",
        "decision",
        "waypoint_index",
        "waypoint_clear_m",
    )

    def __init__(self, stack, directory, record_tof):
        self.directory = directory
        self.camera_count = self.imu_count = self.tof_count = 0
        self.tof_frames = []

        def open_file(name, mode):
            return stack.enter_context(directory.joinpath(name).open(mode))

        self.camera = open_file("camera.mjpg", "xb")
        self.camera_index = csv.writer(
            stack.enter_context(directory.joinpath("camera.csv").open("x", newline=""))
        )
        self.camera_index.writerow(
            ("sequence", "timestamp_ns", "byte_offset", "byte_length")
        )
        self.imu = open_file("imu_shtp.bin", "xb")
        self.reports = open_file("imu_reports.jsonl", "x")
        self.decisions = csv.DictWriter(
            stack.enter_context(
                directory.joinpath("decisions.csv").open("x", newline="")
            ),
            fieldnames=self.decision_fields,
        )
        self.decisions.writeheader()
        if record_tof:
            (directory / "tof").mkdir()

    def camera_frame(self, stamp, jpeg):
        offset = self.camera.tell()
        self.camera.write(jpeg)
        self.camera_index.writerow((self.camera_count, stamp, offset, len(jpeg)))
        self.camera_count += 1

    def imu_transfer(self, stamp, command, received):
        self.imu.write(SHTP_HEADER.pack(stamp, len(command), len(received)))
        self.imu.write(command)
        self.imu.write(received)
        for report, reference in motion_reports(decode_packet(received)):
            decoded = decode_motion_report(report, reference)
            decoded.update(timestamp_ns=stamp, transfer_id=self.imu_count)
            self.reports.write(json.dumps(decoded, separators=(",", ":")) + "\n")
        self.imu_count += 1

    def tof_frame(self, frame):
        self.tof_frames.append(frame)
        if len(self.tof_frames) >= 10:
            self.flush_tof()

    def flush_tof(self):
        if self.tof_frames:
            write_tof_chunk(self.directory / "tof", self.tof_count, self.tof_frames)
            self.tof_count += len(self.tof_frames)
            self.tof_frames.clear()

    def decision(self, frame_id, row):
        self.decisions.writerow(
            {
                "frame_id": frame_id,
                **{key: row.get(key) for key in self.decision_fields[1:]},
            }
        )


@contextmanager
def record_live(output, session, args, record_tof):
    directory = output / session
    directory.mkdir(parents=True)
    calibration = save_calibration(
        SimpleNamespace(output=directory, intrinsics=args.intrinsics, mount=args.mount)
    )
    metadata = {
        "session_id": session,
        "format": "smartcane-live-v1",
        "recording_start_ns": time.monotonic_ns(),
        "calibration_sha256": calibration,
        "record_tof": record_tof,
        "status": "recording",
    }
    path = directory / "metadata.json"
    write_json(path, metadata)
    print(f"Recording sensors to {directory}", flush=True)
    completed = False
    recording = None
    try:
        with ExitStack() as stack:
            recording = LiveRecording(stack, directory, record_tof)
            try:
                yield recording
            finally:
                recording.flush_tof()
        completed = True
    finally:
        if recording is not None:
            metadata.update(
                camera_frames=recording.camera_count,
                imu_transfers=recording.imu_count,
                tof_frames=recording.tof_count,
            )
        metadata.update(
            status="complete"
            if completed and (not record_tof or recording.tof_count)
            else "partial",
            recording_end_ns=time.monotonic_ns(),
        )
        write_json(path, metadata)
