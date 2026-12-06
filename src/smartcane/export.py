"""Render a recorded session to a video, GIF, or single image."""

import math
import shutil
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from smartcane.pipeline import Navigation, preview_frame
from smartcane.recording.reader import RecordedSession
from smartcane.rendering import CANVAS_SIZE, render

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


@contextmanager
def movie_writer(output, fps):
    if output.suffix.lower() == ".gif":
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("GIF export requires ffmpeg on PATH")
        width, height = CANVAS_SIZE
        with subprocess.Popen(
            [
                ffmpeg,
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "bgr24",
                "-video_size",
                f"{width}x{height}",
                "-framerate",
                str(fps),
                "-i",
                "-",
                "-loop",
                "0",
                str(output),
            ],
            stdin=subprocess.PIPE,
        ) as process:
            try:
                yield lambda frame: process.stdin.write(frame.tobytes())
            except BaseException:
                process.terminate()
                raise
            finally:
                process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("ffmpeg could not export the GIF")
    else:
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, CANVAS_SIZE
        )
        try:
            if not writer.isOpened():
                raise RuntimeError("OpenCV could not open the MP4 output")
            yield writer.write
        finally:
            writer.release()


def export(config, directory, output, *, start_at, seconds, fps):
    suffix = output.suffix.lower()
    still = suffix in IMAGE_SUFFIXES
    if not still and suffix not in (".mp4", ".gif"):
        raise ValueError("Choose an MP4, GIF, PNG, or JPEG output")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    fusion = config["tof"]["fusion"]
    source = RecordedSession(directory, tof=fusion)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(prefix=".smartcane-", dir=output.parent) as temp,
        ExitStack() as stack,
    ):
        pending = Path(temp) / output.name
        nav = Navigation(stack, config["inference"], source.intrinsics, source.mount)
        write = None if still else stack.enter_context(movie_writer(pending, fps))
        start_ns = None
        last = None
        next_slot = 0
        for stamp, image in source.camera_frames(start=start_at, seconds=seconds):
            if start_ns is None:
                start_ns = stamp
            slot = math.floor((stamp - start_ns) * fps / 1e9 + 1e-9)
            # Choose the next frame at or after the next export slot.
            if not still and slot < next_slot:
                continue
            result = nav.process(
                stamp,
                image,
                source,
                source if fusion else None,
                preview=True,
                recorded=True,
            )
            canvas = render(preview_frame(nav, result, {}))
            if still:
                if not cv2.imwrite(str(pending), canvas):
                    raise RuntimeError(f"OpenCV could not write {output.name}")
                start_ns = stamp
                break
            # Preserve long camera gaps at the requested video frame rate.
            while next_slot < slot:
                write(last)
                next_slot += 1
            write(canvas)
            last = canvas
            next_slot += 1
        if start_ns is None:
            raise ValueError("No camera frames in the requested export range")
        stack.close()
        if not pending.stat().st_size:
            raise RuntimeError("The renderer wrote an empty output")
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        pending.replace(output)
    print(f"Wrote {output}", flush=True)
