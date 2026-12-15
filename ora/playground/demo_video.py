"""Record the top camera as a bounded MP4 demonstration (in-context learning: record, then attach as a demo).

The recording uses the 960 x 540 center crop of
the top camera's frame at 30 fps, H.264 yuv420p (libx264 ultrafast, crf 23, 4 Mbit/s cap), MP4 with faststart, at most
120 s and under the chat attachment limit, written as .partial and renamed when complete, named
top-camera-demo-<UTC time>-<8 hex>.mp4. Recording stops with an error if the robot starts to move on a model chunk.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import numpy as np

SIZE, FPS, MAX_SECONDS, MAX_BYTES = (960, 540), 30, 120, 100_000_000  # MAX_BYTES: the chat attachment limit


def center_crop(image: np.ndarray, size=SIZE) -> np.ndarray:
    width, height = size
    source_height, source_width = image.shape[:2]
    if source_width < width or source_height < height:
        raise ValueError(f"Top-camera frame {source_width} x {source_height} is smaller than the {width} x {height} recording crop")
    x, y = (source_width - width) // 2, (source_height - height) // 2
    return np.ascontiguousarray(image[y : y + height, x : x + width])


class TopCameraRecorder:
    """read_frame() -> (RGB uint8 image, monotonic seconds of its arrival) or None; is_idle() -> bool."""

    def __init__(self, read_frame, is_idle, directory, *, fps=FPS, max_seconds=MAX_SECONDS, on_done=None):
        self.read_frame, self.is_idle, self.directory = read_frame, is_idle, Path(directory)
        self.fps, self.max_seconds, self.on_done = fps, max_seconds, on_done
        self.path, self.error, self.frames, self.seconds, self.status = None, "", 0, 0.0, "Starting"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._record, name="top-camera-demo", daemon=True)
        self._thread.start()

    @property
    def active(self):
        return self._thread.is_alive()

    def stop(self):
        self._stop.set()

    def close(self):
        self.stop()
        self._thread.join(timeout=5)

    def result(self) -> dict:
        if self.path is None:
            return {"error": self.error or "No recording"}
        return {"path": str(self.path), "name": self.path.name, "bytes": self.path.stat().st_size, "frames": self.frames,
                "seconds": round(self.seconds, 2), "size": list(SIZE), "fps": self.fps}

    def _record(self):
        partial = None
        try:
            import av

            self.directory.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            destination = self.directory / f"top-camera-demo-{stamp}-{uuid4().hex[:8]}.mp4"
            partial = destination.with_suffix(".mp4.partial")
            started, last_pts, last_capture, encoded_bytes = time.monotonic(), -1, 0.0, 0
            with av.open(str(partial), mode="w", format="mp4", options={"movflags": "+faststart"}) as container:
                stream = None
                while not self._stop.is_set() and time.monotonic() - started < self.max_seconds:
                    frame_started = time.monotonic()
                    if not self.is_idle():
                        raise RuntimeError("The robot started to move: a demo is recorded while it is paused")
                    capture = self.read_frame()
                    if capture is None or not 0 <= time.monotonic() - capture[1] <= 2:
                        raise RuntimeError("Top-camera feed is stale")
                    if capture[1] <= last_capture:  # no new sensor frame yet
                        self._stop.wait(0.002)
                        continue
                    image = center_crop(capture[0])
                    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                        raise ValueError("Top camera must provide RGB uint8 frames")
                    if stream is None:
                        stream = container.add_stream("libx264", rate=self.fps)
                        stream.width, stream.height = SIZE
                        stream.pix_fmt = "yuv420p"
                        stream.codec_context.thread_count = 2
                        stream.options = {"preset": "ultrafast", "crf": "23", "maxrate": "4M", "bufsize": "8M"}
                        stream.codec_context.open()
                        continue  # encoder startup must finish before the first recorded sensor frame
                    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                    frame.pts = max(last_pts + 1, round((frame_started - started) * self.fps))
                    frame.time_base = Fraction(1, self.fps)
                    last_pts, last_capture = frame.pts, capture[1]
                    for packet in stream.encode(frame):
                        encoded_bytes += packet.size
                        container.mux(packet)
                    self.frames += 1
                    self.seconds, self.status = time.monotonic() - started, "Recording"
                    if encoded_bytes >= MAX_BYTES - 5_000_000:
                        break
                    self._stop.wait(max(0, 1 / self.fps - (time.monotonic() - frame_started)))
                self.status = "Saving"
                if stream is None or not self.frames:
                    raise ValueError("No frames recorded")
                for packet in stream.encode():
                    container.mux(packet)
            if partial.stat().st_size > MAX_BYTES:
                raise ValueError("Recording exceeds the 100 MB attachment limit")
            partial.rename(destination)
            self.path, self.status = destination, "Saved"
        except Exception as error:
            self.error, self.status = f"{type(error).__name__}: {error}", "Recording failed"
        finally:
            if partial is not None and partial.exists():
                partial.unlink()
            if self.on_done is not None:
                self.on_done(self)
