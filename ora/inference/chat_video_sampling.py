"""Plan uploaded video sampling from metadata without decoding a frame."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from ora.data.token_budget import VideoTokenEstimator

DEFAULT_MAX_DECODED_BYTES = 2 * 1024**3


class VideoEstimateQuery(BaseModel):
    """Bound untrusted clip headers before planning a read-only preview."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    width: int = Field(gt=0, le=65535)
    height: int = Field(gt=0, le=65535)
    duration: float = Field(gt=0, le=366 * 86400)
    stream_start: float = Field(default=0, ge=-1e10, le=1e10)
    source_fps: float = Field(gt=0, le=10000)
    max_fps: float | None = Field(default=None, gt=0, le=10000)
    max_width: int | None = Field(default=None, gt=0, le=65535)
    max_height: int | None = Field(default=None, gt=0, le=65535)

    def plan_args(self) -> dict:
        if (self.max_height is None) != (self.max_width is None):
            raise ValueError("a resolution limit needs both width and height")
        limits = None if self.max_width is None else (self.max_width, self.max_height)
        return {**self.model_dump(exclude={"max_width", "max_height"}), "max_resolution": limits}


@dataclass(frozen=True)
class VideoSamplingPlan:
    frames: int
    resize_to: tuple[int, int] | None  # Optional input size before the native processor's resize.
    tokens: int


def plan_chat_video(
    estimator: VideoTokenEstimator,
    *,
    stream_start: float,
    duration: float,
    source_fps: float,
    width: int,
    height: int,
    token_budget: int,
    source_frame_count: int | None = None,
    max_decoded_bytes: int | None = None,
    max_frames: int | None = None,
    max_fps: float | None = None,
    max_resolution: Sequence[int] | None = None,
    tokens_per_timestamp: int = 0,
) -> VideoSamplingPlan:
    """Select the largest frame count fitting the processor, source decode limit, and requested caps."""
    from ora.data.video_fps import frames_in_interval

    if type(token_budget) is not int or token_budget <= 0:
        raise ValueError(f"video token budget must be positive, got {token_budget}")
    if source_frame_count is None:
        # Previews only have clip headers; the upload decoder supplies the exact count.
        source_frame_count = frames_in_interval(stream_start, stream_start + duration, source_fps)
    # Every temporal patch costs at least one token. Spatial resizing can
    # reduce the count at higher frame counts, so inspect candidates from
    # highest to lowest without assuming monotonic token cost.
    upper = min(source_frame_count, token_budget * estimator.temporal_patch_size)
    if max_frames is not None:
        upper = min(upper, max_frames)
    if max_fps is not None and max_fps < source_fps:
        upper = min(upper, max(1, math.floor(duration * max_fps)))
    if max_resolution is not None:
        if len(max_resolution) != 2 or any(type(v) is not int or v <= 0 for v in max_resolution):
            raise ValueError("max_resolution requires positive integer width and height")
        # Fit without cropping or upscaling. A partial patch at the edge cannot fit inside the box.
        cap_w, cap_h = max_resolution
        limit_w = min(width, cap_w)
        limit_h = min(height, cap_h)
        scale = min(limit_w / width, limit_h / height)
        fitted = round(height * scale), round(width * scale)
        factor = estimator.patch_size * estimator.spatial_merge_size
        if min(limit_w, limit_h) < factor:
            raise ValueError(f"video resolution is too small to fit a {factor}-pixel model patch")
        bounded = tuple(
            max(1, min(limit // factor, round(dim / factor))) * factor
            for dim, limit in zip(fitted, (limit_h, limit_w), strict=True)
        )
    if max_decoded_bytes is not None:
        frame_bytes = 3 * height * width
        memory_frames = max_decoded_bytes // frame_bytes
        if memory_frames < 1:
            raise ValueError(f"one video frame requires {frame_bytes} decoded bytes, exceeding {max_decoded_bytes}")
        upper = min(upper, memory_frames)
    sparsest = None
    any_geometry = False
    for frame_count in range(upper, 0, -1):
        geometry = height, width
        groups = math.ceil(frame_count / estimator.temporal_patch_size)
        if max_resolution is not None:
            native_h, native_w = estimator.resized_size(frame_count, *geometry)
            if native_h > cap_h or native_w > cap_w:
                geometry = bounded
                out_h, out_w = estimator.resized_size(frame_count, *geometry)
                if out_h > cap_h or out_w > cap_w:
                    # With odd frame counts the native size check uses padded frames but its
                    # scale uses real frames. Choose a grid that also fits the padded volume.
                    scale = math.sqrt(
                        estimator.max_pixels / (groups * estimator.temporal_patch_size * math.prod(geometry))
                    )
                    if scale < 1:
                        geometry = tuple(max(1, math.floor(dim * scale / factor)) * factor for dim in geometry)
                        out_h, out_w = estimator.resized_size(frame_count, *geometry)
                    if out_h > cap_h or out_w > cap_w:
                        continue
        any_geometry = True
        tokens = estimator.video_tokens(frame_count, *geometry)
        if tokens <= token_budget:
            plan = VideoSamplingPlan(frame_count, geometry if geometry != (height, width) else None, tokens)
            if not tokens_per_timestamp or tokens + groups * tokens_per_timestamp + 2 <= token_budget:
                return plan
            sparsest = plan
    # Timestamp costs are estimates. Let the actual prefix decide before rejecting the upload.
    if sparsest is not None:
        return sparsest
    if not any_geometry and max_resolution is not None:
        raise ValueError("requested video resolution cannot fit the model's processed grid")
    raise ValueError(f"video token budget {token_budget} cannot fit one processed video frame")
