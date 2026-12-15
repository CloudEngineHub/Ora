"""Estimate the vision token budget for video chat."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


# This estimator matches Qwen3.5's video processor. Update its resizing and
# token-counting rules to match the new video processor when switching models.
class VideoTokenEstimator(BaseModel):
    """Config-only count of processed video vision tokens.

    The Qwen-VL video processor resizes against the complete clip's pixel
    volume, aligns spatial dimensions to merged patches, and pads frames to
    complete temporal patches. Timestamp text and chat wrappers are excluded.

    Attributes:
        family: Video tokenization convention.
        patch_size: Spatial vision patch size.
        spatial_merge_size: Spatial patches merged along each axis.
        temporal_patch_size: Frames grouped into one temporal patch.
        min_pixels: Minimum pixel volume across the padded clip.
        max_pixels: Maximum pixel volume across the padded clip.
    """

    model_config = ConfigDict(extra="forbid")

    family: Literal["qwen_vl"]
    patch_size: int = Field(gt=0)
    spatial_merge_size: int = Field(gt=0)
    temporal_patch_size: int = Field(gt=0)
    min_pixels: int = Field(gt=0)
    max_pixels: int = Field(gt=0)

    @model_validator(mode="after")
    def _check_pixel_limits(self):
        if self.min_pixels > self.max_pixels:
            raise ValueError("video min_pixels must not exceed max_pixels")
        return self

    def resized_size(self, num_frames: int, height: int, width: int) -> tuple[int, int]:
        """Predict the video processor's spatial output for sampled frames."""
        if type(num_frames) is not int or num_frames < 1:
            raise ValueError(f"num_frames must be a positive integer, got {num_frames}")
        factor = self.patch_size * self.spatial_merge_size
        if height < factor or width < factor:
            raise ValueError(f"video dimensions ({height}, {width}) must be at least {factor}")
        if max(height, width) / min(height, width) > 200:
            raise ValueError("video aspect ratio exceeds processor maximum 200")
        h_bar = round(height / factor) * factor
        w_bar = round(width / factor) * factor
        padded_frames = math.ceil(num_frames / self.temporal_patch_size) * self.temporal_patch_size
        if padded_frames * h_bar * w_bar > self.max_pixels:
            beta = math.sqrt(num_frames * height * width / self.max_pixels)
            h_bar = max(factor, math.floor(height / beta / factor) * factor)
            w_bar = max(factor, math.floor(width / beta / factor) * factor)
        elif padded_frames * h_bar * w_bar < self.min_pixels:
            beta = math.sqrt(self.min_pixels / (num_frames * height * width))
            h_bar = math.ceil(height * beta / factor) * factor
            w_bar = math.ceil(width * beta / factor) * factor
        return h_bar, w_bar

    def video_tokens(self, num_frames: int, height: int, width: int) -> int:
        """Count merged vision tokens, including temporal padding."""
        resized_height, resized_width = self.resized_size(num_frames, height, width)
        factor = self.patch_size * self.spatial_merge_size
        return math.ceil(num_frames / self.temporal_patch_size) * (resized_height // factor) * (resized_width // factor)


__all__ = ["VideoTokenEstimator"]
