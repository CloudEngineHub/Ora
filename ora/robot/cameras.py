"""Prepare model camera frames with an aspect crop, INTER_AREA resize and optional crop or bilinear zoom."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def resize_camera_rgb(image, size, vertical_alignment="center"):
    """Crop to the output aspect ratio, then resize without stretching."""
    import cv2

    if vertical_alignment not in ("center", "top"):
        raise ValueError("vertical_alignment must be center or top")
    h, w = image.shape[:2]
    oh, ow = size
    if w * oh > h * ow:
        cw = h * ow // oh
        image = image[:, (w - cw) // 2 : (w + cw) // 2]
    else:
        ch = w * oh // ow
        y = 0 if vertical_alignment == "top" else (h - ch) // 2
        image = image[y : y + ch, :]
    return cv2.resize(image, (ow, oh), interpolation=cv2.INTER_AREA)



def zoomed(size: int, zoom: float) -> int:
    return max(1, math.floor(size * zoom + 0.5))



def model_input(image: np.ndarray, crop: tuple[int, int, int, int] | None, zoom: float = 1.0) -> np.ndarray:
    """One camera image as the model receives it: a crop (a view, no copy) and a bilinear zoom."""
    if crop is not None:
        x, y, width, height = crop
        image = image[y : y + height, x : x + width]
    if zoom != 1.0:
        import cv2

        height, width = image.shape[:2]
        image = cv2.resize(image, (zoomed(width, zoom), zoomed(height, zoom)), interpolation=cv2.INTER_LINEAR)
    return image



def model_inputs(images: Sequence[np.ndarray], crops, zooms) -> list[np.ndarray]:
    return [model_input(image, crop, zoom) for image, crop, zoom in zip(images, crops, zooms, strict=True)]

