"""Explicit, reproducible controls for native Multicolor Order instances."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_c.common import CUBE_PALETTE

PALETTE = CUBE_PALETTE
KEYS = {"delivery_offset_y", "colors", "counts", "prefilled", "extras", "assignments", "poses"}


def _number(value: Any, low: float, high: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")


def validate_options(configuration: dict[str, Any] | None) -> dict[str, Any]:
    """Validate explicit fields without changing, clamping or resampling them."""
    if configuration is None:
        return {}
    if not isinstance(configuration, dict):
        raise ValueError("configuration must be an object")
    if unknown := set(configuration) - KEYS:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    if "delivery_offset_y" in configuration:
        _number(configuration["delivery_offset_y"], -0.06, 0.06, "delivery_offset_y (m)")
    if "colors" in configuration:
        colors = configuration["colors"]
        if (
            not isinstance(colors, list)
            or len(colors) != 3
            or any(c not in PALETTE for c in colors)
            or len(set(colors)) != 3
        ):
            raise ValueError(f"colors must contain three distinct colors from {PALETTE}")
    for key, low in (("counts", 1), ("extras", 1), ("prefilled", 0)):
        if key in configuration:
            values = configuration[key]
            if (
                not isinstance(values, list)
                or len(values) != 3
                or any(type(v) is not int or not low <= v <= 3 for v in values)
            ):
                raise ValueError(f"{key} must contain three integers in [{low}, 3]")
    if "assignments" in configuration:
        items = configuration["assignments"]
        if not isinstance(items, list) or len(items) != 12:
            raise ValueError("assignments must contain one role/color object for each of the 12 cube identities")
        for item in items:
            if not isinstance(item, dict) or set(item) != {"role", "color"}:
                raise ValueError("Each assignment must have exactly role and color")
            if item["role"] not in ("prefilled", "supply", "distractor") or item["color"] not in (
                *PALETTE,
                "distractor",
            ):
                raise ValueError("Unknown assignment role or color")
    if "poses" in configuration:
        poses = configuration["poses"]
        joints = {f"or_cube_{i}_joint" for i in range(12)}
        if not isinstance(poses, dict) or set(poses) - joints:
            raise ValueError("poses must map existing cube joint identities to [x, y, yaw_radians]")
        for joint, pose in poses.items():
            if not isinstance(pose, list) or len(pose) != 3:
                raise ValueError(f"{joint}: pose must be [x, y, yaw_radians]")
            _number(pose[0], 0.46, 0.65, f"{joint} x (m)")
            _number(pose[1], -0.45, 0.45, f"{joint} y (m)")
            _number(pose[2], -math.pi, math.pi, f"{joint} yaw (rad)")
    return configuration


def validate_poses(placements: dict, assignments: list, delivery: tuple) -> None:
    """Enforce the native reset sampler's bounds, spacing and role constraints."""
    loose = []
    prefilled = []
    margin = 0.030 + math.sqrt(2) * 0.019 + 0.005
    x0, x1, y0, y1 = delivery
    for i, (role, _) in enumerate(assignments):
        joint = f"or_cube_{i}_joint"
        x, y, _, yaw = placements[joint]
        if role == "prefilled":
            if not (x0 + 0.03 <= x <= x1 - 0.03 and y0 + 0.03 <= y <= y1 - 0.03):
                raise ValueError(f"{joint}: prefilled center must be at least 30 mm inside the delivery rectangle")
            prefilled.append((x, y))
        else:
            if not (0.46 <= x <= 0.65 and -0.45 <= y <= 0.45):
                raise ValueError(f"{joint}: loose cube center is outside native supply bounds")
            if x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin:
                raise ValueError(
                    f"{joint}: loose cube must stay outside the delivery exclusion margin ({margin:.9f} m)"
                )
            loose.append((x, y))
        if role != "supply" and yaw != 0.0:
            raise ValueError(f"{joint}: native {role} cubes have fixed zero yaw")
    for points, distance, label in ((prefilled, 0.060, "prefilled"), (loose, 0.065, "loose")):
        for i, first in enumerate(points):
            for second in points[i + 1 :]:
                if math.dist(first, second) < distance - 1e-12:
                    raise ValueError(f"{label} centers must be separated by at least {distance} m")
    if len(loose) > 1 and np.any(np.ptp(loose, axis=0) < np.array([0.06, 0.12]) - 1e-12):
        raise ValueError("Loose cube layout must span at least 0.06 m in X and 0.12 m in Y")
