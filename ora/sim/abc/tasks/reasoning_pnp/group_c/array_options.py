"""Explicit Multiplication Array reset options; never approximate requested values."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_c.common import COUNTING_COLORS, CUBE_HALF_M


def array_option_schema() -> dict[str, Any]:
    """Describe every independent native array axis, in metres and radians."""
    return {
        "rows": [2, 3],
        "cols": [2, 3, 4],
        "origin_corner": [0, 1, 2, 3],
        "color": list(COUNTING_COLORS),
        "board_dy": [-0.06, 0.06],
        "supply_count": 12,
        "supply_x": [0.46, 0.65],
        "supply_y": [-0.45, 0.45],
        "supply_yaw": [-math.pi, math.pi],
        "minimum_center_separation_m": 0.065,
        "minimum_span_xy_m": [0.06, 0.12],
        "board_exclusion_margin_m": math.sqrt(2) * CUBE_HALF_M + 0.005,
    }


def validate_array_options(options: dict[str, Any] | None) -> dict[str, Any]:
    """Validate types/ranges without clamping; omitted axes retain seeded sampling."""
    if options is None:
        return {}
    if not isinstance(options, Mapping):
        raise ValueError("array_options must be an object")
    options = dict(options)
    unknown = set(options) - {"rows", "cols", "origin_corner", "color", "board_dy", "supply"}
    if unknown:
        raise ValueError(f"Unknown array options: {sorted(unknown)}")
    schema = array_option_schema()
    for key in ("rows", "cols", "origin_corner", "color"):
        if key in options:
            expected = str if key == "color" else int
            if type(options[key]) is not expected or options[key] not in schema[key]:
                raise ValueError(f"{key} must be one of {schema[key]}")
    if "board_dy" in options:
        value = options["board_dy"]
        if type(value) not in (int, float) or not math.isfinite(value) or not -0.06 <= value <= 0.06:
            raise ValueError("board_dy must be finite and in [-0.06, 0.06] metres")
    if "supply" in options:
        raw_poses = options["supply"]
        if not isinstance(raw_poses, list) or any(
            not isinstance(row, list) or any(type(value) not in (int, float) for value in row) for row in raw_poses
        ):
            raise ValueError("supply must contain 12 numeric [x, y, yaw] triples")
        try:
            poses = np.asarray(raw_poses, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("supply must contain 12 [x, y, yaw] numeric triples") from exc
        if poses.shape != (12, 3) or not np.isfinite(poses).all():
            raise ValueError("supply must contain 12 finite [x, y, yaw] triples")
        for axis, key in enumerate(("supply_x", "supply_y", "supply_yaw")):
            lo, hi = schema[key]
            if np.any(poses[:, axis] < lo) or np.any(poses[:, axis] > hi):
                raise ValueError(f"{key} must lie in [{lo}, {hi}]")
        options["supply"] = poses.tolist()
    return options


def validate_array_supply(poses: list[list[float]], board: tuple[float, float, float, float]) -> None:
    """Enforce the same separation, spread, and board exclusion as native scatter."""
    schema = array_option_schema()
    xy = np.asarray(poses)[:, :2]
    delta = xy[:, None] - xy[None, :]
    distances = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(distances, np.inf)
    if np.any(distances < schema["minimum_center_separation_m"] - 1e-12):
        i, j = np.unravel_index(distances.argmin(), distances.shape)
        raise ValueError(f"Supply cubes {i} and {j} need at least 0.065 m centre separation")
    if np.any(np.ptp(xy, axis=0) < np.asarray(schema["minimum_span_xy_m"]) - 1e-12):
        raise ValueError("Supply must span at least 0.06 m in X and 0.12 m in Y")
    margin = schema["board_exclusion_margin_m"]
    x0, x1, y0, y1 = board
    for i, (x, y) in enumerate(xy):
        if x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin:
            raise ValueError(f"Supply cube {i} intersects the board's native scatter exclusion margin")
