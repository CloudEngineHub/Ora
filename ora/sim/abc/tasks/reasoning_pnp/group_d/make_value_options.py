"""Explicit native configurations for Make the Target Value.

All supplied dimensions are authoritative. Validation rejects an impossible
combination instead of finding a nearby seeded episode.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import combinations
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_d import task_057_make_value as task
from ora.sim.abc.tasks.reasoning_pnp.group_d.common import (
    SUPPLY_BOUNDS,
    WIDE_ITEM_PALETTE,
    compiled_marker_half,
    looks_alike,
    pose,
    rotated_half,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    Region,
    polygons_overlap,
)


def option_schema() -> dict[str, Any]:
    """Return every finite option and the bounds of every continuous dimension."""
    return {
        "legend": [list(v) for v in task._LEGENDS],
        "colors": list(WIDE_ITEM_PALETTE),
        "role_multiplicities": [3, 3, 2],
        "region_half_x_mm": list(range(100, 126)),
        "region_half_y_mm": list(range(62, 86)),
        "region_yaw_deg": {"discrete": [0], "continuous": [70, 110]},
        "region_center": "x bounds depend on rotated half-width; y bounds follow the native orientation envelope",
        "supply": {"count": 8, "x_m": [0.40, 0.65], "y_m": [-0.42, 0.42], "yaw_deg": [-180, 180]},
        "clearance_m": 0.005,
        "minimum_supply_span_m": [0.10, 0.10],
        "profile": "reasoning_pnp_placement_v2",
    }


def center_bounds(half_mm: list[int], yaw_deg: float) -> list[list[float]]:
    """Compute the native region envelope for a particular size and orientation."""
    half = np.asarray(half_mm) / 1000
    bx, by = rotated_half(half, float(np.deg2rad(yaw_deg)))
    yrange = [0.14, 0.21] if yaw_deg == 0 else [0.14 - half[1] + by, SUPPLY_BOUNDS[3] - by]
    return [[SUPPLY_BOUNDS[0] + bx, SUPPLY_BOUNDS[1] - bx], [float(v) for v in yrange]]


def validate_options(options: dict[str, Any]) -> dict[str, Any]:
    """Validate all selected dimensions, retaining their exact numeric values."""
    fields = {"legend", "target", "colors", "region_half_mm", "region_center", "region_yaw_deg", "supply"}
    if not isinstance(options, dict) or set(options) != fields:
        raise ValueError(f"configuration must contain exactly {sorted(fields)}")
    out = deepcopy(options)
    try:
        legend = tuple(out["legend"])
        half = np.asarray(out["region_half_mm"], dtype=float)
        center = np.asarray(out["region_center"], dtype=float)
        supply = np.asarray(out["supply"], dtype=float)
        yaw = float(out["region_yaw_deg"])
    except (TypeError, ValueError) as exc:
        raise ValueError("configuration contains a nonnumeric geometry value") from exc
    if any(type(value) is not int for value in legend) or legend not in task._LEGENDS:
        raise ValueError("legend must be one of the ten native denomination triples")
    denoms = [legend[task._CLASS_ORDER.index(c)] for c in task._CUBE_CLASS]
    target = out["target"]
    if (
        type(target) is not int
        or target not in task._reachable_subsets(denoms)
        or not min(denoms) < target < sum(denoms)
    ):
        raise ValueError(
            "target must be a reachable integer strictly above the smallest denomination and below the total"
        )
    colors = out["colors"]
    if not isinstance(colors, list) or len(colors) != 3 or any(c not in WIDE_ITEM_PALETTE for c in colors):
        raise ValueError("select one native palette color for each of the three roles")
    if len(set(colors)) != 3 or any(looks_alike(a, b) for a, b in combinations(colors, 2)):
        raise ValueError("role colors must be distinct and must not be a native look-alike pair")
    if half.shape != (2,) or not np.isfinite(half).all() or not np.equal(half, np.floor(half)).all():
        raise ValueError("region half-extents must be whole millimetres")
    if not 100 <= half[0] <= 125 or not 62 <= half[1] <= 85:
        raise ValueError("region half-extents must lie in x=100..125 mm, y=62..85 mm")
    if not np.isfinite(yaw) or not (yaw == 0 or 70 <= yaw <= 110):
        raise ValueError("region yaw must be 0 degrees or between 70 and 110 degrees")
    bounds = center_bounds(half.tolist(), yaw)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("region center must contain two finite coordinates")
    if any(lo > hi or not lo - 1e-12 <= value <= hi + 1e-12 for value, (lo, hi) in zip(center, bounds, strict=True)):
        raise ValueError(f"region center or rotated size does not fit native envelope; center bounds are {bounds}")
    if supply.shape != (8, 3) or not np.isfinite(supply).all():
        raise ValueError("supply must contain eight finite [x_m, y_m, yaw_deg] rows")
    if np.any(np.abs(supply[:, 2]) > 180):
        raise ValueError("each supply yaw must be between -180 and 180 degrees")
    if np.any(np.ptp(supply[:, :2], axis=0) < 0.10 - 1e-12):
        raise ValueError("supply centers must span at least 0.10 m in both x and y")
    region = Region(tuple(center), rotated_half(half / 1000, np.deg2rad(yaw))).vertices()
    polygons = []
    for i, (x, y, angle) in enumerate(supply):
        polygon = Region((x, y), (0.019, 0.019), np.deg2rad(angle)).vertices()
        if (
            (polygon[:, 0] < 0.40 - 1e-12).any()
            or (polygon[:, 0] > 0.65 + 1e-12).any()
            or (polygon[:, 1] < -0.42 - 1e-12).any()
            or (polygon[:, 1] > 0.42 + 1e-12).any()
        ):
            raise ValueError(f"supply cube {i} footprint is outside the native supply envelope")
        if polygons_overlap(polygon, region, clearance_m=0.005):
            raise ValueError(f"supply cube {i} must clear the answer region's native scatter bounding box by 5 mm")
        for j, other in enumerate(polygons):
            if polygons_overlap(polygon, other, clearance_m=0.005):
                raise ValueError(f"supply cubes {j} and {i} must have 5 mm footprint clearance")
        polygons.append(polygon)
    return out


def default_options() -> dict[str, Any]:
    """Return a reproducible valid configuration without sampling."""
    return {
        "legend": [1, 2, 5],
        "target": 7,
        "colors": ["blue", "amber", "red"],
        "region_half_mm": [120, 75],
        "region_center": [0.52, 0.19],
        "region_yaw_deg": 0,
        "supply": [[x, y, 0] for x, y in task._SUPPLY_XY],
    }


def scene_xml(options: dict[str, Any]) -> str:
    """Generate native scene geometry at the exact selected compiled size."""
    values = validate_options(options)
    return task.build_scene_xml(task._scene(tuple(v / 1000 for v in values["region_half_mm"])))


def apply_options(
    randomizer: task.Randomizer, model: mujoco.MjModel, data: mujoco.MjData, options: dict[str, Any], *, seed: int = 0
) -> RandomizationState:
    """Apply exact options after checking native fixtures and reference stability."""
    from ora.sim.abc.tasks.reasoning_pnp.group_d.explicit_reset import apply_explicit_instance

    values = validate_options(options)
    half = tuple(v / 1000 for v in values["region_half_mm"])
    if compiled_marker_half(model, task._MARKER_GEOM) != half:
        raise ValueError("compiled scene size does not match selected region half-extents; regenerate scene XML")
    inst = task.instance(seed, options=values)
    states = {
        joint: pose(x, y, z_on_table(task._CUBE_HALF[2]), yaw=float(np.deg2rad(yaw)))
        for joint, (x, y, yaw) in zip(task.CUBE_JOINTS, values["supply"], strict=True)
    }
    return apply_explicit_instance(randomizer, model, data, inst, states)
