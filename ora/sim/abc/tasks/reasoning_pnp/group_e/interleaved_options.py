"""Explicit, reproducible choices for the Interleaved Sequences native reset."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import mujoco
import numpy as np

from ora.sim.abc.tasks.reasoning_pnp import protocol

PALETTE = ("red", "blue", "green", "amber", "purple", "cyan", "orange", "pink", "lime", "navy")
OPTION_KEYS = {"prefix_length", "odd_pattern", "even_pattern", "spare_colors", "layout_offset", "supply"}


def validate_options(options: dict[str, Any]) -> dict[str, Any]:
    """Validate a complete selection without filling, clamping, or resampling values.

    Supply rows are world-frame ``[x_m, y_m, yaw_rad]``, in sorted cube-color order.
    Geometry-dependent constraints are checked against the compiled native scene.
    """
    if not isinstance(options, dict) or set(options) != OPTION_KEYS:
        raise ValueError(f"Explicit options must contain exactly {sorted(OPTION_KEYS)}")
    result = deepcopy(options)
    length = result["prefix_length"]
    if type(length) is not int or length not in (6, 7, 8):
        raise ValueError("prefix_length must be 6, 7, or 8")
    for name in ("odd_pattern", "even_pattern"):
        pattern = result[name]
        if not isinstance(pattern, list) or len(pattern) not in (1, 2):
            raise ValueError(f"{name} must contain one or two colors")
        if any(color not in PALETTE for color in pattern) or len(set(pattern)) != len(pattern):
            raise ValueError(f"{name} requires distinct colors from {PALETTE}")
    odd, even = result["odd_pattern"], result["even_pattern"]
    if len(odd) == len(even) == 1:
        raise ValueError("At least one pattern must alternate two colors")
    if set(odd) & set(even):
        raise ValueError("Odd and even patterns must use disjoint colors")
    required = [
        (odd if p % 2 else even)[((p - 1) // 2) % len(odd if p % 2 else even)] for p in (length + 1, length + 2)
    ]
    spares = result["spare_colors"]
    if not isinstance(spares, list) or len(spares) != 2 or any(c not in PALETTE for c in spares):
        raise ValueError("spare_colors must contain two palette colors")
    if len(set(spares)) != 2 or set(spares) & set(required):
        raise ValueError(f"Spare colors must differ from each other and the answers {required}")
    for name, shape, lower, upper in (
        ("layout_offset", (2,), [-0.010, -0.018], [0.010, 0.018]),
        ("supply", (4, 3), [0.46, -0.32, -np.pi], [0.665, 0.32, np.pi]),
    ):
        try:
            values = np.asarray(result[name], dtype=float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} must be numeric") from exc
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"{name} must be a finite array with shape {shape}")
        if np.any(values < lower) or np.any(values > upper):
            raise ValueError(f"{name} outside bounds {lower} through {upper}")
        result[name] = values.tolist()
    return result


def apply_supply(model, data, joints, rows, *, bounds, regions, clearance_m, min_span_xy):
    """Apply exact poses using the same footprint/fixture constraints as native scatter.

    Invalid poses raise rather than moving objects to nearby free positions.
    Callers restore the scene on failure.
    """
    roots = {protocol._joint_root(model, joint)[0] for joint in joints}
    geom_roots = model.body_rootid[model.geom_bodyid]
    geoms = protocol._collision_geoms(model)
    states = {}
    for joint, (x, y, yaw) in zip(joints, rows, strict=True):
        _, adr = protocol._joint_root(model, joint)
        data.qpos[adr : adr + 2] = [x, y]
        data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        states[joint] = {"pos": data.qpos[adr : adr + 3].tolist(), "quat": data.qpos[adr + 3 : adr + 7].tolist()}
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    obstacles = [protocol._geom_footprint(model, data, int(g)) for g in geoms if int(geom_roots[g]) not in roots]
    placed = []
    xmin, xmax, ymin, ymax = bounds
    for joint in joints:
        root, _ = protocol._joint_root(model, joint)
        footprints = [protocol._geom_footprint(model, data, int(g)) for g in geoms if int(geom_roots[g]) == root]
        for fp in footprints:
            if not np.all(
                (fp.vertices[:, 0] >= xmin)
                & (fp.vertices[:, 0] <= xmax)
                & (fp.vertices[:, 1] >= ymin)
                & (fp.vertices[:, 1] <= ymax)
            ):
                raise ValueError(f"{joint}: entire rotated footprint must fit within supply bounds {bounds}")
            if any(protocol.polygons_overlap(fp.vertices, r.vertices(), clearance_m=clearance_m) for r in regions):
                raise ValueError(f"{joint}: footprint must clear the answer region by {clearance_m} m")
            if any(protocol._footprints_collide(fp, other, clearance_m) for other in (*obstacles, *placed)):
                raise ValueError(f"{joint}: footprint intersects a cube or native fixture within {clearance_m} m")
        placed.extend(footprints)
    if np.any(np.ptp(np.asarray(rows)[:, :2], axis=0) < min_span_xy):
        raise ValueError(f"Supply centers must span at least {min_span_xy} m in both X and Y")
    return states
