"""Explicit configurations for Change the Sorting Rule's native randomizer."""

from copy import deepcopy
from itertools import combinations
from typing import Any

import mujoco
import numpy as np

from ora.sim.abc.tasks.reasoning_pnp import protocol as P
from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C


def validate_options(options: dict[str, Any], *, require_supply: bool = False) -> dict[str, Any]:
    """Reject unknown, incomplete, out-of-range, or non-bijective selections."""
    from ora.sim.abc.tasks.reasoning_pnp.group_b import task_028_change_sorting_rule as T

    required = {"key_order", "color_regions", "shape_regions", "hues", "mirror", "dx", "dy"}
    if set(options) - required - {"supply"} or required - set(options):
        raise ValueError(f"Configuration requires exactly {sorted(required)} and optional supply")
    if tuple(options["key_order"]) not in T._KEY_ORDERS:
        raise ValueError("key_order must be color then shape or shape then color")
    for key, values in (("color_regions", T._COLOR_REGIONS), ("shape_regions", T._SHAPE_REGIONS)):
        if sorted(options[key]) != sorted(values):
            raise ValueError(f"{key} must assign each destination exactly once")
    hues = options["hues"]
    if len(hues) != 7 or len(set(hues)) != 7 or not set(hues) <= set(C.DISTINCT_HUES):
        raise ValueError("The two block hues and five region hues require seven distinct native hues")
    C.require_compatible_hues(hues)
    if not isinstance(options["mirror"], bool):
        raise ValueError("mirror must be boolean")
    for key, low, high in (("dx", -0.001, 0.001), ("dy", -0.10, 0.005)):
        value = options[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError(f"{key} must be finite and within [{low}, {high}] metres")
    if require_supply and "supply" not in options:
        raise ValueError("Explicit generation requires x, y and yaw for every supply block")
    if "supply" in options:
        if set(options["supply"]) != {p.joint for p in T.PIECES}:
            raise ValueError("supply must contain exactly all six block joints")
        for joint, pose in options["supply"].items():
            if set(pose) != {"x", "y", "yaw"}:
                raise ValueError(f"{joint} requires exactly x, y and yaw")
            for key, low, high in (("x", 0.46, 0.65), ("y", -0.45, 0.45), ("yaw", -np.pi, np.pi)):
                value = pose[key]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not np.isfinite(value)
                    or not low <= value <= high
                ):
                    raise ValueError(f"{joint}.{key} must be finite and within [{low}, {high}]")
    return deepcopy(options)


def sample_options(seed: int) -> dict[str, Any]:
    """Resolve seeded categorical and continuous choices without supply sampling."""
    from ora.sim.abc.tasks.reasoning_pnp.group_b import task_028_change_sorting_rule as T

    order, colors, shapes = T.sample_instance_params(seed)
    labels, regions = T.sample_colors(seed)
    dx, dy = C.layout_offset(seed, dx=(-0.001, 0.001), dy=(-0.10, 0.005))
    return dict(
        key_order=list(order),
        color_regions=list(colors.values()),
        shape_regions=list(shapes.values()),
        hues=[*labels.values(), *regions.values()],
        mirror=T.sample_mirrored(seed),
        dx=dx,
        dy=dy,
    )


def record_supply(options: dict[str, Any], objects: dict[str, Any]) -> dict[str, Any]:
    """Record exact reset coordinates and yaw so a sampled scene can be selected explicitly."""
    result = deepcopy(options)
    result["supply"] = {
        joint: dict(x=pose["pos"][0], y=pose["pos"][1], yaw=float(C.yaw_from_quat(np.asarray(pose["quat"]))))
        for joint, pose in objects.items()
    }
    return result


def apply_supply(model: mujoco.MjModel, data: mujoco.MjData, options: dict[str, Any], goal: dict[str, Any]) -> dict:
    """Apply exact selected poses after enforcing the native scatter constraints."""
    from ora.sim.abc.tasks.reasoning_pnp.group_b import task_028_change_sorting_rule as T

    validate_options(options, require_supply=True)
    objects = {}
    for piece in T.PIECES:
        pose = options["supply"][piece.joint]
        yaw = pose["yaw"]
        objects[piece.joint] = {
            "pos": [pose["x"], pose["y"], C.TABLE_TOP_Z + piece.half_extents[2]],
            "quat": [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))],
        }
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    C.apply_object_poses(model, probe, objects)
    footprints = P.object_footprints(model, probe, tuple(objects))
    xmin, xmax, ymin, ymax = C.TABLE_BOUNDS
    regions = [P.Region(tuple(goal["region_centers"][r.name]), r.half_xy).vertices() for r in T.REGIONS]
    roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(joint).id]]) for joint in objects}
    obstacles = [
        P._geom_footprint(model, probe, int(g))
        for g in P._collision_geoms(model)
        if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
    ]
    for joint, parts in footprints.items():
        for fp in parts:
            xy = fp.vertices
            if not np.all((xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)):
                raise ValueError(f"{joint}: full rotated footprint must lie within native table supply bounds")
            if any(P.polygons_overlap(xy, region, clearance_m=0.01) for region in regions):
                raise ValueError(f"{joint}: supply must clear every destination region by 10 mm")
            if any(P._footprints_collide(fp, obstacle, 0.01) for obstacle in obstacles):
                raise ValueError(f"{joint}: supply must clear robot and fixtures by 10 mm")
    for (first, a), (second, b) in combinations(footprints.items(), 2):
        if any(P._footprints_collide(x, y, 0.01) for x in a for y in b):
            raise ValueError(f"{first} and {second}: supply footprints require 10 mm clearance")
    if np.any(np.ptp(np.array([p["pos"][:2] for p in objects.values()]), axis=0) < (0.10, 0.10)):
        raise ValueError("Supply centers must span at least 100 mm in both X and Y")
    data.qvel[:] = 0
    C.apply_object_poses(model, data, objects)
    return objects
