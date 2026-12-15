"""Explicit, reproducible native configurations for Order Prisms by Height."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp import protocol as P
from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C
from ora.sim.abc.tasks.reasoning_pnp.group_b import task_032_order_prisms_by_height as T

_FIELDS = {"base_mm", "step_mm", "order", "flipped", "tilt_deg", "dx_m", "dy_m", "colors", "supply"}


def configuration_options() -> dict[str, Any]:
    """Describe all finite options and continuous native ranges."""
    return {
        "base_mm": list(T.BASE_WIDTHS_MM),
        "step_mm": list(T.HEIGHT_STEPS_MM),
        "order": list(T._ORDERS),
        "flipped": [False, True],
        "tilt_deg": [-10.0, 10.0],
        "dx_m": list(T.ROW_DX),
        "dy_m": list(T.ROW_DY),
        "colors": list(C.DISTINCT_HUES),
        "supply": {
            "joints": [p.joint for p in T.PIECES],
            "x_m": list(C.TABLE_BOUNDS[:2]),
            "y_m": list(C.TABLE_BOUNDS[2:]),
            "yaw_deg": [-180.0, 180.0],
        },
        "constraints": [
            "The four eligible colors must be distinct and visually compatible.",
            "Supply bounds constrain whole collision footprints, not only centers.",
            "Supply objects require 10 mm clearance from each other, fixtures and rotated slot exclusion regions.",
            "Supply centers must span at least 100 mm on each world axis.",
            "Supply Z is fixed at native table-resting height; pitch and roll are zero.",
            "Base width and height step require recompiling the native scene.",
        ],
    }


def _number(value: Any, low: float, high: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    if not np.isfinite(result) or not low <= result <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return result


def validate_configuration(config: dict[str, Any], *, require_supply: bool = True) -> dict[str, Any]:
    """Validate exact selections without coercion, clamping or resampling."""
    if not isinstance(config, dict) or set(config) != _FIELDS:
        raise ValueError(f"configuration requires exactly these fields: {sorted(_FIELDS)}")
    result = deepcopy(config)
    for key, choices in (("base_mm", T.BASE_WIDTHS_MM), ("step_mm", T.HEIGHT_STEPS_MM), ("order", T._ORDERS)):
        if result[key] not in choices or isinstance(result[key], bool):
            raise ValueError(f"{key} must be one of {choices}")
    if not isinstance(result["flipped"], bool):
        raise ValueError("flipped must be a boolean")
    for key, bounds in (("tilt_deg", (-10, 10)), ("dx_m", T.ROW_DX), ("dy_m", T.ROW_DY)):
        result[key] = _number(result[key], *bounds, key)
    colors = result["colors"]
    if not isinstance(colors, list) or len(colors) != 4 or any(c not in C.DISTINCT_HUES for c in colors):
        raise ValueError(f"colors must contain four choices from {C.DISTINCT_HUES}")
    if len(set(colors)) != 4:
        raise ValueError("the four eligible colors must be distinct")
    C.require_compatible_hues(colors)
    supply = result["supply"]
    if supply is None and not require_supply:
        return result
    if not isinstance(supply, dict) or set(supply) != {p.joint for p in T.PIECES}:
        raise ValueError("supply requires explicit x_m, y_m and yaw_deg for all six object joints")
    for joint, pose in supply.items():
        if not isinstance(pose, dict) or set(pose) != {"x_m", "y_m", "yaw_deg"}:
            raise ValueError(f"{joint} requires exactly x_m, y_m and yaw_deg")
        for key, bounds in (("x_m", C.TABLE_BOUNDS[:2]), ("y_m", C.TABLE_BOUNDS[2:]), ("yaw_deg", (-180, 180))):
            pose[key] = _number(pose[key], *bounds, f"{joint}.{key}")
    return result


def configured_goal(config: dict[str, Any], pieces: tuple[C.BlockSpec, ...]) -> dict[str, Any]:
    """Resolve explicit row controls into native marker poses and scoring targets."""
    expected = T.eligible_heights_mm(config["base_mm"], config["step_mm"])
    if tuple(T.compiled_heights_mm(pieces).values()) != expected:
        raise ValueError("selected dimensions differ from compiled scene; recompile with selected base_mm and step_mm")
    yaw = C.wrap_angle(np.deg2rad(config["tilt_deg"]) + (np.pi if config["flipped"] else 0.0))
    nominal = np.asarray([s.center_xy for s in T.ROW_SLOTS])
    pivot = nominal.mean(axis=0)
    rotation = np.asarray([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    world = (nominal - pivot) @ rotation.T + pivot + [config["dx_m"], config["dy_m"]]
    centers = {slot.name: xy.tolist() for slot, xy in zip(T.ROW_SLOTS, world, strict=True)}
    return {
        **T.build_goal(config["order"], T.compiled_heights_mm(pieces)),
        "slot_centers": centers,
        "marker_bodies": C.marker_bodies_from_centers(centers),
        "marker_quats": {C.marker_body_name(s.name): C.yaw_quat(yaw) for s in T.ROW_SLOTS},
        "row_yaw": float(yaw),
        "row_flipped": config["flipped"],
    }


def _validate_supply(model: Any, data: Any, joints: list[str], regions: list[P.Region]) -> None:
    footprints = P.object_footprints(model, data, joints)
    roots = {P._joint_root(model, joint)[0] for joint in joints}
    obstacles = [
        P._geom_footprint(model, data, int(g))
        for g in P._collision_geoms(model)
        if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
    ]
    xmin, xmax, ymin, ymax = C.TABLE_BOUNDS
    placed = []
    for joint, shapes in footprints.items():
        for shape in shapes:
            xy = shape.vertices
            if not np.all((xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)):
                raise ValueError(f"{joint}: whole collision footprint must fit inside {C.TABLE_BOUNDS}")
            if any(P.polygons_overlap(xy, region.vertices(), clearance_m=0.01) for region in regions):
                raise ValueError(f"{joint}: requires 10 mm clearance from the rotated slot exclusion regions")
            if any(P._footprints_collide(shape, other, 0.01) for other in (*obstacles, *placed)):
                raise ValueError(f"{joint}: requires 10 mm clearance from other supply objects and fixtures")
        placed.extend(shapes)
    centers = np.asarray(
        [data.qpos[C.free_joint_adr(model, joint) : C.free_joint_adr(model, joint) + 2] for joint in joints]
    )
    if np.any(np.ptp(centers, axis=0) < 0.10):
        raise ValueError("supply centers must span at least 100 mm on each world axis")


def apply_configuration(
    model: Any, data: Any, config: dict[str, Any], *, sample_supply: bool = False, seed: int = 0
) -> RandomizationState:
    """Apply exact native parameters, sampling supply only on an explicit request.

    All supplied object poses are validated against the native scatter constraints.
    A sampling request replaces the entire supply and records the resolved poses.
    """
    resolved = validate_configuration(config, require_supply=not sample_supply)
    pieces = T.compiled_pieces(model)
    goal = configured_goal(resolved, pieces)
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    probe.qvel[:] = data.qvel
    joints = [p.joint for p in pieces]
    regions = [P.Region(tuple(xy), (0.055, 0.055), goal["row_yaw"]) for xy in goal["slot_centers"].values()]
    if sample_supply:
        objects = C.scatter_objects(
            model, probe, seed=seed, joints=joints, bounds=C.TABLE_BOUNDS, regions=regions, clearance_m=0.01
        )
        resolved["supply"] = {
            joint: {
                "x_m": pose["pos"][0],
                "y_m": pose["pos"][1],
                "yaw_deg": float(np.rad2deg(C.yaw_from_quat(np.asarray(pose["quat"])))),
            }
            for joint, pose in objects.items()
        }
    else:
        objects = {
            p.joint: {
                "pos": [
                    resolved["supply"][p.joint]["x_m"],
                    resolved["supply"][p.joint]["y_m"],
                    C.TABLE_TOP_Z + p.half_extents[2],
                ],
                "quat": C.yaw_quat(np.deg2rad(resolved["supply"][p.joint]["yaw_deg"])),
            }
            for p in pieces
        }
        C.apply_object_poses(model, probe, objects)
        _validate_supply(model, probe, joints, regions)
    C.recolor_blocks(model, {f"s32_e{i}": color for i, color in enumerate(resolved["colors"])})
    C.apply_marker_bodies(model, goal["marker_bodies"])
    C.apply_marker_quats(model, goal["marker_quats"])
    data.qvel[:] = 0
    C.apply_object_poses(model, data, objects)
    prompt = T.build_prompt(resolved["order"])
    goal["max_drift_m"] = 0.004
    C.record_sampled_attributes(goal, model=model, pieces=pieces, seed=seed, prompt=prompt)
    metadata = {
        "prompt": prompt,
        "task_name": T.TASK_NAME,
        "seed": seed,
        "goal": goal,
        "configuration": resolved,
        "reference_poses": {**objects, **T.build_reference(seed, goal, pieces)},
        "sampling": C.sampling_record(joints, C.TABLE_BOUNDS, regions, clearance_m=0.01),
    }
    state = RandomizationState(seed=seed, object_states=objects, metadata=metadata)
    return T.OrderPrismsByHeightRandomizer().finalize_state(model, state)
