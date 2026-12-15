"""Deterministic, validated configuration of the native Identify Matching task."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_f import task_098_identify_matching as task
from ora.sim.abc.tasks.reasoning_pnp.protocol import Region, polygons_overlap


def validate_configuration(config: dict[str, Any]) -> dict[str, Any]:
    """Validate every explicit dimension without resampling or altering values."""
    required = {"colors", "target", "answer_xy", "answer_yaw", "clue_side", "geometry", "halves_mm", "supply_xy"}
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError(f"Configuration must contain exactly {sorted(required)}")
    cfg = deepcopy(config)
    colors = cfg["colors"]
    if (
        not isinstance(colors, list)
        or len(colors) != task._N
        or any(color not in task._PALETTE for color in colors)
        or len(set(colors)) != task._N
    ):
        raise ValueError(f"The six colors must be distinct choices from {task._PALETTE}; green is reserved for the pad")
    if type(cfg["target"]) is not int or not 0 <= cfg["target"] < 6:
        raise ValueError("target must be an integer block index 0–5")
    if cfg["clue_side"] not in (-1, 1):
        raise ValueError("clue_side must be -1 (right) or 1 (left)")
    for key, shape in (("answer_xy", (2,)), ("halves_mm", (6, 3)), ("supply_xy", (6, 2))):
        values = np.asarray(cfg[key], dtype=float)
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"{key} must contain finite values with shape {shape}")
    x, y = cfg["answer_xy"]
    if not task._ANSWER_X[0] <= x <= task._ANSWER_X[1] or not task._ANSWER_Y[0] <= y <= task._ANSWER_Y[1]:
        raise ValueError("Pad center must lie in X [0.515, 0.585], Y [-0.10, 0.10] metres")
    if not np.isfinite(cfg["answer_yaw"]) or not 0 <= cfg["answer_yaw"] <= np.pi / 2:
        raise ValueError("Pad yaw must lie in [0, pi/2] radians")
    halves_mm = np.asarray(cfg["halves_mm"], dtype=float)
    if cfg["geometry"] == "registry":
        if not np.allclose(halves_mm, np.asarray(task._HALVES) * 1000, rtol=0, atol=1e-10):
            raise ValueError("Registry geometry requires the six declared registry dimensions")
    elif cfg["geometry"] == "variant":
        bounds = np.array([task._VARIANT_HX_MM, task._VARIANT_HY_MM, task._VARIANT_HZ_MM])
        if (
            np.any(halves_mm != np.round(halves_mm))
            or np.any(halves_mm < bounds[:, 0])
            or np.any(halves_mm > bounds[:, 1])
        ):
            raise ValueError("Variant half-extents are whole mm: X 16–30, Y 16–26, Z 13–28")
        if len(set(map(tuple, halves_mm))) != 6:
            raise ValueError("Variant geometry requires six distinct box shapes")
    else:
        raise ValueError("geometry must be registry or variant")
    halves = halves_mm / 1000
    supplies = np.asarray(cfg["supply_xy"], dtype=float)
    xmin, xmax, ymin, ymax = task.Randomizer.SUPPLY_BOUNDS
    if np.any(supplies - halves[:, :2] < np.array([xmin, ymin]) - 1e-12) or np.any(
        supplies + halves[:, :2] > np.array([xmax, ymax]) + 1e-12
    ):
        raise ValueError("Each complete supply footprint must fit X [0.46, 0.65], Y [-0.32, 0.32] metres")
    if np.any(np.ptp(supplies, axis=0) < task.Randomizer.scatter_min_span):
        raise ValueError("Supply centers must span at least 100 mm along both X and Y")
    pad = Region(tuple(cfg["answer_xy"]), task._ANSWER_HALF, cfg["answer_yaw"]).vertices()
    clue = Region((x, y + cfg["clue_side"] * task._CLUE_OFFSET_Y), task._CLUE_HALF[:2]).vertices()
    footprints = [Region(tuple(xy), tuple(h[:2])).vertices() for xy, h in zip(supplies, halves)]
    for i, footprint in enumerate(footprints):
        for name, other in [("answer pad", pad), ("clue swatch", clue)] + [
            (f"block {j}", p) for j, p in enumerate(footprints[:i])
        ]:
            if polygons_overlap(footprint, other, clearance_m=task.Randomizer.scatter_clearance_m):
                raise ValueError(f"Supply block {i} overlaps or lacks 8 mm clearance from {name}")
    return cfg


def scene_xml(config: dict[str, Any]) -> str:
    """Build the native scene with the exact selected physical box dimensions."""
    cfg = validate_configuration(config)
    base = task._scene()
    boxes = tuple(
        replace(box, half=tuple(np.asarray(cfg["halves_mm"][i]) / 1000)) if i < 6 else box
        for i, box in enumerate(base.boxes)
    )
    return task.build_scene_xml(replace(base, boxes=boxes))


def apply_configuration(model: mujoco.MjModel, data: mujoco.MjData, config: dict[str, Any]) -> RandomizationState:
    """Apply an explicit native reset, certify its reference and capture replay metadata."""
    cfg = validate_configuration(config)
    halves = tuple(tuple(v / 1000 for v in h) for h in cfg["halves_mm"])
    if not np.allclose(task.compiled_halves(model), halves, rtol=0, atol=1e-9):
        raise ValueError("Compile the selected scene geometry before applying configuration")
    inst = task.instance(0, halves, configuration=cfg)
    randomizer = task.Randomizer()
    randomizer.apply_scene(model, data, inst)
    states = {
        j: task.pose(*cfg["supply_xy"][i], task.z_on_table(halves[i][2])) for i, j in enumerate(task.MOVABLE_JOINTS)
    }
    randomizer._apply_states(model, data, states)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    # Native collision geometry also excludes robot/fixture intersections.
    from ora.sim.abc.tasks.reasoning_pnp.protocol import (
        _collision_geoms,
        _footprints_collide,
        _geom_footprint,
        object_footprints,
    )

    roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(j).id]]) for j in task.MOVABLE_JOINTS}
    obstacles = [
        _geom_footprint(model, data, int(g))
        for g in _collision_geoms(model)
        if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
    ]
    for joint, footprints in object_footprints(model, data, task.MOVABLE_JOINTS).items():
        if any(
            _footprints_collide(fp, obstacle, randomizer.scatter_clearance_m)
            for fp in footprints
            for obstacle in obstacles
        ):
            raise ValueError(f"Supply {joint} intersects or lacks clearance from a native robot/fixture")
    randomizer.finalize_instance(inst, states)
    randomizer._ensure_certified(model, inst)
    metadata = inst.to_metadata()
    metadata["resolved_configuration"] = cfg
    return randomizer.finalize_state(model, RandomizationState(seed=0, object_states=states, metadata=metadata))
