"""Explicit native Place Relative configurations with unchanged scoring and reset geometry."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp import protocol
from ora.sim.abc.tasks.reasoning_pnp.group_f import task_099_place_relative as task

_FIELDS = {"edge_mm", "height_mm", "grid_center", "colors", "reference_cells", "instructions", "supplies"}


def resolve_configuration(configuration: dict[str, Any]) -> dict[str, Any]:
    """Validate all explicit choices without resampling, rounding, or clamping.

    Supplies are three ``[x_metres, y_metres, yaw_radians]`` triples. Geometry-dependent
    footprint and obstacle constraints are checked when applying the compiled scene.
    """
    if not isinstance(configuration, dict) or set(configuration) != _FIELDS:
        raise ValueError(f"Configuration must contain exactly {sorted(_FIELDS)}")
    cfg = deepcopy(configuration)
    if cfg["edge_mm"] not in task._VARIANT_EDGES_MM or cfg["height_mm"] not in task._VARIANT_HEIGHTS_MM:
        raise ValueError(
            f"Block edge must be one of {task._VARIANT_EDGES_MM}; height one of {task._VARIANT_HEIGHTS_MM}"
        )
    half = cfg["edge_mm"] / 2000
    center = np.asarray(cfg["grid_center"], dtype=float)
    reach = task._PITCH + half
    bounds = task.Randomizer.SUPPLY_BOUNDS
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("Grid center must contain two finite numbers")
    if not (bounds[0] + reach <= center[0] <= bounds[1] - reach and task._GRID_Y[0] <= center[1] <= task._GRID_Y[1]):
        raise ValueError(f"Grid center x must be in [{bounds[0] + reach}, {bounds[1] - reach}], y in [-0.14, 0.14] m")
    colors = cfg["colors"]
    if len(colors) != 5 or len(set(colors)) != 5 or any(c not in task._PALETTE for c in colors):
        raise ValueError(f"Choose five distinct colors from {task._PALETTE}")
    refs = cfg["reference_cells"]
    if len(refs) != 2 or any(tuple(c) not in task._CELL_KEYS for c in refs) or tuple(refs[0]) == tuple(refs[1]):
        raise ValueError("Choose two distinct reference cells on the 3x3 grid")
    occupied = {tuple(c) for c in refs}
    targets = []
    if len(cfg["instructions"]) != 3:
        raise ValueError("Exactly three movable-block instructions are required")
    for index, instruction in enumerate(cfg["instructions"]):
        if set(instruction) != {"reference", "direction", "cells"}:
            raise ValueError("Each instruction requires reference, direction, and cells")
        ref, direction, count = (instruction[k] for k in ("reference", "direction", "cells"))
        if (
            type(ref) is not int
            or ref not in (0, 1)
            or direction not in task._DIRS
            or type(count) is not int
            or count not in (1, 2)
        ):
            raise ValueError("Instructions use reference 0/1, left/right/behind/front, and 1/2 cells")
        dr, dc = task._DIRS[direction]
        target = (refs[ref][0] + count * dr, refs[ref][1] + count * dc)
        if target not in task._CELL_KEYS:
            raise ValueError(f"Block {index + 1} instruction points outside the 3x3 grid")
        if target in occupied:
            raise ValueError(f"Block {index + 1} target overlaps a reference or another target cell")
        occupied.add(target)
        targets.append(list(target))
    supplies = np.asarray(cfg["supplies"], dtype=float)
    if supplies.shape != (3, 3) or not np.isfinite(supplies).all():
        raise ValueError("Supply poses must be three finite [x, y, yaw] triples")
    if np.any(np.abs(supplies[:, 2]) > np.pi):
        raise ValueError("Supply yaw must lie in [-pi, pi] radians")
    if np.any(np.ptp(supplies[:, :2], axis=0) < np.asarray(task.Randomizer.scatter_min_span) - 1e-12):
        raise ValueError("Supply centers must span at least 0.10 m along both x and y")
    cfg["target_cells"] = targets
    return cfg


def configuration_from_state(state: RandomizationState) -> dict[str, Any]:
    """Export the exact native scene and pickup choices for deterministic regeneration."""
    goal = state.metadata["goal"]
    center = np.asarray(goal["grid_center"])
    refs = []
    for color in goal["ref_colors"]:
        xy = np.asarray(goal["ref_positions"][color])
        refs.append(
            [int(round(1 - (xy[0] - center[0]) / task._PITCH)), int(round(1 - (xy[1] - center[1]) / task._PITCH))]
        )
    supplies = []
    for joint in task.MOVABLE_JOINTS:
        p = state.object_states[joint]
        supplies.append([*p["pos"][:2], float(2 * np.arctan2(p["quat"][3], p["quat"][0]))])
    return {
        "edge_mm": round(goal["block_half"][0] * 2000, 4),
        "height_mm": round(goal["block_half"][2] * 2000, 4),
        "grid_center": list(goal["grid_center"]),
        "colors": list(goal["ref_colors"] + goal["colors"]),
        "reference_cells": refs,
        "instructions": [
            {"reference": goal["ref_colors"].index(i["reference"]), "direction": i["direction"], "cells": i["cells"]}
            for i in goal["instructions"]
        ],
        "supplies": supplies,
    }


def compile_configuration(configuration: dict[str, Any], *, linear_grippers: bool = True) -> mujoco.MjModel:
    """Compile exact selected block dimensions with native YAM assets and cameras."""
    cfg = resolve_configuration(configuration)
    scene_seed = task._VARIANT_EDGES_MM.index(cfg["edge_mm"]) + len(
        task._VARIANT_EDGES_MM
    ) * task._VARIANT_HEIGHTS_MM.index(cfg["height_mm"])
    xml = ET.fromstring(task.Randomizer.scene_xml(scene_seed))
    assets = Path(__file__).resolve().parents[5] / "external/abc-rigor/abc_sim/models/assets"
    compiler = xml.find("compiler")
    compiler.set("meshdir", str(assets))
    compiler.set("texturedir", str(assets))
    spec = mujoco.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))
    if linear_grippers:
        from ora.sim.abc.grippers import YamGripperCfg
        from ora.sim.abc.scene import compose_grippers

        spec = compose_grippers(spec, YamGripperCfg())
    return spec.compile()


def apply_configuration(
    model: mujoco.MjModel, data: mujoco.MjData, configuration: dict[str, Any]
) -> RandomizationState:
    """Apply and certify explicit native reset choices; reject invalid pickup geometry."""
    cfg = resolve_configuration(configuration)
    half = task.compiled_block_half(model)
    inst = task.instance(0, half, configuration=configuration)
    randomizer = task.Randomizer()
    randomizer.apply_scene(model, data, inst)
    states = {
        j: task.pose(*s[:2], task.z_on_table(half[2]), yaw=s[2])
        for j, s in zip(task.MOVABLE_JOINTS, cfg["supplies"], strict=True)
    }
    randomizer._apply_states(model, data, states)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    roots = {protocol._joint_root(model, joint)[0] for joint in task.MOVABLE_JOINTS}
    geom_roots = model.body_rootid[model.geom_bodyid]
    collision_geoms = protocol._collision_geoms(model)
    obstacles = [
        protocol._geom_footprint(model, data, int(g)) for g in collision_geoms if int(geom_roots[g]) not in roots
    ]
    regions = randomizer.destination_regions(inst)
    placed = []
    xmin, xmax, ymin, ymax = randomizer.SUPPLY_BOUNDS
    for joint in task.MOVABLE_JOINTS:
        root, _ = protocol._joint_root(model, joint)
        footprints = [
            protocol._geom_footprint(model, data, int(g)) for g in collision_geoms if int(geom_roots[g]) == root
        ]
        for fp in footprints:
            xy = fp.vertices
            if np.any(xy[:, 0] < xmin) or np.any(xy[:, 0] > xmax) or np.any(xy[:, 1] < ymin) or np.any(xy[:, 1] > ymax):
                raise ValueError(f"{joint}: whole rotated footprint must remain in {randomizer.SUPPLY_BOUNDS}")
            if any(
                protocol.polygons_overlap(xy, r.vertices(), clearance_m=randomizer.scatter_clearance_m) for r in regions
            ):
                raise ValueError(f"{joint}: supply overlaps the reserved grid region or its 8 mm clearance")
            if any(
                protocol._footprints_collide(fp, other, randomizer.scatter_clearance_m)
                for other in (*obstacles, *placed)
            ):
                raise ValueError(f"{joint}: supply collides with a fixture or another supply within 8 mm clearance")
        placed.extend(footprints)
    randomizer._ensure_certified(model, inst)
    metadata = inst.to_metadata()
    metadata["explicit_configuration"] = deepcopy(configuration)
    return randomizer.finalize_state(model, RandomizationState(seed=0, object_states=states, metadata=metadata))
