"""Explicit Copy Offset configurations using native geometry and reset records."""

from copy import deepcopy
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp import protocol
from ora.sim.abc.tasks.reasoning_pnp.group_a import layout

_FIELDS = {"rule", "clue_cells", "board_offset", "colors", "cube_side_mm", "supply"}


def option_catalog() -> dict[str, Any]:
    """Describe all finite choices and the continuous native supply bounds."""
    return {
        "rules": [
            {"name": rule.name, "text": rule.text, "sources": list(rule.sources), "cells": list(rule.cells)}
            for rule in layout.GRID_TASKS["offset"].rules
        ],
        "cube_side_mm": list(layout.GRID_EXPLICIT_SIDES_MM),
        "colors": list(layout.GRID_OBJECT_COLORS),
        "board_shifts": {
            str(size): layout._grid_shift_options(layout.GRID_TASKS["offset"].rules[0], size / 2000)
            for size in layout.GRID_EXPLICIT_SIDES_MM
        },
        "supply_bounds_m": list(layout.GRID_SUPPLY_BOUNDS),
        "supply_yaw_rad": [-float(np.pi), float(np.pi)],
        "supply_clearance_m": 0.005,
        "supply_min_span_m": [0.10, 0.10],
    }


def validate_selection(selection: dict[str, Any]) -> dict[str, Any]:
    """Validate exact choices without sampling, substituting or rounding them."""
    if not isinstance(selection, dict) or set(selection) != _FIELDS:
        raise ValueError(f"explicit selection must contain exactly {sorted(_FIELDS)}")
    result = deepcopy(selection)
    rules = {rule.name: rule for rule in layout.GRID_TASKS["offset"].rules}
    if result["rule"] not in rules:
        raise ValueError("rule must be one of the twelve native displacements")
    rule = rules[result["rule"]]
    side = result["cube_side_mm"]
    if isinstance(side, bool) or side not in layout.GRID_EXPLICIT_SIDES_MM:
        raise ValueError(f"cube_side_mm must be one of {layout.GRID_EXPLICIT_SIDES_MM}")
    colors = result["colors"]
    if not isinstance(colors, list) or len(colors) != 3 or any(c not in layout.GRID_OBJECT_COLORS for c in colors):
        raise ValueError("colors must contain three native colour names")
    if len(set(colors)) != 3:
        raise ValueError("the three clue/answer colours must be distinct")
    cells = np.asarray(result["clue_cells"], dtype=float)
    if cells.shape != (3, 2) or not np.isfinite(cells).all():
        raise ValueError("clue_cells must contain three finite XY cells")
    pattern = list(map(tuple, cells))
    if len(set(pattern)) != 3 or any(cell not in rule.sources for cell in pattern):
        raise ValueError("choose three distinct source cells whose translated answers remain on the board")
    if set(pattern) & {rule.transform(*cell) for cell in pattern}:
        raise ValueError("translated answers must not occupy any fixed clue cell")
    shift = np.asarray(result["board_offset"], dtype=float)
    if shift.shape != (2,) or not np.isfinite(shift).all():
        raise ValueError("board_offset must be a finite XY pair")
    if tuple(shift) not in layout._grid_shift_options(rule, side / 2000):
        raise ValueError("board_offset must be a valid native 5 mm grid shift for the selected cube size")
    supply = np.asarray(result["supply"], dtype=float)
    if supply.shape != (3, 3) or not np.isfinite(supply).all():
        raise ValueError("supply must contain exact finite [x_m, y_m, yaw_rad] values for each of three answers")
    xmin, xmax, ymin, ymax = layout.GRID_SUPPLY_BOUNDS
    if np.any((supply[:, 0] < xmin) | (supply[:, 0] > xmax) | (supply[:, 1] < ymin) | (supply[:, 1] > ymax)):
        raise ValueError("supply centres must lie within the native supply bounds")
    if np.any(np.abs(supply[:, 2]) > np.pi):
        raise ValueError("supply yaw must lie in [-pi, pi] radians")
    if np.any(np.ptp(supply[:, :2], axis=0) < 0.10):
        raise ValueError("supply centres must span at least 0.10 m on both X and Y")
    return result


def apply_selection(
    randomizer: Any, model: mujoco.MjModel, data: mujoco.MjData, selection: dict, *, seed: int = 0
) -> RandomizationState:
    """Apply exact choices with native collision, support and reference validation.

    Validation happens on scratch model/data so rejected choices leave the caller's
    scene and reset state intact. The commit restores only scene values; the
    calling environment owns physics-profile selection and episode initialization.
    """
    import copy

    resolved = validate_selection(selection)
    half = tuple(model.geom_size[model.geom(f"{layout.GRID_ANSWER_BODIES[0]}_col").id])
    inst = layout.grid_instance("offset", seed, half, selection=resolved)
    for body in layout.GRID_CLUE_BODIES + layout.GRID_ANSWER_BODIES:
        if not np.allclose(model.geom_size[model.geom(f"{body}_col").id], half, rtol=0, atol=1e-12):
            raise ValueError("all compiled clue and answer cubes must match the selected size")
    scratch_model = copy.copy(model)
    scratch = mujoco.MjData(scratch_model)
    scratch.qpos[:] = data.qpos
    randomizer.apply_scene(scratch_model, scratch, inst)
    states = {}
    for joint, (x, y, yaw) in zip(layout.GRID_ANSWER_JOINTS, resolved["supply"], strict=True):
        pose = layout._pose(x, y, layout.z_on_table(half[2]), yaw=yaw)
        adr = int(scratch_model.joint(joint).qposadr[0])
        scratch.qpos[adr : adr + 7] = [*pose["pos"], *pose["quat"]]
        states[joint] = pose
    mujoco.mj_forward(scratch_model, scratch)
    joints = layout.GRID_ANSWER_JOINTS
    footprints = protocol.object_footprints(scratch_model, scratch, joints)
    roots = {protocol._joint_root(scratch_model, joint)[0] for joint in joints}
    geom_roots = scratch_model.body_rootid[scratch_model.geom_bodyid]
    obstacles = [
        protocol._geom_footprint(scratch_model, scratch, int(g))
        for g in protocol._collision_geoms(scratch_model)
        if int(geom_roots[g]) not in roots
    ]
    regions = randomizer.destination_regions(inst)
    xmin, xmax, ymin, ymax = layout.GRID_SUPPLY_BOUNDS
    placed = []
    for joint in joints:
        for fp in footprints[joint]:
            vertices = fp.vertices
            if np.any(
                (vertices[:, 0] < xmin) | (vertices[:, 0] > xmax) | (vertices[:, 1] < ymin) | (vertices[:, 1] > ymax)
            ):
                raise ValueError(f"{joint}: rotated footprint leaves the supply bounds")
            if any(protocol.polygons_overlap(vertices, r.vertices(), clearance_m=0.005) for r in regions):
                raise ValueError(f"{joint}: supply overlaps a reserved answer target")
            if any(protocol._footprints_collide(fp, other, 0.005) for other in [*obstacles, *placed]):
                raise ValueError(f"{joint}: supply lacks 5 mm clearance from another object or fixture")
        placed.extend(footprints[joint])
    randomizer._ensure_certified(scratch_model, inst)
    metadata = inst.to_metadata()
    metadata["resolved_options"] = resolved
    metadata["sampling"] = {
        "mode": "explicit",
        "joints": list(joints),
        "bounds": list(layout.GRID_SUPPLY_BOUNDS),
        "clearance_m": 0.005,
        "min_span_xy": [0.10, 0.10],
        "empty_regions": [{"center_xy": list(r.center_xy), "half_xy": list(r.half_xy), "yaw": r.yaw} for r in regions],
    }
    state = randomizer.finalize_state(
        scratch_model, RandomizationState(seed=seed, object_states=states, metadata=metadata)
    )
    randomizer._validate_scene(model, state)
    return randomizer._restore_scene(model, data, state)
