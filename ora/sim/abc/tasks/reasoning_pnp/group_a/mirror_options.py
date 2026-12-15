"""Explicit mirror configurations using native scenes, reset geometry and rewards."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp import protocol
from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
from ora.sim.abc.tasks.reasoning_pnp.group_a.randomizers import MirrorRandomizer
from ora.sim.abc.tasks.reasoning_pnp.group_a.scene_builder import build_scene_xml


def option_catalog() -> dict[str, Any]:
    """Return every finite choice and the exact continuous supply envelope."""
    return {
        "rules": [
            {
                "name": rule.name,
                "text": rule.text,
                "sources": rule.sources,
                "shifts_by_size": {
                    str(size): layout._grid_shift_options(rule, size / 2000) for size in layout.GRID_EXPLICIT_SIDES_MM
                },
            }
            for rule in layout.GRID_TASKS["mirror"].rules
        ],
        "cube_side_mm": layout.GRID_EXPLICIT_SIDES_MM,
        "colors": layout.GRID_OBJECT_COLORS,
        "supply_bounds_m": layout.GRID_SUPPLY_BOUNDS,
        "supply_yaw_radians": MirrorRandomizer.scatter_yaw_range,
        "minimum_span_m": MirrorRandomizer.scatter_min_span,
        "clearance_m": MirrorRandomizer.scatter_clearance_m,
        "profile": "reasoning_pnp_placement_v2",
    }


def resolve_options(options: dict[str, Any]) -> tuple[layout.Instance, list[dict[str, list[float]]]]:
    """Validate explicit choices without clamping, seed searching or resampling."""
    keys = {"rule", "cube_side_mm", "clue_indices", "colors", "board_offset", "supply"}
    if set(options) != keys:
        raise ValueError(f"Configuration must contain exactly {sorted(keys)}")
    rules = {rule.name: rule for rule in layout.GRID_TASKS["mirror"].rules}
    if options["rule"] not in rules:
        raise ValueError("Unknown mirror rule")
    rule = rules[options["rule"]]
    size = options["cube_side_mm"]
    if size not in layout.GRID_EXPLICIT_SIDES_MM:
        raise ValueError(f"Cube side must be one of {layout.GRID_EXPLICIT_SIDES_MM} mm")
    indices = options["clue_indices"]
    if len(indices) != 3 or any(type(i) is not int or i not in range(6) for i in indices) or len(set(indices)) != 3:
        raise ValueError("Choose three distinct clue cell indices from 0 through 5")
    colors = options["colors"]
    if len(colors) != 3 or len(set(colors)) != 3 or any(c not in layout.GRID_OBJECT_COLORS for c in colors):
        raise ValueError("Choose three distinct colors from the native palette")
    shift = tuple(options["board_offset"])
    if shift not in layout._grid_shift_options(rule, size / 2000):
        raise ValueError("Board shift must be a listed 5 mm grid option for the selected rule and cube size")
    supply = np.asarray(options["supply"], dtype=float)
    if supply.shape != (3, 3) or not np.isfinite(supply).all():
        raise ValueError("Supply must be three finite [x metres, y metres, yaw radians] triples")
    if np.any(np.abs(supply[:, 2]) > np.pi):
        raise ValueError("Supply yaw must be in [-pi, pi] radians")
    inst = layout._grid_instance_from_parts(
        layout.GRID_TASKS["mirror"],
        0,
        (size / 2000,) * 3,
        rule,
        tuple(rule.sources[i] for i in indices),
        shift,
        list(colors),
    )
    poses = [layout._pose(x, y, layout.z_on_table(size / 2000), yaw=yaw) for x, y, yaw in supply]
    return inst, poses


def scene_xml(options: dict[str, Any]) -> str:
    """Compile the exact selected native cube size, independent of episode seeds."""
    inst, _ = resolve_options(options)
    scene = layout.grid_scene("mirror")
    half = tuple(inst.goal["cube_half"])
    return build_scene_xml(replace(scene, boxes=tuple(replace(box, half=half) for box in scene.boxes)))


def reset_explicit(model: mujoco.MjModel, data: mujoco.MjData, options: dict[str, Any]) -> RandomizationState:
    """Validate and certify a candidate before changing the caller's scene or reset state."""
    candidate_model = copy.copy(model)
    candidate_data = mujoco.MjData(candidate_model)
    state = _stage_explicit(candidate_model, candidate_data, options)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    MirrorRandomizer().apply(model, data, state)
    return state


def _stage_explicit(model: mujoco.MjModel, data: mujoco.MjData, options: dict[str, Any]) -> RandomizationState:
    """Build an exact native reset on the isolated candidate model and data."""
    inst, poses = resolve_options(options)
    half = np.asarray(inst.goal["cube_half"])
    for body in layout.GRID_CLUE_BODIES + layout.GRID_ANSWER_BODIES:
        if not np.allclose(model.geom_size[model.geom(f"{body}_col").id], half, rtol=0, atol=1e-9):
            raise ValueError("Compile the selected cube size before resetting this configuration")
    randomizer = MirrorRandomizer()
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    randomizer.apply_scene(model, data, inst)
    states = dict(zip(layout.GRID_ANSWER_JOINTS, poses, strict=True))
    for joint, pose in states.items():
        adr = int(model.joint(joint).qposadr[0])
        data.qpos[adr : adr + 7] = [*pose["pos"], *pose["quat"]]
    mujoco.mj_forward(model, data)
    roots = {protocol._joint_root(model, joint)[0] for joint in states}
    collision_geoms = protocol._collision_geoms(model)
    geom_roots = model.body_rootid[model.geom_bodyid]
    obstacles = [
        protocol._geom_footprint(model, data, int(g)) for g in collision_geoms if int(geom_roots[g]) not in roots
    ]
    regions = [r.vertices() for r in randomizer.destination_regions(inst)]
    xmin, xmax, ymin, ymax = layout.GRID_SUPPLY_BOUNDS
    placed = []
    for index, joint in enumerate(states):
        root, _ = protocol._joint_root(model, joint)
        for geom in collision_geoms[geom_roots[collision_geoms] == root]:
            footprint = protocol._geom_footprint(model, data, int(geom))
            vertices = footprint.vertices
            if not np.all(
                (vertices[:, 0] >= xmin - 1e-12)
                & (vertices[:, 0] <= xmax + 1e-12)
                & (vertices[:, 1] >= ymin - 1e-12)
                & (vertices[:, 1] <= ymax + 1e-12)
            ):
                raise ValueError(f"Supply cube {index + 1}: rotated collision footprint leaves supply bounds")
            if any(
                protocol.polygons_overlap(vertices, region, clearance_m=randomizer.scatter_clearance_m)
                for region in regions
            ):
                raise ValueError(f"Supply cube {index + 1}: footprint overlaps an answer region")
            if any(
                protocol._footprints_collide(footprint, other, randomizer.scatter_clearance_m)
                for other in obstacles + placed
            ):
                raise ValueError(f"Supply cube {index + 1}: violates 5 mm clearance from another cube or fixture")
            placed.append(footprint)
    xy = np.asarray([pose["pos"][:2] for pose in poses])
    if np.any(np.ptp(xy, axis=0) < np.asarray(randomizer.scatter_min_span) - 1e-12):
        raise ValueError("Supply centers must span at least 0.10 m on both X and Y")
    randomizer._ensure_certified(model, inst)
    metadata = inst.to_metadata()
    metadata["explicit_options"] = {
        "rule": inst.goal["rule"],
        "cube_side_mm": inst.goal["cube_side_mm"],
        "clue_indices": list(options["clue_indices"]),
        "colors": inst.goal["colors"],
        "board_offset": inst.goal["board_offset"],
        "supply": np.asarray(options["supply"], dtype=float).tolist(),
    }
    return randomizer.finalize_state(model, RandomizationState(seed=0, object_states=states, metadata=metadata))
