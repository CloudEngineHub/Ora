"""Deterministic, validated explicit configurations for Replan Around Fixed Supports."""

from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_f import task_080_replan_supports as task
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    object_footprints,
    polygons_overlap,
)

_KEYS = {
    "pier_span_m",
    "pier_height_m",
    "cap_lengths_m",
    "gap_order",
    "gap_widths_m",
    "row_center_m",
    "row_yaw_rad",
    "support_color",
    "cap_colors",
    "supply",
}


def configuration_options() -> dict:
    """Return complete finite options and continuous bounds, in SI units."""
    return {
        "pier_span_m": list(task.PIER_SPANS),
        "pier_height_m": list(task.PIER_HEIGHTS),
        "cap_lengths_m": [list(v) for v in task.CAP_LENGTH_SETS],
        "gap_order": [list(v) for v in permutations(range(3))],
        "support_color": list(task._SUPPORT_PALETTE),
        "cap_colors": list(task.castle.PIECE_PALETTE),
        "row_center_m": [[0.535, 0.575], [-0.06, 0.06]],
        "row_yaw_rad": [np.pi / 2 - task._ROW_YAW_MAX, np.pi / 2 + task._ROW_YAW_MAX],
        "supply_bounds_m": list(task.Randomizer.SUPPLY_BOUNDS),
        "supply_yaw_rad": [-np.pi, np.pi],
        "clearance_m": task.Randomizer.scatter_clearance_m,
        "min_supply_span_m": list(task.Randomizer.scatter_min_span),
        "constraints": (
            "Gap widths are chosen from geometry-dependent 5 mm bands; one width per band. "
            "Cap colors are distinct and differ from the support color. Row yaw and center must fit "
            "the rotated footprint in the native row envelope and its pose-sampler domain. "
            "Whole supply footprints must fit the supply bounds, avoid the destination, each other "
            "and native fixtures by 8 mm, and span at least 100 mm in both X and Y."
        ),
    }


def _vector(value, size: int, label: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {size} finite numbers")
    return result


def configuration_geometry(config: dict) -> dict:
    """Validate and resolve one of the native compiled geometry combinations."""
    span, height = config["pier_span_m"], config["pier_height_m"]
    lengths = tuple(config["cap_lengths_m"])
    if span not in task.PIER_SPANS or height not in task.PIER_HEIGHTS or lengths not in task.CAP_LENGTH_SETS:
        raise ValueError("pier span/height and cap length set must use the declared native options")
    return {
        "pier_half": (span / 2, span / 2, height / 2),
        "cap_halves": tuple((length / 2, task._CAP_WIDTH / 2, task._CAP_THICKNESS / 2) for length in lengths),
    }


def resolve_configuration(config: dict) -> tuple[dict, dict]:
    """Validate exact selected values without clamping, seed lookup or resampling."""
    if not isinstance(config, dict) or set(config) != _KEYS:
        raise ValueError(f"configuration must contain exactly {sorted(_KEYS)}")
    resolved = deepcopy(config)
    geometry = configuration_geometry(resolved)
    order = resolved["gap_order"]
    if order not in [list(v) for v in permutations(range(3))]:
        raise ValueError("gap_order must be a permutation of [0, 1, 2]")
    widths = _vector(resolved["gap_widths_m"], 3, "gap_widths_m")
    for band, (width, choices) in enumerate(zip(widths, task.gap_bands(geometry), strict=True)):
        if float(width) not in choices:
            raise ValueError(f"gap band {band} must use one of {choices} metres")
    colors = resolved["cap_colors"]
    if resolved["support_color"] not in task._SUPPORT_PALETTE:
        raise ValueError(f"support_color must be one of {task._SUPPORT_PALETTE}")
    if len(colors) != 3 or len(set(colors)) != 3 or any(c not in task.castle.PIECE_PALETTE for c in colors):
        raise ValueError("three distinct native cap colors are required")
    if resolved["support_color"] in colors:
        raise ValueError("cap colors must differ from the support color")
    center = _vector(resolved["row_center_m"], 2, "row_center_m")
    yaw = float(resolved["row_yaw_rad"])
    if not np.isfinite(yaw):
        raise ValueError("row_yaw_rad must be finite")
    half = (
        (3 * geometry["pier_half"][0] * 2 + sum(widths)) / 2 + geometry["pier_half"][0] + task._REGION_MARGIN[0],
        geometry["pier_half"][1] + task._REGION_MARGIN[1],
    )
    xmin, xmax, ymin, ymax = task.castle._ROW_BOUNDS
    room = np.array([(xmax - xmin) / 2, (ymax - ymin) / 2])
    turns = [
        v
        for v in np.linspace(0, task._ROW_YAW_MAX, 61)
        if np.all(np.asarray(task.castle._row_extents(half, v)) <= room)
    ]
    delta = yaw - np.pi / 2
    if not turns or abs(delta) > turns[-1] + 1e-12:
        raise ValueError(f"row yaw exceeds this geometry's allowed offset ±{turns[-1] if turns else 0} rad from pi/2")
    slack = np.minimum(room - task.castle._row_extents(half, delta), task.castle._ROW_CENTER_OFFSET)
    midpoint = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
    if np.any(abs(center - midpoint) > slack + 1e-12):
        raise ValueError(f"row center must be within {slack.tolist()} metres of {midpoint.tolist()} for this yaw")
    if not isinstance(resolved["supply"], list) or len(resolved["supply"]) != 3:
        raise ValueError("supply must contain one [x, y, yaw] pose per cap, shortest first")
    for i, value in enumerate(resolved["supply"]):
        pose = _vector(value, 3, f"supply[{i}]")
        if not -np.pi <= pose[2] <= np.pi:
            raise ValueError(f"supply[{i}] yaw must be in [-pi, pi]")
    return resolved, geometry


def scene_xml(config: dict) -> str:
    """Build the native scene for an explicit validated geometry and layout."""
    _, geometry = resolve_configuration(config)
    return task.build_scene_xml(task._scene(geometry))


def configuration_from_state(state: RandomizationState) -> dict:
    """Export all selected values from a native randomized or explicit episode."""
    if "explicit_configuration" in state.metadata:
        return deepcopy(state.metadata["explicit_configuration"])
    goal = state.metadata["goal"]
    widths = goal["gap_widths_m"]
    order = np.argsort(np.argsort(widths)).tolist()
    supply = []
    for joint in task.CAP_JOINTS:
        p = state.object_states[joint]
        q = p["quat"]
        supply.append([*p["pos"][:2], float(2 * np.arctan2(q[3], q[0]))])
    return {
        "pier_span_m": goal["pier_size_mm"][0] / 1000,
        "pier_height_m": goal["pier_size_mm"][2] / 1000,
        "cap_lengths_m": [v / 1000 for v in goal["cap_lengths_mm"]],
        "gap_order": order,
        "gap_widths_m": sorted(widths),
        "row_center_m": goal["region_center"],
        "row_yaw_rad": goal["row_yaw"],
        "support_color": goal["support_color"],
        "cap_colors": goal["cap_colors"],
        "supply": supply,
    }


def apply_configuration(randomizer, model, data, config: dict, *, seed: int | None = None) -> RandomizationState:
    """Apply a complete explicit native reset and reject infeasible supply geometry."""
    resolved, geometry = resolve_configuration(config)
    for body in task._PIER_BODIES:
        if not np.allclose(task.castle.compiled_half(model, body), geometry["pier_half"], atol=1e-12, rtol=0):
            raise ValueError("compiled pier size differs from configuration; compile scene_xml(configuration) first")
    for body, half in zip(task._CAP_BODIES, geometry["cap_halves"], strict=True):
        if not np.allclose(task.castle.compiled_half(model, body), half, atol=1e-12, rtol=0):
            raise ValueError("compiled cap sizes differ from configuration; compile scene_xml(configuration) first")
    inst = task.instance(0 if seed is None else int(seed), geometry, options=resolved)
    randomizer.apply_scene(model, data, inst)
    states = {}
    for joint, (x, y, yaw) in zip(task.CAP_JOINTS, resolved["supply"], strict=True):
        p = task.pose(x, y, task.TABLE_TOP_Z + task._CAP_THICKNESS / 2, yaw=yaw)
        data.joint(joint).qpos[:] = [*p["pos"], *p["quat"]]
        data.joint(joint).qvel[:] = 0
        states[joint] = p
    mujoco.mj_forward(model, data)
    footprints = object_footprints(model, data, task.CAP_JOINTS)
    roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(j).id]]) for j in task.CAP_JOINTS}
    obstacles = [
        _geom_footprint(model, data, int(g))
        for g in _collision_geoms(model)
        if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
    ]
    xmin, xmax, ymin, ymax = randomizer.SUPPLY_BOUNDS
    region = randomizer.destination_regions(inst)[0].vertices()
    placed = []
    for joint in task.CAP_JOINTS:
        for fp in footprints[joint]:
            xy = fp.vertices
            if not np.all((xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)):
                raise ValueError(f"{joint}: whole supply footprint must fit {randomizer.SUPPLY_BOUNDS}")
            if polygons_overlap(xy, region, clearance_m=randomizer.scatter_clearance_m):
                raise ValueError(f"{joint}: supply footprint overlaps the destination or its 8 mm clearance")
            if any(_footprints_collide(fp, other, randomizer.scatter_clearance_m) for other in (*obstacles, *placed)):
                raise ValueError(f"{joint}: supply footprint collides with a cap or native fixture within 8 mm")
        placed.extend(footprints[joint])
    if np.any(np.ptp(np.asarray(resolved["supply"])[:, :2], axis=0) < randomizer.scatter_min_span):
        raise ValueError("supply centers must span at least 0.10 m in both X and Y")
    randomizer._ensure_certified(model, inst)
    metadata = inst.to_metadata()
    metadata["explicit_configuration"] = resolved
    return randomizer.finalize_state(model, RandomizationState(seed=inst.seed, object_states=states, metadata=metadata))
