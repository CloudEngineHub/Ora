"""Deterministic explicit Castle Path combinations and native reset validation."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import mujoco
import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_f import castle_route as route

CHOICES = {
    "tower_span_mm": [round(v * 1000, 4) for v in route.TOWER_SPANS],
    "tower_height_mm": [round(v * 1000, 4) for v in route.TOWER_HEIGHTS],
    "beam_length_mm": [round(v * 1000, 4) for v in route.BEAM_LENGTHS],
    "beam_width_mm": [round(v * 1000, 4) for v in route.BEAM_WIDTHS],
    "plate_length_mm": [round(v * 1000, 4) for v in route.PLATE_LENGTHS],
    "gap_mm": [round(v * 1000) for v in route.CLEAR_GAPS],
    "beam_color": list(route.PIECE_PALETTE),
    "plate_color": list(route.PIECE_PALETTE),
}
DEFAULT = {
    "tower_span_mm": 60,
    "tower_height_mm": 40,
    "beam_length_mm": 140,
    "beam_width_mm": 50,
    "plate_length_mm": 60,
    "gap_mm": 50,
    "beam_color": "green",
    "plate_color": "blue",
    "row_x_m": 0.555,
    "row_y_m": 0.0,
    "row_turn_deg": 0.0,
    "supply": [
        {"x_m": 0.49, "y_m": -0.235, "yaw_deg": 90.0},
        {"x_m": 0.60, "y_m": 0.235, "yaw_deg": 90.0},
        {"x_m": 0.61, "y_m": -0.215, "yaw_deg": 0.0},
    ],
}


def row_limits(geometry: dict, gap: float, turn: float) -> dict:
    """Return the sampler's exact conditional bounds without clipping selections."""
    half = route.route_region_half(geometry, gap)
    room = np.asarray([0.09, 0.30])
    turns = [
        d
        for d in np.linspace(0, route._ROW_YAW_MAX, 61)
        if np.all(np.asarray(route._row_extents(half, d)) <= room + 1e-12)
    ]
    maximum = float(np.rad2deg(turns[-1])) if turns else 0.0
    slack = room - np.asarray(route._row_extents(half, np.deg2rad(turn)))
    offset = np.minimum(slack, route._ROW_CENTER_OFFSET)
    return {
        "turn_deg": [-maximum, maximum],
        "x_m": [0.555 - float(offset[0]), 0.555 + float(offset[0])],
        "y_m": [-float(offset[1]), float(offset[1])],
    }


def resolve(configuration: dict) -> tuple[dict, dict]:
    """Validate a complete configuration; never sample, clamp, or substitute values."""
    if not isinstance(configuration, dict) or set(configuration) != set(DEFAULT):
        raise ValueError(f"configuration must contain exactly {list(DEFAULT)}")
    config = deepcopy(configuration)
    for key, choices in CHOICES.items():
        if config[key] not in choices or isinstance(config[key], bool):
            raise ValueError(f"{key} must be one of {choices}")
    if config["beam_color"] == config["plate_color"]:
        raise ValueError("beam and plate colors must differ, as in the native sampler")
    geometry = {
        "tower_half": (config["tower_span_mm"] / 2000,) * 2 + (config["tower_height_mm"] / 2000,),
        "beam_half": (config["beam_length_mm"] / 2000, config["beam_width_mm"] / 2000, 0.0075),
        "plate_half": (config["plate_length_mm"] / 2000, 0.025, 0.0075),
    }
    gaps = route.valid_gaps(geometry)
    # Dimension membership was checked above; feasibility uses the same gap
    # predicate as the compiled pool without scanning its full Cartesian product.
    if len(gaps) < 2 or config["gap_mm"] / 1000 not in gaps:
        raise ValueError(f"geometry supports clear gaps {[round(g * 1000) for g in gaps]} mm")
    for key in ("row_x_m", "row_y_m", "row_turn_deg"):
        if not isinstance(config[key], (int, float)) or not np.isfinite(config[key]):
            raise ValueError(f"{key} must be finite")
    limits = row_limits(geometry, config["gap_mm"] / 1000, config["row_turn_deg"])
    for key, bound in (("row_turn_deg", "turn_deg"), ("row_x_m", "x_m"), ("row_y_m", "y_m")):
        lo, hi = limits[bound]
        if not lo - 1e-12 <= config[key] <= hi + 1e-12:
            raise ValueError(f"{key} must lie within [{lo}, {hi}] for this geometry, gap and turn")
    if not isinstance(config["supply"], list) or len(config["supply"]) != 3:
        raise ValueError("supply must contain one explicit pose for each of the two beams and plate")
    for index, item in enumerate(config["supply"]):
        if not isinstance(item, dict) or set(item) != {"x_m", "y_m", "yaw_deg"}:
            raise ValueError(f"supply {index} requires x_m, y_m and yaw_deg")
        for key, (lo, hi) in {"x_m": (0.46, 0.65), "y_m": (-0.32, 0.32), "yaw_deg": (-180, 180)}.items():
            value = item[key]
            if not isinstance(value, (int, float)) or not np.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"supply {index} {key} must lie within [{lo}, {hi}]")
    return config, geometry


def apply_configuration(model: Any, data: Any, configuration: dict):
    """Apply explicit native geometry, prompt and supply poses, rejecting invalid layouts."""
    from abc_sim.randomization import RandomizationState

    from ora.sim.abc.tasks.reasoning_pnp import protocol
    from ora.sim.abc.tasks.reasoning_pnp.group_f import task_077_castle_path as task

    config, geometry = resolve(configuration)
    for body, half in zip(
        (*task._TOWER_BODIES, *task._PIECE_BODIES),
        (
            geometry["tower_half"],
            geometry["tower_half"],
            geometry["beam_half"],
            geometry["beam_half"],
            geometry["plate_half"],
        ),
        strict=True,
    ):
        if not np.allclose(route.compiled_half(model, body), half, atol=1e-10, rtol=0):
            raise ValueError(f"{body}: selected geometry does not match compiled scene")
    inst = task.instance(0, configuration=config)
    randomizer = task.Randomizer()
    randomizer.apply_scene(model, data, inst)
    states = {}
    for joint, item, half in zip(task.PIECE_JOINTS, config["supply"], inst.goal["piece_halves"], strict=True):
        state = task.pose(item["x_m"], item["y_m"], task.TABLE_TOP_Z + half[2], yaw=np.deg2rad(item["yaw_deg"]))
        adr = int(model.joint(joint).qposadr[0])
        data.qpos[adr : adr + 7] = [*state["pos"], *state["quat"]]
        states[joint] = state
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    roots = {protocol._joint_root(model, joint)[0] for joint in task.PIECE_JOINTS}
    geoms = protocol._collision_geoms(model)
    geom_roots = model.body_rootid[model.geom_bodyid]
    obstacles = [protocol._geom_footprint(model, data, int(g)) for g in geoms if int(geom_roots[g]) not in roots]
    placed = []
    region = randomizer.destination_regions(inst)[0].vertices()
    xmin, xmax, ymin, ymax = randomizer.SUPPLY_BOUNDS
    for joint in task.PIECE_JOINTS:
        root = protocol._joint_root(model, joint)[0]
        footprints = [protocol._geom_footprint(model, data, int(g)) for g in geoms if int(geom_roots[g]) == root]
        for fp in footprints:
            vertices = fp.vertices
            if not np.all(
                (vertices[:, 0] >= xmin - 1e-12)
                & (vertices[:, 0] <= xmax + 1e-12)
                & (vertices[:, 1] >= ymin - 1e-12)
                & (vertices[:, 1] <= ymax + 1e-12)
            ):
                raise ValueError(f"{joint}: whole rotated footprint must fit supply bounds {randomizer.SUPPLY_BOUNDS}")
            if protocol.polygons_overlap(vertices, region, clearance_m=randomizer.scatter_clearance_m):
                raise ValueError(f"{joint}: supply footprint must clear the destination by 8 mm")
            if any(
                protocol._footprints_collide(fp, obstacle, randomizer.scatter_clearance_m)
                for obstacle in (*obstacles, *placed)
            ):
                raise ValueError(f"{joint}: supply footprint must clear other pieces and fixtures by 8 mm")
        placed.extend(footprints)
    xy = np.asarray([[item["x_m"], item["y_m"]] for item in config["supply"]])
    if np.any(np.ptp(xy, axis=0) < np.asarray(randomizer.scatter_min_span) - 1e-12):
        raise ValueError("supply centers must span at least 0.10 m on both X and Y, matching native scatter")
    randomizer._ensure_certified(model, inst)
    metadata = inst.to_metadata()
    metadata["explicit_configuration"] = config
    return randomizer.finalize_state(model, RandomizationState(seed=0, object_states=states, metadata=metadata))
