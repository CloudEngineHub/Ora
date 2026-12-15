"""Deterministic, validated native Bridge Limited scene configurations."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from copy import deepcopy
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp import protocol
from ora.sim.abc.tasks.reasoning_pnp.group_f import castle_route as route
from ora.sim.abc.tasks.reasoning_pnp.group_f import task_079_bridge_limited as task
from ora.sim.abc.tasks.reasoning_pnp.group_f.common import scene_path
from ora.sim.abc.tasks.reasoning_pnp.group_f.scene_builder import build_scene_xml

DISCRETE_OPTIONS = {
    "tower_span_mm": [round(v * 1000, 4) for v in route.TOWER_SPANS],
    "tower_height_mm": [round(v * 1000, 4) for v in route.TOWER_HEIGHTS],
    "beam_length_mm": [round(v * 1000, 4) for v in route.BEAM_LENGTHS],
    "beam_width_mm": [round(v * 1000, 4) for v in route.BEAM_WIDTHS],
    "plate_length_mm": [round(v * 1000, 4) for v in route.PLATE_LENGTHS],
    "distractor_shape": list(task.DISTRACTOR_SHAPES),
    "gap_mm": [round(v * 1000, 4) for v in route.CLEAR_GAPS],
    **{key: list(route.PIECE_PALETTE) for key in ("beam_color", "plate_color", "d0_color", "d1_color")},
}
SUPPLY_KEYS = ("r0", "r1", "r2", "d0", "d1")


def validate_configuration(config: dict[str, Any]) -> dict[str, Any]:
    """Validate exact geometry, color and row selections without clamping or sampling."""
    expected = set(DISCRETE_OPTIONS) | {"center_x_m", "center_y_m", "yaw_rad", "supply"}
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError(f"Configuration fields must be exactly {sorted(expected)}")
    for key, options in DISCRETE_OPTIONS.items():
        if config[key] not in options:
            raise ValueError(f"{key} must be one of {options}")
    geometry = {
        "tower_half": (config["tower_span_mm"] / 2000,) * 2 + (config["tower_height_mm"] / 2000,),
        "beam_half": (config["beam_length_mm"] / 2000, config["beam_width_mm"] / 2000, 0.0075),
        "plate_half": (config["plate_length_mm"] / 2000, 0.025, 0.0075),
    }
    if len(route.valid_gaps(geometry)) < 2:
        raise ValueError("Tower and beam dimensions must admit at least two native valid gaps")
    if config["gap_mm"] / 1000 not in route.valid_gaps(geometry):
        raise ValueError(
            f"These dimensions allow clear gaps {[round(v * 1000) for v in route.valid_gaps(geometry)]} mm"
        )
    colors = [config[key] for key in ("beam_color", "plate_color", "d0_color", "d1_color")]
    if len(set(colors)) != 4:
        raise ValueError("Beam, plate and both distractor colors must all be distinct")
    geometry["distractor_shape"] = config["distractor_shape"]
    half = task.zone_half(geometry)
    room = np.asarray([0.09, 0.30])
    turns = [d for d in np.linspace(0, 0.6, 61) if np.all(np.asarray(route._row_extents(half, d)) <= room)]
    delta = float(config["yaw_rad"]) - np.pi / 2
    center = np.asarray([config["center_x_m"], config["center_y_m"]], dtype=float)
    if not np.isfinite([*center, delta]).all() or not turns or abs(delta) > turns[-1] + 1e-12:
        raise ValueError(f"Row yaw must be within pi/2 ± {turns[-1] if turns else 0} radians for these dimensions")
    limit = np.minimum(room - route._row_extents(half, delta), route._ROW_CENTER_OFFSET)
    if np.any(np.abs(center - [0.555, 0]) > limit + 1e-12):
        raise ValueError(f"At this yaw, row center limits are [0.555, 0] ± {limit.tolist()} metres")
    if set(config["supply"]) != set(SUPPLY_KEYS):
        raise ValueError(f"Supply must explicitly specify all five pieces: {SUPPLY_KEYS}")
    xmin, xmax, ymin, ymax = task.Randomizer.SUPPLY_BOUNDS
    for key, values in config["supply"].items():
        if set(values) != {"x_m", "y_m", "yaw_rad"}:
            raise ValueError(f"{key} requires x_m, y_m, yaw_rad")
        x, y, yaw = (float(values[k]) for k in ("x_m", "y_m", "yaw_rad"))
        if not np.isfinite([x, y, yaw]).all() or not (
            xmin <= x <= xmax and ymin <= y <= ymax and -np.pi <= yaw <= np.pi
        ):
            raise ValueError(f"{key} supply position/yaw is outside native bounds")
    return geometry


def _place_supply(model, data, inst, config):
    joints = task.PIECE_JOINTS
    roots = {int(model.body_rootid[model.joint(j).bodyid[0]]) for j in joints}
    collision = protocol._collision_geoms(model)
    obstacles = [
        protocol._geom_footprint(model, data, int(g))
        for g in collision
        if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
    ]
    zone = protocol.Region(
        tuple(inst.goal["zone_center"]), tuple(inst.goal["zone_half"]), inst.goal["zone_yaw"]
    ).vertices()
    xmin, xmax, ymin, ymax = task.Randomizer.SUPPLY_BOUNDS
    clearance = task.Randomizer.scatter_clearance_m
    placed, states = [], {}
    for key, joint in zip(SUPPLY_KEYS, joints, strict=True):
        selection = config["supply"][key]
        adr = int(model.joint(joint).qposadr[0])
        yaw = selection["yaw_rad"]
        data.qpos[adr : adr + 2] = [selection["x_m"], selection["y_m"]]
        data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_kinematics(model, data)
        root = int(model.body_rootid[model.joint(joint).bodyid[0]])
        footprints = [
            protocol._geom_footprint(model, data, int(g))
            for g in collision
            if int(model.body_rootid[model.geom_bodyid[g]]) == root
        ]
        for fp in footprints:
            if not np.all(
                (fp.vertices[:, 0] >= xmin)
                & (fp.vertices[:, 0] <= xmax)
                & (fp.vertices[:, 1] >= ymin)
                & (fp.vertices[:, 1] <= ymax)
            ):
                raise ValueError(f"{key} whole collision footprint must fit the native supply bounds")
            if protocol.polygons_overlap(fp.vertices, zone, clearance_m=clearance):
                raise ValueError(f"{key} must stay at least 8 mm outside the build area")
            if any(protocol._footprints_collide(fp, other, clearance) for other in (*obstacles, *placed)):
                raise ValueError(f"{key} overlaps another piece or fixture within the native 8 mm clearance")
        placed.extend(footprints)
        states[joint] = {"pos": data.qpos[adr : adr + 3].tolist(), "quat": data.qpos[adr + 3 : adr + 7].tolist()}
    if np.any(np.ptp([p["pos"][:2] for p in states.values()], axis=0) < task.Randomizer.scatter_min_span):
        raise ValueError("Supply layout must span at least 100 mm on both X and Y")
    return states


def build_explicit_scene(config: dict[str, Any]) -> tuple[mujoco.MjModel, mujoco.MjData, RandomizationState]:
    """Compile and reset the exact selected native scene, returning model, data and state.

    Every supply pose is required. Invalid choices raise before any result is
    returned; no seed search, resampling, or nearest-option substitution occurs.
    """
    config = deepcopy(config)
    geometry = validate_configuration(config)
    xml = ET.fromstring(build_scene_xml(task._scene(geometry)))
    assets = scene_path(task.STEM).parents[5] / "external/abc-rigor/abc_sim/models/assets"
    xml.find("compiler").set("meshdir", str(assets))
    xml.find("compiler").set("texturedir", str(assets))
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    inst = task.instance(0, geometry, explicit=config)
    randomizer = task.Randomizer()
    randomizer.apply_scene(model, data, inst)
    mujoco.mj_forward(model, data)
    states = _place_supply(model, data, inst, config)
    randomizer.finalize_instance(inst, states)
    randomizer._ensure_certified(model, inst)
    metadata = inst.to_metadata()
    metadata["explicit_configuration"] = config
    state = randomizer.finalize_state(model, RandomizationState(seed=0, object_states=states, metadata=metadata))
    mujoco.mj_forward(model, data)
    return model, data, state
