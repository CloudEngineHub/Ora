"""Exact native geometry, assembly, colors and supply controls for Support Order."""

from __future__ import annotations

from copy import copy, deepcopy
from numbers import Real

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_f import task_081_support_order as task
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    object_footprints,
    polygons_overlap,
)

_KEYS = {
    "pedestal_height_m",
    "bridge_length_m",
    "doorway_gap_m",
    "build_center_m",
    "build_yaw_rad",
    "top_present",
    "piece_colors",
    "supply",
}
_ROLES = ("pedestal", "bridge", "top")


def configuration_options() -> dict:
    """Describe complete native choices and conditional continuous controls in SI units."""
    xmin, xmax, ymin, ymax = task.castle._ROW_BOUNDS
    midpoint = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
    return {
        "pedestal_height_m": list(task.PEDESTAL_HEIGHTS),
        "bridge_length_m": list(task.BRIDGE_LENGTHS),
        "doorway_gap_m": list(task._DOORWAY_GAPS),
        "top_present": [False, True],
        "piece_colors": {role: list(task._PIECE_PALETTE) for role in _ROLES},
        "build_center_m": [
            [float(center - radius), float(center + radius)]
            for center, radius in zip(midpoint, task.castle._ROW_CENTER_OFFSET, strict=True)
        ],
        "build_yaw_rad": [float(np.pi / 2 - task._ROW_YAW_MAX), float(np.pi / 2 + task._ROW_YAW_MAX)],
        "supply_order": list(task.Randomizer.LOOSE_JOINTS),
        "supply_bounds_m": list(task.Randomizer.SUPPLY_BOUNDS),
        "supply_yaw_rad": [-float(np.pi), float(np.pi)],
        "supply_clearance_m": task.Randomizer.scatter_clearance_m,
        "supply_min_span_m": list(task.Randomizer.scatter_min_span),
        "constraints": (
            "Doorway gap must leave both complete pedestal tops under the compiled bridge. "
            "Build yaw and center must satisfy row_limits for that geometry. Three role colors "
            "must differ. Supply contains four [x, y, yaw] poses in the declared order: whole "
            "collision footprints must fit the bounds, clear the destination, each other and "
            "native fixtures by 8 mm, and span at least 100 mm on both X and Y."
        ),
    }


def _scalar(value, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _vector(value, size: int, label: str) -> np.ndarray:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{label} must contain {size} finite numbers")
    return np.asarray([_scalar(item, label) for item in value])


def row_limits(geometry: dict, yaw: float) -> dict:
    """Return the sampler's yaw and center bounds without altering a selected pose."""
    half = (geometry["bridge_half"][0] + 0.01, max(geometry["bridge_half"][1], task._CELL_HALF[1]) + 0.02)
    xmin, xmax, ymin, ymax = task.castle._ROW_BOUNDS
    room = np.array([(xmax - xmin) / 2, (ymax - ymin) / 2])
    midpoint = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
    turns = [
        delta
        for delta in np.linspace(0.0, task._ROW_YAW_MAX, 61)
        if np.all(np.asarray(task.castle._row_extents(half, delta)) <= room)
    ]
    if not turns:
        raise ValueError("compiled SupportOrder geometry cannot fit the native build envelope")
    delta = _scalar(yaw, "build_yaw_rad") - np.pi / 2
    radius = np.minimum(room - task.castle._row_extents(half, delta), task.castle._ROW_CENTER_OFFSET)
    return {
        "build_yaw_rad": [float(np.pi / 2 - turns[-1]), float(np.pi / 2 + turns[-1])],
        "build_center_m": [
            [float(center - extent), float(center + extent)] for center, extent in zip(midpoint, radius, strict=True)
        ],
    }


def resolve_configuration(configuration: dict) -> tuple[dict, dict]:
    """Validate a complete selection and resolve its exact compiled geometry."""
    if not isinstance(configuration, dict) or set(configuration) != _KEYS:
        raise ValueError(f"configuration must contain exactly {sorted(_KEYS)}")
    config = deepcopy(configuration)
    for key, choices in (
        ("pedestal_height_m", task.PEDESTAL_HEIGHTS),
        ("bridge_length_m", task.BRIDGE_LENGTHS),
        ("doorway_gap_m", task._DOORWAY_GAPS),
    ):
        config[key] = _scalar(config[key], key)
        if config[key] not in choices:
            raise ValueError(f"{key} must be one of {choices}")
    geometry = {
        "ped_half": (*task._PED_HALF[:2], config["pedestal_height_m"] / 2),
        "bridge_half": (config["bridge_length_m"] / 2, *task._BRIDGE_HALF[1:]),
    }
    spacing = geometry["ped_half"][0] + config["doorway_gap_m"] / 2
    if spacing > geometry["bridge_half"][0] - geometry["ped_half"][0] + 1e-12:
        raise ValueError("doorway_gap_m is too large for both pedestal tops to fit beneath the selected bridge")
    if type(config["top_present"]) is not bool:
        raise ValueError("top_present must be a boolean")
    colors = config["piece_colors"]
    if not isinstance(colors, dict) or set(colors) != set(_ROLES):
        raise ValueError(f"piece_colors must contain exactly {_ROLES}")
    if any(not isinstance(color, str) or color not in task._PIECE_PALETTE for color in colors.values()):
        raise ValueError(f"piece_colors must use the native colors {task._PIECE_PALETTE}")
    if len(set(colors.values())) != len(_ROLES):
        raise ValueError("pedestal, bridge and top colors must be distinct")
    center = _vector(config["build_center_m"], 2, "build_center_m")
    yaw = _scalar(config["build_yaw_rad"], "build_yaw_rad")
    limits = row_limits(geometry, yaw)
    if not limits["build_yaw_rad"][0] - 1e-12 <= yaw <= limits["build_yaw_rad"][1] + 1e-12:
        raise ValueError(f"build_yaw_rad must lie within {limits['build_yaw_rad']} for this geometry")
    for value, (lo, hi) in zip(center, limits["build_center_m"], strict=True):
        if not lo - 1e-12 <= value <= hi + 1e-12:
            raise ValueError(f"build_center_m must lie within {limits['build_center_m']} for this geometry and yaw")
    config["build_center_m"] = center.tolist()
    config["build_yaw_rad"] = yaw
    if not isinstance(config["supply"], list) or len(config["supply"]) != 4:
        raise ValueError("supply must contain four [x, y, yaw] poses ordered pedestal0, pedestal1, bridge, top")
    xmin, xmax, ymin, ymax = task.Randomizer.SUPPLY_BOUNDS
    supply = []
    for index, value in enumerate(config["supply"]):
        x, y, angle = _vector(value, 3, f"supply[{index}]")
        if not (xmin <= x <= xmax and ymin <= y <= ymax and -np.pi <= angle <= np.pi):
            raise ValueError(f"supply[{index}] must lie within supply bounds with yaw in [-pi, pi]")
        supply.append([float(x), float(y), float(angle)])
    config["supply"] = supply
    return config, geometry


def scene_xml(configuration: dict) -> str:
    """Build a native scene with the exact selected pedestal and bridge dimensions."""
    _, geometry = resolve_configuration(configuration)
    return task.build_scene_xml(task._scene(geometry))


def configuration_from_state(state: RandomizationState) -> dict:
    """Export a complete configuration from an applied native reset, including all supply poses."""
    if "explicit_configuration" in state.metadata:
        return deepcopy(state.metadata["explicit_configuration"])
    goal = state.metadata["goal"]
    cells = np.asarray(goal["cells"])
    return {
        "pedestal_height_m": goal["pedestal_size_mm"][2] / 1000,
        "bridge_length_m": goal["bridge_size_mm"][0] / 1000,
        "doorway_gap_m": round(float(np.linalg.norm(cells[1] - cells[0])) - 2 * goal["ped_half"][0], 12),
        "build_center_m": deepcopy(goal["build_center"]),
        "build_yaw_rad": goal["build_yaw"],
        "top_present": goal["top_present"],
        "piece_colors": deepcopy(goal["piece_colors"]),
        "supply": [
            [
                *state.object_states[joint]["pos"][:2],
                float(2 * np.arctan2(state.object_states[joint]["quat"][3], state.object_states[joint]["quat"][0])),
            ]
            for joint in task.Randomizer.LOOSE_JOINTS
        ],
    }


def preflight_configuration(
    randomizer, configuration: dict, *, seed: int | None = None, keep_arm_state: bool = False
) -> None:
    """Validate an explicit reset using its configured or retained robot pose."""
    config, _ = resolve_configuration(configuration)
    env = randomizer._env_ref
    if env is None:
        raise RuntimeError("SupportOrder reset preflight requires a bound native environment")
    model = copy(env.model)
    data = mujoco.MjData(model)
    if keep_arm_state:
        for name, values in env._get_reset_robot_qpos().items():
            data.qpos[env._robot_qpos_slices[name]] = values
    else:
        env._write_policy_qpos(data.qpos, env.get_init_q().astype(np.float32, copy=True))
    # The cloned randomizer keeps certificates and candidate state separate from the active episode.
    apply_configuration(randomizer.clone(), model, data, config, seed=seed)


def apply_configuration(randomizer, model, data, configuration: dict, *, seed: int | None = None) -> RandomizationState:
    """Validate native footprints and apply one exact reset without sampling or substitution."""
    config, geometry = resolve_configuration(configuration)
    bodies = (task._PED0_B, task._PED1_B, task._BRIDGE_B, task._TOP_B)
    halves = (geometry["ped_half"], geometry["ped_half"], geometry["bridge_half"], task._TOP_HALF)
    for body, half in zip(bodies, halves, strict=True):
        actual = model.geom_size[model.geom(f"{body}_col").id]
        if not np.allclose(actual, half, atol=1e-12, rtol=0):
            raise ValueError(f"{body}: selected geometry differs from the compiled scene; compile scene_xml first")
    inst = task.instance(0 if seed is None else int(seed), configuration=config)
    states = {
        joint: task.pose(x, y, task.TABLE_TOP_Z + half[2], yaw=yaw)
        for joint, (x, y, yaw), half in zip(randomizer.LOOSE_JOINTS, config["supply"], halves, strict=True)
    }
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    randomizer._apply_states(model, probe, states)
    mujoco.mj_forward(model, probe)
    footprints = object_footprints(model, probe, randomizer.LOOSE_JOINTS)
    roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(joint).id]]) for joint in randomizer.LOOSE_JOINTS}
    obstacles = [
        _geom_footprint(model, probe, int(geom))
        for geom in _collision_geoms(model)
        if int(model.body_rootid[model.geom_bodyid[geom]]) not in roots
    ]
    region = randomizer.destination_regions(inst)[0].vertices()
    xmin, xmax, ymin, ymax = randomizer.SUPPLY_BOUNDS
    placed = []
    for joint in randomizer.LOOSE_JOINTS:
        for footprint in footprints[joint]:
            xy = footprint.vertices
            if not np.all(
                (xy[:, 0] >= xmin - 1e-12)
                & (xy[:, 0] <= xmax + 1e-12)
                & (xy[:, 1] >= ymin - 1e-12)
                & (xy[:, 1] <= ymax + 1e-12)
            ):
                raise ValueError(f"{joint}: whole supply footprint must fit {randomizer.SUPPLY_BOUNDS}")
            if polygons_overlap(xy, region, clearance_m=randomizer.scatter_clearance_m):
                raise ValueError(f"{joint}: supply footprint must clear the destination by 8 mm")
            if any(
                _footprints_collide(footprint, other, randomizer.scatter_clearance_m) for other in (*obstacles, *placed)
            ):
                raise ValueError(f"{joint}: supply footprint must clear other pieces and fixtures by 8 mm")
        placed.extend(footprints[joint])
    if np.any(np.ptp(np.asarray(config["supply"])[:, :2], axis=0) < np.asarray(randomizer.scatter_min_span) - 1e-12):
        raise ValueError("supply centers must span at least 0.10 m on both X and Y")
    randomizer.finalize_instance(inst, states)
    randomizer._ensure_certified(model, inst)
    randomizer.apply_scene(model, data, inst)
    randomizer._apply_states(model, data, states)
    for joint in randomizer.LOOSE_JOINTS:
        data.joint(joint).qvel[:] = 0
    mujoco.mj_forward(model, data)
    metadata = inst.to_metadata()
    metadata["explicit_configuration"] = config
    return randomizer.finalize_state(model, RandomizationState(seed=inst.seed, object_states=states, metadata=metadata))
