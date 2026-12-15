"""Explicit Fill Gap configurations using the native geometry and reset constraints."""

from copy import copy, deepcopy
from typing import Any

import mujoco
import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_e.common import WORKSPACE_FOOTPRINT_BOUNDS, yaw_quat, z_on_table
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    polygons_overlap,
)

_FIELDS = {
    "gap_width_mm",
    "gap_depth_mm",
    "distractor_kinds",
    "rect_center",
    "rect_yaw",
    "bar_top",
    "gap_left",
    "candidate_colors",
    "weld_color",
    "supply_poses",
}


def validate_configuration(configuration: dict[str, Any]) -> dict[str, Any]:
    """Validate an exact complete selection; never sample, clamp, or replace a value."""
    from . import task_015_fill_gap as task

    if not isinstance(configuration, dict) or set(configuration) != _FIELDS:
        raise ValueError(f"configuration must contain exactly {sorted(_FIELDS)}")
    c = deepcopy(configuration)
    for key, limits in (("gap_width_mm", task._GAP_WIDTH_MM), ("gap_depth_mm", task._GAP_DEPTH_MM)):
        value = c[key]
        if type(value) is not int or value not in range(limits[0], limits[1] + 1):
            raise ValueError(f"{key} must be one of {list(range(limits[0], limits[1] + 1))}")
    if c["gap_width_mm"] - c["gap_depth_mm"] < task._GAP_MIN_ASPECT_MM:
        raise ValueError("gap width must exceed depth by at least 6 mm")
    kinds = c["distractor_kinds"]
    if not isinstance(kinds, list) or len(kinds) != 2 or any(k not in task._DISTRACTOR_KINDS_MM for k in kinds):
        raise ValueError(f"select two distractor kinds from {list(task._DISTRACTOR_KINDS_MM)}")
    if len(set(kinds)) != 2:
        raise ValueError("distractor kinds must be distinct")
    colors = c["candidate_colors"]
    if not isinstance(colors, list) or len(colors) != 3 or any(v not in task._HUES for v in colors):
        raise ValueError(f"candidate_colors must contain three colors from {task._HUES}")
    if c["weld_color"] not in task._HUES or len(set([*colors, c["weld_color"]])) != 4:
        raise ValueError("the three candidate colors and welded color must all be distinct")
    if type(c["bar_top"]) is not bool or type(c["gap_left"]) is not bool:
        raise ValueError("bar_top and gap_left must be booleans")
    try:
        center = np.asarray(c["rect_center"], dtype=float)
        supply = np.asarray(c["supply_poses"], dtype=float)
        yaw = float(c["rect_yaw"])
    except (ValueError, TypeError) as exc:
        raise ValueError("rectangle and supply poses must be numeric") from exc
    if center.shape != (2,) or supply.shape != (3, 3):
        raise ValueError("rect_center must have X/Y; supply_poses must have three X/Y/yaw triples")
    if not np.isfinite(center).all() or not np.isfinite(supply).all() or not np.isfinite(yaw):
        raise ValueError("all pose values must be finite")
    if not -np.pi <= yaw <= np.pi or np.any(np.abs(supply[:, 2]) > np.pi):
        raise ValueError("rectangle and supply yaw must be within [-pi, pi] radians")
    half = np.asarray([c["gap_width_mm"], c["gap_depth_mm"]]) / 1000
    extent = abs(np.cos(yaw)) * half[0] + abs(np.sin(yaw)) * half[1]
    lo, hi = WORKSPACE_FOOTPRINT_BOUNDS[0] + extent + 0.005, WORKSPACE_FOOTPRINT_BOUNDS[1] - extent - 0.005
    if not lo - 1e-12 <= center[0] <= hi + 1e-12:
        raise ValueError(f"rectangle X must be in [{lo:.12g}, {hi:.12g}] m for the selected dimensions and yaw")
    if not task._RCY_RANGE[0] <= center[1] <= task._RCY_RANGE[1]:
        raise ValueError("rectangle Y must be within [-0.1, 0.1] m")
    c["rect_center"], c["rect_yaw"], c["supply_poses"] = center.tolist(), yaw, supply.tolist()
    return c


def configuration_from_state(state: Any) -> dict[str, Any]:
    """Export every sampled dimension from an actual native randomized state."""
    from . import task_015_fill_gap as task

    g = state.metadata["goal"]
    supply = []
    for joint in task.CANDIDATE_JOINTS:
        p = state.object_states[joint]
        w, _, _, z = p["quat"]
        supply.append([*p["pos"][:2], float(2 * np.arctan2(z, w))])
    return validate_configuration(
        {
            "gap_width_mm": round(g["gap_wh"][0] * 1000),
            "gap_depth_mm": round(g["gap_wh"][1] * 1000),
            "distractor_kinds": g["distractor_kinds"],
            "rect_center": g["rect_center"],
            "rect_yaw": g["rect_yaw"],
            "bar_top": g["gap_center_local"][1] < 0,
            "gap_left": g["gap_center_local"][0] < 0,
            "candidate_colors": g["candidate_colors"],
            "weld_color": g["weld_color"],
            "supply_poses": supply,
        }
    )


def apply_reset(randomizer: Any, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> Any:
    """Validate and certify an exact reset before changing the live model or data."""
    candidate_model = copy(model)
    candidate_data = mujoco.MjData(candidate_model)
    mujoco.mj_copyData(candidate_data, candidate_model, data)
    state = _stage_reset(randomizer, candidate_model, candidate_data, seed)
    for field in state.metadata["model_state"]:
        getattr(model, field)[:] = getattr(candidate_model, field)
    mujoco.mj_copyData(data, model, candidate_data)
    return state


def _stage_reset(randomizer: Any, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> Any:
    """Check the native footprint and reference constraints on private scene state."""
    from abc_sim.randomization import RandomizationState

    from . import task_015_fill_gap as task

    c = randomizer.configuration
    inst = randomizer.make_instance(model, seed)
    randomizer.apply_scene(model, data, inst)
    states = {}
    roots = set()
    for joint, (x, y, yaw) in zip(task.CANDIDATE_JOINTS, c["supply_poses"], strict=True):
        j = model.joint(joint)
        adr = int(j.qposadr[0])
        value = {"pos": [x, y, z_on_table(task._HALF_Z)], "quat": yaw_quat(yaw)}
        data.qpos[adr : adr + 7] = [*value["pos"], *value["quat"]]
        roots.add(int(model.body_rootid[model.jnt_bodyid[j.id]]))
        states[joint] = value
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    collision = _collision_geoms(model)
    geom_roots = model.body_rootid[model.geom_bodyid]
    obstacles = [_geom_footprint(model, data, int(g)) for g in collision if int(geom_roots[g]) not in roots]
    regions = [region.vertices() for region in randomizer.regions(inst)]
    placed = []
    xmin, xmax, ymin, ymax = randomizer.supply_bounds(inst)
    for joint in task.CANDIDATE_JOINTS:
        root = model.body_rootid[model.jnt_bodyid[model.joint(joint).id]]
        for geom in collision[geom_roots[collision] == root]:
            fp = _geom_footprint(model, data, int(geom))
            if np.any(fp.vertices < [xmin - 1e-12, ymin - 1e-12]) or np.any(fp.vertices > [xmax + 1e-12, ymax + 1e-12]):
                raise ValueError(
                    f"{joint}: whole footprint must stay within {xmin}..{xmax} X and {ymin}..{ymax} Y metres"
                )
            if any(
                polygons_overlap(fp.vertices, region, clearance_m=randomizer.scatter_clearance_m) for region in regions
            ):
                raise ValueError(f"{joint}: reset footprint must clear the outlined rectangle by 5 mm")
            if any(_footprints_collide(fp, other, randomizer.scatter_clearance_m) for other in [*obstacles, *placed]):
                raise ValueError(f"{joint}: reset footprint must clear other pieces and fixtures by 5 mm")
            placed.append(fp)
    if np.any(np.ptp(np.asarray(c["supply_poses"])[:, :2], axis=0) + 1e-12 < randomizer.scatter_min_span):
        raise ValueError("supply centers must span at least 0.10 m along both X and Y")
    randomizer.finalize_instance(inst, states)
    randomizer._ensure_certified(model, inst)
    metadata = inst.to_metadata()
    metadata["explicit_configuration"] = deepcopy(c)
    return randomizer.finalize_state(model, RandomizationState(seed=seed, object_states=states, metadata=metadata))
