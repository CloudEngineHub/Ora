"""Exact native configurations for the finite-inventory Fewer Blocks task."""

from __future__ import annotations

from copy import copy, deepcopy
from itertools import combinations
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_d.common import (
    REGION_MAX_TILT_RAD,
    SUPPLY_BOUNDS,
    WIDE_ITEM_PALETTE,
    item_color_sets,
    pose,
    rotated_half,
)
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    Region,
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    object_footprints,
    polygons_overlap,
)


def configuration_options() -> dict[str, Any]:
    """Expose native finite choices and continuous constraints for exact selectors."""
    from ora.sim.abc.tasks.reasoning_pnp.group_d import task_058_fewer_blocks as task

    color_sets = item_color_sets(3, exclude=("green",), palette=WIDE_ITEM_PALETTE)
    return {
        "legend": [list(legend) for legend in task._LEGENDS],
        "target_by_legend": {
            ",".join(map(str, legend)): task._nontrivial_targets(task._denoms_for(legend)) for legend in task._LEGENDS
        },
        "colors": [c for c in WIDE_ITEM_PALETTE if any(c in group for group in color_sets)],
        "valid_color_sets": [list(group) for group in color_sets],
        "color_roles": list(task._CLASS_ORDER),
        "region_half_x_mm": list(range(task._REGION_HALF_X_MM[0], task._REGION_HALF_X_MM[1] + 1)),
        "region_half_y_mm": list(range(task._REGION_HALF_Y_MM[0], task._REGION_HALF_Y_MM[1] + 1)),
        "orientation_modes": ["along_x", "quarter_turn"],
        "quarter_turn_max_tilt_rad": REGION_MAX_TILT_RAD,
        "region_center_constraints": {
            "x": "0.40 + rotated_half_x <= x <= 0.65 - rotated_half_x",
            "y_along_x": [0.14, 0.21],
            "y_quarter_turn": "0.14 - half_y + rotated_half_y <= y <= 0.42 - rotated_half_y",
            "tilt": "size-dependent cap from the native 41-point tilt feasibility grid, at most 20 degrees",
        },
        "supply_count": len(task.CUBE_JOINTS),
        "supply_bounds": list(SUPPLY_BOUNDS),
        "supply_yaw_range": [-float(np.pi), float(np.pi)],
        "supply_clearance_m": 0.005,
        "supply_min_span_m": [0.10, 0.10],
        "reset_answer_clearance_m": 0.030,
        "reset_exclusions": (
            "Both the declared axis-aligned target bounds and the rotated coarse envelope, plus 5 mm clearance"
        ),
    }


def validate_configuration(configuration: dict[str, Any]) -> dict[str, Any]:
    """Validate exact selections without rounding, clamping, sampling or mutation.

    Native fixture contacts are checked against the compiled model separately
    by ``explicit_randomization`` before any caller-owned state is changed.
    """
    from ora.sim.abc.tasks.reasoning_pnp.group_d import task_058_fewer_blocks as task

    keys = {"legend", "target", "colors", "region_half", "region_center", "region_yaw", "supply"}
    if not isinstance(configuration, dict) or set(configuration) != keys:
        raise ValueError(f"configuration keys must be exactly {sorted(keys)}")
    config = deepcopy(configuration)
    legend = config["legend"]
    if (
        not isinstance(legend, (list, tuple))
        or any(type(v) is not int for v in legend)
        or tuple(legend) not in task._LEGENDS
    ):
        raise ValueError("legend must be one of the ten native denomination triples")
    target = config["target"]
    if type(target) is not int or target not in task._nontrivial_targets(task._denoms_for(tuple(legend))):
        raise ValueError("target must be a native nontrivial reachable total for the selected legend")
    colors = config["colors"]
    if (
        not isinstance(colors, (list, tuple))
        or len(colors) != 3
        or any(not isinstance(c, str) for c in colors)
        or len(set(colors)) != 3
        or not any(
            set(colors) == set(valid) for valid in item_color_sets(3, exclude=("green",), palette=WIDE_ITEM_PALETTE)
        )
    ):
        raise ValueError("colors must be three distinct, look-alike-free native stock colors, excluding green")
    half = np.asarray(config["region_half"], dtype=np.float64)
    center = np.asarray(config["region_center"], dtype=np.float64)
    yaw = config["region_yaw"]
    if (
        half.shape != (2,)
        or not np.isfinite(half).all()
        or np.any(half < [0.100, 0.062])
        or np.any(half > [0.125, 0.085])
        or not np.allclose(half * 1000, np.round(half * 1000), rtol=0, atol=1e-10)
    ):
        raise ValueError("region_half requires integer millimetres: X 100–125, Y 62–85")
    if isinstance(yaw, bool) or not isinstance(yaw, (float, int)) or not np.isfinite(yaw):
        raise ValueError("region_yaw must be a finite number of radians")
    if yaw != 0.0:
        tilts = [t for t in np.linspace(0, REGION_MAX_TILT_RAD, 41) if rotated_half(half, np.pi / 2 + t)[0] <= 0.125]
        if not tilts or abs(yaw - np.pi / 2) > tilts[-1] + 1e-12:
            raise ValueError("region_yaw must be zero or a quarter turn within the native size-dependent tilt limit")
    bx, by = rotated_half(half, yaw)
    low_y, high_y = (0.14, 0.21) if yaw == 0 else (0.14 - half[1] + by, 0.42 - by)
    rounding = 16 * np.finfo(float).eps
    if (
        center.shape != (2,)
        or not np.isfinite(center).all()
        or not 0.40 + bx - rounding <= center[0] <= 0.65 - bx + rounding
        or not low_y - rounding <= center[1] <= high_y + rounding
    ):
        raise ValueError("region_center is outside the native size/orientation-dependent workspace bounds")
    supply = np.asarray(config["supply"], dtype=np.float64)
    if supply.shape != (8, 3) or not np.isfinite(supply).all() or np.any(abs(supply[:, 2]) > np.pi):
        raise ValueError("supply must be eight finite [x metres, y metres, yaw radians] triples; yaw in [-pi, pi]")
    if np.any(np.ptp(supply[:, :2], axis=0) < 0.10):
        raise ValueError("supply must span at least 0.10 m on both axes")
    footprints = [Region(center_xy=(x, y), half_xy=task._CUBE_HALF[:2], yaw=angle).vertices() for x, y, angle in supply]
    destinations = [region.vertices() for region in task.reset_exclusion_regions(center, half, yaw)]
    xmin, xmax, ymin, ymax = SUPPLY_BOUNDS
    for vertices in footprints:
        if not np.all(
            (vertices[:, 0] >= xmin - rounding)
            & (vertices[:, 0] <= xmax + rounding)
            & (vertices[:, 1] >= ymin - rounding)
            & (vertices[:, 1] <= ymax + rounding)
        ):
            raise ValueError("a rotated supply footprint exceeds X [.40,.65], Y [-.42,.42]")
        if any(polygons_overlap(vertices, destination, clearance_m=0.005) for destination in destinations):
            raise ValueError("supply must clear the declared target bounds and 30 mm coarse answer envelope by 5 mm")
    if any(polygons_overlap(a, b, clearance_m=0.005) for a, b in combinations(footprints, 2)):
        raise ValueError("supply footprints overlap or violate 5 mm clearance")
    return config


def explicit_randomization(randomizer, model, data, seed, configuration):
    """Validate and install one exact native scene transactionally, including fixtures."""
    from ora.sim.abc.tasks.reasoning_pnp.group_d import task_058_fewer_blocks as task

    config = validate_configuration(configuration)
    inst = task.instance(seed, configuration=config)
    if not np.allclose(task.compiled_marker_half(model, task._MARKER_GEOM), config["region_half"], rtol=0, atol=1e-12):
        raise ValueError(
            "compiled answer-area size does not match the explicit configuration; recompile the native scene"
        )
    trial_model = copy(model)
    trial = mujoco.MjData(trial_model)
    trial.qpos[:] = data.qpos
    trial.ctrl[:] = data.ctrl
    randomizer.apply_scene(trial_model, trial, inst)
    states = {}
    for joint, (x, y, yaw) in zip(task.CUBE_JOINTS, config["supply"], strict=True):
        state = pose(x, y, task.z_on_table(task._CUBE_HALF[2]), yaw=yaw)
        adr = int(model.joint(joint).qposadr[0])
        trial.qpos[adr : adr + 7] = [*state["pos"], *state["quat"]]
        states[joint] = state
    mujoco.mj_forward(trial_model, trial)
    roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(j).id]]) for j in task.CUBE_JOINTS}
    obstacles = [
        _geom_footprint(trial_model, trial, int(g))
        for g in _collision_geoms(trial_model)
        if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
    ]
    for shapes in object_footprints(trial_model, trial, task.CUBE_JOINTS).values():
        if any(_footprints_collide(fp, obstacle, 0.005) for fp in shapes for obstacle in obstacles):
            raise ValueError("supply footprint intersects a native fixture or its 5 mm clearance")
    randomizer._ensure_certified(trial_model, inst)
    metadata = inst.to_metadata()
    metadata["explicit_configuration"] = config
    metadata["sampling"] = {"mode": "explicit", "bounds": list(SUPPLY_BOUNDS), "clearance_m": 0.005}
    randomizer.apply_scene(model, data, inst)
    data.qpos[:] = trial.qpos
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    return randomizer.finalize_state(model, RandomizationState(seed=seed, object_states=states, metadata=metadata))
