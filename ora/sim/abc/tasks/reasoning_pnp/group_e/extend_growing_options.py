"""Exact reset-pose overrides for Extend a Growing Sequence."""

from __future__ import annotations

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    object_footprints,
    polygons_overlap,
)


def explicit_randomization(randomizer, model, data, seed, supply_poses):
    """Validate and apply all seven XY/yaw selections with native scatter guards.

    The input rows are world X/Y metres and yaw radians. Invalid requests raise
    before any caller-owned model or data is changed.
    """
    from copy import copy

    from ora.sim.abc.tasks.reasoning_pnp.group_e.task_023_extend_growing import _CUBE_HALF, CUBE_JOINTS

    rows = np.asarray(supply_poses, dtype=np.float64)
    if rows.shape != (7, 3) or not np.isfinite(rows).all() or np.any(np.abs(rows[:, 2]) > np.pi):
        raise ValueError(
            "supply_poses must contain seven finite [x metres, y metres, yaw radians] rows; yaw in [-pi, pi]"
        )
    inst = randomizer.make_instance(model, seed)
    trial_model = copy(model)
    trial = mujoco.MjData(trial_model)
    trial.qpos[:] = data.qpos
    randomizer.apply_scene(trial_model, trial, inst)
    states = {}
    for joint, (x, y, yaw) in zip(CUBE_JOINTS, rows, strict=True):
        adr = int(model.joint(joint).qposadr[0])
        pos = [float(x), float(y), inst.goal["table_top_z"] + _CUBE_HALF[2]]
        quat = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
        trial.qpos[adr : adr + 7] = [*pos, *quat]
        states[joint] = {"pos": pos, "quat": quat}
    mujoco.mj_forward(trial_model, trial)
    footprints = object_footprints(trial_model, trial, CUBE_JOINTS)
    roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(j).id]]) for j in CUBE_JOINTS}
    obstacles = [
        _geom_footprint(trial_model, trial, int(g))
        for g in _collision_geoms(trial_model)
        if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
    ]
    regions = randomizer.destination_regions(inst)
    xmin, xmax, ymin, ymax = randomizer.supply_bounds(inst)
    placed = []
    for joint, shapes in footprints.items():
        for fp in shapes:
            if not np.all(
                (fp.vertices[:, 0] >= xmin)
                & (fp.vertices[:, 0] <= xmax)
                & (fp.vertices[:, 1] >= ymin)
                & (fp.vertices[:, 1] <= ymax)
            ):
                raise ValueError(f"{joint}: rotated footprint exceeds supply bounds")
            if any(
                polygons_overlap(fp.vertices, r.vertices(), clearance_m=randomizer.scatter_clearance_m) for r in regions
            ):
                raise ValueError(f"{joint}: footprint violates patch clearance (answer includes coarse tolerance)")
            if any(
                _footprints_collide(fp, obstacle, randomizer.scatter_clearance_m) for obstacle in (*obstacles, *placed)
            ):
                raise ValueError(f"{joint}: footprint violates 5 mm object/fixture clearance")
        placed.extend(shapes)
    if np.any(np.ptp(rows[:, :2], axis=0) < randomizer.scatter_min_span):
        raise ValueError("supply poses must span at least 0.10 m on both world axes")
    randomizer._ensure_certified(trial_model, inst)
    randomizer.finalize_instance(inst, states)
    inst.goal["resolved_supply_poses"] = rows.tolist()
    metadata = inst.to_metadata()
    metadata["sampling"] = {"mode": "explicit", "bounds": [xmin, xmax, ymin, ymax], "clearance_m": 0.005}
    randomizer.apply_scene(model, data, inst)
    data.qpos[:] = trial.qpos
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    return randomizer.finalize_state(model, RandomizationState(seed=seed, object_states=states, metadata=metadata))
