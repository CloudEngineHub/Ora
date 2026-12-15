"""Validate exact Group D reset poses before applying a native scene."""

from __future__ import annotations

from copy import deepcopy

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    _joint_root,
    object_footprints,
    polygons_overlap,
)


def configuration_request(request: object) -> dict:
    """Require one complete configuration mapping in the native reset request."""
    if not isinstance(request, dict) or set(request) != {"configuration"}:
        raise ValueError("reset request must contain exactly a configuration mapping")
    if not isinstance(request["configuration"], dict):
        raise ValueError("configuration must be a complete mapping, not null")
    return deepcopy(request["configuration"])


def apply_explicit_instance(randomizer, model, data, inst, states: dict, *, metadata: dict | None = None):
    """Check native footprint constraints and commit an exact reset without sampling."""
    randomizer._validate_object_poses(model, states, "explicit object states")
    trial = mujoco.MjData(model)
    mujoco.mj_copyData(trial, model, data)
    randomizer._apply_states(model, trial, states)
    mujoco.mj_forward(model, trial)
    joints = tuple(states)
    roots = {_joint_root(model, joint)[0] for joint in joints}
    geom_roots = model.body_rootid[model.geom_bodyid]
    obstacles = [
        _geom_footprint(model, trial, int(g)) for g in _collision_geoms(model) if int(geom_roots[g]) not in roots
    ]
    regions = randomizer.destination_regions(inst)
    xmin, xmax, ymin, ymax = randomizer.supply_bounds(inst)
    clearance = randomizer.scatter_clearance_m
    placed = []
    for joint, footprints in object_footprints(model, trial, joints).items():
        for footprint in footprints:
            vertices = footprint.vertices
            if np.any(vertices < [xmin - 1e-12, ymin - 1e-12]) or np.any(vertices > [xmax + 1e-12, ymax + 1e-12]):
                raise ValueError(f"{joint}: whole supply footprint must fit the supply bounds")
            if any(polygons_overlap(vertices, region.vertices(), clearance_m=clearance) for region in regions):
                raise ValueError(f"{joint}: supply footprint violates destination clearance")
            if any(_footprints_collide(footprint, other, clearance) for other in (*obstacles, *placed)):
                raise ValueError(f"{joint}: supply footprint violates another piece or fixture clearance")
        placed.extend(footprints)
    xy = np.asarray([states[joint]["pos"][:2] for joint in joints])
    if np.any(np.ptp(xy, axis=0) < np.asarray(randomizer.scatter_min_span) - 1e-12):
        raise ValueError("supply centers must span at least 0.10 m along both X and Y")
    randomizer._ensure_certified(model, inst)
    randomizer.apply_scene(model, data, inst)
    data.qpos[:] = trial.qpos
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    resolved = inst.to_metadata()
    resolved["sampling"] = {"mode": "explicit", "resampled": False}
    if metadata is not None:
        resolved.update(deepcopy(metadata))
    return randomizer.finalize_state(
        model, RandomizationState(seed=inst.seed, object_states=deepcopy(states), metadata=resolved)
    )
