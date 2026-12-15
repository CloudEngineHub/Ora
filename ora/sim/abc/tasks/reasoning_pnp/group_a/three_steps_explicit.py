"""Deterministic explicit three-step configurations using the native scene rules."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
from ora.sim.abc.tasks.reasoning_pnp.group_a.randomizers import ThreeStepsRandomizer
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    polygons_overlap,
    scatter_objects,
)


def randomize_explicit(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    seed: int,
    overrides: dict[str, Any],
    pickups: dict[str, dict[str, float]] | None = None,
) -> RandomizationState:
    """Resolve explicit task choices and optional complete pickup positions/yaws.

    Positions are in metres and yaw is in radians. Invalid selections raise
    ValueError; user selections are never changed to obtain a valid scene.
    """
    randomizer = ThreeStepsRandomizer()
    compiled = randomizer.make_instance(model, seed)
    inst = layout.three_steps_instance(
        seed, tuple(compiled.goal["cube_half"]), compiled.goal["marker_half"], overrides=overrides
    )
    candidate = mujoco.MjData(model)
    candidate.qpos[:] = data.qpos
    bounds = randomizer.supply_bounds(inst)
    regions = randomizer.destination_regions(inst)
    if pickups is None:
        states = scatter_objects(
            model,
            candidate,
            seed=seed,
            joints=layout.STEP_JOINTS,
            bounds=bounds,
            regions=regions,
            clearance_m=randomizer.scatter_clearance_m,
            min_span_xy=randomizer.scatter_min_span,
            yaw_range=randomizer.scatter_yaw_range,
        )
    else:
        if set(pickups) != set(layout.STEP_JOINTS):
            raise ValueError("pickups must specify x, y and yaw for all six cube joints")
        for joint, choice in pickups.items():
            if set(choice) != {"x", "y", "yaw"} or not np.isfinite(list(choice.values())).all():
                raise ValueError(f"{joint}: expected finite x, y and yaw")
            if not -np.pi <= choice["yaw"] <= np.pi:
                raise ValueError(f"{joint}: pickup yaw must be within [-pi, pi]")
            address = int(model.joint(joint).qposadr[0])
            candidate.qpos[address : address + 7] = [
                choice["x"],
                choice["y"],
                layout.TABLE_TOP_Z + inst.goal["cube_half"][2],
                np.cos(choice["yaw"] / 2),
                0,
                0,
                np.sin(choice["yaw"] / 2),
            ]
        mujoco.mj_forward(model, candidate)
        collision_geoms = _collision_geoms(model)
        roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(j).id]]) for j in pickups}
        obstacles = [
            _geom_footprint(model, candidate, int(g))
            for g in collision_geoms
            if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
        ]
        xmin, xmax, ymin, ymax = bounds
        placed = []
        states = {}
        for joint in layout.STEP_JOINTS:
            body = int(model.jnt_bodyid[model.joint(joint).id])
            geoms = collision_geoms[model.geom_bodyid[collision_geoms] == body]
            footprints = [_geom_footprint(model, candidate, int(g)) for g in geoms]
            for footprint in footprints:
                vertices = footprint.vertices
                if not np.all(
                    (vertices[:, 0] >= xmin)
                    & (vertices[:, 0] <= xmax)
                    & (vertices[:, 1] >= ymin)
                    & (vertices[:, 1] <= ymax)
                ):
                    raise ValueError(f"{joint}: whole pickup footprint must lie within {bounds}")
                if any(
                    polygons_overlap(footprint.vertices, region.vertices(), clearance_m=0.005) for region in regions
                ):
                    raise ValueError(f"{joint}: pickup intersects the reserved row or its 5 mm clearance")
                if any(_footprints_collide(footprint, other, 0.005) for other in [*obstacles, *placed]):
                    raise ValueError(f"{joint}: pickup intersects another object or its 5 mm clearance")
            placed.extend(footprints)
            address = int(model.joint(joint).qposadr[0])
            states[joint] = {
                "pos": candidate.qpos[address : address + 3].tolist(),
                "quat": candidate.qpos[address + 3 : address + 7].tolist(),
            }
        xy = np.asarray([pose["pos"][:2] for pose in states.values()])
        if np.any(np.ptp(xy, axis=0) < randomizer.scatter_min_span):
            raise ValueError("pickup centres must span at least 100 mm on both X and Y")
    randomizer._ensure_certified(model, inst)
    randomizer.apply_scene(model, data, inst)
    data.qpos[:] = candidate.qpos
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    metadata = inst.to_metadata()
    metadata["explicit_overrides"] = deepcopy(overrides)
    metadata["sampling"] = {
        "bounds": list(bounds),
        "clearance_m": 0.005,
        "min_span_xy": [0.1, 0.1],
        "explicit_pickups": pickups is not None,
    }
    return randomizer.finalize_state(model, RandomizationState(seed=seed, object_states=states, metadata=metadata))
