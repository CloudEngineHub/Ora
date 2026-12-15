"""Scene randomizer for the ``Stack Mixed Shapes`` task.

Fixed topology: the four pieces are declared in the scene XML and only scattered
(pose + yaw) on reset — no XML reload and no scale jitter — so every seed
compiles to the same model and the task is GPU-batchable. Before serving a
reset the randomizer certifies that a feasible reference stack settles for five
seconds, and writes the task instance into the metadata the
evaluator reads.
"""

from __future__ import annotations

from typing import Any, Mapping

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState, SceneRandomizer

from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    ReasoningSceneRandomizer,
    ReferenceCertificationCache,
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    scatter_objects,
)
from ora.sim.abc.tasks.reasoning_pnp.stack_mixed_shapes import generator as sms

SUPPLY_BOUNDS = (0.46, 0.65, -0.32, 0.32)
MIN_SPAN_XY = (0.10, 0.20)
FOOTPRINT_CLEARANCE_M = 0.075


def apply_pickup_poses(model: Any, data: Any, poses: Mapping[str, Any]) -> dict:
    """Apply exact pickup X/Y/yaw choices after validating the native scatter constraints.

    Every piece must specify ``x_m``, ``y_m`` and ``yaw_rad``. Invalid layouts
    raise ``ValueError`` before changing the caller's data; no resampling occurs.
    """
    joints = {piece.joint for piece in sms.PIECES}
    if not isinstance(poses, Mapping) or set(poses) != joints:
        raise ValueError("pickup_poses must contain exactly the four native piece joints")
    candidate = mujoco.MjData(model)
    candidate.qpos[:] = data.qpos
    xmin, xmax, ymin, ymax = SUPPLY_BOUNDS
    states = {}
    roots = set()
    for piece in sms.PIECES:
        choice = poses[piece.joint]
        if not isinstance(choice, Mapping) or set(choice) != {"x_m", "y_m", "yaw_rad"}:
            raise ValueError(f"{piece.joint}: expected x_m, y_m and yaw_rad")
        try:
            x, y, yaw = (float(choice[key]) for key in ("x_m", "y_m", "yaw_rad"))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{piece.joint}: pickup choices must be numeric") from error
        if not np.isfinite([x, y, yaw]).all():
            raise ValueError(f"{piece.joint}: pickup choices must be finite")
        if not (xmin <= x <= xmax and ymin <= y <= ymax and -np.pi <= yaw <= np.pi):
            raise ValueError(f"{piece.joint}: X/Y outside supply bounds or yaw outside [-pi, pi]")
        joint = model.joint(piece.joint)
        address = int(joint.qposadr[0])
        candidate.qpos[address : address + 2] = [x, y]
        candidate.qpos[address + 3 : address + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        roots.add(int(model.body_rootid[int(joint.bodyid[0])]))
        states[piece.joint] = {
            "pos": candidate.qpos[address : address + 3].tolist(),
            "quat": candidate.qpos[address + 3 : address + 7].tolist(),
        }
    mujoco.mj_forward(model, candidate)
    geom_roots = model.body_rootid[model.geom_bodyid]
    geoms = _collision_geoms(model)
    obstacles = [_geom_footprint(model, candidate, int(g)) for g in geoms if int(geom_roots[g]) not in roots]
    placed = []
    for piece in sms.PIECES:
        root = int(model.body_rootid[int(model.joint(piece.joint).bodyid[0])])
        footprints = [_geom_footprint(model, candidate, int(g)) for g in geoms if int(geom_roots[g]) == root]
        for footprint in footprints:
            vertices = footprint.vertices
            if not np.all(
                (vertices[:, 0] >= xmin)
                & (vertices[:, 0] <= xmax)
                & (vertices[:, 1] >= ymin)
                & (vertices[:, 1] <= ymax)
            ):
                raise ValueError(f"{piece.joint}: whole collision footprint must fit in supply bounds")
            if any(_footprints_collide(footprint, other, FOOTPRINT_CLEARANCE_M) for other in (*obstacles, *placed)):
                raise ValueError(f"{piece.joint}: requires 75 mm footprint clearance from other pieces and fixtures")
        placed.extend(footprints)
    xy = np.asarray([pose["pos"][:2] for pose in states.values()])
    if np.any(np.ptp(xy, axis=0) < MIN_SPAN_XY):
        raise ValueError("pickup centres require at least 100 mm X span and 200 mm Y span")
    data.qpos[:] = candidate.qpos
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    return states


class StackMixedShapesRandomizer(ReasoningSceneRandomizer):
    """Scatter the fixed mixed-shape pool into separated, reachable pickup poses."""

    def __init__(self) -> None:
        super().__init__()
        self._certification = ReferenceCertificationCache()

    def clone(self) -> "SceneRandomizer":
        return type(self)()

    def _ensure_certified(self, model: Any) -> None:
        """Certify the current model/reference geometry before serving a reset."""
        self._certification.check(
            model,
            sms.reference_stack_poses(),
            seconds=sms.REFERENCE_SETTLE_SECONDS,
            max_drift_m=sms.MAX_DRIFT_M,
        )

    def randomize(
        self,
        model: Any,
        data: Any,
        seed: int | None = None,
        request: Any | None = None,
    ) -> RandomizationState:
        self._ensure_certified(model)
        s = int(seed) if seed is not None else 0
        instance = sms.build_instance(s)
        joints = [piece.joint for piece in instance.pieces]
        explicit = request.get("pickup_poses") if isinstance(request, Mapping) else None
        if isinstance(request, Mapping) and "pickup_poses" in request:
            states = apply_pickup_poses(model, data, explicit)
        else:
            states = scatter_objects(
                model,
                data,
                seed=s,
                joints=joints,
                bounds=SUPPLY_BOUNDS,
                clearance_m=FOOTPRINT_CLEARANCE_M,
                min_span_xy=MIN_SPAN_XY,
            )
        metadata = instance.to_metadata()
        if explicit is not None:
            metadata["pickup_poses"] = {joint: dict(choice) for joint, choice in explicit.items()}
        metadata["sampling"] = {
            "joints": joints,
            "bounds": list(SUPPLY_BOUNDS),
            "clearance_m": FOOTPRINT_CLEARANCE_M,
            "min_span_xy": list(MIN_SPAN_XY),
            "empty_regions": [],
        }
        return self.finalize_state(model, RandomizationState(seed=s, object_states=states, metadata=metadata))


__all__ = ["StackMixedShapesRandomizer"]
