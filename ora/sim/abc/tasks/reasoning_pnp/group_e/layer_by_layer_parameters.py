"""Exact, reproducible configurations for native layer-by-layer episodes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp import protocol
from ora.sim.abc.tasks.reasoning_pnp.group_e import task_011_layer_by_layer as task
from ora.sim.abc.tasks.reasoning_pnp.group_e.common import TABLE_TOP_Z, yaw_quat
from ora.sim.abc.tasks.reasoning_pnp.group_e.scene_builder import build_scene_xml


@dataclass(frozen=True)
class LayerParameters:
    """Fully resolved episode choices; positions are metres and angles degrees.

    Attributes:
        heights: Left, middle, and right column occupancies.
        colors: Six colors, indexed by column-major target cube identity.
        shift_x: Row translation relative to world X=0.55.
        shift_y: Row translation relative to world Y=0.
        yaw_degrees: Row rotation about world Z.
        cube_side_mm: Compiled cube side; 35 is the native registry default.
        supply: Six explicit (world X, world Y, yaw degrees) reset poses.
    """

    heights: tuple[int, int, int]
    colors: tuple[str, ...]
    shift_x: float
    shift_y: float
    yaw_degrees: float
    cube_side_mm: float
    supply: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        if tuple(self.heights) not in task._HEIGHT_PROFILES:
            raise ValueError("heights must be one of the ten native profiles")
        if (
            len(self.colors) != 6
            or any(c not in task._PALETTE for c in self.colors)
            or len(set(self.colors)) < task._MIN_DISTINCT_COLORS
        ):
            raise ValueError(f"six cube colors must use {task._PALETTE} with at least three hues")
        for name, low, high in (("shift_x", -0.01, 0.01), ("shift_y", -0.1, 0.1), ("yaw_degrees", -30, 30)):
            value = getattr(self, name)
            if not np.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be finite in [{low}, {high}]")
        if self.cube_side_mm not in task._CUBE_SIDES_MM:
            raise ValueError(f"cube_side_mm must be one of {task._CUBE_SIDES_MM}, including the 35 mm registry default")
        supply = np.asarray(self.supply, dtype=float)
        if supply.shape != (6, 3) or not np.isfinite(supply).all():
            raise ValueError("supply must contain six finite [x, y, yaw_degrees] triples")
        if np.any(np.abs(supply[:, 2]) > 180):
            raise ValueError("supply yaw must lie in [-180, 180] degrees")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> LayerParameters:
        """Reject unknown/missing fields and retain every explicit choice."""
        if set(values) != set(cls.__dataclass_fields__):
            raise ValueError(f"configuration fields must be exactly {sorted(cls.__dataclass_fields__)}")
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def half(self) -> tuple[float, float, float]:
        return (self.cube_side_mm / 2000,) * 3

    def scene_xml(self) -> str:
        """Generate the native scene at exactly the requested cube size."""
        return build_scene_xml(task._scene(self.half))

    def randomize(self, model: mujoco.MjModel, data: mujoco.MjData) -> RandomizationState:
        """Apply exact options and reject invalid native reset geometry.

        Validation occurs on scratch data before any caller state is changed.
        No seed search, clamp, resampling, or pose substitution is performed.
        """
        if not np.allclose(task._compiled_cube_half(model), self.half, rtol=0, atol=1e-12):
            raise ValueError("configuration cube size must match the compiled scene")
        inst = task.instance(0, self.half, parameters=self)
        randomizer = task.Randomizer()
        candidate = mujoco.MjData(model)
        candidate.qpos[:] = data.qpos
        states = {}
        for joint, (x, y, yaw) in zip(task.CUBE_JOINTS, self.supply, strict=True):
            adr = int(model.joint(joint).qposadr[0])
            state = {"pos": [x, y, TABLE_TOP_Z + self.half[2]], "quat": yaw_quat(np.deg2rad(yaw))}
            candidate.qpos[adr : adr + 7] = [*state["pos"], *state["quat"]]
            states[joint] = state
        mujoco.mj_forward(model, candidate)
        footprints = protocol.object_footprints(model, candidate, task.CUBE_JOINTS)
        bounds = randomizer.supply_bounds(inst)
        xmin, xmax, ymin, ymax = bounds
        regions = [r.vertices() for r in randomizer.regions(inst)]
        roots = {protocol._joint_root(model, j)[0] for j in task.CUBE_JOINTS}
        geom_roots = model.body_rootid[model.geom_bodyid]
        obstacles = [
            protocol._geom_footprint(model, candidate, int(g))
            for g in protocol._collision_geoms(model)
            if int(geom_roots[g]) not in roots
        ]
        placed = []
        for joint, shapes in footprints.items():
            for fp in shapes:
                xy = fp.vertices
                if not np.all((xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)):
                    raise ValueError(f"{joint}: whole cube footprint must fit in supply bounds {bounds}")
                if any(protocol.polygons_overlap(xy, r, clearance_m=0.005) for r in regions):
                    raise ValueError(f"{joint}: supply must clear each destination region by 5 mm")
                if any(protocol._footprints_collide(fp, other, 0.005) for other in (*obstacles, *placed)):
                    raise ValueError(f"{joint}: supply overlaps a fixture or another cube within the 5 mm clearance")
            placed.extend(shapes)
        if np.any(np.ptp(np.asarray(self.supply)[:, :2], axis=0) < randomizer.scatter_min_span):
            raise ValueError("supply centers must span at least 100 mm on both X and Y axes")
        randomizer.apply_scene(model, candidate, inst)
        randomizer.finalize_instance(inst, states)
        randomizer._ensure_certified(model, inst)
        metadata = inst.to_metadata()
        metadata["resolved_parameters"] = self.to_dict()
        metadata["sampling"] = {"mode": "explicit", "bounds": list(bounds), "clearance_m": 0.005}
        data.qpos[:] = candidate.qpos
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        return randomizer.finalize_state(model, RandomizationState(seed=0, object_states=states, metadata=metadata))
