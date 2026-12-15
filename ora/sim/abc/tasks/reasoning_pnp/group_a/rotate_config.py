"""Explicit native configurations for Rotate the Pattern, without seed searching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    _joint_root,
    polygons_overlap,
)


@dataclass(frozen=True)
class RotateConfiguration:
    """All reset choices; positions are world XY in mm, yaw is in degrees."""

    angle: int
    clue_side: str
    colors: tuple[str, str, str]
    texture: str
    cube_side_mm: float
    clue_indices: tuple[int, int, int]
    board_offset_mm: tuple[float, float]
    supply_xy_mm: tuple[tuple[float, float], ...]
    supply_yaw_deg: tuple[float, float, float]

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> RotateConfiguration:
        """Reject missing, unknown, malformed, or unrealizable explicit choices."""
        if not isinstance(values, dict) or set(values) != set(cls.__dataclass_fields__):
            raise ValueError("configuration must contain exactly the documented fields")
        if type(values["angle"]) is not int or values["angle"] not in layout.ROTATE_ANGLES_DEG:
            raise ValueError("angle must be one of 0, 45, 90, 135, 180, 225, 270, 315")
        if values["clue_side"] not in ("left", "right"):
            raise ValueError("clue_side must be left or right")
        if values["cube_side_mm"] not in (*layout.GRID_SIDES_MM, 35.0):
            raise ValueError("cube_side_mm must be a configured size or the 35 mm baseline")
        arrays = {}
        for name, shape in (("board_offset_mm", (2,)), ("supply_xy_mm", (3, 2)), ("supply_yaw_deg", (3,))):
            array = np.asarray(values[name], dtype=np.float64)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"{name} must be a finite array of shape {shape}")
            arrays[name] = array
        if np.any(arrays["supply_yaw_deg"] < -180) or np.any(arrays["supply_yaw_deg"] >= 180):
            raise ValueError("supply yaw must be at least -180 and strictly less than 180 degrees")
        config = cls(
            angle=values["angle"],
            clue_side=values["clue_side"],
            colors=tuple(values["colors"]),
            texture=values["texture"],
            cube_side_mm=float(values["cube_side_mm"]),
            clue_indices=tuple(values["clue_indices"]),
            board_offset_mm=tuple(arrays["board_offset_mm"].tolist()),
            supply_xy_mm=tuple(tuple(row) for row in arrays["supply_xy_mm"].tolist()),
            supply_yaw_deg=tuple(arrays["supply_yaw_deg"].tolist()),
        )
        config.instance()
        return config

    def instance(self) -> layout.Instance:
        return layout.grid_instance(
            "rotate",
            0,
            (self.cube_side_mm / 2000,) * 3,
            rule_name=f"{self.clue_side}_{self.angle}_degrees",
            clue_indices=self.clue_indices,
            board_offset=tuple(value / 1000 for value in self.board_offset_mm),
            colors=self.colors,
            texture=self.texture,
        )

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


def apply_configuration(randomizer, model, data, config: RotateConfiguration) -> RandomizationState:
    """Apply exact poses, checking the same footprint constraints as native scatter.

    No selection is resampled or clamped. Use a fresh scene/reset when retrying
    after an invalid configuration; validation may already have applied markers.
    """
    inst = config.instance()
    expected_half = np.asarray(inst.goal["cube_half"])
    for body in layout.GRID_CLUE_BODIES + layout.GRID_ANSWER_BODIES:
        if not np.allclose(model.geom_size[model.geom(f"{body}_col").id], expected_half, rtol=0, atol=1e-9):
            raise ValueError("selected size differs from compiled scene; recompile the selected cube size")
    randomizer.apply_scene(model, data, inst)
    states = {}
    for i, joint in enumerate(layout.GRID_ANSWER_JOINTS):
        xy = np.asarray(config.supply_xy_mm[i]) / 1000
        yaw = np.deg2rad(config.supply_yaw_deg[i])
        pos = [*xy.tolist(), layout.z_on_table(expected_half[2])]
        quat = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
        address = int(model.joint(joint).qposadr[0])
        data.qpos[address : address + 7] = [*pos, *quat]
        states[joint] = {"pos": pos, "quat": quat}
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    joints = layout.GRID_ANSWER_JOINTS
    roots = {joint: _joint_root(model, joint)[0] for joint in joints}
    geoms = _collision_geoms(model)
    geom_roots = model.body_rootid[model.geom_bodyid]
    obstacles = [_geom_footprint(model, data, int(g)) for g in geoms if int(geom_roots[g]) not in roots.values()]
    regions = randomizer.destination_regions(inst)
    bounds = layout.GRID_SUPPLY_BOUNDS
    xmin, xmax, ymin, ymax = bounds
    placed = []
    for i, joint in enumerate(joints):
        footprints = [_geom_footprint(model, data, int(g)) for g in geoms if geom_roots[g] == roots[joint]]
        for footprint in footprints:
            v = footprint.vertices
            if not np.all((v[:, 0] >= xmin) & (v[:, 0] <= xmax) & (v[:, 1] >= ymin) & (v[:, 1] <= ymax)):
                raise ValueError(f"cube {i + 1}: entire rotated footprint must stay inside the supply bounds")
            if any(polygons_overlap(v, r.vertices(), clearance_m=randomizer.scatter_clearance_m) for r in regions):
                raise ValueError(f"cube {i + 1}: supply footprint must clear the answer regions by 5 mm")
            if any(_footprints_collide(footprint, p, randomizer.scatter_clearance_m) for p in (*obstacles, *placed)):
                raise ValueError(f"cube {i + 1}: supply footprint must clear other objects by 5 mm")
        placed.extend(footprints)
    xy = np.asarray(config.supply_xy_mm) / 1000
    if np.any(np.ptp(xy, axis=0) < np.asarray(randomizer.scatter_min_span)):
        raise ValueError("supply centres must span at least 100 mm along both X and Y")
    randomizer._ensure_certified(model, inst)
    metadata = inst.to_metadata()
    metadata["explicit_configuration"] = config.to_dict()
    metadata["sampling"] = {
        "mode": "explicit",
        "joints": list(joints),
        "bounds": list(bounds),
        "clearance_m": randomizer.scatter_clearance_m,
        "min_span_xy": list(randomizer.scatter_min_span),
        "empty_regions": [{"center_xy": list(r.center_xy), "half_xy": list(r.half_xy), "yaw": r.yaw} for r in regions],
    }
    return randomizer.finalize_state(model, RandomizationState(seed=0, object_states=states, metadata=metadata))
