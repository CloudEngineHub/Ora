"""Exact, replayable rectangle controls with native footprint validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
from ora.sim.abc.tasks.reasoning_pnp.group_a.randomizers import RectangleRandomizer
from ora.sim.abc.tasks.reasoning_pnp.group_a.scene_builder import build_scene_xml
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    object_footprints,
    polygons_overlap,
)


@dataclass(frozen=True)
class RectangleConfiguration:
    """All independently selectable rectangle dimensions, in SI units.

    Attributes:
        side_mm: Square side from the native finite size pool.
        bar_ratio: Bar length divided by square side.
        bar_color: Shared color of both long bars.
        square_color: Distinct shared color of both squares.
        center_xy: Outline center in world metres.
        yaw_rad: Outline yaw in [-pi/2, pi/2].
        supplies: Four (x, y, yaw) triples in long0, long1, square0, square1 order.
    """

    side_mm: int
    bar_ratio: float
    bar_color: str
    square_color: str
    center_xy: tuple[float, float]
    yaw_rad: float
    supplies: tuple[tuple[float, float, float], ...]

    def instance(self) -> layout.Instance:
        """Validate explicit values and generate the native goal and prompt."""
        if self.side_mm not in layout.RECT_SIDES_MM or self.bar_ratio not in layout.RECT_BAR_RATIOS:
            raise ValueError(
                f"side_mm must be in {layout.RECT_SIDES_MM}; bar_ratio must be in {layout.RECT_BAR_RATIOS}"
            )
        supplies = np.asarray(self.supplies, dtype=float)
        if supplies.shape != (4, 3) or not np.isfinite(supplies).all():
            raise ValueError("supplies must contain four finite (x, y, yaw_rad) triples")
        if np.any(np.abs(supplies[:, 2]) > np.pi):
            raise ValueError("every supply yaw must be in [-pi, pi]")
        side = self.side_mm / 2000
        return layout.rectangle_instance(
            0,
            (side * self.bar_ratio, side, 0.0125),
            (side, side, 0.0125),
            center_xy=self.center_xy,
            yaw_rad=self.yaw_rad,
            piece_colors=(self.bar_color, self.square_color),
        )

    def scene_xml(self) -> str:
        """Generate the exact compiled geometry, without a seed lookup."""
        self.instance()
        return build_scene_xml(layout.rectangle_scene(side_mm=self.side_mm, bar_ratio=self.bar_ratio))

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData) -> RandomizationState:
        """Validate and apply exact supplies using native scatter constraints.

        Invalid selections raise before the caller's model or data are changed.
        No coordinate is sampled, clamped or substituted.
        """
        inst = self.instance()
        randomizer = RectangleRandomizer()
        joints = inst.goal["joints"]
        for joint, half in zip(joints, inst.goal["halves"], strict=True):
            body = model.body(int(model.jnt_bodyid[model.joint(joint).id])).name
            if not np.allclose(model.geom_size[model.geom(f"{body}_col").id], half, rtol=0, atol=1e-9):
                raise ValueError("explicit configuration requires recompiling its selected piece sizes")
        candidate = mujoco.MjData(model)
        candidate.qpos[:] = data.qpos
        states = {}
        for joint, (x, y, yaw), half in zip(joints, self.supplies, inst.goal["halves"], strict=True):
            pose = layout._pose(x, y, layout.z_on_table(half[2]), yaw=yaw)
            adr = int(model.joint(joint).qposadr[0])
            candidate.qpos[adr : adr + 7] = [*pose["pos"], *pose["quat"]]
            states[joint] = pose
        mujoco.mj_forward(model, candidate)
        footprints = object_footprints(model, candidate, joints)
        roots = {int(model.body_rootid[int(model.jnt_bodyid[model.joint(j).id])]) for j in joints}
        obstacles = [
            _geom_footprint(model, candidate, int(g))
            for g in _collision_geoms(model)
            if int(model.body_rootid[int(model.geom_bodyid[g])]) not in roots
        ]
        xmin, xmax, ymin, ymax = layout.WORKSPACE_BOUNDS
        placed = []
        for joint in joints:
            for fp in footprints[joint]:
                v = fp.vertices
                if np.any(v < [xmin, ymin]) or np.any(v > [xmax, ymax]):
                    raise ValueError(f"{joint}: entire pickup footprint must stay inside {layout.WORKSPACE_BOUNDS}")
                if any(
                    polygons_overlap(fp.vertices, region.vertices(), clearance_m=randomizer.scatter_clearance_m)
                    for region in randomizer.destination_regions(inst)
                ):
                    raise ValueError(f"{joint}: pickup footprint must clear the outline by 5 mm")
                if any(_footprints_collide(fp, other, randomizer.scatter_clearance_m) for other in obstacles + placed):
                    raise ValueError(f"{joint}: pickup footprint must clear other pieces and fixtures by 5 mm")
            placed.extend(footprints[joint])
        if np.any(np.ptp(np.asarray(self.supplies)[:, :2], axis=0) < randomizer.scatter_min_span):
            raise ValueError("pickup centers must span at least 100 mm on both X and Y")
        randomizer._ensure_certified(model, inst)
        randomizer.apply_scene(model, data, inst)
        data.qpos[:] = candidate.qpos
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        metadata = inst.to_metadata()
        metadata["explicit_configuration"] = self.to_dict()
        return randomizer.finalize_state(model, RandomizationState(seed=0, object_states=states, metadata=metadata))

    def to_dict(self) -> dict[str, Any]:
        """Return the exact configuration for JSON export and replay."""
        return asdict(self)
