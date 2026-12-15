"""Explicit, validated Equal Towers scene and reset configuration."""

from __future__ import annotations

from itertools import combinations
from typing import Literal

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
from ora.sim.abc.tasks.reasoning_pnp.group_a.scene_builder import build_scene_xml
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    Region,
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    object_footprints,
    polygons_overlap,
)


class PickupConfig(BaseModel):
    """Exact planar pose of one loose block, in metres and degrees."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    x: FiniteFloat = Field(ge=0.44, le=0.6675)
    y: FiniteFloat = Field(ge=-0.4, le=0.4)
    yaw_deg: FiniteFloat = Field(ge=-180, le=180)


class PadConfig(BaseModel):
    """Independent pad geometry and its matching inventory color."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    color: Literal["red", "green", "blue", "amber", "purple", "cyan", "orange", "pink", "lime", "navy"]
    width_mm: int = Field(ge=70, le=150, strict=True)
    length_mm: int = Field(ge=70, le=150, strict=True)
    x: FiniteFloat = Field(ge=0.44, le=0.6675)
    y: FiniteFloat = Field(ge=-0.4, le=0.4)
    yaw_deg: FiniteFloat = Field(ge=-45, le=45)

    def region(self) -> Region:
        """Return the native oriented pad footprint."""
        return Region((self.x, self.y), (self.width_mm / 2000, self.length_mm / 2000), np.deg2rad(self.yaw_deg))


class EqualTowersConfig(BaseModel):
    """All 27 independent controls; blocks are A0, A1, A2, B0, B1."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    pads: tuple[PadConfig, PadConfig]
    blocks: tuple[PickupConfig, PickupConfig, PickupConfig, PickupConfig, PickupConfig]

    @model_validator(mode="after")
    def validate_layout(self):
        """Reject incompatible colors, pad geometry, and pickup footprints."""
        if self.pads[0].color == self.pads[1].color:
            raise ValueError("Pads must have distinct colors so each inventory remains identifiable")
        bounds = np.array(
            [
                [layout.WORKSPACE_BOUNDS[0], layout.WORKSPACE_BOUNDS[2]],
                [layout.WORKSPACE_BOUNDS[1], layout.WORKSPACE_BOUNDS[3]],
            ]
        )
        regions = [pad.region() for pad in self.pads]
        for i, region in enumerate(regions):
            vertices = region.vertices()
            if np.any(vertices < bounds[0] - 1e-12) or np.any(vertices > bounds[1] + 1e-12):
                raise ValueError(f"Pad {i + 1}: entire rotated footprint must fit within the workspace")
        centers = np.array([r.center_xy for r in regions])
        required = sum(np.linalg.norm(r.half_xy) for r in regions) + layout.EQT_PATCH_CLEARANCE_M
        if np.linalg.norm(centers[0] - centers[1]) < required - 1e-12:
            raise ValueError("Pad bounding circles require 30 mm clearance, as in native generation")
        footprints = [Region((b.x, b.y), (0.02, 0.02), np.deg2rad(b.yaw_deg)).vertices() for b in self.blocks]
        for i, vertices in enumerate(footprints):
            if np.any(vertices < bounds[0] - 1e-12) or np.any(vertices > bounds[1] + 1e-12):
                raise ValueError(f"Block {i + 1}: entire rotated pickup footprint must fit within the workspace")
            if any(polygons_overlap(vertices, r.vertices(), clearance_m=0.005) for r in regions):
                raise ValueError(f"Block {i + 1}: pickup footprint needs 5 mm clearance from both pads")
        for i, j in combinations(range(5), 2):
            if polygons_overlap(footprints[i], footprints[j], clearance_m=0.005):
                raise ValueError(f"Blocks {i + 1} and {j + 1}: pickup footprints need 5 mm clearance")
        if np.any(np.ptp([[b.x, b.y] for b in self.blocks], axis=0) < 0.10 - 1e-12):
            raise ValueError("Pickup centers must span at least 100 mm on each workspace axis")
        return self

    def instance(self, seed: int = 0) -> layout.Instance:
        """Use the native goal, references, and exact prompt generator."""
        return layout.equal_towers_from_geometry(
            seed,
            [p.region().half_xy for p in self.pads],
            [[p.x, p.y] for p in self.pads],
            [np.deg2rad(p.yaw_deg) for p in self.pads],
            [p.color for p in self.pads],
        )

    def scene_xml(self) -> str:
        """Compile explicit pad dimensions through the native scene builder."""
        return build_scene_xml(layout.equal_towers_scene(patch_halves=tuple(p.region().half_xy for p in self.pads)))

    def apply(self, model, data, randomizer, *, seed: int = 0) -> RandomizationState:
        """Validate the exact reset against native fixtures and apply without resampling."""
        for i, group in enumerate("ab"):
            if not np.allclose(
                model.geom(f"eqt_p{group}_mark").size[:2], self.pads[i].region().half_xy, rtol=0, atol=1e-12
            ):
                raise ValueError("Compiled pad dimensions differ from requested configuration; compile scene_xml first")
        instance = self.instance(seed)
        joints = layout.EQT_A_JOINTS + layout.EQT_B_JOINTS
        poses = {
            j: layout._pose(b.x, b.y, layout.TABLE_TOP_Z + (0.01 if i < 3 else 0.015), yaw=np.deg2rad(b.yaw_deg))
            for i, (j, b) in enumerate(zip(joints, self.blocks, strict=True))
        }
        candidate = mujoco.MjData(model)
        candidate.qpos[:] = data.qpos
        for joint, pose in poses.items():
            adr = int(model.joint(joint).qposadr[0])
            candidate.qpos[adr : adr + 7] = [*pose["pos"], *pose["quat"]]
        mujoco.mj_forward(model, candidate)
        footprints = object_footprints(model, candidate, joints)
        owned = {fp.geom_id for group in footprints.values() for fp in group}
        obstacles = [_geom_footprint(model, candidate, int(g)) for g in _collision_geoms(model) if g not in owned]
        for joint, group in footprints.items():
            if any(_footprints_collide(fp, obstacle, 0.005) for fp in group for obstacle in obstacles):
                raise ValueError(f"{joint}: pickup collides with a native robot or fixture (5 mm clearance)")
        randomizer._ensure_certified(model, instance)
        randomizer.apply_scene(model, data, instance)
        data.qpos[:] = candidate.qpos
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        metadata = instance.to_metadata()
        metadata["explicit_configuration"] = self.model_dump(mode="json")
        return randomizer.finalize_state(model, RandomizationState(seed=seed, object_states=poses, metadata=metadata))

    @classmethod
    def from_state(cls, state: RandomizationState) -> EqualTowersConfig:
        """Resolve every control from a sampled or explicitly generated native state."""
        if "explicit_configuration" in state.metadata:
            return cls.model_validate(state.metadata["explicit_configuration"])
        goal = state.metadata["goal"]
        pads = [
            dict(
                color=goal["colors"][i],
                width_mm=round(goal[f"patch_{g}_half"][0] * 2000),
                length_mm=round(goal[f"patch_{g}_half"][1] * 2000),
                x=goal[f"patch_{g}"][0],
                y=goal[f"patch_{g}"][1],
                yaw_deg=np.rad2deg(goal[f"patch_{g}_yaw"]),
            )
            for i, g in enumerate("ab")
        ]
        blocks = []
        for joint in layout.EQT_A_JOINTS + layout.EQT_B_JOINTS:
            pose = state.object_states[joint]
            q = pose["quat"]
            blocks.append(dict(x=pose["pos"][0], y=pose["pos"][1], yaw_deg=np.rad2deg(2 * np.arctan2(q[3], q[0]))))
        return cls(pads=pads, blocks=blocks)
