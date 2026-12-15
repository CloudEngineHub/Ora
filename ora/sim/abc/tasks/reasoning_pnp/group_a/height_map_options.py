"""Explicit, reproducible configuration for native height-map episodes."""

from __future__ import annotations

from typing import Literal, get_args

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

CubeColor = Literal["red", "green", "blue", "amber", "purple", "cyan", "orange", "pink", "lime", "navy"]
CellColor = Literal["red", "green", "blue", "amber", "purple", "slate", "cyan", "orange", "pink", "lime", "navy"]
HeightMapPitch = Literal[80, 90, 100, 82, 84, 86, 88, 92, 94, 96, 98]
HMAP_CUBE_COLORS = get_args(CubeColor)
HMAP_CELL_COLORS = get_args(CellColor)
HMAP_PITCHES_MM = get_args(HeightMapPitch)


class HeightMapSupplyPose(BaseModel):
    """Planar reset pose of one of the six fixed-size cubes, in metres and radians."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    x: float = Field(ge=0.44, le=0.6675)
    y: float = Field(ge=-0.40, le=0.40)
    yaw: float = Field(ge=-np.pi, le=np.pi)


class HeightMapOptions(BaseModel):
    """Authoritative parameters; geometric supply checks also use the compiled scene."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    layout: Literal["square", "row"]
    pitch_mm: HeightMapPitch
    counts: tuple[int, int, int, int]
    cube_color: CubeColor
    cell_colors: tuple[CellColor, CellColor, CellColor, CellColor]
    board_center: tuple[float, float]
    board_yaw: float = Field(ge=-np.pi / 4, le=np.pi / 4)
    supply: tuple[
        HeightMapSupplyPose,
        HeightMapSupplyPose,
        HeightMapSupplyPose,
        HeightMapSupplyPose,
        HeightMapSupplyPose,
        HeightMapSupplyPose,
    ]

    def cell_offsets(self) -> np.ndarray:
        """Return the selected cell centres in the board frame."""
        from ora.sim.abc.tasks.reasoning_pnp.group_a.layout import height_map_cell_offsets

        return np.asarray(height_map_cell_offsets(layout_name=self.layout, pitch_mm=self.pitch_mm))

    def board_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the exact inclusive centre envelope for this layout, pitch and yaw."""
        from ora.sim.abc.tasks.reasoning_pnp.group_a import layout

        c, s = np.cos(self.board_yaw), np.sin(self.board_yaw)
        relative = self.cell_offsets() @ np.array([[c, s], [-s, c]])
        extent = layout.HMAP_CELL_HALF * (abs(c) + abs(s))
        low = np.array(
            [
                layout.WORKSPACE_BOUNDS[0] - relative[:, 0].min() + extent,
                -layout.DESTINATION_Y_LIMIT - relative[:, 1].min() + extent,
            ]
        )
        high = np.array(
            [
                min(
                    layout.WORKSPACE_BOUNDS[1] - relative[:, 0].max() - extent,
                    layout.HMAP_CUBE_X_MAX - relative[:, 0].max(),
                ),
                layout.DESTINATION_Y_LIMIT - relative[:, 1].max() - extent,
            ]
        )
        return low, high

    @model_validator(mode="after")
    def validate_combination(self) -> HeightMapOptions:
        if any(count < 0 or count > 3 for count in self.counts) or sum(self.counts) != 6:
            raise ValueError("Each cell count must be 0..3 and the four counts must sum to six")
        if len(set(self.cell_colors)) != 4 or self.cube_color in self.cell_colors:
            raise ValueError("Four cell colors must be distinct and different from the cube color")
        low, high = self.board_bounds()
        if (
            np.any(low > high)
            or np.any(np.asarray(self.board_center) < low - 1e-12)
            or np.any(np.asarray(self.board_center) > high + 1e-12)
        ):
            raise ValueError(f"Board centre must be within {low.tolist()} to {high.tolist()} for this layout/pitch/yaw")
        return self


def apply_height_map_supply(model, data, options: HeightMapOptions, regions) -> dict:
    """Apply exact supplied poses and reject violations of native scatter constraints."""
    import mujoco

    from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
    from ora.sim.abc.tasks.reasoning_pnp.protocol import (
        _collision_geoms,
        _footprints_collide,
        _geom_footprint,
        object_footprints,
        polygons_overlap,
    )

    joints = layout.HMAP_JOINTS
    for joint, pose in zip(joints, options.supply, strict=True):
        address = int(model.joint(joint).qposadr[0])
        data.qpos[address : address + 7] = [
            pose.x,
            pose.y,
            layout.TABLE_TOP_Z + layout.CUBE_HALF[2],
            np.cos(pose.yaw / 2),
            0,
            0,
            np.sin(pose.yaw / 2),
        ]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    footprints = object_footprints(model, data, joints)
    roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(j).id]]) for j in joints}
    obstacles = [
        _geom_footprint(model, data, int(g))
        for g in _collision_geoms(model)
        if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
    ]
    xmin, xmax, ymin, ymax = layout.WORKSPACE_BOUNDS
    placed = []
    for joint in joints:
        for fp in footprints[joint]:
            if np.any(fp.vertices < [xmin - 1e-12, ymin - 1e-12]) or np.any(fp.vertices > [xmax + 1e-12, ymax + 1e-12]):
                raise ValueError(f"{joint}: entire cube footprint must stay inside {layout.WORKSPACE_BOUNDS}")
            if any(polygons_overlap(fp.vertices, region.vertices(), clearance_m=0.005) for region in regions):
                raise ValueError(f"{joint}: supply must clear every destination cell by 5 mm")
            if any(_footprints_collide(fp, obstacle, 0.005) for obstacle in [*obstacles, *placed]):
                raise ValueError(f"{joint}: supply must clear other cubes and scene obstacles by 5 mm")
        placed.extend(footprints[joint])
    xy = np.array([[p.x, p.y] for p in options.supply])
    if np.any(np.ptp(xy, axis=0) < 0.10 - 1e-12):
        raise ValueError("Supply cube centres must span at least 0.10 m along both X and Y")
    return {
        joint: {
            "pos": data.qpos[int(model.joint(joint).qposadr[0]) : int(model.joint(joint).qposadr[0]) + 3].tolist(),
            "quat": data.qpos[int(model.joint(joint).qposadr[0]) + 3 : int(model.joint(joint).qposadr[0]) + 7].tolist(),
        }
        for joint in joints
    }
