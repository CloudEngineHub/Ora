"""Explicit half-turn configurations with native geometry, scatter constraints and replay."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp import protocol
from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
from ora.sim.abc.tasks.reasoning_pnp.group_a.randomizers import HalfTurnRandomizer
from ora.sim.abc.tasks.reasoning_pnp.group_a.scene_builder import build_scene_xml


@dataclass(frozen=True)
class HalfTurnConfiguration:
    """Authoritative explicit selections; supply rows contain world X, Y and yaw in radians."""

    rule: str
    source_cells: tuple[int, int, int]
    colors: tuple[str, str, str]
    board_offset: tuple[float, float]
    cube_side_mm: float
    supply: tuple[tuple[float, float, float], ...]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> HalfTurnConfiguration:
        """Validate JSON selections without resampling, rounding or substituting values."""
        fields = {"rule", "source_cells", "colors", "board_offset", "cube_side_mm", "supply"}
        if not isinstance(value, dict) or set(value) != fields:
            raise ValueError(f"configuration requires exactly {sorted(fields)}")
        rules = {r.name: r for r in layout.GRID_TASKS["halfturn"].rules}
        if value["rule"] not in rules:
            raise ValueError(f"rule must be one of {list(rules)}")
        cells = value["source_cells"]
        if (
            not isinstance(cells, (list, tuple))
            or len(cells) != 3
            or any(type(c) is not int or not 0 <= c < 6 for c in cells)
        ):
            raise ValueError("source_cells must contain three distinct integer indices from 0 through 5")
        if len(set(cells)) != 3:
            raise ValueError("the three clue cells must be distinct")
        colors = value["colors"]
        if (
            not isinstance(colors, (list, tuple))
            or len(colors) != 3
            or any(c not in layout.GRID_OBJECT_COLORS for c in colors)
        ):
            raise ValueError(f"colors must be three distinct choices from {layout.GRID_OBJECT_COLORS}")
        if len(set(colors)) != 3:
            raise ValueError("the three clue/answer colors must be distinct")
        side = value["cube_side_mm"]
        if isinstance(side, bool) or side not in layout.GRID_EXPLICIT_SIDES_MM:
            raise ValueError(f"cube_side_mm must be one of {layout.GRID_EXPLICIT_SIDES_MM}")
        try:
            offset = np.asarray(value["board_offset"], dtype=float)
            supply = np.asarray(value["supply"], dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("board_offset and supply must contain finite numeric values") from error
        if offset.shape != (2,) or not np.isfinite(offset).all():
            raise ValueError("board_offset must contain two finite metre values")
        if tuple(offset) not in layout._grid_shift_options(rules[value["rule"]], side / 2000):
            raise ValueError("board_offset must be a valid 5 mm grid shift for the selected rule and cube size")
        if supply.shape != (3, 3) or not np.isfinite(supply).all():
            raise ValueError("supply must contain three finite [x_m, y_m, yaw_rad] rows")
        if np.any(np.abs(supply[:, 2]) > np.pi):
            raise ValueError("each supply yaw must be between -pi and +pi radians, inclusive")
        return cls(value["rule"], tuple(cells), tuple(colors), tuple(offset), side, tuple(map(tuple, supply)))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable exact resolved configuration."""
        return dict(
            rule=self.rule,
            source_cells=list(self.source_cells),
            colors=list(self.colors),
            board_offset=list(self.board_offset),
            cube_side_mm=self.cube_side_mm,
            supply=[list(row) for row in self.supply],
        )

    def instance(self) -> layout.Instance:
        """Generate native prompt, targets and references from the explicit choices."""
        # Validate direct dataclass construction as well as JSON requests.
        config = self.from_dict(self.to_dict())
        gdef = layout.GRID_TASKS["halfturn"]
        rule = next(r for r in gdef.rules if r.name == config.rule)
        half = (config.cube_side_mm / 2000,) * 3
        inst = layout._grid_instance_from_parts(
            gdef,
            0,
            half,
            rule,
            tuple(rule.sources[i] for i in config.source_cells),
            config.board_offset,
            list(config.colors),
        )
        inst.goal["explicit_configuration"] = config.to_dict()
        return inst


def half_turn_options() -> dict[str, Any]:
    """Expose complete finite options and continuous ranges, including native dependencies."""
    return {
        "rules": [
            {
                "name": r.name,
                "prompt": r.text,
                "source_cells": r.sources,
                "shifts_by_size": {
                    str(size): layout._grid_shift_options(r, size / 2000) for size in layout.GRID_EXPLICIT_SIDES_MM
                },
            }
            for r in layout.GRID_TASKS["halfturn"].rules
        ],
        "colors": layout.GRID_OBJECT_COLORS,
        "cube_sides_mm": layout.GRID_EXPLICIT_SIDES_MM,
        "supply_bounds_m": layout.GRID_SUPPLY_BOUNDS,
        "supply_yaw_rad": [-float(np.pi), float(np.pi)],
        "clearance_m": HalfTurnRandomizer.scatter_clearance_m,
        "min_span_xy_m": HalfTurnRandomizer.scatter_min_span,
        "profile": "reasoning_pnp_placement_v2",
    }


def explicit_half_turn_scene(config: HalfTurnConfiguration) -> str:
    """Compile the requested cube size directly, without mapping to a scene seed."""
    config.instance()
    scene = layout.grid_scene("halfturn")
    half = (config.cube_side_mm / 2000,) * 3
    return build_scene_xml(replace(scene, boxes=tuple(replace(box, half=half) for box in scene.boxes)))


def reset_explicit_half_turn(model: Any, data: Any, config: HalfTurnConfiguration) -> RandomizationState:
    """Apply exact choices, rejecting supply layouts that native scatter would reject.

    Call on a freshly compiled/reset scene. Failed configurations raise ValueError;
    callers must discard the scene rather than present it as a successful reset.
    """
    inst = config.instance()
    for body in layout.GRID_CLUE_BODIES + layout.GRID_ANSWER_BODIES:
        if not np.allclose(model.geom_size[model.geom(f"{body}_col").id], inst.goal["cube_half"], atol=1e-9, rtol=0):
            raise ValueError("selected cube size does not match the compiled native scene")
    randomizer = HalfTurnRandomizer()
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    randomizer.apply_scene(model, data, inst)
    states = {}
    for joint, (x, y, yaw) in zip(layout.GRID_ANSWER_JOINTS, config.supply, strict=True):
        address = int(model.joint(joint).qposadr[0])
        pose = [x, y, layout.z_on_table(config.cube_side_mm / 2000), np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        data.qpos[address : address + 7] = pose
        states[joint] = {"pos": pose[:3], "quat": pose[3:]}
    mujoco.mj_forward(model, data)
    footprints = protocol.object_footprints(model, data, layout.GRID_ANSWER_JOINTS)
    object_geom_ids = {fp.geom_id for fps in footprints.values() for fp in fps}
    obstacles = [
        protocol._geom_footprint(model, data, int(g))
        for g in protocol._collision_geoms(model)
        if int(g) not in object_geom_ids
    ]
    xmin, xmax, ymin, ymax = layout.GRID_SUPPLY_BOUNDS
    placed = []
    for joint, fps in footprints.items():
        for fp in fps:
            x, y = fp.vertices.T
            if not np.all((x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)):
                raise ValueError(
                    f"{joint}: whole rotated footprint must stay within supply bounds {layout.GRID_SUPPLY_BOUNDS}"
                )
            if any(
                protocol.polygons_overlap(fp.vertices, region.vertices(), clearance_m=randomizer.scatter_clearance_m)
                for region in randomizer.destination_regions(inst)
            ):
                raise ValueError(f"{joint}: supply footprint intrudes into an empty target region")
            if any(
                protocol._footprints_collide(fp, other, randomizer.scatter_clearance_m) for other in obstacles + placed
            ):
                raise ValueError(f"{joint}: supply collides with a fixture or cube (5 mm clearance required)")
        placed.extend(fps)
    span = np.ptp(np.asarray(config.supply)[:, :2], axis=0)
    if np.any(span < randomizer.scatter_min_span):
        raise ValueError("supply centers must span at least 0.10 m along both X and Y")
    randomizer._ensure_certified(model, inst)
    metadata = inst.to_metadata()
    metadata["explicit_configuration"] = deepcopy(config.to_dict())
    return randomizer.finalize_state(model, RandomizationState(seed=0, object_states=states, metadata=metadata))
