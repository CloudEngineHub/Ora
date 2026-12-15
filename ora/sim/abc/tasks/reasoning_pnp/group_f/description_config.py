"""Deterministic explicit configurations for Build from a Description."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import permutations
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_f import task_097_build_from_description as task
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    object_footprints,
    polygons_overlap,
)


@dataclass(frozen=True)
class DescriptionConfig:
    """Complete explicit geometry, puzzle, and supply configuration.

    Attributes:
        block_edge_mm: Selected compiled block edge in millimetres, including fractional values.
        board_shift_y: Selected lateral board shift in metres.
        witness_cells: Four distinct cell indices, in red/green/blue/amber order.
        constraints: Three or four named directional relations as index/index/token triples.
        supply_xy_yaw: Four supply poses in identity order, in metres/metres/radians.
    """

    block_edge_mm: float
    board_shift_y: float
    witness_cells: tuple[int, ...]
    constraints: tuple[tuple[int, int, str], ...]
    supply_xy_yaw: tuple[tuple[float, float, float], ...]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> DescriptionConfig:
        """Parse a complete configuration without coercing or substituting choices."""
        expected = {"block_edge_mm", "board_shift_y", "witness_cells", "constraints", "supply_xy_yaw"}
        if set(value) != expected:
            raise ValueError(f"configuration fields must be exactly {sorted(expected)}")
        config = cls(
            value["block_edge_mm"],
            value["board_shift_y"],
            tuple(value["witness_cells"]),
            tuple(tuple(c) for c in value["constraints"]),
            tuple(tuple(p) for p in value["supply_xy_yaw"]),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if type(self.block_edge_mm) not in (int, float) or self.block_edge_mm not in task._VARIANT_EDGES_MM:
            raise ValueError(f"block_edge_mm must be one of {task._VARIANT_EDGES_MM}")
        if type(self.board_shift_y) not in (int, float) or self.board_shift_y not in task._BOARD_SHIFTS_Y:
            raise ValueError(f"board_shift_y must be one of {task._BOARD_SHIFTS_Y} metres")
        if (
            len(self.witness_cells) != 4
            or len(set(self.witness_cells)) != 4
            or any(type(i) is not int or not 0 <= i < 6 for i in self.witness_cells)
        ):
            raise ValueError("witness_cells must contain four distinct indices from 0 through 5")
        if len(self.constraints) not in (3, 4):
            raise ValueError("select exactly three or four directional clues")
        positions = [task._CELLS[i] for i in self.witness_cells]
        canonical = set()
        for constraint in self.constraints:
            if len(constraint) != 3:
                raise ValueError("each clue must contain first index, second index and relation")
            a, b, rel = constraint
            if (
                type(a) is not int
                or type(b) is not int
                or a not in range(4)
                or b not in range(4)
                or a == b
                or rel not in task._REL_TEXT
            ):
                raise ValueError(f"invalid clue: {constraint}")
            if not task._relation_holds(positions[a], positions[b], rel, self.block_edge_mm / 2000 + 1e-6):
                raise ValueError(f"clue {constraint} is not satisfied by the selected witness")
            key = (a, b, rel) if rel in ("left", "behind") else (b, a, task._CONVERSE[rel])
            if key in canonical:
                raise ValueError("duplicate clue or equivalent converse clue")
            canonical.add(key)
        poses = np.asarray(self.supply_xy_yaw, dtype=float)
        if poses.shape != (4, 3) or not np.isfinite(poses).all():
            raise ValueError("supply_xy_yaw must contain four finite (x, y, yaw) triples")
        if np.any(np.abs(poses[:, 2]) > np.pi):
            raise ValueError("supply yaw must be within [-pi, pi] radians")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_explicit(model: mujoco.MjModel, data: mujoco.MjData, config: DescriptionConfig) -> RandomizationState:
    """Apply exact validated choices; reject invalid native reset geometry without resampling.

    Use a fresh model/data pair. Compiled block size must match the configuration.
    The native reference certification, scatter footprint constraints, minimum-clue
    supply assignment, and reset-relative reward semantics are preserved.
    """
    config.validate()
    half = task.compiled_block_half(model)
    if not np.allclose(half, config.block_edge_mm / 2000, rtol=0, atol=1e-12):
        raise ValueError("selected block size does not match the compiled scene")
    cells = [(x, y + config.board_shift_y) for x, y in task._CELLS]
    sample = {
        "cells": cells,
        "positions": [cells[i] for i in config.witness_cells],
        "constraints": config.constraints,
        "board_shift_y": config.board_shift_y,
    }
    inst = task._instance_from_sample(0, half, sample)
    randomizer = task.Randomizer()
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    randomizer.apply_scene(model, data, inst)
    poses = {
        joint: task.pose(x, y, task.z_on_table(half[2]), yaw=yaw)
        for joint, (x, y, yaw) in zip(task.MOVABLE_JOINTS, config.supply_xy_yaw, strict=True)
    }
    randomizer._apply_states(model, data, poses)
    mujoco.mj_forward(model, data)
    footprints = object_footprints(model, data, task.MOVABLE_JOINTS)
    xmin, xmax, ymin, ymax = randomizer.SUPPLY_BOUNDS
    regions = randomizer.destination_regions(inst)
    movable_roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(j).id]]) for j in task.MOVABLE_JOINTS}
    obstacles = [
        _geom_footprint(model, data, int(g))
        for g in _collision_geoms(model)
        if int(model.body_rootid[model.geom_bodyid[g]]) not in movable_roots
    ]
    placed = []
    for name, object_shapes in footprints.items():
        for fp in object_shapes:
            if not np.all(
                (fp.vertices[:, 0] >= xmin)
                & (fp.vertices[:, 0] <= xmax)
                & (fp.vertices[:, 1] >= ymin)
                & (fp.vertices[:, 1] <= ymax)
            ):
                raise ValueError(f"{name}: full rotated footprint must fit X [0.46,0.65], Y [-0.32,0.32] m")
            if any(polygons_overlap(fp.vertices, region.vertices(), clearance_m=0.008) for region in regions):
                raise ValueError(f"{name}: supply footprint must clear witness destinations by 8 mm")
            if any(_footprints_collide(fp, other, 0.008) for other in [*obstacles, *placed]):
                raise ValueError(f"{name}: supply footprint must clear objects and fixtures by 8 mm")
        placed.extend(object_shapes)
    xy = np.asarray(config.supply_xy_yaw)[:, :2]
    if np.any(np.ptp(xy, axis=0) < 0.10):
        raise ValueError("supply positions must span at least 0.10 m on both axes")

    def count(order):
        return task.reset_constraint_counts(
            {j: xy[order[k]] for k, j in enumerate(task.MOVABLE_JOINTS)}, config.constraints, half[0]
        )

    if count(range(4)) != min(count(order) for order in permutations(range(4))):
        raise ValueError(
            "supply identity assignment must minimize initially satisfied coarse and full-margin clues "
            "over its 24 permutations"
        )
    randomizer._ensure_certified(model, inst)
    metadata = inst.to_metadata()
    metadata["explicit_configuration"] = config.to_dict()
    state = randomizer.finalize_state(model, RandomizationState(seed=0, object_states=poses, metadata=metadata))
    evaluator = task.Evaluator(model=model, spec=None)
    evaluator.configure_from_randomization(model, state)
    if evaluator.evaluate_qpos_batch(data.qpos[None]).success[0]:
        raise ValueError("explicit supply configuration must start unsolved under the default coarse profile")
    return state
