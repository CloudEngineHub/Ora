"""Place Relative to Reference Blocks.

Two immovable reference blocks sit on a 3x3 grid; three movable blocks must each be
placed at the grid cell given by a per-seed spatial instruction relative to one
reference ("one cell to the right of the red block", "two cells behind the blue
block", ...). Directions are those of the native top view, seen from the robot:
left / right across the table, behind = farther from the robot (+x), in front =
closer (-x). Success = each movable block within tolerance of its instructed cell,
on the table, released.

Seed diversity: ``instance(seed)`` samples the grid's position on the table, the
five block colours (two references, three movable), the reference cells, and three
instructions (reference, direction, one or two cells). The ``Randomizer`` reposes
the nine cell decals and the two WELDED reference blocks via ``model.body_pos`` and
recolours all five blocks via ``model.mat_rgba``, within fixed topology
(GPU-batchable). Pickup scatter of the movable blocks is additive on top.

Scene variants: ``Randomizer.scene_xml(seed)`` compiles the five blocks with a
36–44 mm footprint and a 20–30 mm height, each from ten candidates. Cell decals
are 4 mm wider than the block. The randomizer reads both sizes back from the compiled model.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_f.castle_route import PIECE_PALETTE
from ora.sim.abc.tasks.reasoning_pnp.group_f.common import (
    COLORS,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    Region,
    SceneDef,
    TaskRandomizer,
    on_table,
    pose,
    region_marker,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_f.scene_builder import build_scene_xml

STEM = "place_relative"
NAME = f"reasoning_pnp_f_{STEM}"

_CX, _CY = 0.55, 0.00  # registry grid centre
_PITCH = 0.065
_GRID_Y = (-0.14, 0.14)
_CELL_KEYS = tuple((r, c) for r in range(3) for c in range(3))


def _cell_xy(center: tuple[float, float], rc: tuple[int, int]) -> tuple[float, float]:
    """Native top-view grid: row 0 is +X (behind), column 0 is +Y (left)."""

    return (center[0] + (1 - rc[0]) * _PITCH, center[1] + (1 - rc[1]) * _PITCH)


_BLOCK_HALF = (0.02, 0.02, 0.0125)  # 40 x 40 x 25 mm in the registry scene
_VARIANT_EDGES_MM = (36, 37, 38, 39, 40, 40.4, 41, 42, 43, 44)
_VARIANT_HEIGHTS_MM = (20, 21, 22, 23, 24, 25, 26, 27, 28, 30)
_CELL_MARGIN = 0.004  # cell decal half-extent beyond the block's half-edge
_BLOCK_MASS = 0.05

_PALETTE = (*PIECE_PALETTE, "white")
_REF_BODIES = (f"s30f_{STEM}_ref0", f"s30f_{STEM}_ref1")
MOVABLE_JOINTS = tuple(f"s30f_{STEM}_m{k}_joint" for k in range(3))
_MOVABLE_BODIES = tuple(f"s30f_{STEM}_m{k}" for k in range(3))
_CELL_MARKERS = {rc: f"s30f_marker_cell_{rc[0]}{rc[1]}" for rc in _CELL_KEYS}
_SUPPLY_XY = ((0.46, -0.26), (0.60, -0.26), (0.74, -0.26))

_DIRS = {"right": (0, 1), "left": (0, -1), "behind": (-1, 0), "front": (1, 0)}
_DIR_TEXT = {"right": "to the right of", "left": "to the left of", "behind": "behind", "front": "in front of"}
_COUNT_TEXT = {1: "one cell", 2: "two cells"}
_PLACE_TOL = 0.02
_REFERENCE_SETTLE_SECONDS = 2.0
_MAX_DRIFT_M = 0.003


def _scene(seed: int | None = None) -> SceneDef:
    """Return the registry scene, or the variant whose blocks have the seed's size."""

    if seed is None:
        half = _BLOCK_HALF
    else:
        edge = _VARIANT_EDGES_MM[int(seed) % len(_VARIANT_EDGES_MM)]
        height = _VARIANT_HEIGHTS_MM[(int(seed) // len(_VARIANT_EDGES_MM)) % len(_VARIANT_HEIGHTS_MM)]
        half = (edge / 2000.0, edge / 2000.0, height / 2000.0)
    cell_half = (half[0] + _CELL_MARGIN, half[1] + _CELL_MARGIN)
    boxes = []
    # Welded reference blocks (repositioned and recoloured per seed in the randomizer).
    for name, rc in zip(_REF_BODIES, ((0, 0), (2, 2))):
        boxes.append(Box(name, None, half, "", _BLOCK_MASS, _cell_xy((_CX, _CY), rc)))
    for k in range(3):
        boxes.append(Box(_MOVABLE_BODIES[k], MOVABLE_JOINTS[k], half, "", _BLOCK_MASS, _SUPPLY_XY[k]))
    markers = "".join(
        region_marker(f"cell_{r}{c}", _cell_xy((_CX, _CY), (r, c)), cell_half, "slate") for r, c in _CELL_KEYS
    )
    return SceneDef(STEM, f"yam_reasoning_pnp_f_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def _sample_instructions(rng: random.Random) -> dict[str, Any]:
    """Sample reference cells and three relative instructions on the 3x3 grid."""

    for _ in range(2000):
        ref_cells = rng.sample(list(_CELL_KEYS), 2)
        occupied = set(ref_cells)
        targets: list[tuple[int, int]] = []
        instrs: list[tuple[int, str, int]] = []
        for _m in range(3):
            for _try in range(40):
                ref = rng.randrange(2)
                dname = rng.choice(list(_DIRS))
                count = rng.choice((1, 1, 2))
                dr, dc = _DIRS[dname]
                tr, tc = ref_cells[ref][0] + count * dr, ref_cells[ref][1] + count * dc
                if (tr, tc) in _CELL_KEYS and (tr, tc) not in occupied:
                    occupied.add((tr, tc))
                    targets.append((tr, tc))
                    instrs.append((ref, dname, count))
                    break
            else:
                break
        if len(targets) == 3:
            return {"ref_cells": ref_cells, "targets": targets, "instrs": instrs}
    raise RuntimeError("place_relative: could not sample a valid instance")


def _sample(seed: int, block_half: tuple[float, float, float]) -> dict[str, Any]:
    """Deterministically sample colours, grid centre, reference cells and instructions."""

    s = _sample_instructions(random.Random(10_000 + int(seed)))
    colors = random.Random(99_100 + int(seed)).sample(_PALETTE, 5)
    grid_rng = random.Random(99_200 + int(seed))
    reach = _PITCH + block_half[0]
    x_lo, x_hi = TaskRandomizer.SUPPLY_BOUNDS[0] + reach, TaskRandomizer.SUPPLY_BOUNDS[1] - reach
    center = (round(grid_rng.uniform(x_lo, x_hi), 4), round(grid_rng.uniform(*_GRID_Y), 4))
    return {**s, "ref_colors": colors[:2], "movable_colors": colors[2:], "center": center}


def instance(
    seed: int, block_half: tuple[float, float, float] = _BLOCK_HALF, *, configuration: dict[str, Any] | None = None
) -> Instance:
    """Build the episode for ``seed`` with the compiled block half-extents.

    Args:
        seed: Episode seed.
        block_half: Compiled half-extents shared by the five blocks.
        configuration: Complete explicit configuration, or seeded sampling when absent.

    Returns:
        The seeded instance.
    """

    block_half = tuple(float(v) for v in block_half)
    if configuration is None:
        s = _sample(seed, block_half)
    else:
        from ora.sim.abc.tasks.reasoning_pnp.group_f.place_relative_config import resolve_configuration

        resolved = resolve_configuration(configuration)
        expected = (resolved["edge_mm"] / 2000, resolved["edge_mm"] / 2000, resolved["height_mm"] / 2000)
        if not np.allclose(block_half, expected, rtol=0, atol=1e-12):
            raise ValueError("Explicit dimensions must match the compiled block geometry")
        s = {
            "center": resolved["grid_center"],
            "ref_cells": resolved["reference_cells"],
            "ref_colors": resolved["colors"][:2],
            "movable_colors": resolved["colors"][2:],
            "instrs": [(i["reference"], i["direction"], i["cells"]) for i in resolved["instructions"]],
            "targets": resolved["target_cells"],
        }
    center = s["center"]
    ref_xy = [_cell_xy(center, rc) for rc in s["ref_cells"]]
    target_xy = [list(_cell_xy(center, t)) for t in s["targets"]]
    z = z_on_table(block_half[2])
    ref = {MOVABLE_JOINTS[k]: pose(target_xy[k][0], target_xy[k][1], z) for k in range(3)}

    phrases = []
    for k in range(3):
        ref_index, dname, count = s["instrs"][k]
        phrases.append(
            f"the {s['movable_colors'][k]} block {_COUNT_TEXT[count]} {_DIR_TEXT[dname]} "
            f"the {s['ref_colors'][ref_index]} block"
        )
    prompt = (
        "On the grid, place " + "; ".join(phrases) + ". Directions are seen from the robot: behind means "
        "farther from the robot and in front means closer. Let go so each block rests on the table."
    )
    marker_bodies = {_CELL_MARKERS[rc]: [*_cell_xy(center, rc), TABLE_TOP_Z + 0.001] for rc in _CELL_KEYS}
    goal = {
        "kind": "place_relative",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "grid_center": list(center),
        "ref_colors": list(s["ref_colors"]),
        "ref_positions": {color: list(xy) for color, xy in zip(s["ref_colors"], ref_xy, strict=True)},
        "instructions": [
            {"color": s["movable_colors"][k], "reference": s["ref_colors"][i], "direction": d, "cells": n}
            for k, (i, d, n) in enumerate(s["instrs"])
        ],
        "targets": target_xy,
        "colors": list(s["movable_colors"]),
        "marker_bodies": marker_bodies,
        "block_half": list(block_half),
        "place_tol_m": _PLACE_TOL,
        "table_top_z": TABLE_TOP_Z,
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


def compiled_block_half(model) -> tuple[float, float, float]:
    """Read the half-extents shared by the five compiled blocks."""

    halves = {
        tuple(float(v) for v in model.geom_size[model.geom(f"{body}_col").id])
        for body in (*_REF_BODIES, *_MOVABLE_BODIES)
    }
    if len(halves) != 1:
        raise ValueError(f"place_relative expects five identical blocks, compiled {sorted(halves)}")
    return halves.pop()


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("place_tol_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return MOVABLE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._targets = np.asarray(goal["targets"], dtype=np.float64)
        self._block_half = np.asarray(goal["block_half"], dtype=np.float64)
        compiled = compiled_block_half(self.model)
        if not np.allclose(self._block_half, compiled, rtol=0.0, atol=1e-9):
            raise ValueError(f"place_relative goal block {self._block_half.tolist()} differs from {compiled}")
        self._tol = float(goal["place_tol_m"])
        self._table_z = float(goal["table_top_z"])
        self._fixed_boxes = None
        if self._placement_is_tier:
            reference_xy = np.asarray(list(goal["ref_positions"].values()), dtype=np.float64)
            reference_pos = np.column_stack(
                (reference_xy, np.full(len(reference_xy), self._table_z + self._block_half[2]))
            )
            self._fixed_boxes = (reference_pos, np.zeros(len(reference_pos)), self._block_half)

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_placed = np.zeros(batch, np.int64)
        for b in range(batch):
            eligible = self._placement_nonpenetrating(
                positions[b], yaws[b], self._block_half, fixed_boxes=self._fixed_boxes, quats=quats[b]
            )
            placed = 0
            for k in range(positions.shape[1]):
                p = positions[b, k]
                xy_ok = float(np.linalg.norm(p[:2] - self._targets[k])) <= self._tol
                table_ok = bool(on_table(p[2], float(self._block_half[2]), self._table_z))
                if xy_ok and table_ok and eligible[k] and not grasped[b, k]:
                    placed += 1
            n_placed[b] = placed
            goal_now[b] = bool(placed == positions.shape[1] and released[b])
            shaping[b] = placed / positions.shape[1]
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"num_placed": n_placed}


class Randomizer(TaskRandomizer):
    SAMPLED_GOAL_KEYS = (
        "grid_center",
        "ref_colors",
        "ref_positions",
        "instructions",
        "targets",
        "colors",
        "block_half",
        "place_tol_m",
    )
    STEM = STEM
    GENERATOR = staticmethod(instance)
    LOOSE_JOINTS = MOVABLE_JOINTS

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene whose blocks and cells have the seed's size."""

        return build_scene_xml(_scene(seed))

    def make_instance(self, model, seed: int) -> Instance:
        return instance(seed, compiled_block_half(model))

    def destination_regions(self, inst: Instance) -> tuple[Region, ...]:
        half = _PITCH + inst.goal["block_half"][0] + _CELL_MARGIN
        return (Region(tuple(inst.goal["grid_center"]), (half, half)),)

    def apply_scene(self, model, data, inst: Instance) -> None:
        super().apply_scene(model, data, inst)
        z = z_on_table(inst.goal["block_half"][2])
        for body, color in zip(_REF_BODIES, inst.goal["ref_colors"], strict=True):
            model.body_pos[model.body(body).id] = [*inst.goal["ref_positions"][color], z]
            model.mat_rgba[model.material(f"{body}_mat").id] = COLORS[color]
        for body, color in zip(_MOVABLE_BODIES, inst.goal["colors"], strict=True):
            model.mat_rgba[model.material(f"{body}_mat").id] = COLORS[color]


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "099",
    "source_spec_name": "Place Relative to Reference Blocks",
    "max_chunks": 20,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Each of the three movable blocks is within 30 mm of the grid cell named by its per-seed relative "
        "instruction (one or two cells left, right, behind or in front of a reference block), on the table, "
        "released."
    ),
    "reward_definition": (
        "Placement v2: each required color earns 0.1 within 30 mm, 0.2 within 15 mm, "
        "or 0.3 within 5 mm of its instructed cell, highest tier only; maximum 0.9. "
        "Each precision tier normalizes remaining work against the recorded reset. "
        "Table support, nonpenetration and release apply per placement, so manipulating another piece does not "
        "erase completed placements. Legacy retains the original target geometry and maximum reward 1."
    ),
    "simplifications": (
        "A 3x3 grid with 65 mm pitch defines cell offsets in the native top view (behind = +X, "
        "right = -Y). Grid position, the five block colors, reference cells and three instructions "
        "of one or two cells vary per seed. Reference bodies and cell decals are reposed from the "
        "instance; supplies scatter outside the grid. Placement tolerance is 30 mm."
    ),
    "seed_params": "grid position; block colors; reference cells; relative instructions; loose supply XY/yaw.",
    "randomization_protocol": {
        "seeds": list(range(20)),
        "topology": "fixed",
        "object_count": "fixed",
        "supply_bounds": list(Randomizer.SUPPLY_BOUNDS),
        "clearance_m": Randomizer.scatter_clearance_m,
        "min_span_xy": list(Randomizer.scatter_min_span),
        "placement": "full-area footprint rejection, applied to data.qpos",
        "varying_axes": [
            "grid position",
            "reference and movable block colors",
            "reference cells",
            "relative instructions and distances",
            "loose supply XY/yaw",
        ],
        "scene_variants": "Randomizer.scene_xml(seed): ten footprint edges (36–44 mm) × ten heights (20–30 mm).",
        "fixed_axes": {
            "count": "The reasoning puzzle uses a fixed physical inventory; optional roles never remove bodies.",
            "region_yaw": (
                "Directions are the robot's view; a rotated grid would put one-cell neighbours off the "
                "named direction, so the grid only translates."
            ),
            "scale": "The registry scene uses 40 x 40 x 25 mm blocks; compiled scene variants carry the size axis.",
            "grid_frame": "The marked 3x3 grid and direction frame define the task; its position and cells vary.",
        },
    },
}
