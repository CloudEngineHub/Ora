"""Extend a Growing Sequence.

Three welded example groups, read left to right, follow a counting rule drawn
from four families: grow by one from one or from two, shrink by one, or grow by
two. Seven loose cubes supply the next group, which goes into the answer patch
at the right end of the row of patches; the prompt does not state the count.
All three example patches have the same size, so only the cubes show the
counts. Example colors, supply color and the whole layout's position vary.
Welded unused example bodies stay hidden below the table. Scoring requires the
exact count of separated, non-overlapping footprints inside the answer patch and
all visible leftovers supported in the workspace outside every patch.
"""

from __future__ import annotations

from itertools import permutations
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations
from ora.sim.abc.tasks.reasoning_pnp.group_a.layout import _schedule
from ora.sim.abc.tasks.reasoning_pnp.group_e.common import (
    COLORS,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    ScatterRandomizer,
    SceneDef,
    apply_body_positions,
    apply_colors,
    fully_inside_rect,
    fully_outside_rect,
    marker_poses,
    offset,
    pose,
    region_marker,
    supported_in_workspace,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.protocol import Region

STEM = "extend_growing"
NAME = f"reasoning_pnp_e_{STEM}"

_CUBE_HALF = (0.015, 0.015, 0.015)  # 30 mm cubes
_CUBE_MASS = 0.03

# Counting families: three example counts, left to right, and the next count.
COUNT_FAMILIES: dict[str, tuple[tuple[int, int, int], int]] = {
    "grow_by_one_from_one": ((1, 2, 3), 4),
    "grow_by_one_from_two": ((2, 3, 4), 5),
    "shrink_by_one": ((4, 3, 2), 1),
    "grow_by_two": ((1, 3, 5), 7),
}
_FAMILY_NAMES = tuple(COUNT_FAMILIES)

# Welded example pool: nine cubes, enough for the largest family (1 + 3 + 5).
_N_DEMO = 9
_GROUP_CAPACITY = 5
_DEMO_PITCH = 0.032
_ROW_X = 0.565
# Example patches and the answer patch sit left to right (camera left is +y).
_DEMO_Y = (0.18, 0.09, 0.0)
_GROUP_CENTERS = tuple((_ROW_X, y) for y in _DEMO_Y)
_DEMO_HALF = ((_GROUP_CAPACITY - 1) * _DEMO_PITCH / 2 + _CUBE_HALF[0] + 0.002, _CUBE_HALF[1] + 0.002)
_DEMO_PATCHES = tuple((center, _DEMO_HALF) for center in _GROUP_CENTERS)

# Answer patch: holds a row of five along x at the example pitch, or seven in a grid.
# The whole row of patches stays between the two arms as the top camera sees them.
_ANSWER_CENTER = (_ROW_X, -0.135)
_ANSWER_HALF = (0.085, 0.075)
_ANSWER_LAYOUTS: dict[int, tuple[tuple[float, float], ...]] = {
    1: ((0.0, 0.0),),
    4: ((-0.05, -0.05), (0.05, -0.05), (-0.05, 0.05), (0.05, 0.05)),
    5: ((-0.05, -0.05), (0.05, -0.05), (-0.05, 0.05), (0.05, 0.05), (0.0, 0.0)),
    7: ((-0.05, -0.05), (0.05, -0.05), (-0.05, 0.05), (0.05, 0.05), (0.0, 0.0), (0.0, -0.05), (0.0, 0.05)),
}

# Seven movable supply cubes; their nominal spots lie in the gaps between patches.
_N_CUBES = 7
_SUPPLY_XY = (
    (0.49, 0.135),
    (0.565, 0.135),
    (0.64, 0.135),
    (0.49, 0.045),
    (0.565, 0.045),
    (0.64, 0.045),
    (0.565, 0.25),
)

CUBE_JOINTS = tuple(f"s30e_{STEM}_c{k}_joint" for k in range(_N_CUBES))
_CUBE_BODIES = tuple(f"s30e_{STEM}_c{k}" for k in range(_N_CUBES))
_DEMO_BODIES = tuple(f"s30e_{STEM}_d{k}" for k in range(_N_DEMO))

_PALETTE = tuple(COLORS)
_COLOR_TRIPLES = tuple(permutations(_PALETTE, 3))
_ANSWER_COLOR = "green"
# Supply cubes never share the answer patch's colour (placed cubes stay countable) or an
# example group's colour (loose cubes never read as part of an example).
_SUPPLY_PALETTE = tuple(c for c in _PALETTE if c != _ANSWER_COLOR)
# Min pairwise centre spacing among placed cubes. Two non-overlapping 30 mm squares
# are at least 30 mm apart, so touching cubes pass and overlapping ones fail.
_PLACE_SEP_M = 0.028
_REFERENCE_SETTLE_SECONDS = 2.0
_MAX_DRIFT_M = 0.003


def _scene() -> SceneDef:
    boxes = []
    # Welded demo cubes: dedicated per-body materials (color=""); recoloured + repositioned per seed.
    for k in range(_N_DEMO):
        boxes.append(Box(_DEMO_BODIES[k], None, _CUBE_HALF, "", _CUBE_MASS, _GROUP_CENTERS[0]))
    # Movable supply cubes: dedicated materials, one sampled colour per seed.
    for k in range(_N_CUBES):
        boxes.append(Box(_CUBE_BODIES[k], CUBE_JOINTS[k], _CUBE_HALF, "", _CUBE_MASS, _SUPPLY_XY[k]))
    markers = region_marker("ans", _ANSWER_CENTER, _ANSWER_HALF, _ANSWER_COLOR)
    for i, (c, h) in enumerate(_DEMO_PATCHES):
        markers += region_marker(f"demo{i}", c, h, "slate")
    return SceneDef(STEM, f"yam_reasoning_pnp_e_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def _demo_layout(group_sizes: tuple[int, int, int], demo_colors: tuple[str, str, str]):
    """Per-seed welded-demo positions + colours (unused cubes parked out of view)."""

    z = z_on_table(_CUBE_HALF[2])
    layout: dict[str, list[float]] = {}
    colors: dict[str, str] = {}
    bidx = 0
    for g, size in enumerate(group_sizes):
        for i in range(size):
            body = _DEMO_BODIES[bidx]
            colors[body] = demo_colors[g]
            x = _GROUP_CENTERS[g][0] + (i - (size - 1) / 2.0) * _DEMO_PITCH
            layout[body] = [x, _GROUP_CENTERS[g][1], z]
            bidx += 1
    for k in range(bidx, _N_DEMO):
        body = _DEMO_BODIES[k]
        colors[body] = demo_colors[-1]
        # Parked below the table surface, out of view and clear of every region.
        layout[body] = [0.40 + k * 0.02, 0.50, 0.40]
    return layout, colors


def instance(
    seed: int,
    *,
    count_family: str | None = None,
    demo_colors: tuple[str, str, str] | None = None,
    supply_color: str | None = None,
    layout_offset: tuple[float, float] | None = None,
) -> Instance:
    """Build a native instance with authoritative, validated optional selections."""
    family = _FAMILY_NAMES[int(seed) % len(_FAMILY_NAMES)] if count_family is None else count_family
    if family not in COUNT_FAMILIES:
        raise ValueError(f"unknown count_family: {family!r}")
    group_sizes, target = COUNT_FAMILIES[family]
    family_offset = 13 * _FAMILY_NAMES.index(family)
    if demo_colors is None:
        demo_colors = tuple(_schedule(int(seed) // len(_FAMILY_NAMES) + family_offset, list(_COLOR_TRIPLES)))
    if len(demo_colors) != 3 or len(set(demo_colors)) != 3 or any(c not in _PALETTE for c in demo_colors):
        raise ValueError("demo_colors must contain three distinct native palette colors")
    supply_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 919]))
    supply_options = [c for c in _SUPPLY_PALETTE if c not in demo_colors]
    if supply_color is None:
        supply_color = supply_options[int(supply_rng.integers(len(supply_options)))]
    if supply_color not in supply_options:
        raise ValueError("supply_color must differ from all demo colors and the green answer patch")
    shift = offset(seed) if layout_offset is None else np.asarray(layout_offset, dtype=np.float64)
    if shift.shape != (2,) or not np.isfinite(shift).all() or np.any(np.abs(shift) > [0.010, 0.018]):
        raise ValueError("layout_offset must be finite XY metres within ±0.010 and ±0.018")
    answer = np.asarray(_ANSWER_CENTER) + shift
    demo_patches = [(np.asarray(c) + shift, h) for c, h in _DEMO_PATCHES]
    layout, scene_colors = _demo_layout(group_sizes, demo_colors)
    layout = {body: [p[0] + shift[0], p[1] + shift[1], p[2]] if p[2] > TABLE_TOP_Z else p for body, p in layout.items()}
    scene_colors.update({body: supply_color for body in _CUBE_BODIES})

    z = z_on_table(_CUBE_HALF[2])
    ref: dict[str, dict[str, list[float]]] = {}
    for k, (dx, dy) in enumerate(_ANSWER_LAYOUTS[target]):
        ref[CUBE_JOINTS[k]] = pose(answer[0] + dx, answer[1] + dy, z)
    for k in range(target, _N_CUBES):
        ref[CUBE_JOINTS[k]] = pose(_SUPPLY_XY[k][0] + shift[0], _SUPPLY_XY[k][1] + shift[1], z)

    prompt = (
        "Reading left to right, the cubes in the three marked example patches follow a counting pattern. "
        "Build the next group of that pattern in the empty answer patch at the right end, using supply "
        "cubes flat on the table in a single layer with no stacking or overlap. Leave the other cubes "
        "outside every patch, and let go so each cube rests."
    )
    goal = {
        "kind": "extend_growing",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "count_family": family,
        "layout_offset": shift.tolist(),
        "answer_center": answer.tolist(),
        "marker_bodies": marker_poses({"ans": answer, **{f"demo{k}": c for k, (c, _) in enumerate(demo_patches)}}),
        "answer_half": list(_ANSWER_HALF),
        "demo_patches": [[list(c), list(h)] for c, h in demo_patches],
        "need_count": target,
        "group_sizes": list(group_sizes),
        "demo_colors": list(demo_colors),
        "supply_color": supply_color,
        "demo_layout": layout,
        "scene_colors": scene_colors,
        "cube_half": list(_CUBE_HALF),
        "place_sep_m": _PLACE_SEP_M,
        "placement_tolerance_m": 0.0,
        "table_top_z": TABLE_TOP_Z,
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("placement_tolerance_m",)

    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return CUBE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._answer_center = np.asarray(goal["answer_center"], dtype=np.float64)
        self._answer_half = np.asarray(goal["answer_half"], dtype=np.float64)
        self._demo_patches = [
            (np.asarray(c, dtype=np.float64), np.asarray(h, dtype=np.float64)) for c, h in goal["demo_patches"]
        ]
        self._need = int(goal["need_count"])
        self._cube_half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._sep = float(goal["place_sep_m"])
        self._table_z = float(goal["table_top_z"])
        self._placement_tolerance = float(goal["placement_tolerance_m"])
        self._fixed_positions = np.asarray([p for p in goal["demo_layout"].values() if p[2] > self._table_z])

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_placed = np.zeros(batch, np.int64)
        half_xy = float(self._cube_half[0])
        for b in range(batch):
            xy = positions[b, :, :2]
            table_ok = supported_in_workspace(positions[b], float(self._cube_half[2]), self._table_z, yaws[b])
            extents = half_xy * (np.abs(np.cos(yaws[b])) + np.abs(np.sin(yaws[b])))
            inside_ans = fully_inside_rect(xy, extents, self._answer_center, self._answer_half)
            if self._placement_is_tier:
                # Distance to the valid footprint region, without imposing target slots.
                overhang = np.maximum(np.abs(xy - self._answer_center) + extents[:, None] - self._answer_half, 0.0)
                inside_ans = np.linalg.norm(overhang, axis=1) <= self._placement_tolerance
            table_ok &= self._placement_nonpenetrating(
                positions[b],
                yaws[b],
                self._cube_half,
                fixed_boxes=(self._fixed_positions, np.zeros(len(self._fixed_positions)), self._cube_half),
                quats=quats[b],
            )
            placed = inside_ans & table_ok & ~grasped[b]
            placed_idx = np.flatnonzero(placed)
            n_placed[b] = placed_idx.size

            sep_ok = True
            for a in range(placed_idx.size):
                for c in range(a + 1, placed_idx.size):
                    if float(np.linalg.norm(xy[placed_idx[a]] - xy[placed_idx[c]])) < self._sep:
                        sep_ok = False
                        break
                if not sep_ok:
                    break

            out_ok = True
            partial_out_ok = True
            for k in range(xy.shape[0]):
                if placed[k]:
                    continue
                outside = bool(fully_outside_rect(xy[k], extents[k], self._answer_center, self._answer_half)) and all(
                    bool(fully_outside_rect(xy[k], extents[k], c, h)) for c, h in self._demo_patches
                )
                out_ok &= outside
                partial_out_ok &= bool(grasped[b, k] or (outside and table_ok[k]))

            all_ok = (placed_idx.size == self._need) and sep_ok and out_ok and bool(np.all(table_ok))
            goal_now[b] = bool(all_ok and released[b])
            shaping[b] = (1.0 - min(abs(int(placed_idx.size) - self._need) / self._need, 1.0)) * float(
                sep_ok and partial_out_ok
            )
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"cubes_placed": n_placed}


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)
    SAMPLED_ATTRIBUTES = ("count_family", "answer_center", "need_count", "group_sizes", "demo_colors", "supply_color")
    LOOSE_JOINTS = CUBE_JOINTS

    def __init__(self, *, options: dict[str, Any] | None = None, supply_poses: list[list[float]] | None = None):
        super().__init__()
        from copy import deepcopy

        self.options = deepcopy(options or {})
        self.supply_poses = deepcopy(supply_poses)

    def clone(self):
        return type(self)(options=self.options, supply_poses=self.supply_poses)

    def make_instance(self, model, seed):
        return instance(seed, **self.options)

    def randomize(self, model, data, seed=None, request=None):
        if self.supply_poses is None:
            return super().randomize(model, data, seed=seed, request=request)
        from ora.sim.abc.tasks.reasoning_pnp.group_e.extend_growing_options import explicit_randomization

        return explicit_randomization(self, model, data, int(seed or 0), self.supply_poses)

    def regions(self, inst):
        g = inst.goal
        return (
            Region(tuple(g["answer_center"]), tuple(g["answer_half"])),
            *[Region(tuple(c), tuple(h)) for c, h in g["demo_patches"]],
        )

    def destination_regions(self, inst):
        # Intersect the coarse answer exclusion with the supply envelope. Cubes
        # cannot sample outside that envelope, and all exclusion regions remain
        # within the native workspace contract.
        regions = self.regions(inst)
        answer = regions[0]
        xmin, xmax, ymin, ymax = self.supply_bounds(inst)
        center = np.asarray(answer.center_xy)
        half = np.asarray(answer.half_xy) + self.placement_reset_tolerance_m
        low = np.maximum(center - half, [xmin, ymin])
        high = np.minimum(center + half, [xmax, ymax])
        return (Region(tuple((low + high) / 2), tuple(np.nextafter((high - low) / 2, 0.0))), *regions[1:])

    placement_reset_tolerance_m = Evaluator.placement_coarse_tolerance_m

    def apply_scene(self, model, data, inst):
        super().apply_scene(model, data, inst)
        apply_colors(model, inst.goal["scene_colors"])
        apply_body_positions(model, inst.goal["demo_layout"])


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "023",
    "source_spec_name": "Extend a Growing Sequence",
    "max_chunks": 20,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "fixed_axes": (
        "Seven movable supply cubes stay active; nine welded example cubes display the sampled counts in "
        "three equal patches, with unused clues hidden below the table. Count family, example and supply "
        "colors, and whole-layout position vary."
    ),
    "success_definition": (
        "Exactly the required number of supply cubes rest within 30 mm footprint overhang of the answer "
        "patch in one flat layer "
        "(centres at least 28 mm apart, no stack/overlap), every leftover cube lies fully outside the answer "
        "patch and "
        "all three demonstration patches, every cube released."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of native remaining-work progress "
        "at 30/15/5 mm Euclidean footprint-overhang tolerances; coarse completion determines success. "
        "Each tier uses clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Only released, supported cubes contribute to the answer count. A held next cube preserves "
        "independent credit; released invalid spares still constrain progress. Final success requires release. "
        "Full precision solution scores 0.9. Explicit legacy profile retains strict patch containment."
    ),
    "simplifications": (
        "The welded demonstration groups carry the count clue; the prompt does not state the count. Four "
        "count families (+1 from 1, +1 from 2, -1 from 4, +2 from 1) set the target to 4, 5, 1 or 7. Unused "
        "welded clue bodies are hidden below the table. Seven fixed-size loose cubes scatter outside all "
        "patches; visible leftovers must remain supported in the workspace."
    ),
    "seed_params": (
        "Count family (seed % 4), demonstration colors, independent supply color, continuous layout "
        "translation, and full-area scatter."
    ),
}
