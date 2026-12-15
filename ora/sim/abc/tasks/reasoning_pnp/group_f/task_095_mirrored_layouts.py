"""Build Mirrored Layouts.

A four-cell COLOURED pattern is shown as welded clue cubes in a source grid on one
side of a marked centre line; the robot must reproduce its REFLECTION across that
line using four movable cubes in the target grid on the other side, each placed at
the mirrored cell with the matching colour. Success = every mirrored target cell
holds a released on-table cube of the correct colour.

Seed diversity: ``instance(seed)`` samples the board orientation (three columns
deep by two rows, or two columns deep by three rows), which side holds the source
pattern, the position of the centre line, WHICH four of the six source cells carry
the pattern, and their four distinct colours. The ``Randomizer`` reposes the
centre line, all twelve cell decals and the four welded clue cubes via
``model.body_pos``, recolours the clue cubes and the four movable cubes to match
via ``model.mat_rgba``, then scatters the movable cubes outside the source board
and the target cells — all within fixed topology (GPU-batchable).

Scene variants: ``Randomizer.scene_xml(seed)`` compiles all eight cubes with a
34–42 mm edge selected from ten sizes and the cell decals 3 mm wider. The randomizer reads both
sizes back from the compiled model.

Simplifications: planar yaw only (no orientation markers); four distinct colours
per board so the colour-matched assignment is unambiguous (identical-colour
substitution is still accepted by the scorer). Ownership (which arm touches which
cube) is not enforced; scoring is a pure function of the final object poses.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations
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
    line_marker,
    on_table,
    pose,
    region_marker,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_f.scene_builder import build_scene_xml
from ora.sim.abc.tasks.reasoning_pnp.placement_reward import footprint_credit, footprint_overhang

STEM = "mirrored_layouts"
NAME = f"reasoning_pnp_f_{STEM}"

# Board orientations: cell centres as (x, distance from the centre line), near
# the line first. "deep" has three columns along x, "wide" two columns and three
# rows across the line.
_BOARDS: dict[str, tuple[tuple[float, float], ...]] = {
    "deep": tuple((x, d) for d in (0.10, 0.20) for x in (0.48, 0.55, 0.62)),
    "wide": tuple((x, d) for d in (0.08, 0.15, 0.22) for x in (0.51, 0.59)),
}
_BOARD_ORDER = ("deep", "wide")
_N_CELLS = 6
_AXIS_X = 0.55
_AXIS_LENGTH = 0.22
_AXIS_OFFSETS = tuple(mm / 1000 for mm in range(-30, 31, 5))
_CELL_MARGIN = 0.003  # cell decal half-extent beyond the cube's half-edge

_BLOCK_HALF = (0.019, 0.019, 0.019)  # 38 mm cubes in the registry scene
_VARIANT_EDGES_MM = (34, 35, 36, 37, 38, 38.4, 39, 40, 41, 42)
_BLOCK_MASS = 0.05
_PALETTE = PIECE_PALETTE

_N = 4
_CLUE_BODIES = tuple(f"s30f_{STEM}_clue{k}" for k in range(_N))
MOVABLE_JOINTS = tuple(f"s30f_{STEM}_m{k}_joint" for k in range(_N))
_MOVABLE_BODIES = tuple(f"s30f_{STEM}_m{k}" for k in range(_N))
_AXIS_BODY = f"s30f_marker_{STEM}_axis"
_SOURCE_MARKERS = tuple(f"s30f_marker_{STEM}_lc{i}" for i in range(_N_CELLS))
_TARGET_MARKERS = tuple(f"s30f_marker_{STEM}_rc{i}" for i in range(_N_CELLS))
_SUPPLY_XY = ((0.46, -0.30), (0.56, -0.30), (0.66, -0.30), (0.76, -0.30))

_PLACE_TOL = 0.02
_REFERENCE_SETTLE_SECONDS = 1.0
_MAX_DRIFT_M = 0.003


@dataclass(frozen=True)
class ExplicitConfig:
    """Complete authoritative layout, including each supply's X/Y/yaw in metres/radians."""

    board: str
    source_side: str
    axis_y: float
    cell_idx: tuple[int, ...]
    colors: tuple[str, ...]
    edge_mm: float
    supplies: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        if self.board not in _BOARDS or self.source_side not in ("left", "right"):
            raise ValueError("board must be deep/wide and source_side left/right")
        if self.axis_y not in _AXIS_OFFSETS:
            raise ValueError(f"axis_y must be one of {_AXIS_OFFSETS}")
        if len(self.cell_idx) != 4 or any(type(i) is not int or i not in range(6) for i in self.cell_idx):
            raise ValueError("cell_idx must contain four integer cell indices in 0..5")
        if len(set(self.cell_idx)) != 4:
            raise ValueError("each clue must occupy a different cell")
        if len(self.colors) != 4 or len(set(self.colors)) != 4 or any(c not in _PALETTE for c in self.colors):
            raise ValueError(f"choose four distinct colors from {_PALETTE}")
        if self.edge_mm not in _VARIANT_EDGES_MM:
            raise ValueError(f"edge_mm must be one of {_VARIANT_EDGES_MM}")
        supplies = np.asarray(self.supplies, dtype=float)
        if supplies.shape != (4, 3) or not np.isfinite(supplies).all():
            raise ValueError("supplies must contain four finite [x, y, yaw] triples")
        if np.any(np.abs(supplies[:, 2]) > np.pi):
            raise ValueError("supply yaw must be within [-pi, pi] radians")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ExplicitConfig:
        """Read a complete configuration; reject missing and unknown fields."""
        fields = {"board", "source_side", "axis_y", "cell_idx", "colors", "edge_mm", "supplies"}
        if set(values) != fields:
            raise ValueError(f"configuration must contain exactly {sorted(fields)}")
        return cls(
            **{
                **values,
                "cell_idx": tuple(values["cell_idx"]),
                "colors": tuple(values["colors"]),
                "supplies": tuple(tuple(row) for row in values["supplies"]),
            }
        )


def _cells(board: str, axis_y: float, sign: float) -> list[tuple[float, float]]:
    """Cell centres of ``board`` on the side ``sign`` (+1 left, -1 right) of the line."""

    return [(x, axis_y + sign * d) for x, d in _BOARDS[board]]


def _mirror(xy, axis_y: float) -> tuple[float, float]:
    return (float(xy[0]), float(2 * axis_y - xy[1]))


def _scene(seed: int | None = None, *, edge_mm: float | None = None) -> SceneDef:
    """Return the registry scene, or the variant whose cubes have the seed's edge length."""

    edge = 2000 * _BLOCK_HALF[0] if seed is None else _VARIANT_EDGES_MM[int(seed) % len(_VARIANT_EDGES_MM)]
    if edge_mm is not None:
        if edge_mm not in _VARIANT_EDGES_MM:
            raise ValueError(f"edge_mm must be one of {_VARIANT_EDGES_MM}")
        edge = edge_mm
    half = (edge / 2000.0,) * 3
    cell_half = (half[0] + _CELL_MARGIN, half[1] + _CELL_MARGIN)
    left, right = _cells("deep", 0.0, 1.0), _cells("deep", 0.0, -1.0)
    boxes: list[Box] = []
    # Four welded clue cubes (repositioned + recoloured per seed); start on source cells.
    for k in range(_N):
        boxes.append(Box(_CLUE_BODIES[k], None, half, "", _BLOCK_MASS, left[k]))
    # Four movable cubes (recoloured per seed; scattered clear of clues and targets).
    for k in range(_N):
        boxes.append(Box(_MOVABLE_BODIES[k], MOVABLE_JOINTS[k], half, "", _BLOCK_MASS, _SUPPLY_XY[k]))
    # The centre line sits in its own welded body so reset can translate it.
    markers = f'    <body name="{_AXIS_BODY}" pos="{_AXIS_X:.4f} 0.0000 0.0000">\n'
    markers += line_marker("mirror_axis", (0.0, 0.0), along="x", length=_AXIS_LENGTH, color="slate")
    markers += "    </body>\n"
    for i in range(_N_CELLS):
        markers += region_marker(f"{STEM}_lc{i}", left[i], cell_half, "slate")
        markers += region_marker(f"{STEM}_rc{i}", right[i], cell_half, "slate")
    return SceneDef(STEM, f"yam_reasoning_pnp_f_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def _sample(seed: int) -> dict[str, Any]:
    """Sample the board, source side, centre line, four source cells and four colours."""

    rng = random.Random(95_000 + int(seed))
    idx = rng.sample(range(_N_CELLS), _N)
    colors = rng.sample(_PALETTE, _N)
    board = _BOARD_ORDER[int(seed) % 2]
    source_side = ("left", "right")[(int(seed) // 2) % 2]
    axis_y = random.Random(95_500 + int(seed)).choice(_AXIS_OFFSETS)
    return {"board": board, "source_side": source_side, "axis_y": axis_y, "cell_idx": idx, "colors": colors}


def instance(
    seed: int,
    block_half: tuple[float, float, float] = _BLOCK_HALF,
    cell_half: tuple[float, float] | None = None,
    *,
    config: ExplicitConfig | None = None,
) -> Instance:
    """Build the episode for ``seed`` with the compiled cube and cell sizes.

    Args:
        seed: Episode seed.
        block_half: Compiled cube half-extents (all eight cubes share them).
        cell_half: Compiled cell decal half-extents. Defaults to the cube's
            half-edge plus a 3 mm margin.
        config: Authoritative explicit choices; omitted for native seed sampling.

    Returns:
        The seeded instance.
    """

    block_half = tuple(float(v) for v in block_half)
    if cell_half is None:
        cell_half = (block_half[0] + _CELL_MARGIN, block_half[1] + _CELL_MARGIN)
    cell_half = tuple(float(v) for v in cell_half)
    s = _sample(seed) if config is None else asdict(config)
    if config is not None and not np.allclose(block_half, config.edge_mm / 2000, rtol=0, atol=1e-9):
        raise ValueError("explicit edge_mm differs from the compiled cube geometry")
    axis_y = float(s["axis_y"])
    sign = 1.0 if s["source_side"] == "left" else -1.0
    source = _cells(s["board"], axis_y, sign)
    clue_cells = [source[i] for i in s["cell_idx"]]
    colors = s["colors"]
    targets = [_mirror(c, axis_y) for c in clue_cells]
    z = z_on_table(block_half[2])
    ref = {MOVABLE_JOINTS[k]: pose(targets[k][0], targets[k][1], z) for k in range(_N)}

    target_side = "right" if s["source_side"] == "left" else "left"
    prompt = (
        f"The {', '.join(colors[:-1])} and {colors[-1]} cubes fixed in the {s['source_side']} grid form a "
        "pattern. Build its mirror image across the marked centre line in the "
        f"{target_side} grid: place the loose cube of each colour in the cell that reflects its "
        "clue across the line. Let go so each cube rests on the table."
    )
    marker_bodies = {_AXIS_BODY: [_AXIS_X, axis_y, 0.0]}
    for i, xy in enumerate(source):
        marker_bodies[_SOURCE_MARKERS[i]] = [xy[0], xy[1], TABLE_TOP_Z + 0.001]
        mirrored = _mirror(xy, axis_y)
        marker_bodies[_TARGET_MARKERS[i]] = [mirrored[0], mirrored[1], TABLE_TOP_Z + 0.001]
    lower = np.min(source, axis=0) - cell_half
    upper = np.max(source, axis=0) + cell_half
    goal = {
        "kind": "mirrored_layouts",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "board": s["board"],
        "source_side": s["source_side"],
        "clue_cells": [list(c) for c in clue_cells],
        "clue_bodies": list(_CLUE_BODIES),
        "targets": [list(t) for t in targets],
        "colors": list(colors),
        "block_half": list(block_half),
        "cell_half": list(cell_half),
        "source_board": {"center": ((lower + upper) / 2).tolist(), "half": ((upper - lower) / 2).tolist()},
        "marker_bodies": marker_bodies,
        "place_tol_m": _PLACE_TOL,
        "axis_y": axis_y,
        "table_top_z": TABLE_TOP_Z,
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


def compiled_sizes(model) -> tuple[tuple[float, float, float], tuple[float, float]]:
    """Read the shared cube half-extents and the cell decal half-extents from a compiled model."""

    halves = {tuple(model.geom_size[model.geom(f"{body}_col").id]) for body in (*_CLUE_BODIES, *_MOVABLE_BODIES)}
    if len(halves) != 1:
        raise ValueError(f"mirrored_layouts expects eight identical cubes, compiled {sorted(halves)}")
    cells = {
        tuple(model.geom_size[model.geom(f"s30f_mk_{STEM}_{side}{i}").id][:2])
        for side in ("lc", "rc")
        for i in range(_N_CELLS)
    }
    if len(cells) != 1:
        raise ValueError(f"mirrored_layouts expects twelve identical cells, compiled {sorted(cells)}")
    return tuple(float(v) for v in halves.pop()), tuple(float(v) for v in cells.pop())


class Evaluator(ReasoningStateEvaluator):
    footprint_placement_reward = True
    placement_tolerance_keys = ("place_tol_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return MOVABLE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._targets = np.asarray(goal["targets"], dtype=np.float64)
        self._colors = list(goal["colors"])
        self._block_half = np.asarray(goal["block_half"], dtype=np.float64)
        compiled, cell_half = compiled_sizes(self.model)
        self._cell_half = np.asarray(cell_half, dtype=np.float64)
        if not np.allclose(self._block_half, compiled, rtol=0.0, atol=1e-9):
            raise ValueError(f"mirrored_layouts goal cube size {self._block_half.tolist()} differs from {compiled}")
        self._tol = float(goal["place_tol_m"])
        self._table_z = float(goal["table_top_z"])
        self._fixed_boxes = None
        if self._placement_is_tier or self._uses_footprint_reward:
            clue_xy = np.asarray(goal["clue_cells"], dtype=np.float64)
            clue_pos = np.column_stack((clue_xy, np.full(len(clue_xy), self._table_z + self._block_half[2])))
            self._fixed_boxes = (clue_pos, np.zeros(len(clue_pos)), self._block_half)

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        n = positions.shape[1]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_placed = np.zeros(batch, np.int64)
        placement_quality = np.zeros((batch, n))
        placement_overhang = np.zeros((batch, n))
        for b in range(batch):
            eligible = self._placement_nonpenetrating(
                positions[b], yaws[b], self._block_half, fixed_boxes=self._fixed_boxes, quats=quats[b]
            )
            used = [False] * n
            placed = 0
            credited = 0.0
            # Colour-matched nearest-site assignment (accepts identical-colour swaps).
            for t in range(n):
                tcol = self._colors[t]
                tpos = self._targets[t]
                for k in range(n):
                    if used[k] or self._colors[k] != tcol:
                        continue
                    p = positions[b, k]
                    xy_ok = float(np.linalg.norm(p[:2] - tpos)) <= self._tol
                    quality = float(xy_ok)
                    if self._uses_footprint_reward:
                        overhang = float(footprint_overhang(p, quats[b, k], self._block_half, tpos, self._cell_half))
                        quality = float(footprint_credit(overhang))
                        xy_ok = overhang <= 1e-9
                        placement_overhang[b, t] = overhang
                    table_ok = bool(on_table(p[2], float(self._block_half[2]), self._table_z))
                    if quality > 0.0 and table_ok and eligible[k] and not grasped[b, k]:
                        used[k] = True
                        placed += int(xy_ok)
                        credited += quality
                        placement_quality[b, t] = quality
                        break
            n_placed[b] = placed
            goal_now[b] = bool(placed == n and released[b])
            shaping[b] = credited / n
        shaping = np.where(goal_now, 1.0, shaping)
        return (
            goal_now,
            shaping,
            {
                "num_placed": n_placed,
                "placement_quality": placement_quality,
                "placement_overhang_m": placement_overhang,
            },
        )


class Randomizer(TaskRandomizer):
    SAMPLED_GOAL_KEYS = (
        "board",
        "source_side",
        "clue_cells",
        "targets",
        "colors",
        "block_half",
        "cell_half",
        "place_tol_m",
        "axis_y",
    )
    STEM = STEM
    GENERATOR = staticmethod(instance)
    LOOSE_JOINTS = MOVABLE_JOINTS

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene whose cubes and cells have the seed's size."""

        return build_scene_xml(_scene(seed))

    @staticmethod
    def explicit_scene_xml(config: ExplicitConfig) -> str:
        """Compile the exact selected size without inferring it from a seed."""
        return build_scene_xml(_scene(edge_mm=config.edge_mm))

    def randomize_explicit(self, model, data, config: ExplicitConfig):
        """Apply exact choices, rejecting the same supply constraints as native sampling.

        No seed search, clamping, resampling or repair is performed. The caller
        owns the model/data and must discard them if validation fails.
        """
        import mujoco
        from abc_sim.randomization.core import RandomizationState

        from ora.sim.abc.tasks.reasoning_pnp.protocol import (
            _collision_geoms,
            _footprints_collide,
            _geom_footprint,
            object_footprints,
            polygons_overlap,
        )

        half, cell_half = compiled_sizes(model)
        inst = instance(0, half, cell_half, config=config)
        self.apply_scene(model, data, inst)
        states = {}
        for joint, (x, y, yaw) in zip(MOVABLE_JOINTS, config.supplies, strict=True):
            states[joint] = pose(x, y, z_on_table(half[2]), yaw=yaw)
        self._apply_states(model, data, states)
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        footprints = object_footprints(model, data, MOVABLE_JOINTS)
        owned = {fp.geom_id for fps in footprints.values() for fp in fps}
        obstacles = [_geom_footprint(model, data, int(g)) for g in _collision_geoms(model) if int(g) not in owned]
        regions = [region.vertices() for region in self.destination_regions(inst)]
        xmin, xmax, ymin, ymax = self.SUPPLY_BOUNDS
        placed = []
        for joint, fps in footprints.items():
            for fp in fps:
                v = fp.vertices
                if np.any((v[:, 0] < xmin) | (v[:, 0] > xmax) | (v[:, 1] < ymin) | (v[:, 1] > ymax)):
                    raise ValueError(f"{joint}: whole footprint must fit X [{xmin}, {xmax}], Y [{ymin}, {ymax}] m")
                if any(polygons_overlap(v, region, clearance_m=self.scatter_clearance_m) for region in regions):
                    raise ValueError(f"{joint}: supply must clear source board and target cells by 8 mm")
                if any(_footprints_collide(fp, other, self.scatter_clearance_m) for other in (*obstacles, *placed)):
                    raise ValueError(f"{joint}: supply must clear fixtures and other cubes by 8 mm")
            placed.extend(fps)
        if np.any(np.ptp(np.asarray(config.supplies)[:, :2], axis=0) < self.scatter_min_span):
            raise ValueError("supplies must span at least 0.10 m in both X and Y")
        self._ensure_certified(model, inst)
        metadata = inst.to_metadata()
        metadata["explicit_config"] = asdict(config)
        return self.finalize_state(model, RandomizationState(seed=0, object_states=states, metadata=metadata))

    def make_instance(self, model, seed: int) -> Instance:
        block_half, cell_half = compiled_sizes(model)
        return instance(seed, block_half, cell_half)

    def destination_regions(self, inst: Instance) -> tuple[Region, ...]:
        board = inst.goal["source_board"]
        cell_half = tuple(inst.goal["cell_half"])
        return (
            Region(tuple(board["center"]), tuple(board["half"])),
            *(Region(tuple(target), cell_half) for target in inst.goal["targets"]),
        )

    def apply_scene(self, model, data, inst: Instance) -> None:
        super().apply_scene(model, data, inst)
        z = z_on_table(inst.goal["block_half"][2])
        for k, body in enumerate(_CLUE_BODIES):
            xy = inst.goal["clue_cells"][k]
            model.body_pos[model.body(body).id] = [*xy, z]
            model.mat_rgba[model.material(f"{body}_mat").id] = COLORS[inst.goal["colors"][k]]
        for k, body in enumerate(_MOVABLE_BODIES):
            model.mat_rgba[model.material(f"{body}_mat").id] = COLORS[inst.goal["colors"][k]]


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "095",
    "source_spec_name": "Build Mirrored Layouts",
    "max_chunks": 32,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Each of the four mirrored target cells (reflection of the sampled source clue cells across the "
        "marked centre line) fully contains the footprint of a released on-table cube of the matching colour."
    ),
    "reward_definition": (
        "Continuous footprint placement: each required cube earns max(0, 1 - e / 0.030), where e is its "
        "maximum perpendicular overhang beyond the actual cell boundary in metres. Full containment earns "
        "full placement credit; four placements earn at most 0.225 each, 0.9 total. Matching color, "
        "table support, nonpenetration and release apply independently; reset gives no free credit. "
        "Success requires all footprints fully contained in their matching cells."
    ),
    "simplifications": (
        "Board orientation (3x2 or 2x3), source side, centre-line position, four of six source "
        "cells and four of ten colors are sampled. Welded clues, cell decals and the centre line "
        "are reposed from that instance. Loose supplies scatter outside the complete source "
        "board and target cells. The score does not enforce arm ownership."
    ),
    "seed_params": "board orientation; source side; centre line; clue cells; clue and object colors; loose supply.",
    "randomization_protocol": {
        "seeds": list(range(20)),
        "topology": "fixed",
        "object_count": "fixed",
        "supply_bounds": list(Randomizer.SUPPLY_BOUNDS),
        "clearance_m": Randomizer.scatter_clearance_m,
        "min_span_xy": list(Randomizer.scatter_min_span),
        "placement": "full-area footprint rejection outside the entire source board and targets, applied to data.qpos",
        "varying_axes": [
            "board orientation",
            "source side",
            "centre line position",
            "clue cells",
            "clue and object colors",
            "loose supply XY/yaw",
        ],
        "scene_variants": "Randomizer.scene_xml(seed): ten 34–42 mm cube edges and matched cells.",
        "fixed_axes": {
            "count": "The reasoning puzzle uses a fixed physical inventory; optional roles never remove bodies.",
            "region_yaw": (
                "Board orientation switches between two axis-aligned grids; continuous yaw would push a "
                "three-column board outside the 0.19 m deep supply envelope."
            ),
            "scale": "The registry scene uses 38 mm cubes; compiled scene variants carry the size axis.",
            "mirror_axis": (
                "The reflection line runs along x between the two boards; a front/back mirror would need "
                "two boards stacked in depth, which the reachable depth cannot hold."
            ),
        },
    },
}
