"""Build from a Description.

Four rigid coloured blocks (red / green / blue / amber, fixed identities) start
scattered in a supply area; a per-seed natural-language description lists a set of
spatial constraints ("the green block is to the left of the red block", "the blue
block is in front of the amber block", ...) and the robot must reproduce ANY
arrangement that satisfies ALL of them. Success is a pure predicate check on the
final block poses — not a match to the hidden witness — so every arrangement
meeting the constraints scores, on the table, released.

Directions are those of the native top view, stated in the prompt from the robot's
side: ``+y`` is LEFT, ``-y`` is RIGHT, ``+x`` (farther from the robot) is BEHIND,
``-x`` (closer) is IN FRONT. A relation holds when the two block centres differ by
at least half a block edge along that direction; the prompt states this margin.
The default placement profile scores 30/15/5 mm shortfalls from that margin,
while preserving strictly positive signed direction, release and physical validity.

Seed diversity: ``instance(seed)`` samples a witness assignment of the four blocks
to four of six candidate cells on a board that shifts sideways per seed, then a
subset of the directional relations that hold in that witness, each phrased in a
randomly chosen one of its two directions (``a`` left of ``b`` or ``b`` right of
``a``). At reset the four scattered blocks are permuted over their sampled poses so
that as few constraints as possible already hold.

Scene variants: ``Randomizer.scene_xml(seed)`` selects a block edge from 36 to
44 mm in 0.8 mm increments; relation margins and decals follow that size.

Simplifications: the realised constraint vocabulary is the four directional
relations {left-of, right-of, in-front-of, behind}; "touching" and stacking
("above") from the source spec are omitted to keep the layout planar and the scorer
a clean pure-pose predicate. Four blocks (the spec allows four or five); exact
inventory (all four blocks on the table) is required.
"""

from __future__ import annotations

import random
from itertools import permutations
from typing import Any

import mujoco
import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations
from ora.sim.abc.tasks.reasoning_pnp.group_f.common import (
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

STEM = "build_from_description"
NAME = f"reasoning_pnp_f_{STEM}"

_COLORS = ("red", "green", "blue", "amber")  # fixed block identities
_N = len(_COLORS)
_BLOCK_HALF = (0.02, 0.02, 0.02)  # 40 mm blocks in the registry scene
_VARIANT_EDGES_MM = (36, 40, 44, 36.8, 37.6, 38.4, 39.2, 40.8, 41.6, 42.4, 43.2)
_BLOCK_MASS = 0.05
_CELL_MARGIN = 0.004  # cell decal half-extent beyond the block's half-edge

# Six candidate cells: three lateral (y) columns x two depth (x) rows, 140 mm apart.
_YS = (0.14, 0.00, -0.14)  # left -> right
_XS = (0.62, 0.48)  # behind, front
_CELLS: tuple[tuple[float, float], ...] = tuple((x, y) for x in _XS for y in _YS)
_BOARD_SHIFTS_Y = (-0.04, -0.02, 0.0, 0.02, 0.04, -0.03, -0.01, 0.01, 0.03, -0.035, 0.035)

MOVABLE_JOINTS = tuple(f"s30f_{STEM}_b{k}_joint" for k in range(_N))
_MOVABLE_BODIES = tuple(f"s30f_{STEM}_b{k}" for k in range(_N))
_CELL_MARKERS = tuple(f"s30f_marker_{STEM}_c{i}" for i in range(len(_CELLS)))
_SUPPLY_XY = ((0.48, 0.28), (0.60, 0.30), (0.72, 0.28), (0.60, -0.30))

_REFERENCE_SETTLE_SECONDS = 1.0
_MAX_DRIFT_M = 0.003

_REL_TEXT = {
    "left": "to the left of",
    "right": "to the right of",
    "behind": "behind",
    "front": "in front of",
}
# Each axis relation and its converse: (a, b, rel) holds iff (b, a, converse) holds.
_CONVERSE = {"left": "right", "right": "left", "behind": "front", "front": "behind"}


def _scene(seed: int | None = None) -> SceneDef:
    """Return the registry scene, or the variant whose blocks have the seed's edge length."""

    edge = 2000 * _BLOCK_HALF[0] if seed is None else _VARIANT_EDGES_MM[int(seed) % len(_VARIANT_EDGES_MM)]
    half = (edge / 2000.0,) * 3
    cell_half = (half[0] + _CELL_MARGIN, half[1] + _CELL_MARGIN)
    boxes = [
        Box(_MOVABLE_BODIES[k], MOVABLE_JOINTS[k], half, _COLORS[k], _BLOCK_MASS, _SUPPLY_XY[k]) for k in range(_N)
    ]
    markers = "".join(region_marker(f"{STEM}_c{i}", c, cell_half, "slate") for i, c in enumerate(_CELLS))
    return SceneDef(STEM, f"yam_reasoning_pnp_f_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def _relation_pairs(positions: list[tuple[float, float]], margin: float) -> list[tuple[int, int, str]]:
    """Every clear relation in a witness, once per block pair and axis (left / behind form)."""

    rels: list[tuple[int, int, str]] = []
    for a in range(_N):
        for b in range(_N):
            if a == b:
                continue
            ax, ay = positions[a]
            bx, by = positions[b]
            if ay - by >= margin + 1e-6:
                rels.append((a, b, "left"))
            if ax - bx >= margin + 1e-6:
                rels.append((a, b, "behind"))
    return rels


def _sample(seed: int, margin: float) -> dict[str, Any]:
    """Sample a witness assignment + a subset of the relations it satisfies."""

    rng = random.Random(97_000 + int(seed))
    cell_idx = rng.sample(range(len(_CELLS)), _N)
    shift = random.Random(97_500 + int(seed)).choice(_BOARD_SHIFTS_Y)
    cells = [(x, y + shift) for x, y in _CELLS]
    positions = [cells[i] for i in cell_idx]
    rels = _relation_pairs(positions, margin)
    k = min(len(rels), rng.choice((3, 4)))
    constraints = []
    for a, b, rel in sorted(rng.sample(rels, k)):
        constraints.append((b, a, _CONVERSE[rel]) if rng.random() < 0.5 else (a, b, rel))
    return {"cells": cells, "positions": positions, "constraints": constraints, "board_shift_y": shift}


def instance(seed: int, block_half: tuple[float, float, float] = _BLOCK_HALF) -> Instance:
    """Build the episode for ``seed`` with the compiled block half-extents.

    Args:
        seed: Episode seed.
        block_half: Compiled half-extents shared by the four blocks.

    Returns:
        The seeded instance.
    """

    block_half = tuple(float(v) for v in block_half)
    return _instance_from_sample(seed, block_half, _sample(seed, block_half[0]))


def _instance_from_sample(seed: int, block_half: tuple[float, float, float], s: dict[str, Any]) -> Instance:
    """Build native prompt, goal, markers and references from one resolved layout."""
    margin = block_half[0]
    positions = s["positions"]
    constraints = s["constraints"]
    z = z_on_table(block_half[2])
    ref = {MOVABLE_JOINTS[k]: pose(positions[k][0], positions[k][1], z) for k in range(_N)}

    clauses = "; ".join(
        f"the {_COLORS[a]} block is {_REL_TEXT[rel]} the {_COLORS[b]} block" for a, b, rel in constraints
    )
    prompt = (
        "Arrange all four blocks on the table so that: " + clauses + ". "
        "Directions are seen from the robot: behind means farther from the robot and in front means closer. "
        "Each relation needs the blocks at least half a block width apart in that direction. "
        "Let go so every block rests on the table."
    )
    goal = {
        "kind": "build_from_description",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "colors": list(_COLORS),
        "constraints": [[int(a), int(b), rel] for a, b, rel in constraints],
        "witness": [list(p) for p in positions],
        "marker_bodies": {
            body: [xy[0], xy[1], TABLE_TOP_Z + 0.001] for body, xy in zip(_CELL_MARKERS, s["cells"], strict=True)
        },
        "block_half": list(block_half),
        "rel_margin_m": margin,
        "relation_tolerance_m": 0.0,
        "table_top_z": TABLE_TOP_Z,
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


def compiled_block_half(model) -> tuple[float, float, float]:
    """Read the half-extents shared by the four compiled blocks."""

    halves = {tuple(float(v) for v in model.geom_size[model.geom(f"{body}_col").id]) for body in _MOVABLE_BODIES}
    if len(halves) != 1:
        raise ValueError(f"build_from_description expects four identical blocks, compiled {sorted(halves)}")
    return halves.pop()


def _relation_holds(a_xy, b_xy, rel: str, margin: float) -> bool:
    if rel == "left":
        return bool(a_xy[1] - b_xy[1] >= margin)
    if rel == "right":
        return bool(b_xy[1] - a_xy[1] >= margin)
    if rel == "behind":
        return bool(a_xy[0] - b_xy[0] >= margin)
    if rel == "front":
        return bool(b_xy[0] - a_xy[0] >= margin)
    raise ValueError(f"unknown relation {rel!r}")


def _num_satisfied(xy: dict[str, Any], constraints, margin: float, *, tolerance: float = 0.0) -> int:
    count = 0
    for a, b, rel in constraints:
        if rel not in _REL_TEXT:
            raise ValueError(f"unknown relation {rel!r}")
        axis = 1 if rel in ("left", "right") else 0
        sign = 1.0 if rel in ("left", "behind") else -1.0
        separation = sign * (xy[MOVABLE_JOINTS[a]][axis] - xy[MOVABLE_JOINTS[b]][axis])
        count += int(separation > 0.0 and margin - separation <= tolerance + 1e-12)
    return count


def reset_constraint_counts(xy: dict[str, Any], constraints, margin: float) -> tuple[int, int]:
    """Count reset clues at practical completion precision, then full margin."""
    return (
        _num_satisfied(xy, constraints, margin, tolerance=Evaluator.placement_coarse_tolerance_m),
        _num_satisfied(xy, constraints, margin),
    )


class Evaluator(ReasoningStateEvaluator):
    max_drift_m = _MAX_DRIFT_M
    placement_tolerance_keys = ("relation_tolerance_m",)

    def object_joints(self) -> tuple[str, ...]:
        return MOVABLE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._constraints = [(int(a), int(b), str(rel)) for a, b, rel in goal["constraints"]]
        self._block_half = np.asarray(goal["block_half"], dtype=np.float64)
        compiled = compiled_block_half(self.model)
        if not np.allclose(self._block_half, compiled, rtol=0.0, atol=1e-9):
            raise ValueError(f"build_from_description goal block {self._block_half.tolist()} differs from {compiled}")
        self._margin = float(goal["rel_margin_m"])
        self._relation_tolerance = float(goal["relation_tolerance_m"])
        self._table_z = float(goal["table_top_z"])

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        n = positions.shape[1]
        ncons = len(self._constraints)
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_satisfied = np.zeros(batch, np.int64)
        for b in range(batch):
            table_ok = np.asarray(
                [bool(on_table(positions[b, k, 2], float(self._block_half[2]), self._table_z)) for k in range(n)]
            )
            eligible = table_ok & ~grasped[b]
            eligible &= self._placement_nonpenetrating(positions[b], yaws[b], self._block_half, quats=quats[b])
            sat = 0
            for a, c, rel in self._constraints:
                # Relax only the distance shortfall; the named direction remains mandatory.
                axis = 1 if rel in ("left", "right") else 0
                sign = 1.0 if rel in ("left", "behind") else -1.0
                separation = sign * (positions[b, a, axis] - positions[b, c, axis])
                if (
                    eligible[a]
                    and eligible[c]
                    and separation > 0.0
                    and self._margin - separation <= self._relation_tolerance + 1e-12
                ):
                    sat += 1
            n_satisfied[b] = sat
            all_rel = sat == ncons
            goal_now[b] = bool(all_rel and eligible.all() and released[b])
            shaping[b] = sat / ncons
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"num_constraints_satisfied": n_satisfied}


class Randomizer(TaskRandomizer):
    SAMPLED_GOAL_KEYS = ("colors", "constraints", "block_half", "rel_margin_m")
    STEM = STEM
    GENERATOR = staticmethod(instance)
    LOOSE_JOINTS = MOVABLE_JOINTS

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene whose blocks have the seed's edge length."""

        return build_scene_xml(_scene(seed))

    def make_instance(self, model, seed: int) -> Instance:
        return instance(seed, compiled_block_half(model))

    def randomize(self, model, data, seed=None, request=None):
        state = super().randomize(model, data, seed=seed, request=request)
        goal = state.metadata["goal"]
        states = state.object_states
        poses = [states[joint] for joint in MOVABLE_JOINTS]
        # Equal-sized blocks can exchange poses without changing footprint
        # clearance. Use the first permutation that leaves the fewest
        # constraints already satisfied, so the reset is far from solved.
        best = min(
            permutations(range(_N)),
            key=lambda order: reset_constraint_counts(
                {MOVABLE_JOINTS[k]: poses[order[k]]["pos"] for k in range(_N)},
                goal["constraints"],
                goal["rel_margin_m"],
            ),
        )
        if best != tuple(range(_N)):
            permuted = {MOVABLE_JOINTS[k]: poses[best[k]] for k in range(_N)}
            states.update(permuted)
            self._apply_states(model, data, permuted)
            mujoco.mj_forward(model, data)
        return self.finalize_state(model, state)

    def destination_regions(self, inst: Instance) -> tuple[Region, ...]:
        half = inst.goal["block_half"][0] + _CELL_MARGIN
        return tuple(Region(tuple(site), (half, half)) for site in inst.goal["witness"])


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "097",
    "source_spec_name": "Build from a Description",
    "max_chunks": 30,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Every sampled spatial constraint (directional relation between two named blocks) holds on the final "
        "block poses with a margin of half a block edge (stated in the prompt), all four blocks on the table, "
        "released. The default placement profile tolerates up to 30 mm of margin shortfall, "
        "but never a reversed or zero directional separation or intersecting blocks."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of native remaining-constraint "
        "progress at 30/15/5 mm relation-margin shortfalls. Requested directions, table support, "
        "nonpenetration and release apply to both endpoints of each credited relation. Independent relations "
        "retain progress during another grasp. Coarse completion is success; full precision scores 0.9."
    ),
    "simplifications": (
        "Four fixed color identities and planar directional relations (left, right, behind, in front) "
        "define the instruction. Any on-table arrangement satisfying all sampled constraints is "
        "accepted. Candidate witness cells on a sideways-shifting board provide feasible references; "
        "loose supplies scatter across the declared area and are permuted so few constraints hold at reset."
    ),
    "seed_params": "witness assignment; board shift; directional constraints and phrasing; loose supply XY/yaw.",
    "randomization_protocol": {
        "seeds": list(range(20)),
        "topology": "fixed",
        "object_count": "fixed",
        "supply_bounds": list(Randomizer.SUPPLY_BOUNDS),
        "clearance_m": Randomizer.scatter_clearance_m,
        "min_span_xy": list(Randomizer.scatter_min_span),
        "placement": "full-area footprint rejection, applied to data.qpos",
        "varying_axes": [
            "witness assignment",
            "candidate board shift",
            "directional constraints",
            "relation phrasing direction",
            "loose supply XY/yaw",
        ],
        "scene_variants": (
            "Randomizer.scene_xml(seed): 36–44 mm blocks at 0.8 mm increments; "
            "margin and cells follow the compiled size."
        ),
        "fixed_axes": {
            "count": "The reasoning puzzle uses a fixed physical inventory; optional roles never remove bodies.",
            "region_yaw": "Directions are defined in the native top view, so the candidate board stays axis-aligned.",
            "scale": "The registry scene uses 40 mm blocks; compiled scene variants carry the size axis.",
            "object_colors": "The four named color identities are the vocabulary for sampled relational constraints.",
            "candidate_grid": (
                "Grid cells are only reference witnesses; the score accepts every arrangement satisfying "
                "the sampled relations."
            ),
        },
    },
}
