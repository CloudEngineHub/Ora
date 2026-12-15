"""Single source of truth for ``reasoning_pnp_a`` geometry, scenes, and generators.

Both the scene builder (``scene_builder.py``) and the evaluators/randomizers
import their object pools, grid geometry, and per-seed instance generators from
here, so a scene's MJCF and the code that scores it can never drift apart.

Units are SI (metres). Half-extents are AABB half-sizes; the ``z`` half-extent is
the resting half-height (the tasks permit planar yaw rotation only). All object
free joints are declared in the scene before the arms, so their ``qpos`` slots
lead the keyframe (see ``scene_builder``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, permutations
from math import gcd, prod
from typing import Any, Callable, Literal

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_a.height_map_options import (
    HMAP_CELL_COLORS,
    HMAP_CUBE_COLORS,
    HMAP_PITCHES_MM,
)

TABLE_TOP_Z = 0.75
CX, CY = 0.55, 0.00

# Grid tasks (017-020): the selected task and scene determine cube size and lattice pitch.
CUBE_HALF = (0.0175, 0.0175, 0.0175)
CUBE_FULL_H = 2 * CUBE_HALF[2]
GRID_PITCH = 0.09
OBJECT_COLORS = ("red", "green", "blue", "amber", "purple")
ROTATE_OBJECT_COLORS = (*OBJECT_COLORS, "cyan", "orange", "pink", "lime", "navy")
GRID_OBJECT_COLORS = ROTATE_OBJECT_COLORS
# Conservative footprint bounds keep every >=35 mm pickup center at x <=0.65.
WORKSPACE_BOUNDS = (0.44, 0.6675, -0.40, 0.40)
GRID_SUPPLY_BOUNDS = (0.44, 0.6675, -0.40, -0.15)


def z_on_table(half_z: float) -> float:
    """Centre height for a body of half-height ``half_z`` resting on the table."""

    return TABLE_TOP_Z + half_z


# A fixed permutation seed so per-seed "schedules" are reproducible across runs.
_SCHEDULE_SALT = 0x5130A


def _schedule(seed: int, options: list) -> Any:
    """Pick ``options[perm[seed % N]]`` under a fixed permutation of ``range(N)``.

    Independent per-seed sampling collides (birthday problem), so a task cannot
    guarantee one distinct instance per seed from ``rng.choice`` alone. Indexing a
    *fixed shuffle* instead makes the first ``N`` seeds hit ``N`` distinct options,
    so any ``options`` list of length ``>= 20`` yields 20 distinct instances across
    the benchmark seeds 0-19 while still looking unordered to a solver.
    """

    n = len(options)
    perm = np.random.default_rng(_SCHEDULE_SALT).permutation(n)
    return options[int(perm[int(seed) % n])]


def _offset_grid(radius: float, step: float) -> list[tuple[float, float]]:
    """A symmetric ``(dx, dy)`` grid in ``[-radius, radius]^2`` at ``step`` pitch."""

    ticks = np.round(np.arange(-radius, radius + step / 2, step), 4)
    return [(float(dx), float(dy)) for dx in ticks for dy in ticks]


def _colors(seed: int, count: int) -> list[str]:
    """Cycle the palette independently from geometry and numerical targets."""

    return [OBJECT_COLORS[(int(seed) + i) % len(OBJECT_COLORS)] for i in range(count)]


def _material_colors(seed: int, slots: tuple[str, ...]) -> dict[str, str]:
    return {f"s30a_{slot}": color for slot, color in zip(slots, _colors(seed, len(slots)))}


@dataclass(frozen=True)
class Box:
    """One rigid primitive in a scene's object pool.

    Attributes:
        name: MuJoCo body name.
        joint: Free-joint name, or ``None`` for a welded (fixed) reference body.
        half: AABB half-extents ``(hx, hy, hz)`` in metres.
        color: Key into ``common.COLORS`` for a shared material, or ``""`` for a
            dedicated per-body material ``f"{name}_mat"`` recoloured per seed.
        mass: Body mass in kilograms.
        nominal: Nominal ``(x, y)`` at ``qpos0`` (scatter centre / fixed pose).
        shape: Primitive geometry; cylinder XY half-extents both equal its radius.
    """

    name: str
    joint: str | None
    half: tuple[float, float, float]
    color: str
    mass: float
    nominal: tuple[float, float]
    shape: Literal["box", "cylinder"] = "box"


@dataclass(frozen=True)
class SceneDef:
    """A buildable scene: object pool + optional visual marker decals."""

    stem: str
    model_name: str
    boxes: tuple[Box, ...]
    markers: str = ""  # extra worldbody XML (visual-only decals)
    marker_opacity: float = 0.35
    materials: tuple[str, ...] = ()  # extra per-decal materials, recoloured per seed


@dataclass(frozen=True)
class Instance:
    """A seeded, serialisable task instance carried through randomizer metadata."""

    task_name: str
    seed: int
    prompt: str
    goal: dict[str, Any]
    reference_poses: dict[str, dict[str, list[float]]] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "task_name": self.task_name,
            "goal": dict(self.goal),
            "reference_poses": {
                j: {"pos": list(p["pos"]), "quat": list(p["quat"])} for j, p in self.reference_poses.items()
            },
        }


_SAMPLED_FIELDS = {
    "equal_towers": ("colors", "patch_a", "patch_b", "patch_a_yaw", "patch_b_yaw", "patch_a_half", "patch_b_half"),
    "clear_passage": (
        "colors",
        "target_width_m",
        "target_height_m",
        "required_pieces",
        "beam_length_mm",
        "pillar_block_heights_mm",
        "patch_center",
        "patch_half",
        "patch_yaw",
        "pad_color",
    ),
    "three_steps": (
        "colors",
        "columns",
        "heights",
        "color_mode",
        "step_colors",
        "row_family",
        "row_yaw",
        "tall_end",
        "gap_mm",
        "cube_side_mm",
    ),
    "cantilever": (
        "colors",
        "overhang_target_m",
        "overhang_direction",
        "support_shape",
        "support_width_mm",
        "support_height_mm",
        "beam_length_mm",
        "beam_width_mm",
        "beam_thickness_mm",
    ),
    "height_map": ("colors", "cells", "counts", "cell_colors", "board_yaw", "cell_layout", "cell_pitch_mm"),
    "rectangle": ("colors", "rect_center", "rect_yaw", "rect_w", "rect_h"),
    "grid_transform": ("rule", "colors", "clue_cells", "targets", "board_offset", "cube_side_mm"),
}


def _instance(task_name: str, seed: int, prompt: str, goal: dict, ref: dict) -> Instance:
    goal["sampled_attributes"] = {field: goal[field] for field in _SAMPLED_FIELDS[goal["kind"]]}
    for attribute in ("rotation_degrees", "texture"):
        if attribute in goal:
            goal["sampled_attributes"][attribute] = goal[attribute]
    return Instance(task_name, int(seed), prompt, goal, ref)


def _j(stem: str, name: str) -> str:
    return f"s30a_{stem}_{name}_joint"


def _b(stem: str, name: str) -> str:
    return f"s30a_{stem}_{name}"


def _pose(x: float, y: float, z: float, *, yaw: float = 0.0) -> dict[str, list[float]]:
    return {
        "pos": [float(x), float(y), float(z)],
        "quat": [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))],
    }


# ===========================================================================
# 003 — Build Towers of Equal Height
# ===========================================================================

EQT_STEM = "equal_towers"
EQT_COLORS = ROTATE_OBJECT_COLORS
_EQT_A_HALF = (0.02, 0.02, 0.01)  # 40 x 40 x 20 mm (set A, x3)
_EQT_B_HALF = (0.02, 0.02, 0.015)  # 40 x 40 x 30 mm (set B, x2)
EQT_PATCH_A = (CX, 0.17)
EQT_PATCH_B = (CX, -0.17)
EQT_PATCH_HALVES = ((0.055, 0.055), (0.055, 0.055))  # registry scene: two 110 x 110 mm pads
EQT_PATCH_SIDE_RANGE_MM = (70, 150)
EQT_PA_BODY = "s30a_eqt_pa_body"
EQT_PB_BODY = "s30a_eqt_pb_body"
EQT_PATCH_YAW_RANGE = (-np.pi / 4, np.pi / 4)
EQT_PATCH_CLEARANCE_M = 0.03

EQT_A_JOINTS = tuple(_j(EQT_STEM, f"a{k}") for k in range(3))
EQT_B_JOINTS = tuple(_j(EQT_STEM, f"b{k}") for k in range(2))


def equal_towers_patch_halves(seed: int | None = None) -> tuple[tuple[float, float], tuple[float, float]]:
    """Half-extents of pads A and B; ``seed`` selects one compiled scene variant.

    Every side is drawn independently in whole millimetres, so the two pads of a
    variant generally differ in both size and proportions.
    """

    if seed is None:
        return EQT_PATCH_HALVES
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3003, 1]))
    low, high = EQT_PATCH_SIDE_RANGE_MM
    sides_mm = rng.integers(low, high + 1, size=(2, 2)).tolist()
    return tuple(tuple(side / 2000 for side in pad) for pad in sides_mm)


def equal_towers_scene(
    seed: int | None = None, *, patch_halves: tuple[tuple[float, float], tuple[float, float]] | None = None
) -> SceneDef:
    """Five blocks and two build pads; ``seed`` selects the compiled pad dimensions."""

    half_a, half_b = equal_towers_patch_halves(seed) if patch_halves is None else patch_halves
    boxes = [
        Box(_b(EQT_STEM, "a0"), EQT_A_JOINTS[0], _EQT_A_HALF, "amber", 0.08, (0.48, 0.30)),
        Box(_b(EQT_STEM, "a1"), EQT_A_JOINTS[1], _EQT_A_HALF, "amber", 0.08, (0.55, 0.30)),
        Box(_b(EQT_STEM, "a2"), EQT_A_JOINTS[2], _EQT_A_HALF, "amber", 0.08, (0.62, 0.30)),
        Box(_b(EQT_STEM, "b0"), EQT_B_JOINTS[0], _EQT_B_HALF, "purple", 0.10, (0.50, -0.30)),
        Box(_b(EQT_STEM, "b1"), EQT_B_JOINTS[1], _EQT_B_HALF, "purple", 0.10, (0.60, -0.30)),
    ]
    markers = _welded_marker(
        EQT_PA_BODY, EQT_PATCH_A, _patch_marker("eqt_pa", (0.0, 0.0), size=half_a, material="s30a_amber")
    ) + _welded_marker(
        EQT_PB_BODY, EQT_PATCH_B, _patch_marker("eqt_pb", (0.0, 0.0), size=half_b, material="s30a_purple")
    )
    return SceneDef(EQT_STEM, "yam_reasoning_pnp_a_equal_towers", tuple(boxes), markers)


def equal_towers_instance(
    seed: int, patch_halves: tuple[tuple[float, float], tuple[float, float]] = EQT_PATCH_HALVES
) -> Instance:
    """Place and rotate the two compiled pads; ``patch_halves`` are their compiled half-extents."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3003]))
    xmin, xmax, ymin, ymax = WORKSPACE_BOUNDS
    halves = np.asarray(patch_halves, dtype=np.float64)
    for _ in range(256):
        yaws = rng.uniform(*EQT_PATCH_YAW_RANGE, size=2)
        c, s = np.abs(np.cos(yaws)), np.abs(np.sin(yaws))
        extent = np.column_stack((halves[:, 0] * c + halves[:, 1] * s, halves[:, 0] * s + halves[:, 1] * c))
        centers = rng.uniform([xmin, ymin] + extent, [xmax, ymax] - extent)
        # Bounding circles leave a clear gap between the two rotated pads.
        if np.linalg.norm(centers[0] - centers[1]) >= np.linalg.norm(halves, axis=1).sum() + EQT_PATCH_CLEARANCE_M:
            break
    else:
        raise RuntimeError(f"seed {seed}: could not place two separated tower pads")
    colors = [EQT_COLORS[(seed + index) % len(EQT_COLORS)] for index in range(2)]
    return equal_towers_from_geometry(seed, halves, centers, yaws, colors)


def equal_towers_from_geometry(seed, halves, centers, yaws, colors) -> Instance:
    """Construct the native goal and prompt from validated explicit geometry."""
    halves = np.asarray(halves, dtype=np.float64)
    patch_a, patch_b = np.asarray(centers).tolist()
    yaw_a, yaw_b = np.asarray(yaws).tolist()
    ref: dict[str, dict[str, list[float]]] = {}
    z = TABLE_TOP_Z
    for jnt in EQT_A_JOINTS:
        z += _EQT_A_HALF[2]
        ref[jnt] = _pose(*patch_a, z, yaw=yaw_a)
        z += _EQT_A_HALF[2]
    z = TABLE_TOP_Z
    for jnt in EQT_B_JOINTS:
        z += _EQT_B_HALF[2]
        ref[jnt] = _pose(*patch_b, z, yaw=yaw_b)
        z += _EQT_B_HALF[2]
    goal = {
        "kind": "equal_towers",
        "stability_seconds": 0.0,
        "reference_settle_seconds": 5.0,
        "max_drift_m": 0.003,
        "group_a_joints": list(EQT_A_JOINTS),
        "group_b_joints": list(EQT_B_JOINTS),
        "a_half": list(_EQT_A_HALF),
        "b_half": list(_EQT_B_HALF),
        "patch_a": list(patch_a),
        "patch_b": list(patch_b),
        "patch_a_yaw": yaw_a,
        "patch_b_yaw": yaw_b,
        "patch_a_half": halves[0].tolist(),
        "patch_b_half": halves[1].tolist(),
        "height_tol_m": 0.003,
        "patch_xy_tol_m": 0.0,
        "table_top_z": TABLE_TOP_Z,
        "marker_bodies": {EQT_PA_BODY: [patch_a[0], patch_a[1], 0.0], EQT_PB_BODY: [patch_b[0], patch_b[1], 0.0]},
        "material_colors": {"s30a_amber": colors[0], "s30a_purple": colors[1]},
        "colors": colors,
    }
    prompt = (
        f"Build two separate towers of equal height: stack all {colors[0]} blocks on the "
        f"{colors[0]} patch and all {colors[1]} blocks on the {colors[1]} patch so the two towers "
        "reach the same height. Let go and keep both standing."
    )
    return _instance("reasoning_pnp_a_equal_towers", seed, prompt, goal, ref)


# ===========================================================================
# 004 — Build a Clear Passage
# ===========================================================================

PASS_STEM = "clear_passage"
PASS_SUPPORT_HALVES = ((0.02, 0.02, 0.015), (0.02, 0.02, 0.020), (0.02, 0.02, 0.025))
PASS_BEAM_HALVES = ((0.06, 0.015, 0.010), (0.08, 0.020, 0.0125), (0.10, 0.025, 0.015))
PASS_SUPPORT_PAIRS = tuple(tuple(_j(PASS_STEM, f"support_{kind}_{side}") for side in range(2)) for kind in range(3))
PASS_BEAM_JOINTS = tuple(_j(PASS_STEM, f"beam_{kind}") for kind in range(3))
PASS_JOINTS = tuple(j for pair in PASS_SUPPORT_PAIRS for j in pair) + PASS_BEAM_JOINTS
PASS_HALVES = tuple(half for half in PASS_SUPPORT_HALVES for _ in range(2)) + PASS_BEAM_HALVES
PASS_ROLE_MATERIAL_COLORS = (*OBJECT_COLORS, "slate")
PASS_PALETTE = (*PASS_ROLE_MATERIAL_COLORS, "cyan", "orange", "pink", "lime", "navy")
PASS_MARKER_BODY = "s30a_pass_marker_body"
# Opening widths (inner-face gap) offered with each beam, shortest beam first.
PASS_OPENING_WIDTHS = tuple(
    tuple(mm / 1000 for mm in range(low, high + 1, step))
    for low, high, step in ((40, 60, 2), (60, 100, 4), (80, 120, 4))
)
PASS_PAD_HALF = (0.055, 0.120)  # registry scene: 110 x 240 mm, long enough for every beam
# Pad kept clear beyond each end of the finished passage. Supports turned 45 degrees
# reach 16.6 mm further out than square-on ones, so any support yaw stays on the pad.
PASS_PAD_MARGIN_M = 0.017
_PASS_PAD_HALF_WIDTH_RANGE_MM = (38, 74)
_PASS_PAD_MARGIN_RANGE_MM = (17, 30)


def _passage_half_span(beam_kind: int, width: float) -> float:
    """Half the pad length a finished passage occupies along the pad's long direction."""

    support_side = 2 * PASS_SUPPORT_HALVES[0][1]
    return max(PASS_BEAM_HALVES[beam_kind][0], width / 2 + support_side)


def _passage_fits(pad_half: tuple[float, float], beam_kind: int, width: float) -> bool:
    return _passage_half_span(beam_kind, width) + PASS_PAD_MARGIN_M <= pad_half[1] + 1e-9


def _passage_preference(seed: int) -> tuple[int, float]:
    """The beam and opening width a seed requests whenever the compiled pad can hold them."""

    beam_kind = int(_schedule(seed // 3, [0, 1, 2]))
    return beam_kind, float(_schedule(seed // 9, list(PASS_OPENING_WIDTHS[beam_kind])))


def clear_passage_pad_half(seed: int | None = None) -> tuple[float, float]:
    """Half-extents of the build pad; ``seed`` selects one compiled scene variant.

    A variant's pad is sized in whole millimetres around the passage the same
    seed prefers, so a scene variant and its matching episode seed agree.
    """

    if seed is None:
        return PASS_PAD_HALF
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3004, 1]))
    half_width_mm = int(rng.integers(_PASS_PAD_HALF_WIDTH_RANGE_MM[0], _PASS_PAD_HALF_WIDTH_RANGE_MM[1] + 1))
    margin_mm = int(rng.integers(_PASS_PAD_MARGIN_RANGE_MM[0], _PASS_PAD_MARGIN_RANGE_MM[1] + 1))
    span_mm = round(1000 * _passage_half_span(*_passage_preference(seed)))
    return half_width_mm / 1000, (span_mm + margin_mm) / 1000


def clear_passage_scene(seed: int | None = None, *, pad_half: tuple[float, float] | None = None) -> SceneDef:
    """Nine candidate pieces and one build pad; ``seed`` selects the compiled pad dimensions."""

    boxes = []
    for kind, (pair, half) in enumerate(zip(PASS_SUPPORT_PAIRS, PASS_SUPPORT_HALVES, strict=True)):
        for side, joint in enumerate(pair):
            boxes.append(
                Box(
                    joint.removesuffix("_joint"),
                    joint,
                    half,
                    PASS_PALETTE[kind],
                    0.10,
                    (0.48 + 0.14 * side, -0.25 + 0.10 * kind),
                )
            )
    for kind, (joint, half) in enumerate(zip(PASS_BEAM_JOINTS, PASS_BEAM_HALVES, strict=True)):
        boxes.append(
            Box(joint.removesuffix("_joint"), joint, half, PASS_PALETTE[3 + kind], 0.12, (CX, 0.10 + 0.10 * kind))
        )
    markers = _welded_marker(
        PASS_MARKER_BODY,
        (CX, CY),
        _patch_marker("pass_patch", (0.0, 0.0), size=clear_passage_pad_half(seed) if pad_half is None else pad_half),
    )
    return SceneDef(PASS_STEM, "yam_reasoning_pnp_a_clear_passage", tuple(boxes), markers)


def clear_passage_instance(seed: int, pad_half: tuple[float, float] = PASS_PAD_HALF) -> Instance:
    """Sample one passage for the compiled pad; ``pad_half`` are the pad's compiled half-extents.

    A seed builds its preferred passage when the pad can hold it, and otherwise
    the longest beam with the widest opening that fits.
    """

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3004]))
    levels = int(_schedule(seed, [1, 2, 3]))
    kinds = sorted(rng.choice(3, size=levels, replace=False).tolist())
    beam_kind, width = _passage_preference(seed)
    if not _passage_fits(pad_half, beam_kind, width):
        beam_kind, width = max(
            (kind, option)
            for kind, options in enumerate(PASS_OPENING_WIDTHS)
            for option in options
            if _passage_fits(pad_half, kind, option)
        )
    patch_half = np.asarray(pad_half, dtype=np.float64)
    xmin, xmax, ymin, ymax = WORKSPACE_BOUNDS
    for _ in range(256):
        yaw = float(rng.uniform(-np.pi, np.pi))
        c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
        extent = np.array([patch_half[0] * c + patch_half[1] * s, patch_half[0] * s + patch_half[1] * c])
        if 2 * extent[0] < xmax - xmin:
            center = rng.uniform([xmin, ymin] + extent, [xmax, ymax] - extent)
            break
    else:
        raise RuntimeError(f"seed {seed}: could not fit passage pad in the workspace")
    colors = list(rng.permutation(PASS_PALETTE)[: len(PASS_ROLE_MATERIAL_COLORS)])
    named_colors = {colors[kind] for kind in kinds} | {colors[3 + beam_kind]}
    pad_color = str(rng.choice([color for color in PASS_PALETTE if color not in named_colors]))
    return clear_passage_from_parameters(seed, pad_half, kinds, beam_kind, width, center, yaw, colors, pad_color)


def clear_passage_from_parameters(seed, pad_half, kinds, beam_kind, width, center, yaw, colors, pad_color) -> Instance:
    """Construct the native reference and prompt from resolved passage parameters."""
    levels = len(kinds)
    beam_joint = PASS_BEAM_JOINTS[beam_kind]
    beam_half = PASS_BEAM_HALVES[beam_kind]
    height = sum(2 * PASS_SUPPORT_HALVES[kind][2] for kind in kinds)
    patch_half = np.asarray(pad_half, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    ref = {}
    for side, sign in enumerate((-1, 1)):
        xy = center + rotation @ [0.0, sign * (width / 2 + 0.02)]
        z = TABLE_TOP_Z
        for kind in kinds:
            half = PASS_SUPPORT_HALVES[kind]
            ref[PASS_SUPPORT_PAIRS[kind][side]] = _pose(*xy, z + half[2], yaw=yaw)
            z += 2 * half[2]
    ref[beam_joint] = _pose(*center, TABLE_TOP_Z + height + beam_half[2], yaw=yaw + np.pi / 2)
    supports = [j for kind in kinds for j in PASS_SUPPORT_PAIRS[kind]]
    active = supports + [beam_joint]
    block_heights = [int(round(2000 * PASS_SUPPORT_HALVES[kind][2])) for kind in kinds]
    # Both blocks of one height share a color and every beam has its own, so six colors name six kinds.
    piece_colors = {
        **{joint: str(colors[kind]) for kind, pair in enumerate(PASS_SUPPORT_PAIRS) for joint in pair},
        **{joint: str(colors[3 + kind]) for kind, joint in enumerate(PASS_BEAM_JOINTS)},
    }
    goal = {
        "kind": "clear_passage",
        "stability_seconds": 0.0,
        "reference_settle_seconds": 5.0,
        "max_drift_m": 0.003,
        "sup_joints": supports,
        "beam_joint": beam_joint,
        "object_halves": {joint: list(half) for joint, half in zip(PASS_JOINTS, PASS_HALVES, strict=True)},
        "beam_half": list(beam_half),
        "active_joints": active,
        "distractor_joints": [joint for joint in PASS_JOINTS if joint not in active],
        "pillar_blocks": levels,
        "pillar_block_heights_mm": block_heights,
        "required_pieces": len(active),
        "beam_length_mm": int(round(2000 * beam_half[0])),
        "target_width_m": width,
        "target_height_m": height,
        "tol_m": 0.003,
        "width_tol_m": 0.003,
        "table_top_z": TABLE_TOP_Z,
        "patch_center": center.tolist(),
        "patch_half": patch_half.tolist(),
        "patch_yaw": yaw,
        "pad_color": pad_color,
        "piece_colors": piece_colors,
        "marker_bodies": {PASS_MARKER_BODY: [*center, 0.0]},
        "material_colors": {
            **{f"s30a_{slot}": color for slot, color in zip(PASS_ROLE_MATERIAL_COLORS, colors, strict=True)},
            "s30a_marker": pad_color,
        },
        "colors": colors,
    }
    blocks = [
        f"one {piece_colors[PASS_SUPPORT_PAIRS[kind][0]]} {block_height} mm block"
        for kind, block_height in zip(kinds, block_heights, strict=True)
    ]
    pillar = (
        f"Build each pillar from {blocks[0]}."
        if levels == 1
        else f"Build each pillar by stacking {', '.join(blocks[:-1])} and {blocks[-1]}, in any order."
    )
    prompt = (
        f"Build a clear passage on the {pad_color} pad. {pillar} "
        f"Rest the {piece_colors[beam_joint]} {goal['beam_length_mm']} mm beam across the two pillars. "
        f"The opening must be {int(round(width * 1000))} mm wide along the pad's long direction "
        f"and {int(round(height * 1000))} mm tall underneath. "
        f"Use all {len(active)} named pieces, leave the other pieces off the pad, and release the structure."
    )
    return _instance("reasoning_pnp_a_clear_passage", seed, prompt, goal, ref)


# ===========================================================================
# 005 — Build Three Steps
# ===========================================================================

STEP_STEM = "three_steps"
STEP_COLORS = ROTATE_OBJECT_COLORS
STEP_JOINTS = tuple(_j(STEP_STEM, f"c{k}") for k in range(6))
STEP_CUBE_BODIES = tuple(_b(STEP_STEM, f"c{k}") for k in range(6))
STEP_CUBE_MATERIALS = tuple(f"{body}_mat" for body in STEP_CUBE_BODIES)
# One welded body per column marker, so the pitch and the row pose change at reset.
STEP_COL_BODIES = tuple(f"s30a_step_col{k}_body" for k in range(3))
# Cubes of each step, lowest step first: the single cube, the pair and the triple.
STEP_GROUPS = (STEP_JOINTS[:1], STEP_JOINTS[1:3], STEP_JOINTS[3:])
STEP_SIDES_MM = tuple(range(30, 41))  # cube sides offered by scene variants
STEP_MARKER_RIM_MM = 7  # a marker is this much wider than the cube it holds
STEP_GAPS_MM = tuple(range(16, 41))  # free space between neighbouring cubes along the row
# A cube this far off its column centre still sits visibly on its marker,
# while half the smallest pitch (23 mm) stays well beyond it.
STEP_XY_TOL_M = 0.010
STEP_TILT_MAX_RAD = float(np.deg2rad(5.0))
# The row runs across the top view (left-right) or along it (bottom-top), turned up to 30 degrees.
STEP_ROW_FAMILIES = {"horizontal": 0.0, "vertical": np.pi / 2}
STEP_YAW_JITTER = float(np.deg2rad(30.0))
STEP_COLOR_MODES = ("single", "per_step")
STEP_MARKER_COLOR = "slate"
STEP_CUBE_X_MAX = 0.65
# A full-height column of 40 mm cubes needs its top placement at most this far out near y = 0.
STEP_TALL_X_MAX = 0.60
_STEP_ORIENTATIONS = tuple((family, tall_first) for family in STEP_ROW_FAMILIES for tall_first in (False, True))
_STEP_COUNT_WORDS = {1: "one", 2: "two", 3: "three"}


def three_steps_cube_half(seed: int | None = None) -> tuple[float, float, float]:
    """Cube half-extents; ``seed`` selects one compiled scene variant's cube side."""

    if seed is None:
        return CUBE_HALF
    side = int(_schedule(seed, list(STEP_SIDES_MM)))
    return (side / 2000, side / 2000, side / 2000)


def three_steps_marker_half(cube_half: tuple[float, float, float]) -> float:
    """Half side of the square column marker that holds a cube of ``cube_half``."""

    return (round(2000 * cube_half[0]) + STEP_MARKER_RIM_MM) / 2000


def three_steps_scene(seed: int | None = None, *, cube_side_mm: int | None = None) -> SceneDef:
    """Six cubes and three square column markers; ``seed`` selects the compiled cube side."""

    if cube_side_mm is None:
        half = three_steps_cube_half(seed)
    else:
        if cube_side_mm not in STEP_SIDES_MM:
            raise ValueError(f"cube_side_mm must be one of {STEP_SIDES_MM}")
        half = (cube_side_mm / 2000,) * 3
    nominals = [(0.48, 0.30), (0.55, 0.30), (0.62, 0.30), (0.48, -0.30), (0.55, -0.30), (0.62, -0.30)]
    boxes = tuple(Box(STEP_CUBE_BODIES[k], STEP_JOINTS[k], half, "", 0.05, nominals[k]) for k in range(6))
    marker_half = three_steps_marker_half(half)
    pitch = 2 * half[0] + STEP_GAPS_MM[0] / 1000
    markers = "".join(
        _welded_marker(
            body, (CX, CY + (1 - k) * pitch), _patch_marker(f"step_c{k}", (0.0, 0.0), size=(marker_half,) * 2)
        )
        for k, body in enumerate(STEP_COL_BODIES)
    )
    return SceneDef(STEP_STEM, "yam_reasoning_pnp_a_three_steps", boxes, markers, marker_opacity=1.0)


def _step_local_offsets(pitch: float) -> np.ndarray:
    """Column centres in the row frame; column 0 lies on the row's local +y side."""

    return np.array([[0.0, (1 - k) * pitch] for k in range(3)])


def _step_center_bounds(rel: np.ndarray, extent: float, tall: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-centre box keeping every marker in the workspace and every column reachable."""

    xmin, xmax = WORKSPACE_BOUNDS[:2]
    x_caps = np.full(3, min(xmax - extent, STEP_CUBE_X_MAX))
    x_caps[tall] = min(x_caps[tall], STEP_TALL_X_MAX)
    low = np.array([xmin + extent - rel[:, 0].min(), -DESTINATION_Y_LIMIT + extent - rel[:, 1].min()])
    high = np.array([(x_caps - rel[:, 0]).min(), DESTINATION_Y_LIMIT - extent - rel[:, 1].max()])
    return low, high


def _step_rotation(yaw: float) -> np.ndarray:
    return np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])


def three_steps_gaps_mm(family: str, tall_first: bool, cube_half: tuple[float, float, float]) -> list[int]:
    """Column gaps whose straight row fits the workspace for this orientation and cube size."""

    marker_half = three_steps_marker_half(cube_half)
    tall = 0 if tall_first else 2
    gaps = []
    for gap in STEP_GAPS_MM:
        rel = _step_local_offsets(2 * cube_half[0] + gap / 1000) @ _step_rotation(STEP_ROW_FAMILIES[family]).T
        low, high = _step_center_bounds(rel, marker_half, tall)
        if np.all(low <= high):
            gaps.append(gap)
    return gaps


def three_steps_instance(
    seed: int,
    cube_half: tuple[float, float, float] = CUBE_HALF,
    marker_half: float | None = None,
    *,
    overrides: dict[str, Any] | None = None,
) -> Instance:
    """Sample one staircase row; ``cube_half`` and ``marker_half`` are the compiled sizes.

    Column 0 lies at the row's local +y end, so a ``horizontal`` row starts at
    the top view's left and a ``vertical`` row at its bottom. ``heights`` lists
    the column counts in that order.
    """

    overrides = {} if overrides is None else dict(overrides)
    allowed = {"row_family", "tall_first", "color_mode", "gap_mm", "row_yaw", "row_center", "step_colors"}
    if unknown := set(overrides) - allowed:
        raise ValueError(f"unknown three-steps overrides: {sorted(unknown)}")
    marker_half = three_steps_marker_half(cube_half) if marker_half is None else marker_half
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3005]))
    family, tall_first = _schedule(seed, list(_STEP_ORIENTATIONS))
    color_mode = str(_schedule(seed // len(_STEP_ORIENTATIONS) // len(STEP_SIDES_MM), list(STEP_COLOR_MODES)))
    family = overrides.get("row_family", family)
    tall_first = overrides.get("tall_first", tall_first)
    color_mode = overrides.get("color_mode", color_mode)
    if family not in STEP_ROW_FAMILIES or type(tall_first) is not bool or color_mode not in STEP_COLOR_MODES:
        raise ValueError("invalid row_family, tall_first or color_mode")
    gaps = three_steps_gaps_mm(family, tall_first, cube_half)
    if not gaps:
        raise ValueError(f"seed {seed}: no column gap fits a {family} row of {cube_half} cubes")
    sampled_gap = int(rng.choice(gaps))
    gap_mm = overrides.get("gap_mm", sampled_gap)
    if gap_mm not in gaps:
        raise ValueError(f"gap_mm must be one of {gaps} for this cube size and row family")
    side = 2 * cube_half[0]
    pitch = side + gap_mm / 1000
    heights = [3, 2, 1] if tall_first else [1, 2, 3]
    tall = int(np.argmax(heights))
    for _ in range(256):
        sampled_yaw = STEP_ROW_FAMILIES[family] + float(rng.uniform(-STEP_YAW_JITTER, STEP_YAW_JITTER))
        yaw = float(overrides.get("row_yaw", sampled_yaw))
        if not np.isfinite(yaw) or abs(yaw - STEP_ROW_FAMILIES[family]) > STEP_YAW_JITTER + 1e-12:
            raise ValueError("row_yaw must be within 30 degrees of the selected row family")
        rel = _step_local_offsets(pitch) @ _step_rotation(yaw).T
        extent = marker_half * (abs(np.cos(yaw)) + abs(np.sin(yaw)))
        low, high = _step_center_bounds(rel, extent, tall)
        if np.all(low <= high):
            sampled_center = rng.uniform(low, high)
            center = np.asarray(overrides.get("row_center", sampled_center), dtype=np.float64)
            if center.shape != (2,) or not np.isfinite(center).all() or np.any(center < low) or np.any(center > high):
                raise ValueError(f"row_center must be inside [{low.tolist()}, {high.tolist()}] metres")
            break
        if "row_yaw" in overrides:
            raise ValueError("selected row orientation and gap do not fit the workspace")
    else:
        raise RuntimeError(f"seed {seed}: could not fit the staircase row in the workspace")
    columns = center + rel
    if color_mode == "single":
        step_colors = [str(rng.choice(STEP_COLORS))] * 3
    else:
        step_colors = [str(color) for color in rng.permutation(STEP_COLORS)[:3]]
    step_colors = list(overrides.get("step_colors", step_colors))
    if len(step_colors) != 3 or any(color not in STEP_COLORS for color in step_colors):
        raise ValueError(f"step_colors must contain three values from {STEP_COLORS}")
    if len(set(step_colors)) != (1 if color_mode == "single" else 3):
        raise ValueError("single mode requires identical colors; per_step mode requires three distinct colors")
    # Markers stay gray: coloured squares the size of a cube read as cubes in the top view.
    marker_color = STEP_MARKER_COLOR
    cube_colors = {joint: step_colors[step] for step, group in enumerate(STEP_GROUPS) for joint in group}
    column_joints = [list(STEP_GROUPS[h - 1]) for h in heights]
    ref: dict[str, dict[str, list[float]]] = {}
    for (col_x, col_y), joints in zip(columns, column_joints, strict=True):
        for level, joint in enumerate(joints):
            ref[joint] = _pose(col_x, col_y, TABLE_TOP_Z + side * (level + 0.5), yaw=yaw)
    if family == "horizontal":
        tall_end = "left" if tall_first else "right"
    else:
        tall_end = "bottom" if tall_first else "top"
    goal = {
        "kind": "three_steps",
        "stability_seconds": 0.0,
        "reference_settle_seconds": 5.0,
        "max_drift_m": 0.003,
        "joints": list(STEP_JOINTS),
        "columns": columns.tolist(),
        "heights": heights,
        "column_joints": column_joints,
        "color_mode": color_mode,
        "row_family": family,
        "row_center": center.tolist(),
        "row_yaw": yaw,
        "tall_end": tall_end,
        "gap_mm": gap_mm,
        "pitch_mm": int(round(1000 * pitch)),
        "cube_half": list(cube_half),
        "cube_side_mm": int(round(1000 * side)),
        "marker_half": marker_half,
        "cube_full_h": side,
        "xy_tol_m": STEP_XY_TOL_M,
        "z_tol_m": 0.003,
        "tilt_max_rad": STEP_TILT_MAX_RAD,
        "table_top_z": TABLE_TOP_Z,
        "step_colors": step_colors,
        "cube_colors": cube_colors,
        "marker_color": marker_color,
        "marker_bodies": {body: [*xy, 0.0] for body, xy in zip(STEP_COL_BODIES, columns.tolist(), strict=True)},
        "marker_yaws": {body: yaw for body in STEP_COL_BODIES},
        "material_colors": {
            **{material: cube_colors[joint] for material, joint in zip(STEP_CUBE_MATERIALS, STEP_JOINTS, strict=True)},
            "s30a_marker": marker_color,
        },
        "colors": list(dict.fromkeys(step_colors)),
    }
    lead = (
        f"Build a three-step staircase on the row of three gray squares, with the tallest step on the "
        f"square at the {tall_end} end of the row in the top view"
    )
    if color_mode == "single":
        body = (
            f": stack the six {step_colors[0]} cubes into columns of one, two and three cubes in that order "
            "along the row, one column on each square."
        )
    else:
        steps = [
            f"the single {color} cube" if n == 1 else f"the {_STEP_COUNT_WORDS[n]} {color} cubes"
            for n, color in zip((1, 2, 3), step_colors, strict=True)
        ]
        body = (
            f". The lowest step is {steps[0]}, the middle step is a column of {steps[1]} and the tallest step "
            f"is a column of {steps[2]}."
        )
    prompt = f"{lead}{body} Release the cubes and keep the steps standing."
    return _instance("reasoning_pnp_a_three_steps", seed, prompt, goal, ref)


# ===========================================================================
# 006 — Build a Cantilever
# ===========================================================================

CANT_STEM = "cantilever"
_CANT_BASE_HALF = (0.035, 0.03, 0.015)  # 70 x 60 x 30 mm
_CANT_BAR_HALF = (0.06, 0.02, 0.0125)  # 120 x 40 x 25 mm
CANT_BASE_J = _j(CANT_STEM, "base")
CANT_BAR_J = _j(CANT_STEM, "bar")
# Filter these distinct targets against the compiled support and beam.
CANT_OVERHANGS = tuple(mm / 1000 for mm in range(20, 101, 2))
CANT_SUPPORT_FAMILIES = ("square", "rectangle", "cylinder")
_CANT_SUPPORT_SPANS = tuple(mm / 1000 for mm in range(60, 91, 2))
_CANT_SUPPORT_HEIGHTS = tuple(mm / 1000 for mm in range(20, 41, 2))
# Depth along x as a fraction of the span along the overhang axis.
_CANT_SUPPORT_DEPTH_RATIOS = {
    "square": (1.0,),
    "rectangle": tuple(round(0.65 + 0.015 * i, 3) for i in range(11)),
    "cylinder": (1.0,),
}
_CANT_BEAM_LENGTHS = tuple(mm / 1000 for mm in range(120, 241, 10))
_CANT_BEAM_WIDTHS = tuple(mm / 1000 for mm in range(24, 49, 2))
_CANT_BEAM_THICKNESSES = tuple(mm / 1000 for mm in range(12, 29))


def _cantilever_geometry(seed: int, family: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Select one geometry without materializing the Cartesian product of dimensions."""
    pools = (
        _CANT_SUPPORT_SPANS,
        _CANT_SUPPORT_DEPTH_RATIOS[family],
        _CANT_SUPPORT_HEIGHTS,
        _CANT_BEAM_LENGTHS,
        _CANT_BEAM_WIDTHS,
        _CANT_BEAM_THICKNESSES,
    )
    count = prod(len(pool) for pool in pools)
    # A coprime affine permutation visits every geometry once, using constant memory.
    stride = 104729
    while gcd(stride, count) != 1:
        stride += 2
    index = (int(seed) * stride + _SCHEDULE_SALT) % count
    dimensions = []
    for pool in pools:
        index, digit = divmod(index, len(pool))
        dimensions.append(pool[digit])
    span, ratio, height, length, width, thickness = dimensions
    return (span * ratio / 2, span / 2, height / 2), (length / 2, width / 2, thickness / 2)


def cantilever_scene(seed: int | None = None) -> SceneDef:
    """One support and one beam; ``seed`` selects their compiled shape and dimensions.

    Seeds cycle through the support families. Each family visits its dimension
    combinations through a fixed permutation without storing the full product.
    """

    boxes = (
        Box(_b(CANT_STEM, "base"), CANT_BASE_J, _CANT_BASE_HALF, "slate", 0.30, (0.50, 0.26)),
        Box(_b(CANT_STEM, "bar"), CANT_BAR_J, _CANT_BAR_HALF, "amber", 0.12, (0.60, -0.26)),
    )
    if seed is not None:
        family_index, step = seed % len(CANT_SUPPORT_FAMILIES), seed // len(CANT_SUPPORT_FAMILIES)
        family = CANT_SUPPORT_FAMILIES[family_index]
        support_half, beam_half = _cantilever_geometry(step, family)
        boxes = (
            Box(
                _b(CANT_STEM, "base"),
                CANT_BASE_J,
                support_half,
                "slate",
                0.30,
                (0.52, 0.24),
                shape="cylinder" if family == "cylinder" else "box",
            ),
            Box(_b(CANT_STEM, "bar"), CANT_BAR_J, beam_half, "amber", 0.10, (0.60, -0.26)),
        )
    return SceneDef(CANT_STEM, "yam_reasoning_pnp_a_cantilever", boxes)


def cantilever_instance(
    seed: int,
    pieces: tuple[Box, Box] | None = None,
    *,
    overhang_m: float | None = None,
    direction: int | None = None,
    colors: tuple[str, str] | None = None,
    center: tuple[float, float] | None = None,
) -> Instance:
    support, bar = cantilever_scene().boxes if pieces is None else pieces
    pieces = (support, bar)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 6003]))
    colors = list(_schedule(seed, list(permutations(PASS_PALETTE, len(pieces))))) if colors is None else list(colors)
    direction = (-1 if seed % 2 == 0 else 1) if direction is None else direction
    valid = [value for value in CANT_OVERHANGS if abs(value + support.half[1] - bar.half[0]) <= support.half[1] - 0.008]
    overhang = float(rng.choice(valid)) if overhang_m is None else float(overhang_m)
    if overhang not in valid or direction not in (-1, 1):
        raise ValueError("Selected overhang/direction is not feasible for the compiled geometry")
    if len(colors) != 2 or len(set(colors)) != 2 or any(c not in PASS_PALETTE for c in colors):
        raise ValueError("Select two distinct native piece colors")
    center = (float(rng.uniform(0.51, 0.59)), float(rng.uniform(-0.12, 0.12))) if center is None else center
    bar_y = center[1] + direction * (support.half[1] + overhang - bar.half[0])
    ref = {
        support.joint: _pose(*center, TABLE_TOP_Z + support.half[2]),
        bar.joint: _pose(center[0], bar_y, TABLE_TOP_Z + 2 * support.half[2] + bar.half[2], yaw=np.pi / 2),
    }
    if support.shape == "cylinder":
        support_shape = "cylinder"
    else:
        support_shape = "square block" if np.isclose(support.half[0], support.half[1]) else "rectangular block"
    edge = "right" if direction < 0 else "left"
    goal = {
        "kind": "cantilever",
        "stability_seconds": 0.0,
        "reference_settle_seconds": 5.0,
        "max_drift_m": 0.003,
        "base_joint": CANT_BASE_J,
        "bar_joint": CANT_BAR_J,
        "base_half": list(support.half),
        "bar_half": list(bar.half),
        "object_halves": {p.joint: list(p.half) for p in pieces},
        "object_shapes": {p.joint: p.shape for p in pieces},
        "object_masses": {p.joint: p.mass for p in pieces},
        "piece_colors": {p.joint: color for p, color in zip(pieces, colors, strict=True)},
        "support_shape": support_shape,
        "support_width_mm": int(round(2000 * support.half[1])),
        "support_height_mm": int(round(2000 * support.half[2])),
        "beam_length_mm": int(round(2000 * bar.half[0])),
        "beam_width_mm": int(round(2000 * bar.half[1])),
        "beam_thickness_mm": int(round(2000 * bar.half[2])),
        "overhang_target_m": overhang,
        "overhang_edge": "-y" if direction < 0 else "+y",
        "overhang_direction": edge,
        "tol_m": 0.003,
        "overhang_tol_m": 0.003,
        "balance_margin_m": 0.004,
        "table_top_z": TABLE_TOP_Z,
        "material_colors": {f"s30a_{p.color}": color for p, color in zip(pieces, colors, strict=True)},
        "colors": colors,
    }
    prompt = (
        f"Build a balanced cantilever. Use the {colors[0]} {support_shape} as the support. Rest the {colors[1]} "
        f"{goal['beam_length_mm']} mm beam flat on the support so it extends "
        f"{int(round(overhang * 1000))} mm past the support's {edge}-hand edge in the top view. "
        "Use both pieces, keep the support standing on the table, and release the whole structure."
    )
    return _instance("reasoning_pnp_a_cantilever", seed, prompt, goal, ref)


# ===========================================================================
# 009 — Build from a Height Map (4 coloured cells, 6 cubes, cell heights in {0,1,2,3})
# ===========================================================================

# Destination boards stay inside this |y| so neither arm's home pose hides them in the top view.
DESTINATION_Y_LIMIT = 0.26

HMAP_STEM = "height_map"
HMAP_JOINTS = tuple(_j(HMAP_STEM, f"c{k}") for k in range(6))
HMAP_MARKER_BODY = "s30a_hmap_marker_body"
HMAP_CELL_MATERIALS = tuple(f"s30a_hmap_cell{i}" for i in range(4))
HMAP_CELL_HALF = 0.025  # 50 mm cell decals
HMAP_XY_TOL_M = 0.010  # a cube this far off still sits visibly on its 50 mm cell
HMAP_YAW_RANGE = (-np.pi / 4, np.pi / 4)
HMAP_CUBE_X_MAX = 0.65
# Scene variants select a square or straight row and an independent cell pitch.
HMAP_LAYOUTS = ("square", "row")
_HMAP_CELL_MAX = 3  # tallest per-cell stack; 6 cubes over 4 cells -> 44 maps


def _hmap_distributions() -> list[tuple[int, int, int, int]]:
    """All 4-cell height maps with values in ``{0..3}`` summing to exactly 6."""

    out = []
    for a in range(_HMAP_CELL_MAX + 1):
        for b in range(_HMAP_CELL_MAX + 1):
            for c in range(_HMAP_CELL_MAX + 1):
                d = 6 - (a + b + c)
                if 0 <= d <= _HMAP_CELL_MAX:
                    out.append((a, b, c, d))
    return out


def height_map_cell_offsets(
    seed: int | None = None, *, layout_name: str | None = None, pitch_mm: int | None = None
) -> tuple[tuple[float, float], ...]:
    """Cell centres in the board frame; ``seed`` selects one compiled scene variant.

    The registry scene is a 2x2 square at 90 mm pitch. Offsets are whole millimetres.
    """

    if layout_name is None and pitch_mm is None:
        layout_name, pitch_mm = ("square", 90) if seed is None else _hmap_variant(seed)
    if layout_name not in HMAP_LAYOUTS or pitch_mm not in HMAP_PITCHES_MM:
        raise ValueError(f"Explicit cell layout must be square/row and pitch must be one of {HMAP_PITCHES_MM} mm")
    if layout_name == "square":
        half = pitch_mm // 2
        offsets_mm = ((-half, half), (-half, -half), (half, half), (half, -half))
    else:
        offsets_mm = tuple((0, round((k - 1.5) * pitch_mm)) for k in range(4))
    return tuple((x / 1000, y / 1000) for x, y in offsets_mm)


def _hmap_variant(seed: int) -> tuple[str, int]:
    return str(_schedule(seed, list(HMAP_LAYOUTS))), int(_schedule(seed // len(HMAP_LAYOUTS), list(HMAP_PITCHES_MM)))


def height_map_scene(seed: int | None = None, *, options=None) -> SceneDef:
    """Six cubes and four coloured cells; ``seed`` selects the compiled cell layout."""

    offsets = height_map_cell_offsets(seed) if options is None else options.cell_offsets()
    nominals = [(0.48, 0.30), (0.55, 0.30), (0.62, 0.30), (0.48, -0.30), (0.55, -0.30), (0.62, -0.30)]
    boxes = tuple(Box(_b(HMAP_STEM, f"c{k}"), HMAP_JOINTS[k], CUBE_HALF, "green", 0.05, nominals[k]) for k in range(6))
    markers = _welded_marker(
        HMAP_MARKER_BODY,
        (CX, CY),
        "".join(
            _patch_marker(f"hmap_cell{i}", cell, size=(HMAP_CELL_HALF, HMAP_CELL_HALF), material=material)
            for i, (cell, material) in enumerate(zip(offsets, HMAP_CELL_MATERIALS, strict=True))
        ),
    )
    return SceneDef(
        HMAP_STEM,
        "yam_reasoning_pnp_a_height_map",
        boxes,
        markers,
        marker_opacity=1.0,
        materials=HMAP_CELL_MATERIALS,
    )


def _cube_count(n: int) -> str:
    return {1: "one cube", 2: "two cubes", 3: "three cubes"}[n]


def height_map_instance(
    seed: int, cell_offsets: tuple[tuple[float, float], ...] = height_map_cell_offsets(), *, options=None
) -> Instance:
    """Sample the height map, cell colours and board pose; ``cell_offsets`` are the compiled cells."""

    if options is None:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3009]))
        counts = tuple(int(v) for v in _schedule(seed, _hmap_distributions()))
        offsets = np.asarray(cell_offsets, dtype=np.float64)
        xmin, xmax = WORKSPACE_BOUNDS[:2]
        ymin, ymax = -DESTINATION_Y_LIMIT, DESTINATION_Y_LIMIT
        for _ in range(256):
            yaw = float(rng.uniform(*HMAP_YAW_RANGE))
            rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            rel = offsets @ rotation.T
            extent = HMAP_CELL_HALF * (abs(np.cos(yaw)) + abs(np.sin(yaw)))
            low = [xmin - rel[:, 0].min() + extent, ymin - rel[:, 1].min() + extent]
            high = [
                min(xmax - rel[:, 0].max() - extent, HMAP_CUBE_X_MAX - rel[:, 0].max()),
                ymax - rel[:, 1].max() - extent,
            ]
            if low[0] < high[0] and low[1] < high[1]:
                center = rng.uniform(low, high)
                break
        else:
            raise RuntimeError(f"seed {seed}: could not fit the height-map board in the workspace")
        cells = center + rel
        cube_color = str(rng.choice(HMAP_CUBE_COLORS))
        cell_colors = [str(c) for c in rng.permutation([c for c in HMAP_CELL_COLORS if c != cube_color])[:4]]
    else:
        offsets = np.asarray(cell_offsets, dtype=np.float64)
        if not np.allclose(offsets, options.cell_offsets(), rtol=0, atol=1e-12):
            raise ValueError("Selected layout/pitch differs from compiled height-map cells")
        counts = options.counts
        yaw = options.board_yaw
        center = np.asarray(options.board_center)
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        cells = center + offsets @ rotation.T
        cube_color = options.cube_color
        cell_colors = list(options.cell_colors)
    cube_h = CUBE_FULL_H
    ref: dict[str, dict[str, list[float]]] = {}
    ji = 0
    for cell, n in zip(cells, counts):
        for level in range(n):
            z = TABLE_TOP_Z + cube_h * (level + 0.5)
            ref[HMAP_JOINTS[ji]] = _pose(cell[0], cell[1], z, yaw=yaw)
            ji += 1
    pitch = float(np.min([np.linalg.norm(a - b) for a, b in combinations(offsets, 2)]))
    goal = {
        "kind": "height_map",
        "stability_seconds": 0.0,
        "reference_settle_seconds": 3.0,
        "max_drift_m": 0.003,
        "joints": list(HMAP_JOINTS),
        "cells": cells.tolist(),
        "cell_offsets": offsets.tolist(),
        "cell_layout": "row" if np.ptp(offsets[:, 0]) == 0 else "square",
        "cell_pitch_mm": int(round(1000 * pitch)),
        "board_center": center.tolist(),
        "board_yaw": yaw,
        "cell_half": HMAP_CELL_HALF,
        "counts": list(counts),
        "cell_colors": cell_colors,
        "cube_color": cube_color,
        "cube_full_h": cube_h,
        "xy_tol_m": HMAP_XY_TOL_M,
        "z_tol_m": 0.003,
        "table_top_z": TABLE_TOP_Z,
        "marker_bodies": {HMAP_MARKER_BODY: [*center.tolist(), 0.0]},
        "marker_yaws": {HMAP_MARKER_BODY: yaw},
        "material_colors": {
            "s30a_green": cube_color,
            **dict(zip(HMAP_CELL_MATERIALS, cell_colors, strict=True)),
        },
        "colors": [cube_color, *cell_colors],
    }
    stacks = [f"{_cube_count(n)} on the {color} cell" for n, color in zip(counts, cell_colors) if n]
    empty = [color for n, color in zip(counts, cell_colors) if not n]
    stack_text = stacks[0] if len(stacks) == 1 else f"{', '.join(stacks[:-1])} and {stacks[-1]}"
    if not empty:
        empty_text = ""
    elif len(empty) == 1:
        empty_text = f" Leave the {empty[0]} cell empty."
    else:
        empty_text = f" Leave the {' and '.join(empty)} cells empty."
    prompt = (
        f"Build the height map with the six {cube_color} cubes: stack {stack_text}.{empty_text} "
        "Release the cubes and keep the stacks standing."
    )
    return _instance("reasoning_pnp_a_height_map", seed, prompt, goal, ref)


# ===========================================================================
# 013 — Build a Rectangle from Bars (tiling, coverage-scored)
# ===========================================================================

RECT_STEM = "rectangle"
RECT_COLORS = ROTATE_OBJECT_COLORS
_RECT_THICK_HALF = 0.0125  # 25 mm thick pieces
_RECT_LONG_HALF = (0.04, 0.02, _RECT_THICK_HALF)  # registry: 80 x 40 x 25 mm bars
_RECT_SHORT_HALF = (0.02, 0.02, _RECT_THICK_HALF)  # registry: 40 x 40 x 25 mm squares
RECT_LONG_J = tuple(_j(RECT_STEM, f"l{k}") for k in range(2))
RECT_SHORT_J = tuple(_j(RECT_STEM, f"s{k}") for k in range(2))
RECT_TARGET_BODY = "s30a_rect_target_body"
RECT_OUTLINE_T = 0.0015  # outline stroke half-width
RECT_YAW_RANGE = (-np.pi / 2, np.pi / 2)  # the outline is symmetric under a half turn
RECT_PIECE_X_MAX = 0.65
# Scene variants: square side and bar length as a multiple of it.
RECT_SIDES_MM = tuple(range(30, 46))
RECT_BAR_RATIOS = tuple(round(2 + i / 10, 1) for i in range(11))


def rectangle_piece_halves(seed: int | None = None) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Half-extents of the long bars and squares; ``seed`` selects one compiled scene variant.

    A bar is ``ratio`` squares long and one square wide, so two bars side by side
    and two squares stacked beside them tile a ``(ratio + 1) x 2`` square outline.
    """

    if seed is None:
        return _RECT_LONG_HALF, _RECT_SHORT_HALF
    side_mm = int(_schedule(seed, list(RECT_SIDES_MM)))
    ratio = float(_schedule(seed // len(RECT_SIDES_MM), list(RECT_BAR_RATIOS)))
    side = side_mm / 2000
    return (ratio * side_mm / 2000, side, _RECT_THICK_HALF), (side, side, _RECT_THICK_HALF)


def rectangle_outline(long_half: tuple[float, ...], short_half: tuple[float, ...]) -> tuple[float, float]:
    """Outline width (local x) and height (local y) tiled by two bars and two squares."""

    if not (np.isclose(short_half[0], short_half[1]) and np.isclose(long_half[1], short_half[1])):
        raise ValueError(f"rectangle pieces do not tile: bars {long_half}, squares {short_half}")
    return 2 * (long_half[0] + short_half[0]), 4 * long_half[1]


def rectangle_scene(seed: int | None = None, *, side_mm: int | None = None, bar_ratio: float | None = None) -> SceneDef:
    """Two long bars, two squares and the outline they tile; ``seed`` selects their compiled size."""

    if side_mm is None and bar_ratio is None:
        long_half, short_half = rectangle_piece_halves(seed)
    else:
        if side_mm not in RECT_SIDES_MM or bar_ratio not in RECT_BAR_RATIOS:
            raise ValueError("rectangle side_mm and bar_ratio must both be supported discrete choices")
        short_half = (side_mm / 2000, side_mm / 2000, _RECT_THICK_HALF)
        long_half = (bar_ratio * side_mm / 2000, side_mm / 2000, _RECT_THICK_HALF)
    boxes = (
        Box(_b(RECT_STEM, "l0"), RECT_LONG_J[0], long_half, "blue", 0.10, (0.48, 0.30)),
        Box(_b(RECT_STEM, "l1"), RECT_LONG_J[1], long_half, "blue", 0.10, (0.62, 0.30)),
        Box(_b(RECT_STEM, "s0"), RECT_SHORT_J[0], short_half, "amber", 0.05, (0.50, -0.30)),
        Box(_b(RECT_STEM, "s1"), RECT_SHORT_J[1], short_half, "amber", 0.05, (0.60, -0.30)),
    )
    width, height = rectangle_outline(long_half, short_half)
    markers = _welded_marker(RECT_TARGET_BODY, (CX, CY), _rect_outline("rect_target", (0.0, 0.0), width, height))
    return SceneDef(RECT_STEM, "yam_reasoning_pnp_a_rectangle", boxes, markers, marker_opacity=1.0)


def rectangle_instance(
    seed: int,
    long_half: tuple[float, float, float] = _RECT_LONG_HALF,
    short_half: tuple[float, float, float] = _RECT_SHORT_HALF,
    *,
    center_xy: tuple[float, float] | None = None,
    yaw_rad: float | None = None,
    piece_colors: tuple[str, str] | None = None,
) -> Instance:
    """Place and rotate the outline; ``long_half`` and ``short_half`` are the compiled pieces."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3013]))
    width, height = rectangle_outline(long_half, short_half)
    # A tiling witness in the outline frame: two bars side by side over x in
    # [-W/2, W/2 - square], the two squares stacked in the remaining column.
    x0, y0 = -width / 2, -height / 2
    local = {
        RECT_LONG_J[0]: (x0 + long_half[0], y0 + long_half[1]),
        RECT_LONG_J[1]: (x0 + long_half[0], y0 + 3 * long_half[1]),
        RECT_SHORT_J[0]: (x0 + 2 * long_half[0] + short_half[0], y0 + short_half[1]),
        RECT_SHORT_J[1]: (x0 + 2 * long_half[0] + short_half[0], y0 + 3 * short_half[1]),
    }
    offsets = np.asarray(list(local.values()))
    xmin, xmax = WORKSPACE_BOUNDS[:2]
    ymin, ymax = -DESTINATION_Y_LIMIT, DESTINATION_Y_LIMIT
    explicit = (center_xy is not None, yaw_rad is not None, piece_colors is not None)
    if any(explicit) and not all(explicit):
        raise ValueError("explicit rectangle requires center_xy, yaw_rad and piece_colors together")
    if all(explicit):
        if len(piece_colors) != 2 or len(set(piece_colors)) != 2 or not set(piece_colors) <= set(RECT_COLORS):
            raise ValueError("bar and square colors must be distinct members of RECT_COLORS")
        if not np.isfinite(yaw_rad) or not RECT_YAW_RANGE[0] <= yaw_rad <= RECT_YAW_RANGE[1]:
            raise ValueError("outline yaw must be finite and within [-pi/2, pi/2]")
        center_xy = np.asarray(center_xy, dtype=float)
        if center_xy.shape != (2,) or not np.isfinite(center_xy).all():
            raise ValueError("outline center must contain two finite coordinates")
    for _ in range(1 if all(explicit) else 256):
        yaw = float(yaw_rad if all(explicit) else rng.uniform(*RECT_YAW_RANGE))
        c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
        extent = np.array(
            [
                (width / 2 + RECT_OUTLINE_T) * c + (height / 2 + RECT_OUTLINE_T) * s,
                (width / 2 + RECT_OUTLINE_T) * s + (height / 2 + RECT_OUTLINE_T) * c,
            ]
        )
        if 2 * extent[0] >= xmax - xmin:
            continue
        low, high = np.array([xmin, ymin]) + extent, np.array([xmax, ymax]) - extent
        if all(explicit):
            center = center_xy
            if np.any(center < low - 1e-12) or np.any(center > high + 1e-12):
                raise ValueError(
                    f"outline center must lie between {low.tolist()} and {high.tolist()} for this size/yaw"
                )
        else:
            center = rng.uniform(low, high)
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        pieces = center + offsets @ rotation.T
        if pieces[:, 0].max() <= RECT_PIECE_X_MAX:
            break
    else:
        if all(explicit):
            raise ValueError("outline does not fit or a reference piece center exceeds x=0.65 m")
        raise RuntimeError(f"seed {seed}: could not fit the rectangle outline in the workspace")
    z = z_on_table(long_half[2])
    ref = {joint: _pose(*xy, z, yaw=yaw) for joint, xy in zip(local, pieces, strict=True)}
    colors = list(piece_colors) if all(explicit) else [str(color) for color in rng.permutation(RECT_COLORS)[:2]]
    goal = {
        "kind": "rectangle",
        "placement_tol_m": 0.0,
        "stability_seconds": 0.0,
        "reference_settle_seconds": 2.0,
        "max_drift_m": 0.003,
        "joints": list(RECT_LONG_J) + list(RECT_SHORT_J),
        "halves": [list(long_half), list(long_half), list(short_half), list(short_half)],
        "rect_center": center.tolist(),
        "rect_w": width,
        "rect_h": height,
        "rect_yaw": yaw,
        "square_side_mm": int(round(2000 * short_half[0])),
        "bar_length_mm": round(2000 * long_half[0], 8),
        "uncovered_frac_max": 0.03,
        "excess_frac_max": 0.03,
        "overlap_frac_max": 0.01,
        "tilt_max_rad": float(np.deg2rad(5.0)),
        "table_top_z": TABLE_TOP_Z,
        "marker_bodies": {RECT_TARGET_BODY: [*center.tolist(), 0.0]},
        "marker_yaws": {RECT_TARGET_BODY: yaw},
        "material_colors": {"s30a_blue": colors[0], "s30a_amber": colors[1]},
        "colors": colors,
    }
    prompt = (
        f"Tile the outlined rectangle with the two {colors[0]} long bars and the two {colors[1]} squares: "
        "lay all four pieces flat inside the outline so they cover it with no gaps or overlaps. "
        "Release them and keep them flat."
    )
    return _instance("reasoning_pnp_a_rectangle", seed, prompt, goal, ref)


# ---- Marker helpers (visual-only decals; group 2, no collision) -----------


def _welded_marker(body_name: str, base_xy: tuple[float, float], inner: str) -> str:
    """Wrap visual-only marker geoms in a welded body the randomizer can repose.

    The body carries no free joint (no ``qpos`` slot, keyframe untouched); the
    randomizer translates the whole marker set per seed via ``model.body_pos``,
    exactly as the grid tasks repose their welded clue cubes. ``inner`` holds the
    geom XML positioned relative to the body origin.
    """

    return f'    <body name="{body_name}" pos="{base_xy[0]:.4f} {base_xy[1]:.4f} 0">\n{inner}    </body>\n'


def _patch_marker(
    name: str,
    xy: tuple[float, float],
    *,
    size: tuple[float, float] = (0.055, 0.055),
    material: str = "s30a_marker",
) -> str:
    return (
        f'    <geom name="{name}_mark" type="box" size="{size[0]:.4f} {size[1]:.4f} 0.0008" '
        f'pos="{xy[0]:.4f} {xy[1]:.4f} {TABLE_TOP_Z + 0.0008:.4f}" contype="0" conaffinity="0" '
        f'group="2" material="{material}"/>\n'
    )


def _rect_outline(name: str, center: tuple[float, float], w: float, h: float) -> str:
    cx, cy = center
    t = RECT_OUTLINE_T
    z = TABLE_TOP_Z + 0.0008
    segs = [
        (cx, cy + h / 2, w / 2 + t, t),
        (cx, cy - h / 2, w / 2 + t, t),
        (cx - w / 2, cy, t, h / 2),
        (cx + w / 2, cy, t, h / 2),
    ]
    out = ""
    for i, (x, y, sx, sy) in enumerate(segs):
        # Retain fractional millimetres while keeping four decimals for the registry scene.
        size = " ".join(f"{value:.8f}".removesuffix("0000") for value in (sx, sy))
        position = " ".join(f"{value:.8f}".removesuffix("0000") for value in (x, y))
        out += (
            f'    <geom name="{name}_e{i}" type="box" size="{size} 0.0008" '
            f'pos="{position} {z:.4f}" contype="0" conaffinity="0" group="2" '
            f'rgba="0.15 0.15 0.15 1"/>\n'
        )
    return out


def _line_marker(name: str, xy: tuple[float, float], *, along: str, length: float, lift: float = 0.0) -> str:
    z = TABLE_TOP_Z + 0.0008 + lift
    if along == "x":
        sx, sy = length / 2, 0.0015
    else:
        sx, sy = 0.0015, length / 2
    return (
        f'    <geom name="{name}" type="box" size="{sx:.4f} {sy:.4f} 0.0008" '
        f'pos="{xy[0]:.4f} {xy[1]:.4f} {z:.4f}" contype="0" conaffinity="0" group="2" '
        f'rgba="0.1 0.1 0.1 1"/>\n'
    )


def _dot_marker(name: str, xy: tuple[float, float], *, lift: float = 0.0) -> str:
    z = TABLE_TOP_Z + 0.0008 + lift
    return (
        f'    <geom name="{name}" type="cylinder" size="0.008 0.0008" '
        f'pos="{xy[0]:.4f} {xy[1]:.4f} {z:.4f}" contype="0" conaffinity="0" group="2" '
        f'rgba="0.1 0.1 0.1 1"/>\n'
    )


# ===========================================================================
# 017-020 — Grid transform copy tasks (shared structure)
# ===========================================================================

# Each grid task has three welded clue cubes and three loose answer cubes coloured
# to match. A seed samples one rule of its task (mirror axis and side, turn
# direction and side, offset vector, or pair layout), the clue cells, three
# colours, and a board shift in 5 mm steps. Every cell decal is its own
# welded body, so each rule lays out its cells at reset without recompiling.

GRID_ROWS = (CX - GRID_PITCH, CX, CX + GRID_PITCH)  # lattice rows; world +x is up in the top view
GRID_CELL_HALF = 0.025  # 50 mm cell decals
# Per-axis centre tolerance: a cube this far off still sits visibly on its cell,
# while the nearest other cell is a full 90 mm pitch away.
GRID_PLACE_TOL_M = 0.012
# Cell-centre y range at zero shift and after shifting: cube footprints stay
# 12.5 mm clear of the supply area, and the board stays out from under the
# left arm's home pose in the top view.
GRID_CELL_Y_RANGE = (-0.12, 0.33)
GRID_ROW_PITCH = 0.08  # cell pitch along a six-cell row, leaving 45 mm between cube faces
GRID_SHIFT_STEP_MM = 5
GRID_CUBE_X_MAX = 0.65  # pickup and placement centres stay within the measured reach
GRID_GAP = 0.11  # empty band between the two grids of a rotation board
GRID_LINE_LENGTH = 0.28
GRID_DECAL_LIFT_M = 0.0008  # lines and dots sit just above the cell decals
ROTATE_TEXTURES = (
    "checker",
    "speckled",
    "crosshatch",
    "gradient",
    "flat",
    "bordered",
    "checker_cross",
    "checker_speckled",
    "gradient_grid",
    "gradient_speckled",
)
# Explicit user-requested semantic choices; these override the ten-candidate default.
ROTATE_ANGLES_DEG = (0, 45, 90, 135, 180, 225, 270, 315)
ROTATE_GRID_PITCH = 0.08  # diagonals of the 3x2 lattice fit the reachable tabletop
# Ten approximately uniform candidates over the original 30-40 mm range.
GRID_SIDES_MM = (30.0, 31.11, 32.22, 33.33, 34.44, 35.56, 36.67, 37.78, 38.89, 40.0)
GRID_EXPLICIT_SIDES_MM = tuple(sorted((*GRID_SIDES_MM, 35.0)))
GRID_AXIS_BODY = "s30a_grid_axis"
GRID_DOT_BODIES = ("s30a_grid_dot0", "s30a_grid_dot1")
GRID_CLUE_BODIES = tuple(f"s30a_grid_clue{k}" for k in range(3))
GRID_ANSWER_JOINTS = tuple(f"s30a_grid_ans{k}_joint" for k in range(3))
GRID_ANSWER_BODIES = tuple(f"s30a_grid_ans{k}" for k in range(3))
GRID_SUPPLY_XY = ((0.48, -0.32), (0.55, -0.22), (0.62, -0.32))
_NUMBER_WORDS = {1: "one", 2: "two", 3: "three"}

XY = tuple[float, float]


@dataclass(frozen=True)
class GridRule:
    """One rule of a grid task, laid out at zero board shift.

    Attributes:
        name: Rule identifier recorded in the goal.
        sources: Cells that may hold a clue.
        cells: Every cell decal of the board, ``sources`` included.
        transform: Maps a clue cell to its answer cell.
        markers: ``(body, xy, yaw)`` of each line or dot decal.
        text: Rule-specific instruction for the prompt.
        rotation_degrees: Counter-clockwise angle for rotation rules, otherwise None.
    """

    name: str
    sources: tuple[XY, ...]
    cells: tuple[XY, ...]
    transform: Callable[[float, float], XY]
    markers: tuple[tuple[str, XY, float], ...]
    text: str
    rotation_degrees: int | None = None


@dataclass(frozen=True)
class GridTaskDef:
    """A grid task: its registry name, compiled model name, and rule set."""

    stem: str
    task_name: str
    model_name: str
    rules: tuple[GridRule, ...]
    reference_settle_seconds: float = 2.0


def _xy(x: float, y: float) -> XY:
    return (round(float(x), 6), round(float(y), 6))


def _columns(start: float, count: int) -> tuple[float, ...]:
    return tuple(start + k * GRID_PITCH for k in range(count))


def _cells(rows: tuple[float, ...], cols: tuple[float, ...]) -> tuple[XY, ...]:
    return tuple(_xy(x, y) for x in rows for y in cols)


def _paired_boards() -> dict[str, tuple[tuple[XY, ...], tuple[XY, ...], XY, str, str, float]]:
    """Two equal halves either side of a centre: ``(first, second, centre, noun, names, line yaw)``.

    ``left_right`` puts two 3x2 grids side by side in the top view with one empty
    column between them; ``bottom_top`` puts two rows of six cells one above the
    other with the middle lattice row left empty.
    """

    y0 = GRID_CELL_Y_RANGE[0]
    right_cols, left_cols = _columns(y0, 2), _columns(y0 + 3 * GRID_PITCH, 2)
    centre_lr = _xy(CX, (right_cols[-1] + left_cols[0]) / 2)
    row_cols = tuple(y0 + k * GRID_ROW_PITCH for k in range(6))
    centre_bt = _xy(CX, float(np.mean(row_cols)))
    return {
        "left_right": (
            _cells(GRID_ROWS, right_cols),
            _cells(GRID_ROWS, left_cols),
            centre_lr,
            "grid",
            "right left",
            0.0,
        ),
        "bottom_top": (
            _cells(GRID_ROWS[:1], row_cols),
            _cells(GRID_ROWS[2:], row_cols),
            centre_bt,
            "row",
            "bottom top",
            np.pi / 2,
        ),
    }


def _paired_rules(kind: Literal["mirror", "halfturn"]) -> tuple[GridRule, ...]:
    rules = []
    for layout_name, (first, second, centre, noun, names, line_yaw) in _paired_boards().items():
        cx, cy = centre
        if kind == "mirror":
            if line_yaw == 0.0:

                def transform(x: float, y: float, cy=cy) -> XY:
                    return _xy(x, 2 * cy - y)

            else:

                def transform(x: float, y: float, cx=cx) -> XY:
                    return _xy(2 * cx - x, y)

            markers = ((GRID_AXIS_BODY, centre, line_yaw),)
        else:

            def transform(x: float, y: float, cx=cx, cy=cy) -> XY:
                return _xy(2 * cx - x, 2 * cy - y)

            markers = ((GRID_DOT_BODIES[0], centre, 0.0),)
        for clues, side, other in ((first, *names.split()), (second, *reversed(names.split()))):
            if kind == "mirror":
                text = (
                    f"The clue cubes sit on the {side} {noun}. Build their mirror image on the empty {other} "
                    f"{noun}: reflect each clue across the dark line and place the cube of the same colour "
                    "on that cell."
                )
            else:
                text = (
                    f"The clue cubes sit on the {side} {noun}. Complete the half-turn pairs on the empty {other} "
                    f"{noun}: for each clue, place the cube of the same colour on the cell directly opposite "
                    "it through the dot."
                )
            rules.append(GridRule(f"{layout_name}_{side}", clues, first + second, transform, markers, text))
    return tuple(rules)


def _rotate_rules() -> tuple[GridRule, ...]:
    """Rotate a 3x2 clue lattice through the eight requested angles around its dot."""
    offsets = tuple(
        (row * ROTATE_GRID_PITCH, column * ROTATE_GRID_PITCH) for row in (-1, 0, 1) for column in (-0.5, 0.5)
    )
    # The widest diagonal board fits at either centre, with a clear band between boards.
    centres = {"left": (CX, 0.225), "right": (CX, -0.015)}
    rules = []
    for side, source_centre in centres.items():
        other = "right" if side == "left" else "left"
        answer_centre = centres[other]
        sources = tuple(_xy(source_centre[0] + dx, source_centre[1] + dy) for dx, dy in offsets)
        for angle in ROTATE_ANGLES_DEG:
            radians = np.deg2rad(angle)
            cosine, sine = float(np.cos(radians)), float(np.sin(radians))

            def transform(x: float, y: float, s=source_centre, a=answer_centre, c=cosine, t=sine) -> XY:
                dx, dy = x - s[0], y - s[1]
                return _xy(a[0] + c * dx - t * dy, a[1] + t * dx + c * dy)

            answers = tuple(transform(*source) for source in sources)
            markers = (
                (GRID_DOT_BODIES[0], source_centre, 0.0),
                (GRID_DOT_BODIES[1], answer_centre, 0.0),
            )
            instruction = (
                f"Copy the clue pattern without rotating it (0 degrees) onto the empty {other} grid, "
                "using that grid's centre dot as the new centre."
                if angle == 0
                else f"Rotate the clue pattern {angle} degrees counter-clockwise around its centre dot, "
                f"as seen from above. Recreate the rotated pattern on the empty {other} grid, "
                "using that grid's centre dot as the new centre."
            )
            text = (
                f"The clue pattern sits on the {side} grid. {instruction} "
                "Place each cube where its same-colour clue lands. "
                "Rotate the pattern's positions, not the individual cubes."
            )
            rules.append(
                GridRule(
                    f"{side}_{angle}_degrees",
                    sources,
                    sources + answers,
                    transform,
                    markers,
                    text,
                    rotation_degrees=angle,
                )
            )
    return tuple(rules)


def _offset_words(up: int, right: int) -> str:
    parts = []
    if up:
        parts.append(f"{_NUMBER_WORDS[abs(up)]} cell {'up' if up > 0 else 'down'}")
    if right:
        cells = "cell" if abs(right) == 1 else "cells"
        parts.append(f"{_NUMBER_WORDS[abs(right)]} {cells} to the {'right' if right > 0 else 'left'}")
    return " and ".join(parts)


def _offset_rules() -> tuple[GridRule, ...]:
    """One 3x5 board; the copy moves ``up`` rows and ``right`` columns in the top view."""

    board = _cells(GRID_ROWS, _columns(GRID_CELL_Y_RANGE[0], 5))
    rules = []
    for up in (-1, 0, 1):
        for right in (-3, -2, 2, 3):

            def transform(x: float, y: float, up=up, right=right) -> XY:
                # Top-view up is world +x; right is world -y.
                return _xy(x + up * GRID_PITCH, y - right * GRID_PITCH)

            sources = tuple(cell for cell in board if transform(*cell) in board)
            words = _offset_words(up, right)
            text = (
                f"Copy the clue pattern onto the same board, moved {words} in the top view: place each cube "
                f"{words} of the clue with its colour."
            )
            rules.append(GridRule(f"up{up:+d}_right{right:+d}", sources, board, transform, (), text))
    return tuple(rules)


GRID_TASKS: dict[str, GridTaskDef] = {
    "mirror": GridTaskDef(
        "mirror", "reasoning_pnp_a_mirror_image", "yam_reasoning_pnp_a_mirror", _paired_rules("mirror")
    ),
    "rotate": GridTaskDef("rotate", "reasoning_pnp_a_rotate_90", "yam_reasoning_pnp_a_rotate", _rotate_rules()),
    "offset": GridTaskDef("offset", "reasoning_pnp_a_copy_offset", "yam_reasoning_pnp_a_offset", _offset_rules()),
    "halfturn": GridTaskDef(
        "halfturn", "reasoning_pnp_a_half_turn", "yam_reasoning_pnp_a_halfturn", _paired_rules("halfturn")
    ),
}
_GRID_TASK_SALT = {"mirror": 1017, "rotate": 1018, "offset": 1019, "halfturn": 1020}


def grid_cell_bodies(stem: str) -> tuple[str, ...]:
    """Names of the welded cell-decal bodies of one grid task."""

    return tuple(f"s30a_grid_cell{k}" for k in range(len(GRID_TASKS[stem].rules[0].cells)))


def grid_cube_half(seed: int | None = None) -> tuple[float, float, float]:
    """Cube half-extents; ``seed`` selects one compiled scene variant's cube side."""

    if seed is None:
        return CUBE_HALF
    side = float(_schedule(seed, list(GRID_SIDES_MM)))
    return (side / 2000, side / 2000, side / 2000)


def grid_scene(stem: str, seed: int | None = None, *, cube_side_mm: float | None = None) -> SceneDef:
    """Clue and answer cubes, one welded body per cell decal, and the rule's line or dots."""

    if cube_side_mm is not None and stem not in ("rotate", "offset"):
        raise ValueError("explicit cube size is supported only for rotate or offset")
    gdef = GRID_TASKS[stem]
    first = gdef.rules[0]
    half = grid_cube_half(seed)
    if cube_side_mm is not None:
        if cube_side_mm not in GRID_EXPLICIT_SIDES_MM:
            raise ValueError("explicit grid cube side must be a configured candidate or the 35 mm baseline")
        half = (float(cube_side_mm) / 2000,) * 3
    boxes: list[Box] = []
    for k in range(3):
        boxes.append(Box(GRID_CLUE_BODIES[k], None, half, "", 0.05, first.sources[k]))
    for k in range(3):
        boxes.append(Box(GRID_ANSWER_BODIES[k], GRID_ANSWER_JOINTS[k], half, "", 0.05, GRID_SUPPLY_XY[k]))
    cell_bodies = grid_cell_bodies(stem)
    markers = "".join(
        _welded_marker(body, xy, _patch_marker(f"grid_cell{k}", (0.0, 0.0), size=(GRID_CELL_HALF, GRID_CELL_HALF)))
        for k, (body, xy) in enumerate(zip(cell_bodies, first.cells, strict=True))
    )
    for body, xy, _ in first.markers:
        if body == GRID_AXIS_BODY:
            inner = _line_marker("grid_axis", (0.0, 0.0), along="x", length=GRID_LINE_LENGTH, lift=GRID_DECAL_LIFT_M)
        else:
            inner = _dot_marker(f"{body.removeprefix('s30a_')}_mark", (0.0, 0.0), lift=GRID_DECAL_LIFT_M)
        markers += _welded_marker(body, xy, inner)
    xmin, xmax, ymin, ymax = GRID_SUPPLY_BOUNDS
    supply = _patch_marker(
        "grid_supply", ((xmin + xmax) / 2, (ymin + ymax) / 2), size=((xmax - xmin) / 2, (ymax - ymin) / 2)
    )
    return SceneDef(stem, gdef.model_name, tuple(boxes), markers + supply, marker_opacity=1.0)


def _grid_patterns(rule: GridRule) -> list[tuple[XY, ...]]:
    """Clue triples whose answers never land on a clue cell."""

    cells = set(rule.cells)
    patterns = []
    for pattern in combinations(rule.sources, 3):
        answers = [rule.transform(*cell) for cell in pattern]
        if not set(answers) <= cells:
            raise ValueError(f"rule {rule.name}: an answer leaves the board")
        if set(answers).isdisjoint(pattern):
            patterns.append(pattern)
    return patterns


def _grid_shift_options(rule: GridRule, cube_half: float) -> list[XY]:
    """Board shifts in 5 mm steps that keep every cell reachable and clear of the supply."""

    cells = np.asarray(rule.cells)
    xmin, xmax = WORKSPACE_BOUNDS[0] + cube_half, min(GRID_CUBE_X_MAX, WORKSPACE_BOUNDS[1] - cube_half)
    options = []
    for axis, (low, high) in enumerate(((xmin, xmax), GRID_CELL_Y_RANGE)):
        steps_per_m = 1000 / GRID_SHIFT_STEP_MM
        lo = int(np.ceil(round((low - cells[:, axis].min()) * steps_per_m, 6)))
        hi = int(np.floor(round((high - cells[:, axis].max()) * steps_per_m, 6)))
        if hi < lo:
            raise ValueError(f"rule {rule.name}: no board shift fits the workspace")
        options.append([step / steps_per_m for step in range(lo, hi + 1)])
    return [(dx, dy) for dx in options[0] for dy in options[1]]


def _grid_shift(gdef: GridTaskDef, rule: GridRule, seed: int, cube_half: float) -> XY:
    """The seed's board shift.

    Rules that share one cell layout walk the shuffled shift list from evenly
    spaced starting points, so consecutive seeds never repeat a board position.
    """

    siblings = [other.name for other in gdef.rules if other.cells == rule.cells]
    options = _grid_shift_options(rule, cube_half)
    start = siblings.index(rule.name) * len(options) // len(siblings)
    return _schedule(seed // len(gdef.rules) + start, options)


def grid_instance(
    stem: str,
    seed: int,
    cube_half: tuple[float, float, float] = CUBE_HALF,
    *,
    selection: dict[str, Any] | None = None,
    rule_name: str | None = None,
    clue_indices: tuple[int, int, int] | None = None,
    board_offset: XY | None = None,
    colors: tuple[str, str, str] | None = None,
    texture: str | None = None,
) -> Instance:
    """Sample one grid board; ``cube_half`` are the compiled cube half-extents."""

    if stem != "rotate" and any(x is not None for x in (rule_name, clue_indices, board_offset, colors, texture)):
        raise ValueError("explicit grid selections are supported only for rotate")
    gdef = GRID_TASKS[stem]
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), _GRID_TASK_SALT[stem]]))
    if selection is None:
        rule = _schedule(seed, list(gdef.rules))
        if rule_name is not None:
            matches = [r for r in gdef.rules if r.name == rule_name]
            if not matches:
                raise ValueError(f"unknown rotation rule: {rule_name}")
            rule = matches[0]
        patterns = _grid_patterns(rule)
        pattern = patterns[int(rng.integers(len(patterns)))]
        shift = _grid_shift(gdef, rule, seed, cube_half[0])
        palette = ROTATE_OBJECT_COLORS if stem == "rotate" else GRID_OBJECT_COLORS
        sampled_colors = [str(color) for color in rng.permutation(palette)[:3]]
        if clue_indices is not None:
            if len(clue_indices) != 3 or any(type(i) is not int for i in clue_indices):
                raise ValueError("clue_indices must contain three integer cell indices")
            valid_indices = list(combinations(range(len(rule.sources)), 3))
            if tuple(clue_indices) not in valid_indices:
                raise ValueError("clue_indices must be three distinct ascending indices from 0 through 5")
            pattern = tuple(rule.sources[i] for i in clue_indices)
            if pattern not in patterns:
                raise ValueError("selected clue pattern does not have valid answer cells")
        if board_offset is not None:
            if tuple(board_offset) not in _grid_shift_options(rule, cube_half[0]):
                raise ValueError("board offset must use valid 5 mm steps for this angle and compiled size")
            shift = tuple(board_offset)
        if colors is not None:
            if len(colors) != 3 or len(set(colors)) != 3 or any(color not in palette for color in colors):
                raise ValueError("choose three distinct configured cube colors")
            sampled_colors = list(colors)
        colors = sampled_colors
        if texture is not None and texture not in ROTATE_TEXTURES:
            raise ValueError(f"unknown rotate texture: {texture}")
    else:
        if stem != "offset":
            raise ValueError("explicit grid selection is currently supported only for Copy Offset")
        from ora.sim.abc.tasks.reasoning_pnp.group_a.copy_offset_options import validate_selection

        resolved = validate_selection(selection)
        if not np.allclose(cube_half, np.repeat(resolved["cube_side_mm"] / 2000, 3), rtol=0, atol=1e-12):
            raise ValueError("selected cube size differs from the compiled scene")
        rule = next(rule for rule in gdef.rules if rule.name == resolved["rule"])
        pattern = [tuple(cell) for cell in resolved["clue_cells"]]
        shift = resolved["board_offset"]
        colors = resolved["colors"]
    return _grid_instance_from_parts(gdef, seed, cube_half, rule, pattern, shift, colors, texture=texture)


def _grid_instance_from_parts(
    gdef: GridTaskDef,
    seed: int,
    cube_half: tuple[float, float, float],
    rule: GridRule,
    pattern: tuple[XY, ...],
    shift: XY,
    colors: list[str],
    *,
    texture: str | None = None,
) -> Instance:
    """Build one resolved grid configuration using the same geometry and prompt as seeded generation."""
    stem = gdef.stem

    def moved(xy: XY) -> list[float]:
        return [round(xy[0] + shift[0], 6), round(xy[1] + shift[1], 6)]

    clue_cells = [moved(cell) for cell in pattern]
    targets = [moved(rule.transform(*cell)) for cell in pattern]
    z = z_on_table(cube_half[2])
    ref = {GRID_ANSWER_JOINTS[k]: _pose(*targets[k], z) for k in range(3)}
    marker_bodies = {body: [*moved(xy), 0.0] for body, xy in zip(grid_cell_bodies(stem), rule.cells, strict=True)} | {
        body: [*moved(xy), 0.0] for body, xy, _ in rule.markers
    }
    goal = {
        "kind": "grid_transform",
        "stability_seconds": 0.0,
        "reference_settle_seconds": gdef.reference_settle_seconds,
        "max_drift_m": 0.003,
        "rule": rule.name,
        "answer_joints": list(GRID_ANSWER_JOINTS),
        "clue_bodies": list(GRID_CLUE_BODIES),
        "clue_cells": clue_cells,
        "targets": targets,
        "colors": colors,
        "board_offset": list(shift),
        "marker_bodies": marker_bodies,
        "marker_yaws": {body: float(yaw) for body, _, yaw in rule.markers},
        "cube_half": list(cube_half),
        "cube_side_mm": round(2000 * cube_half[0], 2),
        "place_tol_m": GRID_PLACE_TOL_M,
        "table_top_z": TABLE_TOP_Z,
    }
    if stem == "rotate":
        goal["rotation_degrees"] = rule.rotation_degrees
        goal["texture"] = (
            texture
            if texture is not None
            else ROTATE_TEXTURES[(int(seed) % len(gdef.rules) + int(seed) // len(gdef.rules)) % len(ROTATE_TEXTURES)]
        )
    prompt = f"Use the loose cubes in the gray supply area. {rule.text} Release the cubes and keep them still."
    return _instance(gdef.task_name, seed, prompt, goal, ref)
