"""Reusable building blocks for the ``reasoning_pnp_b`` sorting/ordering tasks.

Group B (#027-#036) is a family of sorting and ordering puzzles that all
share one physical idiom: thick, flat, graspable rigid blocks that the YAM arms
pick, rotate in-plane, and release either into a marked tabletop *region* or at a
marked tabletop *row slot*. This module factors out everything those tasks have
in common so each task file only declares its inventory, its markers, its prompt,
and its instantaneous success predicate:

* ``BlockSpec`` / marker specs and
  the MJCF fragment builders that turn them into scene XML (primitive geoms and
  inline-vertex convex meshes only — no external assets);
* pose-only geometric predicates for full-footprint region containment and
  resting-on-table checks;
* ``GroupBEvaluator``, a base evaluator that binds object and marker geometry,
  reconstructs release from complete ``qpos``, tracks success history, and
  exposes task-specific progress;
* ``ScatterRandomizer``, a
  thin ``SceneRandomizer`` that
  scatters the fixed object pool into separated reachable pickup poses and writes
  the task instance (prompt + goal) into ``RandomizationState.metadata``;
* ``GroupTask``, the plain record the
  coordinator imports from this group's ``GROUP_TASKS``.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import combinations, product
from typing import Any, Callable, Iterable, Mapping, Sequence

import mujoco
import numpy as np
from abc_sim.randomization.core import (
    PerturbRange,
    RandomizationSamplingError,
    RandomizationState,
    SceneRandomizer,
)
from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp._common import (
    FINGER_JOINTS as FINGER_JOINTS,
)
from ora.sim.abc.tasks.reasoning_pnp._common import GroupTask as GroupTask
from ora.sim.abc.tasks.reasoning_pnp._common import (
    ObjectGraspDetector,
    SuccessTracker,
    free_joint_adr,
    initial_object_arrays,
    normalize_task_progress,
)
from ora.sim.abc.tasks.reasoning_pnp._common import (
    scalar_joint_adr as scalar_joint_adr,
)
from ora.sim.abc.tasks.reasoning_pnp._predicates import rests_on_surface, yaw_from_quat
from ora.sim.abc.tasks.reasoning_pnp.placement_reward import PROFILE_VERSION, PlacementRewardMixin
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    ReasoningSceneRandomizer,
    Region,
    _hull,
    polygons_overlap,
    scatter_objects,
)

TABLE_TOP_Z = 0.75
TABLE_CENTER_XY = (0.60, 0.00)
# Loose-object footprint bounds inset the table. Retained CPU IK probes cover
# sampled grasp centers in this area; collision-free robot paths require rollout validation.
TABLE_BOUNDS = (0.46, 0.65, -0.45, 0.45)


# Shared color palette (RGBA). Color is a *decoy* attribute in the shape-sorting
# tasks and a *primary* attribute in the clue/ordering tasks; either way these
# are the only colors used, so prompts and legends stay consistent.
COLOR_RGBA: dict[str, tuple[float, float, float, float]] = {
    "red": (0.80, 0.18, 0.16, 1.0),
    "blue": (0.16, 0.30, 0.82, 1.0),
    "yellow": (0.92, 0.78, 0.15, 1.0),
    "green": (0.18, 0.62, 0.28, 1.0),
    "orange": (0.90, 0.47, 0.13, 1.0),
    "purple": (0.55, 0.26, 0.64, 1.0),
    "gray": (0.55, 0.55, 0.57, 1.0),
    "pink": (0.90, 0.36, 0.72, 1.0),
    "cyan": (0.20, 0.76, 0.84, 1.0),
    "black": (0.08, 0.08, 0.09, 1.0),
    "region": (0.86, 0.86, 0.88, 1.0),
    "region_alt": (0.78, 0.82, 0.88, 1.0),
}

# Tasks draw distinguishable combinations from these candidate colors.
DISTINCT_HUES: tuple[str, ...] = ("red", "blue", "yellow", "green", "pink", "cyan", "black", "orange", "purple", "gray")
INCOMPATIBLE_HUE_PAIRS = (
    frozenset(("blue", "purple")),
    frozenset(("red", "orange")),
    frozenset(("yellow", "orange")),
)
HUE_COMBINATIONS = tuple(
    hues for hues in combinations(DISTINCT_HUES, 7) if not any(pair <= set(hues) for pair in INCOMPATIBLE_HUE_PAIRS)
)
_PRIMARY_HUE_COMBINATIONS = tuple(
    hues for hues in combinations(DISTINCT_HUES, 3) if not any(pair <= set(hues) for pair in INCOMPATIBLE_HUE_PAIRS)
)


def require_compatible_hues(hues: Iterable[str]) -> None:
    """Reject unknown colors and visually confusable combinations."""
    chosen = set(hues)
    if not chosen <= set(DISTINCT_HUES):
        raise ValueError(f"unknown visible hues: {sorted(chosen - set(DISTINCT_HUES))}")
    for pair in INCOMPATIBLE_HUE_PAIRS:
        if pair <= chosen:
            raise ValueError(f"incompatible visible hues: {sorted(pair)}")


def sample_hues(seed: int, salt: int) -> tuple[str, ...]:
    """Choose seven mutually distinguishable hues from the candidate pool.

    The first three role colors are drawn directly from valid triples, then
    extended directly to a compatible seven-color combination. Callers take
    disjoint slices for regions and pieces. Sampling the leading triple first
    keeps colors with fewer compatible combinations represented in those roles.

    Args:
        seed: Episode seed.
        salt: Task-specific stream identifier, independent of other sampled axes.

    Returns:
        Seven distinct, mutually compatible hue names in seeded role order.
    """

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(salt)]))
    primary = _PRIMARY_HUE_COMBINATIONS[int(rng.integers(len(_PRIMARY_HUE_COMBINATIONS)))]
    completions = tuple(hues for hues in HUE_COMBINATIONS if set(primary) <= set(hues))
    chosen = completions[int(rng.integers(len(completions)))]
    secondary = tuple(hue for hue in chosen if hue not in primary)
    return tuple(str(name) for name in (*rng.permutation(primary), *rng.permutation(secondary)))


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockSpec:
    """One rigid manipulation object in a group-B task.

    Attributes:
        name: MuJoCo body name.
        joint: Free-joint name (``f"{name}_joint"`` by convention).
        shape: Geometric family — ``"box"``, ``"triangular_prism"``,
            ``"cylinder"``, ``"sphere"``, or ``"cone"``.
        half_extents: AABB half-sizes in metres ``(hx, hy, hz)``. For a cylinder
            ``hx == hy`` is the radius; for a sphere all three equal the radius.
            The ``z`` half-extent doubles as the resting half-height (planar
            rotation only).
        mass: Body mass in kilograms.
        material: Scene material name (drawn from the task's extra assets).
        attrs: Serializable per-task attributes used by the evaluator's predicate
            (e.g. ``{"color": "red", "is_triangle": True, "length": 0.08}``).
    """

    name: str
    joint: str
    shape: str
    half_extents: tuple[float, float, float]
    mass: float
    material: str
    attrs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "joint": self.joint,
            "shape": self.shape,
            "half_extents": [float(v) for v in self.half_extents],
            "mass": float(self.mass),
            "material": self.material,
            "attrs": dict(self.attrs),
        }


@dataclass(frozen=True)
class RegionSpec:
    """A flat rectangular sorting region marked on the table.

    Attributes:
        name: Site/marker base name; the evaluator reads the ``name`` site.
        center_xy: Region centre ``(x, y)`` on the table.
        half_xy: Region half-extents ``(hx, hy)``.
        material: Marker material name.
        label: Human-facing region label (shape/predicate), recorded for the
            prompt and manifest only — never exposed as privileged state.
    """

    name: str
    center_xy: tuple[float, float]
    half_xy: tuple[float, float]
    material: str
    label: str = ""


@dataclass(frozen=True)
class RowSlotSpec:
    """A single marked destination position in an ordered row.

    Attributes:
        name: Site name the evaluator reads.
        center_xy: Slot centre ``(x, y)`` on the table.
        material: Marker material name.
    """

    name: str
    center_xy: tuple[float, float]
    material: str = "s30b_slot"


# ---------------------------------------------------------------------------
# Scene-fragment builders (MJCF strings — primitives + inline meshes only)
# ---------------------------------------------------------------------------


def _fmt(values: Sequence[float]) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def _triangle_xy(hx: float, hy: float) -> np.ndarray:
    return np.asarray([(-hx, -hy), (hx, -hy), (0.0, hy)])


def _cone_base_xy(radius: float, segments: int = 12) -> np.ndarray:
    angles = 2.0 * np.pi * np.arange(segments) / segments
    return radius * np.column_stack((np.cos(angles), np.sin(angles)))


def triangular_prism_vertices(half_extents: tuple[float, float, float]) -> str:
    """Inline-mesh ``vertex`` string for an isosceles triangular prism.

    The triangle footprint (apex toward +y) is extruded ``2*hz`` in z, so the
    piece lies flat with a triangular top-down silhouette. ``(hx, hy)`` are the
    footprint half-extents; the apex sits at ``(0, +hy)`` and the base edge spans
    ``x in [-hx, hx]`` at ``y = -hy``.
    """

    hx, hy, hz = half_extents
    verts = [(x, y, z) for z in (-hz, hz) for x, y in _triangle_xy(hx, hy)]
    return "  ".join(_fmt(v) for v in verts)


def cone_vertices(radius: float, half_height: float, segments: int = 12) -> str:
    """Inline-mesh ``vertex`` string for a cone (apex up), used as a distractor."""

    verts = [(0.0, 0.0, half_height)]
    verts.extend((x, y, -half_height) for x, y in _cone_base_xy(radius, segments))
    return "  ".join(_fmt(v) for v in verts)


def mesh_asset_xml(block: BlockSpec) -> str:
    """Return any inline ``<mesh>`` asset XML a block needs (empty for primitives)."""

    if block.shape == "triangular_prism":
        return f'    <mesh name="{block.name}_mesh" vertex="{triangular_prism_vertices(block.half_extents)}"/>'
    if block.shape == "cone":
        r, _, hz = block.half_extents
        return f'    <mesh name="{block.name}_mesh" vertex="{cone_vertices(r, hz)}"/>'
    return ""


def block_body_xml(block: BlockSpec, pos: tuple[float, float, float]) -> str:
    """MJCF ``<body>`` (freejoint + visual/collision geoms) for one block."""

    hx, hy, hz = block.half_extents
    if block.shape == "box":
        geom = f'type="box" size="{_fmt((hx, hy, hz))}"'
    elif block.shape == "cylinder":
        geom = f'type="cylinder" size="{_fmt((hx, hz))}"'
    elif block.shape == "sphere":
        geom = f'type="sphere" size="{hx:.6g}"'
    elif block.shape in ("triangular_prism", "cone"):
        geom = f'type="mesh" mesh="{block.name}_mesh"'
    else:
        raise ValueError(f"unknown block shape {block.shape!r}")
    return (
        f'    <body name="{block.name}" pos="{_fmt(pos)}">\n'
        f'      <freejoint name="{block.joint}"/>\n'
        f'      <geom name="{block.name}_vis" {geom} class="reasoning_pnpb_block" material="{block.material}"/>\n'
        f'      <geom name="{block.name}_col" {geom} class="reasoning_pnpb_block_col" mass="{block.mass:.6g}"/>\n'
        f"    </body>"
    )


def region_marker_xml(region: RegionSpec) -> str:
    """MJCF for a flat region, wrapped in a welded visual-only body.

    The geom + site sit at the body origin; the body's ``pos`` holds the region
    centre so the randomizer can repose the whole marker per seed via
    ``model.body_pos[{name}_body]`` (no free joint -> no ``qpos`` slot -> the
    ``home`` keyframe and ``nq`` are unchanged across seeds). The evaluator reads
    the per-seed centre from the goal (``region_centers``), not from the site.
    """

    hx, hy = region.half_xy
    cx, cy = region.center_xy
    return (
        f'    <body name="{region.name}_body" pos="{_fmt((cx, cy, 0.0))}">\n'
        f'      <geom name="{region.name}_marker" type="box" size="{_fmt((hx, hy, 0.001))}" '
        f'pos="{_fmt((0.0, 0.0, TABLE_TOP_Z + 0.001))}" contype="0" conaffinity="0" group="2" '
        f'material="{region.material}"/>\n'
        f'      <site name="{region.name}" type="box" size="{_fmt((hx, hy, 0.02))}" '
        f'pos="{_fmt((0.0, 0.0, TABLE_TOP_Z + 0.02))}" group="4" rgba="0 0 0 0"/>\n'
        f"    </body>"
    )


def row_slot_xml(slot: RowSlotSpec) -> str:
    """MJCF for a row destination, wrapped in a welded visual-only body.

    Like ``region_marker_xml``,
    the disc + site sit at the body origin and the body ``pos`` holds the slot
    centre, so the randomizer reposes it per seed via ``model.body_pos`` while the
    ``home`` keyframe and ``nq`` stay fixed. The evaluator reads the per-seed slot
    centre from the goal (``slot_centers``).
    """

    cx, cy = slot.center_xy
    arrow = ""
    if slot.name.endswith("slot0"):
        z = TABLE_TOP_Z + 0.002
        arrow = (
            f'      <geom type="capsule" fromto="-0.05 -0.022 {z} -0.05 0.028 {z}" size="0.002" '
            'contype="0" conaffinity="0" group="2" rgba="0.05 0.05 0.05 1"/>\n'
            f'      <geom type="capsule" fromto="-0.05 0.028 {z} -0.038 0.016 {z}" size="0.002" '
            'contype="0" conaffinity="0" group="2" rgba="0.05 0.05 0.05 1"/>\n'
            f'      <geom type="capsule" fromto="-0.05 0.028 {z} -0.062 0.016 {z}" size="0.002" '
            'contype="0" conaffinity="0" group="2" rgba="0.05 0.05 0.05 1"/>\n'
        )
    return (
        f'    <body name="{slot.name}_body" pos="{_fmt((cx, cy, 0.0))}">\n'
        f'      <geom name="{slot.name}_marker" type="cylinder" size="0.018 0.0008" '
        f'pos="{_fmt((0.0, 0.0, TABLE_TOP_Z + 0.0008))}" contype="0" conaffinity="0" group="2" '
        f'material="{slot.material}"/>\n'
        f'      <site name="{slot.name}" type="cylinder" size="0.018 0.02" '
        f'pos="{_fmt((0.0, 0.0, TABLE_TOP_Z + 0.02))}" group="4" rgba="0 0 0 0"/>\n'
        f"{arrow}"
        f"    </body>"
    )


def marker_body_name(marker_name: str) -> str:
    """Welded-body name hosting a region/slot marker (``f"{marker_name}_body"``)."""

    return f"{marker_name}_body"


def translated_centers(
    nominal: Mapping[str, tuple[float, float]], offset: tuple[float, float]
) -> dict[str, list[float]]:
    """Rigidly translate every ``name -> (x, y)`` centre by ``offset``."""

    dx, dy = offset
    return {name: [float(cx + dx), float(cy + dy)] for name, (cx, cy) in nominal.items()}


def marker_bodies_from_centers(centers: Mapping[str, Sequence[float]]) -> dict[str, list[float]]:
    """Map marker centres to the ``{name}_body -> [x, y, 0]`` dict the randomizer applies."""

    return {marker_body_name(name): [float(c[0]), float(c[1]), 0.0] for name, c in centers.items()}


def apply_marker_bodies(model: mujoco.MjModel, marker_bodies: Mapping[str, Sequence[float]]) -> None:
    """Set ``model.body_pos`` for each welded marker body named in ``marker_bodies``.

    ``marker_bodies`` maps a body name (see
    ``marker_body_name``) to a
    ``[x, y, z]`` position. Used by the randomizers to repose region/row markers
    per seed; a missing body is a hard error (the scene and goal disagree).
    """

    for body_name, pos in marker_bodies.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise ValueError(f"marker body {body_name!r} not found in model")
        model.body_pos[bid] = [float(pos[0]), float(pos[1]), float(pos[2])]


def marker_quats_from_yaws(yaws: Mapping[str, float]) -> dict[str, list[float]]:
    """Map marker yaws to the ``{name}_body -> wxyz`` dict the randomizer applies."""

    return {marker_body_name(name): yaw_quat(yaw) for name, yaw in yaws.items()}


def compiled_solids(model: mujoco.MjModel, pieces: Sequence[BlockSpec]) -> tuple[BlockSpec, ...]:
    """Return ``pieces`` with half-extents read back from the compiled collision geoms.

    Box sizes come from ``geom_size``; mesh solids use the extent of their
    body-frame vertices. Values are rounded to 0.1 mm, below the 0.2 mm minimum
    resolution of the shape-class dimension pools, so float32 mesh storage cannot make
    a goal disagree with the scene. A geom whose type does not match the spec's
    shape raises.

    Args:
        model: Compiled scene holding one ``{name}_col`` geom per piece.
        pieces: Static inventory supplying names, joints, materials and attributes.

    Returns:
        The inventory with compiled ``half_extents``.
    """

    expected = {
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "triangular_prism": mujoco.mjtGeom.mjGEOM_MESH,
        "cone": mujoco.mjtGeom.mjGEOM_MESH,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    }
    out = []
    for piece in pieces:
        gid = model.geom(f"{piece.name}_col").id
        if int(model.geom_type[gid]) != int(expected[piece.shape]):
            raise ValueError(f"{piece.name}: compiled geom type does not match shape {piece.shape!r}")
        size = model.geom_size[gid]
        if piece.shape == "box":
            half = (size[0], size[1], size[2])
        elif piece.shape == "cylinder":
            half = (size[0], size[0], size[1])
        elif piece.shape == "sphere":
            half = (size[0], size[0], size[0])
        else:
            mesh = model.geom_dataid[gid]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[gid])
            local = model.mesh_vert[start : start + count] @ rotation.reshape(3, 3).T + model.geom_pos[gid]
            half = tuple(np.abs(local).max(axis=0))
        out.append(
            BlockSpec(
                piece.name,
                piece.joint,
                piece.shape,
                tuple(round(float(v), 4) for v in half),
                piece.mass,
                piece.material,
                dict(piece.attrs),
            )
        )
    return tuple(out)


def require_piece_dimensions(goal: Mapping[str, Any], pieces: Sequence[BlockSpec]) -> None:
    """Require recorded ``piece_half_extents`` matching the compiled ``pieces``."""

    if "piece_half_extents" not in goal:
        raise ValueError("goal requires piece_half_extents for its compiled piece inventory")
    recorded = goal["piece_half_extents"]
    if not isinstance(recorded, Mapping):
        raise ValueError("goal piece_half_extents must be a mapping of joint names to dimensions")
    compiled = {p.joint: list(p.half_extents) for p in pieces}
    if {joint: list(half) for joint, half in recorded.items()} != compiled:
        raise ValueError(f"goal piece dimensions {recorded} do not match the compiled scene {compiled}")


SHAPE_DIMENSION_OPTIONS_MM = {
    "square": tuple(value / 2 for value in range(40, 57)),
    "bar_length": tuple(value / 2 for value in range(60, 73)),
    "bar_width": tuple(value / 10 for value in range(130, 171, 2)),
    "triangle": tuple(value / 2 for value in range(50, 65)),
}


def shape_class_variant(pieces: Sequence[BlockSpec], seed: int, salt: int) -> tuple[BlockSpec, ...]:
    """Square/bar/triangle inventory with seeded fractional-millimetre half-extents per class.

    Squares take 20-28 mm, bar widths 13-17 mm with lengths 30-36 mm and at least
    1.8 times the width (so a bar never reads as a square), triangles 25-32 mm.
    Every piece of a class shares its class dimensions; thickness, mass, names,
    materials and attributes are kept.

    Args:
        pieces: Inventory whose ``attrs["shape_class"]`` is ``square``, ``bar`` or ``triangle``.
        seed: Scene-variant seed.
        salt: Task-specific stream identifier.

    Returns:
        The inventory with the sampled dimensions.
    """

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(salt)]))
    square = float(rng.choice(SHAPE_DIMENSION_OPTIONS_MM["square"]))
    bar_width = float(rng.choice(SHAPE_DIMENSION_OPTIONS_MM["bar_width"]))
    lengths = tuple(value for value in SHAPE_DIMENSION_OPTIONS_MM["bar_length"] if value >= 1.8 * bar_width)
    bar_length = float(rng.choice(lengths))
    triangle = float(rng.choice(SHAPE_DIMENSION_OPTIONS_MM["triangle"]))
    half_mm = {"square": (square, square), "bar": (bar_length, bar_width), "triangle": (triangle, triangle)}
    out = []
    for p in pieces:
        hx, hy = half_mm[p.attrs["shape_class"]]
        out.append(
            BlockSpec(
                p.name,
                p.joint,
                p.shape,
                (round(hx / 1000.0, 4), round(hy / 1000.0, 4), p.half_extents[2]),
                p.mass,
                p.material,
                dict(p.attrs),
            )
        )
    return tuple(out)


def material_asset_xml(materials: Mapping[str, tuple[float, float, float, float]]) -> str:
    return "\n".join(f'    <material name="{name}" rgba="{_fmt(rgba)}"/>' for name, rgba in materials.items())


def supply_grid(
    joints: Sequence[str],
    *,
    x_lo: float = 0.46,
    x_hi: float = 0.74,
    y_lo: float = -0.42,
    y_hi: float = 0.42,
) -> dict[str, tuple[float, float]]:
    """Build nominal XML home poses that the per-seed randomizer replaces."""

    n = len(joints)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    xs = np.linspace(x_lo, x_hi, cols)
    ys = np.linspace(y_lo, y_hi, rows)
    homes: dict[str, tuple[float, float]] = {}
    for k, joint in enumerate(joints):
        r, c = divmod(k, cols)
        homes[joint] = (float(xs[c]), float(ys[r]))
    return homes


def scatter_perturbations(
    joints: Sequence[str],
    *,
    dx: tuple[float, float] = (-0.14, 0.14),
    dy: tuple[float, float] = (-0.30, 0.30),
) -> list[PerturbRange]:
    """One full-yaw ``PerturbRange`` per joint."""

    return [PerturbRange(j, delta_x=dx, delta_y=dy) for j in joints]


def recolor_blocks(
    model: mujoco.MjModel,
    assignment: Mapping[str, str],
) -> None:
    """Set each block's material RGBA from a ``material_name -> color_name`` map.

    Used by the shape-classification tasks to randomize the *decoy* color of
    each block per seed (color never affects their scoring), so the ten eval
    seeds differ visually and a policy cannot latch onto a fixed color layout.
    """

    for material_name, color_name in assignment.items():
        rgba = COLOR_RGBA[color_name]
        mat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, material_name)
        if mat_id < 0:
            raise ValueError(f"material {material_name!r} not found in model")
        model.mat_rgba[mat_id] = rgba


def balanced_permutation(values: Sequence[str], seed: int) -> tuple[str, ...]:
    """Enumerate permutations while cycling the first value on every seed."""

    import itertools

    n = len(values)
    tail = tuple(itertools.permutations(range(1, n)))[(int(seed) // n) % math.factorial(n - 1)]
    return tuple(values[(i + int(seed)) % n] for i in (0, *tail))


def color_labels(categories: Sequence[str], seed: int) -> dict[str, str]:
    """Assign distinct visible hues to fixed object categories."""

    palette = ("red", "blue", "yellow", "green", "orange", "purple")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 5831]))
    colors = rng.permutation(palette).tolist()
    return dict(zip(categories, colors[: len(categories)], strict=True))


def record_sampled_attributes(
    goal: dict[str, Any], *, model: Any, pieces: Sequence[BlockSpec], seed: int, prompt: str
) -> None:
    """Expose the episode's semantic choices, marker coordinates and actual colors."""

    goal["sampled_attributes"] = {
        key: value
        for key, value in goal.items()
        if key not in ("sampled_attributes", "marker_bodies", "prestage_reference_poses")
    }
    goal["sampled_attributes"].update(
        seed=int(seed),
        prompt=prompt,
        active_count=len(pieces),
        object_rgba={p.joint: model.mat_rgba[model.material(p.material).id].tolist() for p in pieces},
    )


def layout_offset(seed: int, *, dx: tuple[float, float], dy: tuple[float, float]) -> tuple[float, float]:
    """Sample marker translation from a stream independent of semantic choices."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2741]))
    return float(rng.uniform(*dx)), float(rng.uniform(*dy))


def region_goal(
    goal: dict[str, Any], regions: Sequence[RegionSpec], seed: int, *, dx: tuple[float, float], dy: tuple[float, float]
) -> dict[str, Any]:
    centers = translated_centers(
        {region.name: region.center_xy for region in regions}, layout_offset(seed, dx=dx, dy=dy)
    )
    return {**goal, "region_centers": centers, "marker_bodies": marker_bodies_from_centers(centers)}


def row_goal(
    goal: dict[str, Any],
    slots: Sequence[RowSlotSpec],
    seed: int,
    *,
    dx: tuple[float, float] = (-0.025, 0.025),
    dy: tuple[float, float] = (-0.05, 0.05),
) -> dict[str, Any]:
    centers = translated_centers({slot.name: slot.center_xy for slot in slots}, layout_offset(seed, dx=dx, dy=dy))
    return {**goal, "slot_centers": centers, "marker_bodies": marker_bodies_from_centers(centers)}


def reference_pose(piece: BlockSpec, xy: Sequence[float]) -> dict[str, list[float]]:
    return {"pos": [float(xy[0]), float(xy[1]), TABLE_TOP_Z + piece.half_extents[2]], "quat": [1.0, 0.0, 0.0, 0.0]}


def region_reference(
    pieces: Sequence[BlockSpec],
    assignment: Mapping[str, str],
    regions: Sequence[RegionSpec],
    centers: Mapping[str, Sequence[float]],
    *,
    clearance_m: float = 0.01,
    margin_m: float = 0.003,
    yaws: Mapping[str, float] | None = None,
) -> dict[str, dict[str, list[float]]]:
    """Construct and dimension-check a supported, separated row inside each region.

    The row runs along each region's local y axis. ``yaws`` (region name ->
    radians) rotates a region's row and its pieces with the region; regions
    absent from it are axis-aligned.
    """

    poses = {}
    for region in regions:
        members = [piece for piece in pieces if assignment[piece.joint] == region.name]
        if not members:
            continue
        height = sum(2 * piece.half_extents[1] for piece in members) + clearance_m * (len(members) - 1)
        if height + 2 * margin_m > 2 * region.half_xy[1]:
            raise ValueError(f"{region.name}: reference inventory does not fit its length")
        x, y = centers[region.name]
        yaw = 0.0 if yaws is None or region.name not in yaws else float(yaws[region.name])
        c, s = np.cos(yaw), np.sin(yaw)
        cursor = -height / 2
        for piece in members:
            if piece.half_extents[0] + margin_m > region.half_xy[0]:
                raise ValueError(f"{region.name}: {piece.name} does not fit its width")
            local_y = cursor + piece.half_extents[1]
            pose = reference_pose(piece, (x - s * local_y, y + c * local_y))
            pose["quat"] = yaw_quat(yaw)
            poses[piece.joint] = pose
            cursor += 2 * piece.half_extents[1] + clearance_m
    return poses


def slot_reference(
    pieces_in_order: Sequence[BlockSpec], slots: Sequence[RowSlotSpec], centers: Mapping[str, Sequence[float]]
) -> dict[str, dict[str, list[float]]]:
    return {
        piece.joint: reference_pose(piece, centers[slot.name])
        for piece, slot in zip(pieces_in_order, slots, strict=True)
    }


def yaw_quat(yaw: float) -> list[float]:
    """Unit wxyz quaternion for a rotation of ``yaw`` radians about world z."""

    return [float(np.cos(yaw / 2.0)), 0.0, 0.0, float(np.sin(yaw / 2.0))]


def oriented_row_goal(
    goal: dict[str, Any],
    slots: Sequence[RowSlotSpec],
    seed: int,
    *,
    flipped: bool,
    max_tilt_rad: float,
    dx: tuple[float, float],
    dy: tuple[float, float],
) -> dict[str, Any]:
    """Place a row of slots at a seeded translation and heading.

    The nominal row runs from ``slots[0]`` along +y, the direction the arrow in
    the first slot's body points. The row turns about its centre by a tilt drawn
    uniformly from ``[-max_tilt_rad, max_tilt_rad]`` plus a half turn when
    ``flipped``, then translates by ``layout_offset``. Every slot body takes the
    row heading, so the arrow keeps pointing from the first slot to the last.

    Args:
        goal: Task goal to extend.
        slots: Ordered row slots; the first one carries the arrow.
        seed: Episode seed. The tilt uses its own stream.
        flipped: Whether the row points toward -y instead of +y.
        max_tilt_rad: Largest tilt away from the y axis.
        dx: Range of the row translation along x.
        dy: Range of the row translation along y.

    Returns:
        ``goal`` with ``slot_centers``, ``marker_bodies``, ``marker_quats``,
        ``row_yaw`` (heading of the arrow minus 90 degrees, so a bar at this
        yaw lies across the row) and ``row_flipped``.
    """

    nominal = np.asarray([slot.center_xy for slot in slots], dtype=np.float64)
    pivot = nominal.mean(axis=0)
    tilt = float(np.random.default_rng(np.random.SeedSequence([int(seed), 4519])).uniform(-max_tilt_rad, max_tilt_rad))
    yaw = wrap_angle(tilt + (np.pi if flipped else 0.0))
    rotation = np.asarray([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    offset = np.asarray(layout_offset(seed, dx=dx, dy=dy))
    world = (nominal - pivot) @ rotation.T + pivot + offset
    centers = {slot.name: [float(x), float(y)] for slot, (x, y) in zip(slots, world, strict=True)}
    return {
        **goal,
        "slot_centers": centers,
        "marker_bodies": marker_bodies_from_centers(centers),
        "marker_quats": {marker_body_name(slot.name): yaw_quat(yaw) for slot in slots},
        "row_yaw": float(yaw),
        "row_flipped": bool(flipped),
    }


def oriented_slot_reference(
    pieces_in_order: Sequence[BlockSpec],
    slots: Sequence[RowSlotSpec],
    centers: Mapping[str, Sequence[float]],
    yaw: float,
) -> dict[str, dict[str, list[float]]]:
    """Rest each piece on its slot, turned to the row heading ``yaw``."""

    return {
        piece.joint: {**reference_pose(piece, centers[slot.name]), "quat": yaw_quat(yaw)}
        for piece, slot in zip(pieces_in_order, slots, strict=True)
    }


def apply_marker_quats(model: mujoco.MjModel, marker_quats: Mapping[str, Sequence[float]]) -> None:
    """Set ``model.body_quat`` for each welded marker body named in ``marker_quats``."""

    for body_name, quat in marker_quats.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise ValueError(f"marker body {body_name!r} not found in model")
        model.body_quat[bid] = [float(v) for v in quat]


def compiled_pieces(model: mujoco.MjModel, pieces: Sequence[BlockSpec]) -> tuple[BlockSpec, ...]:
    """Return ``pieces`` with each box's half-extents read from its compiled collision geom.

    Scene variants compile other box dimensions under the same body names, so a
    goal or score built from these specs always matches the rendered pieces.
    Non-box pieces are returned unchanged.
    """

    out = []
    for piece in pieces:
        if piece.shape != "box":
            out.append(piece)
            continue
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{piece.name}_col")
        if gid < 0:
            raise ValueError(f"collision geom {piece.name}_col not found in model")
        if int(model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_BOX):
            raise ValueError(f"{piece.name}_col is not a box in the compiled model")
        half = tuple(float(v) for v in model.geom_size[gid])
        out.append(BlockSpec(piece.name, piece.joint, piece.shape, half, piece.mass, piece.material, dict(piece.attrs)))
    return tuple(out)


def apply_object_poses(
    model: mujoco.MjModel, data: mujoco.MjData, poses: Mapping[str, Mapping[str, Sequence[float]]]
) -> None:
    for joint, pose in poses.items():
        adr = free_joint_adr(model, joint)
        data.qpos[adr : adr + 3] = pose["pos"]
        data.qpos[adr + 3 : adr + 7] = pose["quat"]
    mujoco.mj_forward(model, data)


def sampling_record(
    joints: Sequence[str],
    bounds: Sequence[float],
    regions: Sequence[Region],
    *,
    clearance_m: float = 0.01,
    min_span_xy: tuple[float, float] = (0.10, 0.10),
) -> dict[str, Any]:
    return {
        "joints": list(joints),
        "bounds": list(bounds),
        "clearance_m": clearance_m,
        "min_span_xy": list(min_span_xy),
        "empty_regions": [
            {"center_xy": list(region.center_xy), "half_xy": list(region.half_xy), "yaw": region.yaw}
            for region in regions
        ],
    }


# ---------------------------------------------------------------------------
# Pose-only geometric predicates
# ---------------------------------------------------------------------------


def wrap_angle(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""

    return (float(angle) + np.pi) % (2.0 * np.pi) - np.pi


def axis_aligned_yaw_error(yaw: float) -> float:
    """Smallest angle (rad) from ``yaw`` to any multiple of 90 degrees.

    A piece whose footprint must stay axis-aligned is in-plane upright when this
    is small, regardless of which of the four equivalent quarter-turns it took.
    """

    return abs(wrap_angle(yaw - round(yaw / (np.pi / 2.0)) * (np.pi / 2.0)))


def long_axis_yaw_error(yaw: float) -> float:
    """Smallest angle (rad) from ``yaw`` to 0 degrees modulo 180.

    A bar whose long (local-x) axis must point a specific way across the row is
    correct at yaw 0 or a 180-degree flip, but **not** at 90 degrees (where the
    long axis would lie along the row instead of across it).
    """

    return abs(wrap_angle(yaw - round(yaw / np.pi) * np.pi))


def yaw_footprint_half(half_xy: tuple[float, float], yaw: float) -> tuple[float, float]:
    """Axis-aligned bounding half-extents of a yaw-rotated rectangle footprint."""

    hx, hy = half_xy
    c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
    return (hx * c + hy * s, hx * s + hy * c)


def _block_vertices(block: BlockSpec) -> np.ndarray:
    """Return local vertices for a polygonal manipulation solid."""

    hx, hy, hz = block.half_extents
    if block.shape == "box":
        local = np.asarray(list(product((-hx, hx), (-hy, hy), (-hz, hz))))
    elif block.shape == "triangular_prism":
        local = np.asarray([(x, y, z) for z in (-hz, hz) for x, y in _triangle_xy(hx, hy)])
    elif block.shape == "cone":
        local = np.asarray([(0.0, 0.0, hz), *((x, y, -hz) for x, y in _cone_base_xy(hx))])
    else:
        raise ValueError(f"shape {block.shape!r} has no polygonal vertices")
    return local


def _polygon_footprint(block: BlockSpec, center_xy: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """Project the complete solid's quaternion-transformed vertices into world XY."""
    local = _block_vertices(block)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quat)
    return _hull(local @ rotation.reshape(3, 3)[:2].T + center_xy)


def _vertical_bounds(block: BlockSpec, center_z: float, quat: np.ndarray) -> tuple[float, float]:
    """Return the oriented solid's lower and upper world-Z extents."""
    if block.shape == "sphere":
        radius = block.half_extents[0]
        return center_z - radius, center_z + radius
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quat)
    world_z = rotation.reshape(3, 3)[2]
    if block.shape == "cylinder":
        radius, _, height = block.half_extents
        extent = radius * np.linalg.norm(world_z[:2]) + height * abs(world_z[2])
        return center_z - extent, center_z + extent
    vertices_z = _block_vertices(block) @ world_z + center_z
    return float(vertices_z.min()), float(vertices_z.max())


def _circle_polygon_overlap(
    center_xy: np.ndarray, radius: float, polygon: np.ndarray, penetration_tolerance_m: float
) -> bool:
    """Test a circle against a convex, counterclockwise polygon using signed distance."""

    edges = np.roll(polygon, -1, axis=0) - polygon
    to_center = center_xy - polygon
    fractions = np.sum(to_center * edges, axis=1) / np.sum(edges * edges, axis=1)
    nearest = polygon + np.clip(fractions, 0.0, 1.0)[:, None] * edges
    distance = float(np.linalg.norm(nearest - center_xy, axis=1).min())
    cross = edges[:, 0] * to_center[:, 1] - edges[:, 1] * to_center[:, 0]
    inside = bool(np.all(cross >= 0.0))
    signed_distance = -distance if inside else distance
    return signed_distance < radius - penetration_tolerance_m


def block_footprints_overlap(
    first: BlockSpec,
    first_xy: np.ndarray,
    first_quat: np.ndarray,
    second: BlockSpec,
    second_xy: np.ndarray,
    second_quat: np.ndarray,
    *,
    penetration_tolerance_m: float = 1e-4,
    _polygon: Callable[[BlockSpec, np.ndarray, np.ndarray], np.ndarray] = _polygon_footprint,
) -> bool:
    """Test world-XY footprints with a default penetration tolerance of 0.1 mm.

    Polygonal solids use their complete wxyz orientation and thickness.
    Spheres and flat cylinders have exact circular footprints.
    """

    first_round = first.shape in ("cylinder", "sphere")
    second_round = second.shape in ("cylinder", "sphere")
    if first_round and second_round:
        return bool(
            np.linalg.norm(first_xy - second_xy)
            < first.half_extents[0] + second.half_extents[0] - penetration_tolerance_m
        )
    if first_round:
        polygon = _polygon(second, second_xy, second_quat)
        return _circle_polygon_overlap(first_xy, first.half_extents[0], polygon, penetration_tolerance_m)
    if second_round:
        polygon = _polygon(first, first_xy, first_quat)
        return _circle_polygon_overlap(second_xy, second.half_extents[0], polygon, penetration_tolerance_m)
    return polygons_overlap(
        _polygon(first, first_xy, first_quat),
        _polygon(second, second_xy, second_quat),
        clearance_m=-penetration_tolerance_m,
    )


def _to_region_frame(points_xy: np.ndarray, region_center_xy: np.ndarray, region_yaw: float) -> np.ndarray:
    """Rotate world-XY points about the region centre by ``-region_yaw``.

    The result stays expressed around the region centre, so an axis-aligned
    containment test against ``region_center_xy +/- half`` is a test in the
    region's own frame.
    """

    c, s = np.cos(region_yaw), np.sin(region_yaw)
    offset = np.asarray(points_xy, dtype=np.float64) - region_center_xy
    return offset @ np.asarray([[c, -s], [s, c]]) + region_center_xy


def region_contains(
    block: BlockSpec,
    center_xy: np.ndarray,
    quat: np.ndarray,
    region_center_xy: np.ndarray,
    region_half_xy: np.ndarray,
    *,
    margin_m: float,
    region_yaw: float = 0.0,
    _polygon: Callable[[BlockSpec, np.ndarray, np.ndarray], np.ndarray] = _polygon_footprint,
) -> bool:
    """Whether a block's world-XY footprint lies inside a region.

    Quaternion-transformed polygon vertices or exact circle extents must fit
    inside the region with ``margin_m`` clearance. Cylinders follow the flat
    placement convention. A block protruding over the edge fails. A region
    rotated by ``region_yaw`` about world Z is tested in its own frame.
    """

    if block.shape in ("cylinder", "sphere"):
        center = np.asarray(center_xy, dtype=np.float64)
        if region_yaw != 0.0:
            center = _to_region_frame(center[None], region_center_xy, region_yaw)[0]
        lower, upper = center - block.half_extents[0], center + block.half_extents[0]
    else:
        vertices = _polygon(block, center_xy, quat)
        if region_yaw != 0.0:
            vertices = _to_region_frame(vertices, region_center_xy, region_yaw)
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    return bool(
        np.all(lower >= region_center_xy - region_half_xy + margin_m)
        and np.all(upper <= region_center_xy + region_half_xy - margin_m)
    )


# ---------------------------------------------------------------------------
# Base evaluator
# ---------------------------------------------------------------------------


class GroupBEvaluator(PlacementRewardMixin):
    """Base evaluator: binding, instantaneous success tracking, reward shaping.

    Subclasses define the static inventory and markers via
    ``pieces``,
    ``region_specs``,
    and ``row_slot_specs``,
    and implement
    ``score_world``
    — the instantaneous, pose-only success predicate for one world. This base
    handles qpos extraction, gripper-release detection, the per-world
    success history and the shared metrics dict. Reward is the
    task-specific progress returned by ``score_world``.
    """

    def __init__(
        self,
        *,
        model: mujoco.MjModel,
        spec: SimTaskSpec,
        control_dt: float = 0.034,
        max_drift_m: float = 0.004,
        region_margin_m: float = 0.003,
        slot_tol_m: float = 0.008,
        table_z_tol_m: float = 0.012,
        placement_reward_profile: str = PROFILE_VERSION,
    ) -> None:
        self._init_placement_profile(
            placement_reward_profile,
            dict(
                control_dt=control_dt,
                max_drift_m=max_drift_m,
                region_margin_m=region_margin_m,
                slot_tol_m=slot_tol_m,
                table_z_tol_m=table_z_tol_m,
            ),
        )
        self.spec = spec
        self.control_dt = float(control_dt)
        self.max_drift_m = float(max_drift_m)
        self.region_margin_m = float(region_margin_m)
        self.slot_tol_m = float(slot_tol_m)
        self.table_z_tol_m = float(table_z_tol_m)
        self._goal: dict[str, Any] = {}
        self._polygon_cache: dict[tuple, np.ndarray] | None = None
        self._initial_progress = 0.0
        self._bind_model(model, initialize_goal=True)
        self.reset(nworld=1)

    # ---- static task description (subclass overrides) ------------------

    def pieces(self) -> tuple[BlockSpec, ...]:  # pragma: no cover - overridden
        raise NotImplementedError

    def region_specs(self) -> tuple[RegionSpec, ...]:
        return ()

    def row_slot_specs(self) -> tuple[RowSlotSpec, ...]:
        return ()

    def default_goal(self) -> dict[str, Any]:
        """Goal used before ``configure_from_randomization`` runs (tests/replay)."""
        return {}

    # ---- instantaneous predicate (subclass implements) ----------------

    def score_world(
        self,
        positions: np.ndarray,
        yaws: np.ndarray,
        released: bool,
        on_table: np.ndarray,
        world: int,
        *,
        quats: np.ndarray,
    ) -> tuple[bool, float, dict[str, Any]]:  # pragma: no cover - overridden
        """Return ``(goal_satisfied, progress_in_0_1, metrics)`` for one world.

        Args:
            positions: ``(n_pieces, 3)`` world positions of each block.
            yaws: ``(n_pieces,)`` yaw angles (radians).
            released: Whether no task object is pinched by opposing finger contacts this step.
            on_table: ``(n_pieces,)`` bool — each block resting at table height.
            world: Index of this world in the batch (for per-world latches in
                multi-stage tasks; stateless tasks ignore it).
            quats: ``(n_pieces, 4)`` world orientations in wxyz order.
        """

        raise NotImplementedError

    # ---- binding -------------------------------------------------------

    def _bind_model(self, model: mujoco.MjModel, *, initialize_goal: bool = False) -> None:
        self.model = model
        self._pieces = tuple(self.pieces())
        self._piece_adr = np.asarray([free_joint_adr(model, p.joint) for p in self._pieces], dtype=np.int32)
        self._half = np.asarray([p.half_extents for p in self._pieces], dtype=np.float64)
        self._grasp_detector = ObjectGraspDetector(model, tuple(p.joint for p in self._pieces))
        self._bind_physical_geometry(model, tuple(p.joint for p in self._pieces))

        # Region/slot geometry comes from the typed specs (nominal centre + half
        # extents); a per-seed goal may override the centres (markers are welded
        # bodies the randomizer reposes). Bound here to the nominal layout, then
        # refreshed from the goal in `_adopt_goal_geometry`.
        self._region_center = {}
        self._region_half = {}
        for region in self.region_specs():
            self._region_center[region.name] = np.asarray(region.center_xy, dtype=np.float64)
            self._region_half[region.name] = np.asarray(region.half_xy, dtype=np.float64)
        self._slot_xy = {}
        for slot in self.row_slot_specs():
            self._slot_xy[slot.name] = np.asarray(slot.center_xy, dtype=np.float64)

        self._stability_steps = 0
        if initialize_goal:
            self._goal = self.default_goal()
        self._adopt_goal_geometry()

    def _adopt_goal_geometry(self) -> None:
        """Override bound region/slot centres from the active goal, if present.

        A repositioning task writes per-seed ``region_centers`` / ``slot_centers``
        (marker_name -> ``[x, y]``) into its goal; the markers themselves are
        reposed by the randomizer. Tasks that keep fixed markers write neither and
        the nominal spec centres stand.
        """

        goal = self._goal
        for name, center in goal.get("region_centers", {}).items():
            if name in self._region_center:
                self._region_center[name] = np.asarray(center[:2], dtype=np.float64)
        for name, center in goal.get("slot_centers", {}).items():
            if name in self._slot_xy:
                self._slot_xy[name] = np.asarray(center[:2], dtype=np.float64)
        # Rotated regions (``region_yaws``: marker_name -> radians) are scored in
        # their own frame; a goal without yaws keeps every region axis-aligned.
        self._region_yaw = {
            name: float(yaw) for name, yaw in goal.get("region_yaws", {}).items() if name in self._region_center
        }

    @staticmethod
    def _site_box(model: mujoco.MjModel, name: str) -> tuple[np.ndarray, np.ndarray]:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        if sid < 0:
            raise ValueError(f"site {name!r} not found in model")
        return (
            np.asarray(model.site_pos[sid], dtype=np.float64),
            np.asarray(model.site_size[sid], dtype=np.float64),
        )

    # ---- episode state -------------------------------------------------

    def reset(self, *, nworld: int = 1) -> None:
        self._nworld = int(nworld)
        self._latch = SuccessTracker(self._nworld)
        self._reset_placement_profile(self._nworld)

    def configure_from_randomization(self, model: mujoco.MjModel, randomization: object) -> None:
        """Adopt the per-episode goal written by the randomizer (and rebind on swap)."""

        metadata = getattr(randomization, "metadata", None)
        if metadata is None and isinstance(randomization, Mapping):
            metadata = randomization.get("metadata")
        if isinstance(metadata, Mapping):
            goal = metadata.get("goal")
            if isinstance(goal, Mapping):
                self._goal = dict(goal)
        self._bind_model(model)
        nworld = self._nworld
        self.reset(nworld=1)
        self._initial_progress = 0.0
        if isinstance(metadata, Mapping) and ("initial_object_poses" in metadata or "model_state" in metadata):
            positions, quats, yaws = initial_object_arrays(metadata, tuple(p.joint for p in self._pieces))
            on_table = np.abs(positions[:, 2] - (TABLE_TOP_Z + self._half[:, 2])) <= self.table_z_tol_m
            on_table &= self._physical_nonpenetrating(positions, quats)
            if self._placement_is_tier:
                on_table &= self.nonoverlapping_pieces(positions, quats, check_height=True)
            _, self._initial_progress, _ = self.score_world(positions, yaws, True, on_table, 0, quats=quats)
            normalize_task_progress(np.array([self._initial_progress]), self._initial_progress)
        self.reset(nworld=nworld)
        self._configure_placement_profile(model, metadata)

    def set_goal(self, goal: Mapping[str, Any]) -> None:
        """Directly set the per-episode goal (used by tests and replay)."""

        self._goal = dict(goal)
        self._initial_progress = 0.0
        self._adopt_goal_geometry()
        self.reset(nworld=self._nworld)
        self._configure_placement_profile(self.model, {"goal": dict(goal)})

    # ---- scoring -------------------------------------------------------

    def _active_goal(self) -> dict[str, Any]:
        return self._goal if self._goal else self.default_goal()

    def evaluate_qpos_batch(self, qpos_batch: np.ndarray) -> TaskEvalResult:
        qpos = np.asarray(qpos_batch, dtype=np.float64)
        if qpos.ndim != 2 or qpos.shape[1] != self.model.nq:
            raise ValueError(f"expected qpos batch shape (B, {self.model.nq}), got {qpos.shape}")
        if qpos.shape[0] != self._nworld:
            self.reset(nworld=qpos.shape[0])
        batch = qpos.shape[0]

        positions = np.stack([qpos[:, a : a + 3] for a in self._piece_adr], axis=1)
        quats = np.stack([qpos[:, a + 3 : a + 7] for a in self._piece_adr], axis=1)
        yaws = yaw_from_quat(quats)
        grasped = self._grasp_detector.grasped(qpos)
        released = ~grasped.any(axis=1)

        rest_z = TABLE_TOP_Z + self._half[:, 2]
        on_table = (np.abs(positions[:, :, 2] - rest_z[None, :]) <= self.table_z_tol_m) & ~grasped
        on_table &= self._physical_nonpenetrating(positions, quats)

        goal_now = np.zeros((batch,), dtype=bool)
        progress = np.zeros((batch,), dtype=np.float64)
        per_world_metrics: list[dict[str, Any]] = []
        for b in range(batch):
            previous_cache = self._polygon_cache
            self._polygon_cache = {}
            try:
                if self._placement_is_tier:
                    on_table[b] &= self.nonoverlapping_pieces(positions[b], quats[b], check_height=True)
                ok, prog, m = self.score_world(positions[b], yaws[b], bool(released[b]), on_table[b], b, quats=quats[b])
            finally:
                self._polygon_cache = previous_cache
            goal_now[b] = bool(ok)
            progress[b] = float(prog)
            per_world_metrics.append(m)

        success = self._latch.advance(goal_now)

        reward = normalize_task_progress(progress, self._initial_progress).astype(np.float32)

        metrics: dict[str, Any] = {
            "goal_satisfied_now": goal_now,
            "released": released,
            "num_grasped": grasped.sum(axis=1),
            "progress": reward.copy(),
            "training_reward": reward.copy(),
            "benchmark_reward": success.astype(np.float32),
            "raw_progress": progress.astype(np.float32),
            "initial_progress": np.full(batch, self._initial_progress, dtype=np.float32),
            "progress_reward_version": "reasoning_pnp_remaining_work_v1",
            "hold_steps": self._latch.hold_steps.copy(),
            "stability_steps": int(self._stability_steps),
            "stable_seconds": (self._latch.hold_steps * self.control_dt).astype(np.float32),
            "completed": self._latch.completed.copy(),
            "collapse_events": self._latch.collapse_events.copy(),
            "ever_success": self._latch.ever_success.copy(),
        }
        # Stack per-world subclass metrics into batched arrays where shapes agree.
        if per_world_metrics:
            for key in per_world_metrics[0]:
                vals = [m[key] for m in per_world_metrics]
                try:
                    metrics[key] = np.asarray(vals)
                except (ValueError, TypeError):
                    # Ragged per-world diagnostics retain their original lists.
                    metrics[key] = vals
        metrics["sampled_attributes"] = [
            deepcopy(self._active_goal().get("sampled_attributes", {})) for _ in range(batch)
        ]
        return self._compose_placement_result(qpos, TaskEvalResult(reward=reward, success=success, metrics=metrics))

    # ---- shared predicate helpers for subclasses -----------------------

    def _project_polygon(self, block: BlockSpec, center_xy: np.ndarray, quat: np.ndarray) -> np.ndarray:
        """Reuse a pose's projection during the current world's score invocation."""
        if self._polygon_cache is None:
            return _polygon_footprint(block, center_xy, quat)
        key = (id(block), *center_xy, *quat)
        if key not in self._polygon_cache:
            self._polygon_cache[key] = _polygon_footprint(block, center_xy, quat)
        return self._polygon_cache[key]

    def in_region(self, pos_xy: np.ndarray, quat: np.ndarray, block_idx: int, region_name: str) -> bool:
        return region_contains(
            self._pieces[block_idx],
            pos_xy,
            quat,
            self._region_center[region_name],
            self._region_half[region_name],
            margin_m=self.region_margin_m,
            region_yaw=self._region_yaw.get(region_name, 0.0),
            _polygon=self._project_polygon,
        )

    def slot_assignment(
        self, positions: np.ndarray, indices: Sequence[int], tol: float
    ) -> tuple[dict[int, str | None], bool]:
        """Assign each listed block to its nearest row slot within ``tol``.

        Returns ``(block_idx -> slot_name|None, bijection)`` where ``bijection``
        is True iff every listed block landed on a slot and no two share one.
        """

        names = list(self._slot_xy.keys())
        centers = np.asarray([self._slot_xy[n] for n in names], dtype=np.float64)
        assign: dict[int, str | None] = {}
        for i in indices:
            d = np.linalg.norm(centers - positions[i, :2], axis=1)
            j = int(np.argmin(d))
            assign[i] = names[j] if d[j] <= tol else None
        occupied = [a for a in assign.values() if a is not None]
        bijection = all(a is not None for a in assign.values()) and len(occupied) == len(set(occupied))
        return assign, bijection

    def slot_order_index(self, slot_name: str) -> int:
        """Return the 0-based position of ``slot_name`` in declaration order."""

        return list(self._slot_xy.keys()).index(slot_name)

    def nonoverlapping_pieces(
        self, positions: np.ndarray, quats: np.ndarray, *, check_height: bool = False
    ) -> np.ndarray:
        """Identify nonintersecting footprints, optionally requiring vertical overlap."""
        n = positions.shape[0]
        clear = np.ones(n, dtype=bool)
        if check_height:
            bounds = np.asarray([_vertical_bounds(self._pieces[i], positions[i, 2], quats[i]) for i in range(n)])
        for i in range(n):
            for j in range(i + 1, n):
                if check_height and min(bounds[i, 1], bounds[j, 1]) - max(bounds[i, 0], bounds[j, 0]) <= 1e-4:
                    continue
                if block_footprints_overlap(
                    self._pieces[i],
                    positions[i, :2],
                    quats[i],
                    self._pieces[j],
                    positions[j, :2],
                    quats[j],
                    _polygon=self._project_polygon,
                ):
                    clear[i] = clear[j] = False
        return clear

    def nonoverlapping(self, positions: np.ndarray, quats: np.ndarray) -> bool:
        """True if the actual planar block footprints have no penetrating overlap."""
        return bool(self.nonoverlapping_pieces(positions, quats).all())


# ---------------------------------------------------------------------------
# Base randomizer
# ---------------------------------------------------------------------------


class ScatterRandomizer(ReasoningSceneRandomizer):
    """Apply the instance geometry before scattering its fixed object inventory."""

    min_clearance_m = 0.01
    max_tries = 100
    size_perturbations: list = []
    table_bounds = TABLE_BOUNDS
    pieces_spec: tuple[BlockSpec, ...] = ()
    destination_regions: tuple[RegionSpec, ...] = ()
    destination_slots: tuple[RowSlotSpec, ...] = ()
    source_region: RegionSpec | None = None
    instance_builder: Callable[[int], dict[str, Any]]
    reference_builder: Callable[[int, dict[str, Any]], dict[str, dict[str, list[float]]]]

    def clone(self) -> "SceneRandomizer":
        return type(self)()

    def make_instance(self, model: Any, seed: int) -> dict[str, Any]:
        """Build the episode metadata; tasks with compiled scene variants read ``model`` here."""

        return self.instance_builder(seed)

    def make_reference(self, model: Any, seed: int, goal: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
        """Build the reference poses; tasks with compiled scene variants read ``model`` here."""

        return self.reference_builder(seed, goal)

    def randomize(
        self,
        model: Any,
        data: Any,
        seed: int | None = None,
        request: Any | None = None,
    ) -> RandomizationState:
        s = int(seed) if seed is not None else 0
        meta = dict(self.make_instance(model, s))
        goal = meta["goal"]
        recolor_blocks(model, meta.pop("_recolor", {}))
        apply_marker_bodies(model, goal["marker_bodies"])
        apply_marker_quats(model, goal.get("marker_quats", {}))
        regions = [
            Region(tuple(goal["region_centers"][r.name]), r.half_xy, goal.get("region_yaws", {}).get(r.name, 0.0))
            for r in self.destination_regions
        ]
        regions.extend(
            Region(tuple(goal["slot_centers"][slot.name]), (0.055, 0.055), goal.get("row_yaw", 0.0))
            for slot in self.destination_slots
        )
        bounds = self.table_bounds
        if self.source_region is not None:
            cx, cy = goal["region_centers"][self.source_region.name]
            hx, hy = self.source_region.half_xy
            bounds = (cx - hx + 0.003, cx + hx - 0.003, cy - hy + 0.003, cy + hy - 0.003)
        objects = scatter_objects(
            model,
            data,
            seed=s,
            joints=[p.joint for p in self.pieces_spec],
            bounds=bounds,
            regions=regions,
            clearance_m=self.min_clearance_m,
            max_layout_attempts=self.max_tries,
        )
        state = RandomizationState(seed=s, object_states=objects, metadata=meta)
        state.metadata["reference_poses"] = {**objects, **self.make_reference(model, s, goal)}
        state.metadata["sampling"] = sampling_record(
            [p.joint for p in self.pieces_spec], bounds, regions, clearance_m=self.min_clearance_m
        )
        goal["max_drift_m"] = 0.004
        record_sampled_attributes(goal, model=model, pieces=self.pieces_spec, seed=s, prompt=meta["prompt"])
        return self.finalize_state(model, state)


__all__ = [
    "TABLE_TOP_Z",
    "TABLE_CENTER_XY",
    "TABLE_BOUNDS",
    "COLOR_RGBA",
    "BlockSpec",
    "RegionSpec",
    "RowSlotSpec",
    "GroupTask",
    "ScatterRandomizer",
    "GroupBEvaluator",
    "RandomizationSamplingError",
    "PerturbRange",
    "RandomizationState",
    "SceneRandomizer",
    "triangular_prism_vertices",
    "cone_vertices",
    "mesh_asset_xml",
    "block_body_xml",
    "region_marker_xml",
    "row_slot_xml",
    "marker_body_name",
    "apply_marker_bodies",
    "translated_centers",
    "marker_bodies_from_centers",
    "material_asset_xml",
    "recolor_blocks",
    "supply_grid",
    "scatter_perturbations",
    "region_contains",
    "yaw_footprint_half",
    "wrap_angle",
    "axis_aligned_yaw_error",
    "long_axis_yaw_error",
    "rests_on_surface",
    "yaw_from_quat",
]
