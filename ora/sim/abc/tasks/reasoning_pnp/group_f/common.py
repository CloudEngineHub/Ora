"""Shared building blocks for the ``reasoning_pnp_f`` planning/structure task group.

These ten tasks (#077,079,080,081,095-100) are planning/structure puzzles:
the robot builds supported routes between fixed towers, reproduces or reflects
sampled layouts, places blocks by relational instructions, or follows a condition
read from the visible inventory. Goal checks use object free-joint poses and
known geometry (colour = fixed body identity from the goal). Reward reflects
task progress; success additionally requires release.

**Seed-diversity bar (group-wide):** every task's ``instance(seed)`` must yield
DISTINCT instances across seeds 0-19 (target 20) — sampled patterns, targets,
reference cells, instructions, or conditions — with pickup scatter ADDITIVE on top,
never a substitute. Where a task's combinatorics cannot reach 20, widen the
parameter space as far as sensible and document the achievable max in ``ENTRY``.
Per-seed variation of welded reference/clue bodies is applied in the randomizer via
``model.body_pos``/``model.body_quat`` (+ ``model.mat_rgba`` to recolour) within
FIXED topology (constant body count / nq) so the scene stays GPU-batchable — see
``reasoning_pnp_a._GridRandomizer`` for the proven pattern.

The generic engine contract, including ``StageLatch``, comes from
``reasoning_pnp._common``; scene primitives come from ``group_a.layout``.
This module adds region/grid/line markers, region membership with a
boundary-ambiguity band, nearest-site assignment, rasterised coverage, and a
support-connectivity helper for the castle/bridge tasks.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState
from scipy.spatial import ConvexHull

from ora.sim.abc.tasks.reasoning_pnp._common import (
    FINGER_JOINTS,
    TABLE_TOP_Z,
    ConstructionRandomizer,
    GroupTask,
    ReasoningStateEvaluator,
    StageLatch,
    SuccessTracker,
    certify_structure,
    free_joint_adr,
    scalar_joint_adr,
)
from ora.sim.abc.tasks.reasoning_pnp._predicates import (
    connected_components,
    point_in_footprint,
    rests_on,
    rests_on_surface,
)
from ora.sim.abc.tasks.reasoning_pnp.group_a.common import COLORS as _BASE_COLORS
from ora.sim.abc.tasks.reasoning_pnp.group_a.layout import (
    Box,
    Instance,
    SceneDef,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.protocol import Region

COLORS = {**_BASE_COLORS, "white": (0.95, 0.95, 0.95, 1.0), "cyan": (0.1, 0.8, 0.85, 1.0)}

__all__ = [
    "COLORS",
    "FINGER_JOINTS",
    "TABLE_TOP_Z",
    "SuccessTracker",
    "GroupTask",
    "ReasoningStateEvaluator",
    "certify_structure",
    "free_joint_adr",
    "scalar_joint_adr",
    "Box",
    "Instance",
    "SceneDef",
    "TaskRandomizer",
    "z_on_table",
    "scene_path",
    "pose",
    "region_marker",
    "line_marker",
    "fully_inside_rect",
    "fully_outside_rect",
    "on_table",
    "assign_to_sites",
    "footprint_coverage",
    "bearing_supports",
    "support_graph_status",
    "support_connected",
    "StageLatch",
    "Region",
]

_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

SUPPORT_GAP = 0.010
SUPPORT_PEN = 0.006
BOUNDARY_BAND = 0.005
_SUPPORT_INTERIOR_M = 0.0005


class TaskRandomizer(ConstructionRandomizer):
    """Apply a Group F instance and scatter its explicitly declared loose pool."""

    SAMPLED_GOAL_KEYS: tuple[str, ...] = ()
    LOOSE_JOINTS: tuple[str, ...] = ()
    # Footprint limits within the committed control-task workspace. Arm
    # reachability is validated separately from this geometric sampling envelope.
    SUPPLY_BOUNDS = (0.46, 0.65, -0.32, 0.32)
    scatter_clearance_m = 0.008
    scatter_min_span = (0.10, 0.10)

    @classmethod
    def sampled_goal_keys(cls) -> tuple[str, ...]:
        """Return the task's declared scored fields, excluding solver bookkeeping."""
        keys = cls.SAMPLED_GOAL_KEYS
        if not keys or len(set(keys)) != len(keys):
            raise ValueError(f"{cls.__name__}.SAMPLED_GOAL_KEYS must declare distinct scored goal fields")
        bookkeeping = {"seed", "witness", "reference_poses", "prestage_reference_poses", "sampled_attributes"}
        if bookkeeping.intersection(keys):
            raise ValueError(f"{cls.__name__}.SAMPLED_GOAL_KEYS contains solver or logging bookkeeping")
        return keys

    @classmethod
    def goal_attributes(cls, goal: dict[str, Any]) -> dict[str, Any]:
        """Copy the declared semantic fields from a finalized goal."""
        return {key: deepcopy(goal[key]) for key in cls.sampled_goal_keys()}

    def finalize_state(self, model: mujoco.MjModel, state: RandomizationState) -> RandomizationState:
        """Capture scored attributes after every task-specific instance update."""
        goal = state.metadata["goal"]
        goal["sampled_attributes"] = self.goal_attributes(goal)
        return super().finalize_state(model, state)

    def loose_joints(self, inst: Instance) -> tuple[str, ...]:
        return self.LOOSE_JOINTS

    def supply_bounds(self, inst: Instance) -> tuple[float, float, float, float]:
        return self.SUPPLY_BOUNDS

    def apply_scene(self, model, data, inst: Instance) -> None:
        super().apply_scene(model, data, inst)
        self._apply_states(model, data, self.fixed_reset_poses(inst))

    def destination_regions(self, inst: Instance) -> tuple[Region, ...]:
        raise NotImplementedError

    def fixed_reset_poses(self, inst: Instance) -> dict:
        return {}

    def preserved_joints(self, inst: Instance) -> tuple[str, ...]:
        return ()

    def finalize_instance(self, inst: Instance, states: dict) -> None:
        states.update(self.fixed_reset_poses(inst))
        for joint in self.preserved_joints(inst):
            inst.reference_poses[joint] = deepcopy(states[joint])
        for stage in inst.goal.get("prestage_reference_poses", ()):
            for joint, state in states.items():
                stage.setdefault(joint, deepcopy(state))


def scene_path(stem: str) -> Path:
    """Absolute path to a group scene XML (``yam_reasoning_pnp_f_<stem>_scene.xml``)."""

    return _MODELS_DIR / f"yam_reasoning_pnp_f_{stem}_scene.xml"


def pose(x: float, y: float, z: float, *, yaw: float = 0.0) -> dict[str, list[float]]:
    """Reference pose at ``(x, y, z)`` with a planar orientation."""

    return {"pos": [float(x), float(y), float(z)], "quat": [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]}


MARKER_Z = TABLE_TOP_Z + 0.001
"""Height of a region decal's body centre; ``region_marker`` adds its ``lift``."""


def region_marker(
    name: str, xy: tuple[float, float], half_xy: tuple[float, float], color: str, *, lift: float = 0.0
) -> str:
    """A thin, opaque rectangular floor decal marking a region/grid cell/pad.

    Args:
        name: Suffix of the decal body (``s30f_marker_<name>``) and geom (``s30f_mk_<name>``).
        xy: Decal centre on the table.
        half_xy: Decal half-extents.
        color: Key into ``COLORS``.
        lift: Extra height above ``MARKER_Z``. A decal that overlaps another
            decal needs a different lift so the two never render coplanar.

    Returns:
        The MJCF body element.
    """

    r, g, b, _ = COLORS[color]
    return (
        f'    <body name="s30f_marker_{name}" pos="{xy[0]:.4f} {xy[1]:.4f} {MARKER_Z + lift:.4f}">\n'
        f'      <geom name="s30f_mk_{name}" type="box" '
        f'size="{half_xy[0]:.4f} {half_xy[1]:.4f} 0.001" contype="0" conaffinity="0" '
        f'rgba="{r:.3f} {g:.3f} {b:.3f} 1"/>\n'
        "    </body>\n"
    )


def line_marker(name: str, xy: tuple[float, float], *, along: str, length: float, color: str = "slate") -> str:
    """A thin line decal, oriented ``along`` the ``x`` or ``y`` axis."""

    r, g, b, _ = COLORS[color]
    if along == "x":
        hx, hy = length / 2.0, 0.003
    else:
        hx, hy = 0.003, length / 2.0
    return (
        f'    <geom name="s30f_ln_{name}" type="box" pos="{xy[0]:.4f} {xy[1]:.4f} {TABLE_TOP_Z + 0.001:.4f}" '
        f'size="{hx:.4f} {hy:.4f} 0.001" contype="0" conaffinity="0" '
        f'rgba="{r:.3f} {g:.3f} {b:.3f} 0.7"/>\n'
    )


def fully_inside_rect(xy, cube_half_xy, center, half_xy, *, band=BOUNDARY_BAND):
    """Whether an axis-aligned footprint lies wholly inside a rectangle (shrunk by ``band``)."""

    d = np.abs(np.asarray(xy, dtype=np.float64) - np.asarray(center, dtype=np.float64))
    limit = np.asarray(half_xy, dtype=np.float64) - np.asarray(cube_half_xy) - float(band)
    return np.all(d <= limit, axis=-1)


def fully_outside_rect(xy, cube_half_xy, center, half_xy, *, band=BOUNDARY_BAND):
    """Whether a footprint lies wholly outside a rectangle (grown by ``band``)."""

    d = np.abs(np.asarray(xy, dtype=np.float64) - np.asarray(center, dtype=np.float64))
    limit = np.asarray(half_xy, dtype=np.float64) + float(cube_half_xy) + float(band)
    return np.any(d >= limit, axis=-1)


def on_table(z, half_z, table_z, *, tol=SUPPORT_GAP):
    """Whether a body's bottom face sits on the table (not stacked/floating)."""

    bottom = np.asarray(z, dtype=np.float64) - float(half_z)
    gap = bottom - float(table_z)
    return (gap <= tol) & (gap >= -SUPPORT_PEN)


def assign_to_sites(xy, sites, *, xy_tol):
    """Assign each object to its nearest site within ``xy_tol``; return (per_site_count, n_unassigned)."""

    xy = np.asarray(xy, dtype=np.float64)
    sites = np.asarray(sites, dtype=np.float64)
    counts = [0] * sites.shape[0]
    n_unassigned = 0
    for p in xy:
        d = np.linalg.norm(sites - p, axis=1)
        j = int(np.argmin(d))
        if d[j] <= xy_tol:
            counts[j] += 1
        else:
            n_unassigned += 1
    return counts, n_unassigned


def footprint_coverage(positions, yaws, halves, center, rect_wh, *, res=0.003, margin=0.05):
    """Rasterised ``(uncovered, excess, overlap)`` fractions of a piece set vs a target rect."""

    w, h = float(rect_wh[0]), float(rect_wh[1])
    center = np.asarray(center, dtype=np.float64)
    xs = np.arange(-w / 2 - margin, w / 2 + margin, res)
    ys = np.arange(-h / 2 - margin, h / 2 + margin, res)
    gx, gy = np.meshgrid(xs, ys)
    sx = gx.ravel() + center[0]
    sy = gy.ravel() + center[1]
    in_rect = (np.abs(gx.ravel()) <= w / 2) & (np.abs(gy.ravel()) <= h / 2)
    counts = np.zeros(sx.shape[0], dtype=np.int32)
    for i in range(positions.shape[0]):
        inside = point_in_footprint(
            sx - positions[i, 0],
            sy - positions[i, 1],
            yaws[i],
            (float(halves[i][0]), float(halves[i][1])),
            margin_m=0.0,
        )
        counts += inside.astype(np.int32)
    rect_area = w * h
    cell_area = res * res
    uncovered = float(np.mean(counts[in_rect] == 0)) if in_rect.any() else 1.0
    overlap = int(np.sum(counts[in_rect] >= 2)) * cell_area / rect_area
    excess = int(np.sum((counts >= 1) & (~in_rect))) * cell_area / rect_area
    return uncovered, excess, overlap


def _bearing_patch(upper: np.ndarray, lower: np.ndarray) -> np.ndarray:
    """Clip two counterclockwise box footprints to their XY contact patch."""

    patch = upper
    for start, end in zip(lower, np.roll(lower, -1, axis=0)):
        if len(patch) == 0:
            break
        edge = end - start
        inward = np.asarray([-edge[1], edge[0]])
        distances = (patch - start) @ inward
        clipped = []
        for i, point in enumerate(patch):
            previous = patch[i - 1]
            distance, previous_distance = distances[i], distances[i - 1]
            inside, previous_inside = distance >= 0.0, previous_distance >= 0.0
            if inside != previous_inside:
                fraction = previous_distance / (previous_distance - distance)
                clipped.append(previous + fraction * (point - previous))
            if inside:
                clipped.append(point)
        patch = np.asarray(clipped, dtype=np.float64).reshape(-1, 2)
    return patch


def bearing_supports(positions: np.ndarray, yaws: np.ndarray, halves: np.ndarray) -> np.ndarray:
    """Return direct bearing edges between flat boxes, including multi-support spans.

    A bearing edge requires a positive-area intersection of the oriented
    footprints and matching top/bottom heights. Each elevated box's centre of
    mass must lie inside the convex hull of all its bearing patches, with a
    0.5 mm interior margin. This permits a centre over the gap between supports
    while rejecting one-sided cantilevers and zero-area edge contact.

    Args:
        positions: Box centres with shape ``(N, 3)``.
        yaws: Planar box rotations with shape ``(N,)``, in radians.
        halves: Box half-extents with shape ``(N, 3)``.

    Returns:
        Boolean array ``(N, N)`` whose entry ``[i, j]`` is true when box
        ``i`` bears directly on box ``j`` as part of a stable support polygon.
    """

    positions = np.asarray(positions, dtype=np.float64)
    halves = np.asarray(halves, dtype=np.float64)
    n = positions.shape[0]
    footprints = [
        Region(tuple(p[:2]), tuple(h[:2]), float(yaw)).vertices() for p, h, yaw in zip(positions, halves, yaws)
    ]
    on = np.zeros((n, n), dtype=bool)
    for i in range(n):
        patches = []
        supports = []
        for j in range(n):
            if i == j:
                continue
            gap = positions[i, 2] - halves[i, 2] - positions[j, 2] - halves[j, 2]
            if not -SUPPORT_PEN <= gap <= SUPPORT_GAP:
                continue
            patch = _bearing_patch(footprints[i], footprints[j])
            if len(patch) < 3:
                continue
            area = 0.5 * abs(np.sum(patch[:, 0] * np.roll(patch[:, 1], -1) - patch[:, 1] * np.roll(patch[:, 0], -1)))
            if area > 1e-10:
                patches.append(patch)
                supports.append(j)
        if patches:
            hull = ConvexHull(np.concatenate(patches))
            distances = hull.equations[:, :2] @ positions[i, :2] + hull.equations[:, 2]
            if np.all(distances <= -_SUPPORT_INTERIOR_M):
                on[i, supports] = True
    return on


def support_graph_status(
    positions: np.ndarray, halves: np.ndarray, table_z: float, bearings: np.ndarray
) -> tuple[bool, bool]:
    """Return table-rooted connectivity and full support from direct bearing edges.

    Args:
        positions: Box centres with shape ``(N, 3)``.
        halves: Box half-extents with shape ``(N, 3)``.
        table_z: Height of the table's supporting surface.
        bearings: Boolean array ``(N, N)`` from ``bearing_supports`` whose
            entry ``[i, j]`` indicates that box ``i`` bears directly on box ``j``.

    Returns:
        Whether the graph is one component reaching the table, and whether
        every box has bearing support or rests on the table.
    """

    positions = np.asarray(positions, dtype=np.float64)
    halves = np.asarray(halves, dtype=np.float64)
    n = positions.shape[0]
    on_table_ = np.asarray(
        [
            bool(rests_on_surface(positions[i], halves[i], table_z, z_gap_max_m=SUPPORT_GAP, z_pen_max_m=SUPPORT_PEN))
            for i in range(n)
        ]
    )
    supported = on_table_ | bearings.any(axis=1)
    comps = connected_components(bearings | bearings.T)
    single = len(comps) == 1
    rooted = bool(on_table_.any())
    return (single and rooted), bool(supported.all())


def support_connected(positions, yaws, halves, table_z):
    """Return connectivity and support of flat boxes, including multi-support spans.

    Every box must have direct bearing support or rest on the table, and the
    connected graph must reach the table. Release is
    checked by the caller.
    """

    bearings = bearing_supports(positions, yaws, halves)
    return support_graph_status(positions, halves, table_z, bearings)


def route_progress(positions, quats, yaws, available, route, status):
    """Score released route pieces with their current supporting prerequisites."""
    flat = np.abs(1 - 2 * (quats[:, 1] ** 2 + quats[:, 2] ** 2)) >= np.cos(route["flat_tol"])
    available = available & flat
    on_tower = (
        rests_on(
            positions[:2, None, :],
            route["piece_halves"][:2, None, :],
            route["tower_positions"][None],
            route["tower_half"],
            route["tower_yaws"][None],
            z_gap_max_m=SUPPORT_GAP,
            z_pen_max_m=SUPPORT_PEN,
            xy_margin_m=-0.0005,
        )
        & available[:2, None]
    )
    beam_fraction = (
        max(
            int(on_tower[0, 0]) + int(on_tower[1, 1]),
            int(on_tower[0, 1]) + int(on_tower[1, 0]),
        )
        / 2
    )
    beams_ready = beam_fraction == 1
    return (
        bool(available.all() and status["route_connected"]),
        beam_fraction,
        bool(beams_ready and status["inner_ends_meet"]),
        bool(beams_ready and available[2] and status["plate_on_both_beams"]),
    )
