"""Per-task scene layouts and seeded instance generators for ``reasoning_pnp_c``.

Each layout owns one task's fixed object pool, its static region/mark markers, and
a deterministic ``generate(seed)`` that samples the reasoning target, the supply
scatter, and any pre-placed / held-out objects. The generator returns an
``Instance``: a fully-serialisable
record (prompt + goal + absolute placements + recolouring) the randomizer applies
and the evaluator reads back. Nothing here loads a model or renders.

Design notes that hold across the group:

* **Fixed topology.** The whole pool is declared in the scene XML; a reset only
  scatters / recolours it (no per-seed XML reload). Where a source spec samples an
  *inventory count*, the count is varied by partitioning the fixed pool into an
  **active** colored set and dark gray **distractors** that remain untouched.
  Every cube stays visible and fully scattered in the supply area.
* **Goals state intent, never the solution.** The delivered prompt gives the target
  quantity / rule and the legitimate visible clues (marks, legend) but never which
  object or in what order.
* **Physical, exploit-resistant success** is computed by the evaluator from pose
  geometry only (release + upright + table support + full-footprint containment /
  on-mark + no-stack + release). Layouts only have to guarantee the sampled
  target is achievable with the declared pool and that the supply scatter is
  collision-free and reachable.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, ClassVar

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationSamplingError

from ora.sim.abc.tasks.reasoning_pnp._common import TABLE_TOP_Z
from ora.sim.abc.tasks.reasoning_pnp.group_c import scene_build as sb
from ora.sim.abc.tasks.reasoning_pnp.group_c.common import (
    COLORS,
    COUNTING_COLORS,
    CUBE_HALF_M,
    CUBE_PALETTE,
    MAX_DRIFT_M,
    REFERENCE_SETTLE_SECONDS,
    TEN_FRAME_COLORS,
    footprint_corners,
)

# ---------------------------------------------------------------------------
# Shared geometry constants (metres). Reachable tabletop band for the YAM arms.
# ---------------------------------------------------------------------------

CUBE_MASS = 0.025
CUBE_Z = TABLE_TOP_Z + CUBE_HALF_M  # resting cube centre height
# A cube counts as on a mark when its centre is within 15 mm of the mark centre:
# the 12 mm mark is then still under the 38 mm cube, and no cube can reach two marks.
MARK_TOL_M = 0.015
REGION_CLEARANCE_M = 0.005
SUPPLY_MIN_SEP_M = 0.065  # 38 mm cubes retain clearance at every sampled yaw
MARK_RADIUS_M = 0.012
MAX_SCATTER_TRIES = 600
MAX_LAYOUT_TRIES = 80


# Outline colors for destinations; no cube in the group is ever drawn green or orange.
GROUP_RGBA = (0.15, 0.55, 0.30, 1.0)  # green
REMAINDER_RGBA = (0.95, 0.50, 0.10, 1.0)  # orange
GRID_RGBA = (0.25, 0.45, 0.85, 1.0)


def _axis_rng(seed: int, axis: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, axis]))


def _counting_rgba(seed: int) -> tuple[float, float, float, float]:
    return COLORS[COUNTING_COLORS[seed % len(COUNTING_COLORS)]]


def _counting_color(seed: int, period: int) -> str:
    """Counting color independent of operands that repeat every ``period`` seeds.

    Each operand's color advances once per complete operand cycle. Every operand
    meets every color within ``len(COUNTING_COLORS) * period`` seeds, including
    when the palette size and the operand period share a factor.
    """

    return COUNTING_COLORS[(seed % period + seed // period) % len(COUNTING_COLORS)]


def _mirror_rect(rect: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Reflect a ``(x_lo, x_hi, y_lo, y_hi)`` rect across the table's centre line ``y = 0``."""

    return (rect[0], rect[1], -rect[3], -rect[2])


def _footprints_overlap(a: np.ndarray, b: np.ndarray, *, clearance: float = 0.0) -> bool:
    for polygon in (a, b):
        for i, j in ((0, 1), (0, 2)):
            edge = polygon[j] - polygon[i]
            axis = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
            pa, pb = a @ axis, b @ axis
            if pa.max() + clearance <= pb.min() or pb.max() + clearance <= pa.min():
                return False
    return True


def _quat_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def _shift_rect(rect: tuple[float, float, float, float], dx: float, dy: float) -> tuple[float, float, float, float]:
    """Translate a ``(x_lo, x_hi, y_lo, y_hi)`` rect by ``(dx, dy)``."""

    return (rect[0] + dx, rect[1] + dx, rect[2] + dy, rect[3] + dy)


def _region_bar_moves(name: str, rect: tuple[float, float, float, float]) -> dict[str, tuple[float, float]]:
    """Absolute ``(x, y)`` of a region outline's four border bars for ``rect``.

    Mirrors ``scene_build.render_region_outline``'s bar ordering (top, bottom, left,
    right) so repositioning a region is a pure translation of its four geoms.
    """

    x_lo, x_hi, y_lo, y_hi = rect
    cx, cy = (x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0
    return {
        f"{name}_b0": (cx, y_hi),
        f"{name}_b1": (cx, y_lo),
        f"{name}_b2": (x_lo, cy),
        f"{name}_b3": (x_hi, cy),
    }


def _scatter(
    rng: np.random.Generator,
    rect: tuple[float, float, float, float],
    n: int,
    *,
    min_sep: float,
    exclusions: list[tuple[float, float, float, float]] | None = None,
    placed: list[tuple[float, float]] | None = None,
    min_span_xy: tuple[float, float] = (0.06, 0.12),
) -> list[tuple[float, float]]:
    """Sample ``n`` non-overlapping XY points in ``rect`` avoiding exclusion rects.

    Raises:
        RandomizationSamplingError: if a collision-free layout is not found.
    """

    x_lo, x_hi, y_lo, y_hi = rect
    # Inflate exclusion rects by a cube footprint margin so a scattered *centre*
    # near a region edge cannot leave the cube's footprint overlapping the region.
    margin = math.sqrt(2) * CUBE_HALF_M + REGION_CLEARANCE_M
    exclusions = [(ex[0] - margin, ex[1] + margin, ex[2] - margin, ex[3] + margin) for ex in (exclusions or [])]
    if n == 0:
        return []
    for _layout_try in range(MAX_LAYOUT_TRIES):
        pts: list[tuple[float, float]] = list(placed or [])
        out: list[tuple[float, float]] = []
        for _ in range(n):
            for _try in range(MAX_SCATTER_TRIES):
                x = float(rng.uniform(x_lo, x_hi))
                y = float(rng.uniform(y_lo, y_hi))
                if any(ex[0] <= x <= ex[1] and ex[2] <= y <= ex[3] for ex in exclusions):
                    continue
                if all(math.hypot(x - px, y - py) >= min_sep for px, py in pts):
                    pts.append((x, y))
                    out.append((x, y))
                    break
            else:
                break
        if len(out) == n and (n == 1 or np.all(np.ptp(out, axis=0) >= min_span_xy)):
            return out
    raise RandomizationSamplingError(
        f"reasoning_pnp_c: could not scatter {n} objects in {rect} after {MAX_LAYOUT_TRIES} whole layouts"
    )


@dataclass(frozen=True)
class Instance:
    """A fully-specified, seeded task instance (serialisable).

    ``marker_positions`` carries the per-seed absolute ``(x, y)`` of each welded
    visual marker body. The randomizer writes these into ``model.body_pos`` so the rendered
    outline matches the per-seed rect/mark coordinates already baked into ``goal``;
    the evaluator and reference solver read those coordinates from ``goal`` only, so
    moving the visual never changes the contract. A task that never repositions a
    geom leaves this empty.
    """

    seed: int
    prompt: str
    goal: dict[str, Any]
    placements: dict[str, tuple[float, float, float, float]]  # joint -> (x, y, z, yaw)
    colors: dict[str, tuple[float, float, float, float]]  # object name -> rgba
    marker_positions: dict[str, tuple[float, float]] = field(default_factory=dict)  # welded body -> (x, y)
    sampling: dict[str, Any] = field(default_factory=dict)

    def object_states(self) -> dict[str, dict[str, list[float]]]:
        states: dict[str, dict[str, list[float]]] = {}
        for joint, (x, y, z, yaw) in self.placements.items():
            states[joint] = {"pos": [x, y, z], "quat": list(_quat_from_yaw(yaw))}
        return states

    def metadata(self) -> dict[str, Any]:
        from ora.sim.abc.tasks.reasoning_pnp.group_c.solve import reference_placements

        reference = reference_placements(self.goal, self)
        return {
            "prompt": self.prompt,
            "task_name": self.goal.get("task_name", ""),
            "seed": int(self.seed),
            "goal": dict(self.goal),
            "colors": {name: list(rgba) for name, rgba in self.colors.items()},
            "reference_poses": {
                joint: {"pos": list(pose[:3]), "quat": list(_quat_from_yaw(pose[3]))}
                for joint, pose in reference.items()
            },
            "marker_positions": {name: list(pos) for name, pos in self.marker_positions.items()},
            "sampling": self.sampling,
        }


@dataclass
class Layout:
    """Base layout: fixed pool + static markers + a seeded generator.

    Subclasses define the pool and markers in ``__post_init__`` and implement
    ``generate``. The base renders the scene XML and carries the registry
    metadata.
    """

    stem: str
    task_name: str
    source_spec_id: str
    source_spec_name: str
    kind: str
    evaluator_name: str
    aliases: tuple[str, ...] = ()
    # populated by subclasses
    cubes: list[sb.CubeSpec] = field(default_factory=list)
    bars: list[sb.BarSpec] = field(default_factory=list)
    regions: list[sb.RegionSpec] = field(default_factory=list)
    marks: list[sb.MarkSpec] = field(default_factory=list)
    SUPPLY_CENTER_BOUNDS: ClassVar[tuple[float, float, float, float]] = (0.46, 0.65, -0.45, 0.45)

    @property
    def object_names(self) -> list[str]:
        return [o.name for o in (*self.cubes, *self.bars)]

    @property
    def object_joints(self) -> list[str]:
        return [f"{name}_joint" for name in self.object_names]

    def model_name(self) -> str:
        return f"yam_reasoning_pnp_c_{self.stem}"

    # ---- scene XML --------------------------------------------------------

    def build_scene_xml(self) -> str:
        materials: list[str] = []
        if self.stem == "balance":
            materials.append(sb.render_texture_assets("s30c_balance", (CUBE_HALF_M,) * 3))
        bodies: list[str] = []
        home_qpos: list[str] = []
        idx = 0
        for cube in self.cubes:
            materials.append(sb.render_cube_material(self.stem, idx, cube.rgba))
            bodies.append(sb.render_cube_body(self.stem, idx, cube))
            x, y = cube.home_xy
            z = TABLE_TOP_Z + cube.half + 0.002
            home_qpos.append(f"{x:.4f} {y:.4f} {z:.4f} 1 0 0 0")
            idx += 1
        for bar in self.bars:
            materials.append(sb.render_cube_material(self.stem, idx, bar.rgba))
            bodies.append(sb.render_bar_body(self.stem, idx, bar))
            x, y = bar.home_xy
            z = TABLE_TOP_Z + bar.half[2] + 0.002
            w, qx, qy, qz = _quat_from_yaw(bar.home_yaw)
            home_qpos.append(f"{x:.4f} {y:.4f} {z:.4f} {w:.6f} {qx} {qy} {qz:.6f}")
            idx += 1

        region_xml: list[str] = []
        for region in self.regions:
            region_xml.append(sb.render_region_outline(region))
        for mark in self.marks:
            region_xml.append(sb.render_mark(mark))

        return sb.build_scene_xml(
            stem=self.stem,
            model_name=self.model_name(),
            cube_materials=materials,
            object_bodies=bodies,
            region_xml=region_xml,
            object_home_qpos=home_qpos,
        )

    # ---- shared goal scaffolding -----------------------------------------

    def _base_goal(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "task_name": self.task_name,
            "object_joints": list(self.object_joints),
            "object_names": list(self.object_names),
            "cube_half": CUBE_HALF_M,
            "table_z": TABLE_TOP_Z,
            "stability_seconds": 0.0,
            "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
            "max_drift_m": MAX_DRIFT_M,
            "mark_tol_m": MARK_TOL_M,
            "region_clearance_m": REGION_CLEARANCE_M,
        }

    def generate(self, seed: int) -> Instance:  # pragma: no cover - abstract
        raise NotImplementedError

    def _instance(self, seed, prompt, goal, placements, colors, markers, *, empty_regions):
        color_names = {tuple(rgba): name for name, rgba in COLORS.items()}
        semantic_keys = (
            "target",
            "target_color",
            "target_half",
            "target_mm",
            "order",
            "values",
            "rows",
            "cols",
            "group_size",
            "n_groups",
            "n_remainder",
            "n_pairs",
            "n_matched",
            "spare_count",
            "target_cells",
            "prefilled_start",
        )
        goal["sampled_attributes"] = {
            "seed": int(seed),
            "prompt": prompt,
            "active_count": len(goal["active_joints"]),
            "distractor_count": len(goal.get("distractor_joints", ())),
            "prefilled_count": len(goal.get("prefilled_joints", ())),
            "semantic_parameters": {key: deepcopy(goal[key]) for key in semantic_keys if key in goal},
            "visible_colors": {name: color_names[tuple(rgba)] for name, rgba in colors.items()},
            "marker_positions": {name: list(xy) for name, xy in markers.items()},
        }
        radius = max(
            [math.sqrt(2) * cube.half for cube in self.cubes] + [math.hypot(*bar.half[:2]) for bar in self.bars]
        )
        x0, x1, y0, y1 = self.SUPPLY_CENTER_BOUNDS
        sampling = {
            "joints": [j for j in self.object_joints if j not in goal.get("prefilled_joints", ())],
            "bounds": [x0 - radius, x1 + radius, y0 - radius, y1 + radius],
            "center_bounds": [x0, x1, y0, y1],
            "clearance_m": 0.005,
            "min_span_xy": [0.06, 0.12],
            "empty_regions": [
                {
                    "center_xy": [(r[0] + r[1]) / 2, (r[2] + r[3]) / 2],
                    "half_xy": [(r[1] - r[0]) / 2, (r[3] - r[2]) / 2],
                    "yaw": 0.0,
                }
                for r in empty_regions
            ],
        }
        return Instance(seed, prompt, goal, placements, colors, markers, sampling)


# ===========================================================================
# Helpers to lay out home grids and region/mark coordinates.
# ===========================================================================


def _home_grid(n: int, rect: tuple[float, float, float, float]) -> list[tuple[float, float]]:
    """Deterministic non-overlapping home positions on a grid inside ``rect``."""

    x_lo, x_hi, y_lo, y_hi = rect
    cols = int(math.ceil(math.sqrt(n * (x_hi - x_lo) / max(y_hi - y_lo, 1e-6))))
    cols = max(1, cols)
    rows = int(math.ceil(n / cols))
    xs = np.linspace(x_lo, x_hi, cols)
    ys = np.linspace(y_lo, y_hi, rows)
    pts: list[tuple[float, float]] = []
    for r in range(rows):
        for c in range(cols):
            if len(pts) >= n:
                break
            pts.append((float(xs[c]), float(ys[r])))
    return pts


# Committed supply-center bounds; per-arm reach validation is separate.
SUPPLY_RECT = (0.46, 0.65, -0.45, 0.45)
HOME_RECT = (0.46, 0.65, -0.45, 0.45)


# ===========================================================================
# 042 — Pick the Requested Quantity
# ===========================================================================


class QuantityLayout(Layout):
    N_POOL = 8
    # Registry result region: 180 x 330 mm, centred at x = 0.555 with its outer edge at y = 0.43.
    RESULT_HALF_MM = (90, 165)
    RESULT_CENTER_X = 0.555
    RESULT_OUTER_Y = 0.43
    # Scene variants: every combination of these half-extents holds six cubes on a grid.
    VARIANT_HALF_X_MM = (70, 80, 90, 72, 74, 76, 78, 82, 84, 86)
    VARIANT_HALF_Y_MM = (100, 130, 165, 105, 110, 115, 120, 135, 145, 155)
    # Quantity and continuous region pose are independently seed-indexed.
    _Q_VALUES = (2, 3, 4, 5, 6)
    _RESULT_DY = (-0.04, -0.01, 0.01, 0.04)

    def __init__(self, result_half_mm: tuple[int, int] = RESULT_HALF_MM) -> None:
        if len(result_half_mm) != 2 or any(type(value) is not int or value <= 0 for value in result_half_mm):
            raise ValueError("result_half_mm must contain two positive whole-millimetre half-extents")
        self.result_half_mm = tuple(result_half_mm)
        super().__init__(
            stem="quantity",
            task_name="reasoning_pnp_c_pick_requested_quantity",
            source_spec_id="042",
            source_spec_name="Pick the Requested Quantity",
            kind="quantity",
            evaluator_name="reasoning_pnp_c_cube_region",
            aliases=("pick the requested number of cubes",),
        )
        homes = _home_grid(self.N_POOL, HOME_RECT)
        self.cubes = [
            sb.CubeSpec(f"q_cube_{i}", CUBE_HALF_M, CUBE_MASS, COLORS["neutral"], homes[i]) for i in range(self.N_POOL)
        ]
        self.regions = [sb.RegionSpec("q_result", self.result_rect, GROUP_RGBA)]

    @property
    def result_rect(self) -> tuple[float, float, float, float]:
        """Unshifted result region ``(x_lo, x_hi, y_lo, y_hi)`` for this layout's compiled size."""

        hx, hy = (v / 1000.0 for v in self.result_half_mm)
        cy = self.RESULT_OUTER_Y - hy
        return (self.RESULT_CENTER_X - hx, self.RESULT_CENTER_X + hx, cy - hy, cy + hy)

    @classmethod
    def variant(cls, seed: int) -> "QuantityLayout":
        """Select a result-region size from the complete Cartesian half-extent pool."""

        return cls(
            (
                cls.VARIANT_HALF_X_MM[seed % len(cls.VARIANT_HALF_X_MM)],
                cls.VARIANT_HALF_Y_MM[(seed // len(cls.VARIANT_HALF_X_MM)) % len(cls.VARIANT_HALF_Y_MM)],
            )
        )

    def for_model(self, model: Any) -> "QuantityLayout":
        """The layout matching the result-region size compiled into ``model``."""

        border = sb.REGION_BORDER_HALF_M
        hx = float(model.geom_size[model.geom("q_result_b0").id][0]) - border
        hy = float(model.geom_size[model.geom("q_result_b2").id][1]) - border
        half_mm = (round(hx * 1000), round(hy * 1000))
        if not np.allclose((hx, hy), np.asarray(half_mm) / 1000.0, atol=1e-9):
            raise ValueError(f"reasoning_pnp_c quantity: result region {hx, hy} is not whole millimetres")
        return self if half_mm == self.result_half_mm else type(self)(half_mm)

    def generate(self, seed: int, options: dict[str, Any] | None = None) -> Instance:
        """Generate a seeded instance, honoring every explicitly supplied option.

        Supply poses are eight ``[x_m, y_m, yaw_rad]`` rows in object-index order.
        Invalid combinations raise instead of substituting a sampled alternative.
        """
        if options is None:
            options = {}
        elif not isinstance(options, dict):
            raise ValueError("quantity options must be an object")
        allowed = {
            "target",
            "target_color",
            "other_color",
            "target_count",
            "half_x_mm",
            "half_y_mm",
            "side",
            "offset_y_m",
            "supply_poses",
        }
        unknown = set(options) - allowed
        if unknown:
            raise ValueError(f"Unknown quantity options: {sorted(unknown)}")
        rng = np.random.default_rng(seed)
        q = options.get("target", self._Q_VALUES[seed % len(self._Q_VALUES)])
        if isinstance(q, bool) or not isinstance(q, (int, np.integer)) or q not in self._Q_VALUES:
            raise ValueError("target must be an integer from 2 through 6")
        target_color = options.get("target_color", _counting_color(seed, len(self._Q_VALUES)))
        if target_color not in COUNTING_COLORS:
            raise ValueError(f"target_color must be one of {COUNTING_COLORS}")
        other_color = options.get(
            "other_color",
            COUNTING_COLORS[
                (COUNTING_COLORS.index(target_color) + 1 + int(_axis_rng(seed, 2).integers(len(COUNTING_COLORS) - 1)))
                % len(COUNTING_COLORS)
            ],
        )
        if other_color not in COUNTING_COLORS or other_color == target_color:
            raise ValueError("other_color must be a different counting color")
        n_target = options.get("target_count", int(_axis_rng(seed, 3).integers(q + 1, self.N_POOL)))
        if isinstance(n_target, bool) or not isinstance(n_target, (int, np.integer)) or not q < n_target < self.N_POOL:
            raise ValueError("target_count must be an integer from target + 1 through 7")
        for key, value, choices in (
            ("half_x_mm", self.result_half_mm[0], self.VARIANT_HALF_X_MM),
            ("half_y_mm", self.result_half_mm[1], self.VARIANT_HALF_Y_MM),
        ):
            chosen = options.get(key, value)
            if type(chosen) is not int or chosen not in choices or chosen != value:
                raise ValueError(f"{key} must match the compiled scene ({value}); compile the selected size first")
        dy = options.get("offset_y_m", float(_axis_rng(seed, 1).uniform(-0.04, 0.04)))
        if type(dy) not in (int, float) or not math.isfinite(dy) or not -0.04 <= dy <= 0.04:
            raise ValueError("offset_y_m must be finite and within [-0.04, 0.04] metres")
        side = options.get("side", "negative" if _axis_rng(seed, 4).integers(2) else "positive")
        if side not in ("positive", "negative"):
            raise ValueError("side must be positive or negative")
        result_rect = _shift_rect(self.result_rect, 0.0, dy)
        if side == "negative":
            result_rect = _mirror_rect(result_rect)
        if "supply_poses" in options:
            raw_poses = options["supply_poses"]
            if not isinstance(raw_poses, list) or any(
                not isinstance(row, list) or any(type(value) not in (int, float) for value in row) for row in raw_poses
            ):
                raise ValueError("supply_poses must contain eight numeric [x, y, yaw] rows")
            poses = np.asarray(raw_poses, dtype=float)
            if poses.shape != (self.N_POOL, 3) or not np.isfinite(poses).all():
                raise ValueError("supply_poses must contain eight finite [x, y, yaw] rows")
            supply, yaws = poses[:, :2], poses[:, 2]
            if np.any((supply < [SUPPLY_RECT[0], SUPPLY_RECT[2]]) | (supply > [SUPPLY_RECT[1], SUPPLY_RECT[3]])):
                raise ValueError("Supply centers must have x in [0.46, 0.65] and y in [-0.45, 0.45] metres")
            if np.any(np.abs(yaws) > math.pi):
                raise ValueError("Supply yaw must be within [-pi, pi] radians")
            distances = np.linalg.norm(supply[:, None] - supply[None, :], axis=-1)
            np.fill_diagonal(distances, np.inf)
            if distances.min() < SUPPLY_MIN_SEP_M - 1e-12:
                raise ValueError("Supply centers must remain at least 65 mm apart")
            if np.any(np.ptp(supply, axis=0) < np.array([0.06, 0.12]) - 1e-12):
                raise ValueError("Supply spread must span at least 60 mm in X and 120 mm in Y")
            margin = math.sqrt(2) * CUBE_HALF_M + REGION_CLEARANCE_M
            x0, x1, y0, y1 = result_rect
            if any(x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin for x, y in supply):
                raise ValueError("Supply centers must lie outside the result region inflated by sqrt(2)*19 + 5 mm")
        else:
            supply = _scatter(rng, SUPPLY_RECT, self.N_POOL, min_sep=SUPPLY_MIN_SEP_M, exclusions=[result_rect])
            yaws = rng.uniform(-math.pi, math.pi, size=self.N_POOL)
        placements = {
            f"q_cube_{i}_joint": (float(supply[i][0]), float(supply[i][1]), CUBE_Z, float(yaws[i]))
            for i in range(self.N_POOL)
        }
        colors = {c.name: COLORS[target_color if i < n_target else other_color] for i, c in enumerate(self.cubes)}
        marker_positions = _region_bar_moves("q_result", result_rect)
        resolved = dict(
            target=int(q),
            target_color=target_color,
            other_color=other_color,
            target_count=int(n_target),
            half_x_mm=self.result_half_mm[0],
            half_y_mm=self.result_half_mm[1],
            side=side,
            offset_y_m=dy,
            supply_poses=[[float(x), float(y), float(yaw)] for (x, y), yaw in zip(supply, yaws)],
        )
        goal = self._base_goal()
        goal.update(
            {
                "target": q,
                "target_color": target_color,
                "result_rect": list(result_rect),
                "active_joints": [f"q_cube_{i}_joint" for i in range(n_target)],
                "other_joints": [f"q_cube_{i}_joint" for i in range(n_target, self.N_POOL)],
                "region_placement_tolerance_m": 0.0,
                "resolved_options": resolved,
            }
        )
        prompt = (
            f"Move exactly {q} {target_color} cubes from the supply into the green outlined result region. "
            "The region shows no per-cube slots; leave every other cube in the supply. "
            "Place each transferred cube flat inside the region and release it."
        )
        return self._instance(seed, prompt, goal, placements, colors, marker_positions, empty_regions=[result_rect])


# ===========================================================================
# 047 — Split into Equal Groups
# ===========================================================================


class SplitLayout(Layout):
    N_POOL = 10
    AREA_A = (0.465, 0.645, 0.17, 0.44)
    AREA_B = (0.465, 0.645, -0.44, -0.17)
    # Operand count and continuous region pose vary independently. The first five seeds
    # cover every even count; odd counts leave one cube that belongs in neither area.
    _N_VALUES = (2, 4, 6, 8, 10, 3, 5, 7, 9)
    _AREA_DX = (-0.015, -0.005, 0.005, 0.015)

    def __init__(self) -> None:
        super().__init__(
            stem="split",
            task_name="reasoning_pnp_c_split_equal_groups",
            source_spec_id="047",
            source_spec_name="Split into Equal Groups",
            kind="split",
            evaluator_name="reasoning_pnp_c_cube_region",
        )
        homes = _home_grid(self.N_POOL, HOME_RECT)
        self.cubes = [
            sb.CubeSpec(f"s_cube_{i}", CUBE_HALF_M, CUBE_MASS, COLORS["neutral"], homes[i]) for i in range(self.N_POOL)
        ]
        self.regions = [
            sb.RegionSpec("s_area_a", self.AREA_A, GROUP_RGBA),
            sb.RegionSpec("s_area_b", self.AREA_B, GROUP_RGBA),
        ]

    def validate_options(
        self,
        *,
        count: int | None = None,
        color: str | None = None,
        area_dx: float | None = None,
        supply_xy: list[list[float]] | None = None,
        active_yaws: list[float] | None = None,
    ) -> None:
        """Validate supplied controls without selecting any omitted seeded values."""
        if count is not None and (type(count) is not int or count not in self._N_VALUES):
            raise ValueError("count must be an integer from 2 through 10")
        if color is not None and color not in COUNTING_COLORS:
            raise ValueError(f"color must be one of {COUNTING_COLORS}")
        if area_dx is not None:
            if type(area_dx) not in (int, float) or not math.isfinite(area_dx):
                raise ValueError("area_dx must be a finite number in metres")
            if not self._AREA_DX[0] <= area_dx <= self._AREA_DX[-1]:
                raise ValueError("area_dx must be within [-0.015, 0.015] metres")

        if supply_xy is not None:
            if not isinstance(supply_xy, list) or any(
                not isinstance(row, list) or any(type(value) not in (int, float) for value in row) for row in supply_xy
            ):
                raise ValueError("supply_xy must contain ten numeric [x, y] coordinates")
            points = np.asarray(supply_xy, dtype=np.float64)
            if points.shape != (self.N_POOL, 2) or not np.isfinite(points).all():
                raise ValueError("supply_xy must contain ten finite [x, y] coordinates")
            if np.any(points < [SUPPLY_RECT[0], SUPPLY_RECT[2]]) or np.any(points > [SUPPLY_RECT[1], SUPPLY_RECT[3]]):
                raise ValueError("supply centres must be in x=[0.46,0.65], y=[-0.45,0.45] metres")
            margin = math.sqrt(2) * CUBE_HALF_M + REGION_CLEARANCE_M
            for area in (self.AREA_A, self.AREA_B):
                if area_dx is None:
                    # Only reject the intersection shared by every possible area translation.
                    rect = (area[0] + self._AREA_DX[-1], area[1] + self._AREA_DX[0], area[2], area[3])
                else:
                    rect = _shift_rect(area, float(area_dx), 0.0)
                inside = (points >= [rect[0] - margin, rect[2] - margin]) & (
                    points <= [rect[1] + margin, rect[3] + margin]
                )
                if np.any(inside.all(axis=1)):
                    raise ValueError("supply centres must avoid both areas inflated by sqrt(2)*19+5 mm")
            for i in range(self.N_POOL):
                if np.any(np.linalg.norm(points[i + 1 :] - points[i], axis=1) < SUPPLY_MIN_SEP_M - 1e-12):
                    raise ValueError("supply centre separation must be at least 65 mm")
            if np.any(np.ptp(points, axis=0) < np.array([0.06, 0.12]) - 1e-12):
                raise ValueError("supply span must be at least 60 mm in X and 120 mm in Y")
        if active_yaws is not None:
            if not isinstance(active_yaws, list) or any(type(value) not in (int, float) for value in active_yaws):
                raise ValueError("active_yaws must contain count numeric angles")
            angles = np.asarray(active_yaws, dtype=np.float64)
            valid_count = len(active_yaws) in self._N_VALUES if count is None else len(active_yaws) == count
            if not valid_count or not np.isfinite(angles).all() or np.any(np.abs(angles) > math.pi):
                raise ValueError("active_yaws must contain count finite angles within [-pi, pi] radians")

    def generate(
        self,
        seed: int,
        *,
        count: int | None = None,
        color: str | None = None,
        area_dx: float | None = None,
        supply_xy: list[list[float]] | None = None,
        active_yaws: list[float] | None = None,
    ) -> Instance:
        """Generate selected controls exactly; omitted controls retain seeded defaults.

        Supply centers use metres and active yaws use radians. Every explicit
        supply keeps the native exclusion margin, separation and scatter span.
        """
        rng = np.random.default_rng(seed)
        n = self._N_VALUES[seed % len(self._N_VALUES)] if count is None else count
        color = COUNTING_COLORS[seed % len(COUNTING_COLORS)] if color is None else color
        dx = float(_axis_rng(seed, 1).uniform(self._AREA_DX[0], self._AREA_DX[-1])) if area_dx is None else area_dx
        self.validate_options(count=n, color=color, area_dx=dx, supply_xy=supply_xy, active_yaws=active_yaws)
        dx = float(dx)
        area_a = _shift_rect(self.AREA_A, dx, 0.0)
        area_b = _shift_rect(self.AREA_B, dx, 0.0)
        active = list(range(n))
        distractor = list(range(n, self.N_POOL))
        scatter = (
            _scatter(rng, SUPPLY_RECT, self.N_POOL, min_sep=SUPPLY_MIN_SEP_M, exclusions=[area_a, area_b])
            if supply_xy is None
            else np.asarray(supply_xy, dtype=np.float64).tolist()
        )
        supply, distractor_xy = scatter[:n], scatter[n:]
        placements: dict[str, tuple[float, float, float, float]] = {}
        distractor_start: dict[str, list[float]] = {}
        for k, i in enumerate(active):
            yaw = float(rng.uniform(-math.pi, math.pi)) if active_yaws is None else float(active_yaws[k])
            placements[f"s_cube_{i}_joint"] = (supply[k][0], supply[k][1], CUBE_Z, yaw)
        for k, i in enumerate(distractor):
            j = f"s_cube_{i}_joint"
            placements[j] = (distractor_xy[k][0], distractor_xy[k][1], CUBE_Z, 0.0)
            distractor_start[j] = [distractor_xy[k][0], distractor_xy[k][1], CUBE_Z]
        colors = {c.name: (COLORS[color] if i in active else COLORS["distractor"]) for i, c in enumerate(self.cubes)}
        marker_positions = {**_region_bar_moves("s_area_a", area_a), **_region_bar_moves("s_area_b", area_b)}
        goal = self._base_goal()
        goal.update(
            {
                "target": n // 2,
                "split_placement_tol_m": 0.0,
                "n_remainder": n % 2,
                "area_a": list(area_a),
                "area_b": list(area_b),
                "active_joints": [f"s_cube_{i}_joint" for i in active],
                "distractor_joints": [f"s_cube_{i}_joint" for i in distractor],
                "distractor_start": distractor_start,
                "resolved_options": {
                    "count": n,
                    "color": color,
                    "area_dx": dx,
                    "supply_xy": [list(xy) for xy in scatter],
                    "active_yaws": [placements[f"s_cube_{i}_joint"][3] for i in active],
                },
            }
        )
        prompt = (
            "Split the colored cubes evenly between the two green group areas so both areas end up "
            "with the same number of cubes, using as many colored cubes as possible. If one colored "
            "cube is left over, leave it outside both areas. Leave the dark gray distractor cubes "
            "untouched. Place cubes flat and release them."
        )
        return self._instance(seed, prompt, goal, placements, colors, marker_positions, empty_regions=[area_a, area_b])


# ===========================================================================
# 048 — Balance Two Totals
# ===========================================================================


class BalanceLayout(Layout):
    N_POOL = 8
    AREA_A = (0.465, 0.645, 0.17, 0.44)
    AREA_B = (0.465, 0.645, -0.44, -0.17)
    # Value sets and the color legend vary per seed; no cube color matches the green outlines.
    VALUE_SETS = ((1, 2, 3), (1, 2, 4), (1, 3, 5), (2, 3, 4))
    VALUE_PALETTE = CUBE_PALETTE

    def __init__(self) -> None:
        super().__init__(
            stem="balance",
            task_name="reasoning_pnp_c_balance_two_totals",
            source_spec_id="048",
            source_spec_name="Balance Two Totals",
            kind="balance",
            evaluator_name="reasoning_pnp_c_cube_region",
        )
        homes = _home_grid(self.N_POOL, HOME_RECT)
        self.cubes = [
            sb.CubeSpec(f"v_cube_{i}", CUBE_HALF_M, CUBE_MASS, COLORS["blue"], homes[i]) for i in range(self.N_POOL)
        ]
        self.regions = [
            sb.RegionSpec("v_area_a", self.AREA_A, GROUP_RGBA),
            sb.RegionSpec("v_area_b", self.AREA_B, GROUP_RGBA),
        ]

    def _sample_values(self, rng: np.random.Generator, value_set: tuple[int, ...]) -> list[int]:
        """Sample 8 values from ``value_set``, at least two distinct, admitting an equal-sum split."""

        for _ in range(200):
            values = [int(value_set[int(rng.integers(len(value_set)))]) for _ in range(self.N_POOL)]
            total = sum(values)
            if total % 2 != 0 or len(set(values)) < 2:
                continue
            half = total // 2
            if _subset_sum_exists(values, half):
                return values
        raise RandomizationSamplingError("reasoning_pnp_c balance: no splittable inventory sampled")

    def validate_configuration(self, configuration: dict[str, Any]) -> dict[str, Any]:
        """Validate a complete explicit reset without sampling or changing choices.

        Continuous overrides include both geometric endpoints. Random sampling
        retains its original half-open uniform intervals.
        """
        keys = {"value_set", "values", "value_colors", "region_dx_m", "supply_xy", "supply_yaw"}
        if not isinstance(configuration, dict) or set(configuration) not in (keys, keys | {"textures"}):
            raise ValueError(f"configuration must contain exactly {sorted(keys)} and optional textures")
        config = deepcopy(configuration)
        textures = config.get("textures", ["flat"] * self.N_POOL)
        if (
            not isinstance(textures, (list, tuple))
            or len(textures) != self.N_POOL
            or any(name not in sb.TEXTURE_NAMES for name in textures)
        ):
            raise ValueError(f"textures must contain eight choices from {sb.TEXTURE_NAMES}")
        family = config["value_set"]
        if (
            not isinstance(family, (list, tuple))
            or any(type(value) is not int for value in family)
            or tuple(family) not in self.VALUE_SETS
        ):
            raise ValueError(f"value_set must be one of {self.VALUE_SETS}")
        values = config["values"]
        if not isinstance(values, (list, tuple)) or len(values) != self.N_POOL:
            raise ValueError("values must contain one integer for each of the eight cubes")
        if any(type(v) is not int or v not in family for v in values):
            raise ValueError("every cube value must be an integer from value_set")
        if len(set(values)) < 2 or sum(values) % 2 or not _subset_sum_exists(values, sum(values) // 2):
            raise ValueError("inventory needs at least two values, an even total, and an equal-sum partition")
        colors = config["value_colors"]
        if not isinstance(colors, (list, tuple)) or len(colors) != 3:
            raise ValueError("value_colors must contain three color names in value_set order")
        if any(c not in self.VALUE_PALETTE for c in colors) or len(set(colors)) != 3:
            raise ValueError("value_colors must be three distinct colors from the declared palette")
        dx = config["region_dx_m"]
        if (
            not isinstance(dx, (int, float))
            or isinstance(dx, bool)
            or not math.isfinite(dx)
            or not -0.015 <= dx <= 0.015
        ):
            raise ValueError("region_dx_m must be finite and within [-0.015, 0.015] metres")
        xy = np.asarray(config["supply_xy"], dtype=np.float64)
        yaw = np.asarray(config["supply_yaw"], dtype=np.float64)
        if xy.shape != (self.N_POOL, 2) or not np.isfinite(xy).all():
            raise ValueError("supply_xy must contain eight finite [x, y] pairs in metres")
        if yaw.shape != (self.N_POOL,) or not np.isfinite(yaw).all() or np.any(np.abs(yaw) > math.pi):
            raise ValueError("supply_yaw must contain eight finite angles within [-pi, pi] radians")
        x0, x1, y0, y1 = SUPPLY_RECT
        if np.any((xy[:, 0] < x0) | (xy[:, 0] > x1) | (xy[:, 1] < y0) | (xy[:, 1] > y1)):
            raise ValueError("supply positions must stay within X [0.46, 0.65], Y [-0.45, 0.45] metres")
        margin = math.sqrt(2) * CUBE_HALF_M + REGION_CLEARANCE_M
        for area in (self.AREA_A, self.AREA_B):
            x0, x1, y0, y1 = _shift_rect(area, dx, 0.0)
            inside = (
                (xy[:, 0] >= x0 - margin)
                & (xy[:, 0] <= x1 + margin)
                & (xy[:, 1] >= y0 - margin)
                & (xy[:, 1] <= y1 + margin)
            )
            if inside.any():
                raise ValueError("supply centers must avoid both target regions inflated by sqrt(2)*0.019 + 0.005 m")
        for i, point in enumerate(xy):
            if np.any(np.linalg.norm(xy[:i] - point, axis=1) < SUPPLY_MIN_SEP_M):
                raise ValueError("supply centers must be at least 0.065 m apart")
        if np.any(np.ptp(xy, axis=0) < (0.06, 0.12)):
            raise ValueError("supply centers must span at least 0.06 m in X and 0.12 m in Y")
        return dict(
            value_set=list(family),
            values=list(values),
            value_colors=list(colors),
            region_dx_m=float(dx),
            supply_xy=xy.tolist(),
            supply_yaw=yaw.tolist(),
            textures=list(textures),
        )

    def generate(self, seed: int, *, configuration: dict[str, Any] | None = None) -> Instance:
        if configuration is None:
            rng = np.random.default_rng(seed)
            value_set = self.VALUE_SETS[seed % len(self.VALUE_SETS)]
            palette = _axis_rng(seed, 3).permutation(len(self.VALUE_PALETTE))
            value_color = {v: self.VALUE_PALETTE[int(k)] for v, k in zip(value_set, palette)}
            values = self._sample_values(_axis_rng(seed, 2), value_set)
            dx = float(_axis_rng(seed, 1).uniform(-0.015, 0.015))
            area_a = _shift_rect(self.AREA_A, dx, 0.0)
            area_b = _shift_rect(self.AREA_B, dx, 0.0)
            supply = _scatter(rng, SUPPLY_RECT, self.N_POOL, min_sep=SUPPLY_MIN_SEP_M, exclusions=[area_a, area_b])
            yaws = [float(rng.uniform(-math.pi, math.pi)) for _ in range(self.N_POOL)]
            resolved = dict(
                value_set=list(value_set),
                values=values,
                value_colors=[value_color[v] for v in value_set],
                region_dx_m=dx,
                supply_xy=[list(p) for p in supply],
                supply_yaw=yaws,
                textures=_axis_rng(seed, 4).choice(sb.TEXTURE_NAMES, size=self.N_POOL).tolist(),
            )
        else:
            resolved = self.validate_configuration(configuration)
            value_set = resolved["value_set"]
            values = resolved["values"]
            value_color = dict(zip(value_set, resolved["value_colors"], strict=True))
            dx = resolved["region_dx_m"]
            supply = resolved["supply_xy"]
            yaws = resolved["supply_yaw"]
            area_a = _shift_rect(self.AREA_A, dx, 0.0)
            area_b = _shift_rect(self.AREA_B, dx, 0.0)
        placements: dict[str, tuple[float, float, float, float]] = {}
        colors: dict[str, tuple[float, float, float, float]] = {}
        value_by_joint: dict[str, int] = {}
        for i in range(self.N_POOL):
            yaw = yaws[i]
            placements[f"v_cube_{i}_joint"] = (supply[i][0], supply[i][1], CUBE_Z, yaw)
            colors[f"v_cube_{i}"] = COLORS[value_color[values[i]]]
            value_by_joint[f"v_cube_{i}_joint"] = values[i]
        goal = self._base_goal()
        goal["region_tolerance_m"] = 0.0
        goal["resolved_configuration"] = resolved
        goal["textures"] = list(resolved["textures"])
        goal.update(
            {
                "area_a": list(area_a),
                "area_b": list(area_b),
                "active_joints": list(self.object_joints),
                "values": value_by_joint,
                "value_colors": {str(v): name for v, name in value_color.items() if v in values},
                "target_half": sum(values) // 2,
            }
        )
        legend = ", ".join(f"{value_color[v]}={v}" for v in value_set if v in values)
        prompt = (
            "Divide every cube between the two green outlined areas so the two areas hold the same "
            f"total value. Colour legend: {legend}. Place each cube flat fully inside one area "
            "and release it; do not stack."
        )
        marker_positions = {**_region_bar_moves("v_area_a", area_a), **_region_bar_moves("v_area_b", area_b)}
        return self._instance(seed, prompt, goal, placements, colors, marker_positions, empty_regions=[area_a, area_b])


# ===========================================================================
# 055 — Build a Target Length
# ===========================================================================


class BarLengthLayout(Layout):
    BAR_LENGTHS_MM = (40, 60, 80, 100, 120)  # registry bar set
    # Scene variants: five whole-millimetre lengths at least 20 mm apart, so every bar reads as a
    # different size from above.
    VARIANT_BAR_SETS = (
        (40, 60, 80, 100, 120),
        (30, 50, 70, 90, 110),
        (50, 70, 90, 110, 130),
        (40, 60, 90, 110, 140),
        (30, 60, 80, 110, 130),
        (40, 70, 90, 120, 140),
        (35, 55, 75, 95, 115),
        (45, 65, 85, 105, 125),
        (35, 60, 85, 110, 135),
        (30, 55, 80, 105, 130),
    )
    # Longest chain that fits the lane from the start mark with room to spare.
    LANE_CAPACITY_MM = 300
    BAR_HALF_W = 0.015  # 30 mm width
    BAR_HALF_H = 0.0125  # 25 mm height
    LANE_START_Y = -0.15
    LANE_X = 0.555
    LANE_HALF_X = 0.055
    SUPPLY_BAR_RECT = (0.46, 0.62, -0.42, -0.14)
    SUPPLY_BAR_RECT_2 = (0.46, 0.62, 0.14, 0.42)
    START_MARK_RADIUS_M = 0.010
    # A chain end may sit up to half the start mark's radius to either side of the lane centre line.
    START_LATERAL_TOL_M = 0.005
    # Every bar gets its own color so the prompt can name it; the lane is gray, the mark green.
    BAR_PALETTE = CUBE_PALETTE

    def __init__(self, bar_lengths_mm: tuple[int, ...] = BAR_LENGTHS_MM) -> None:
        if any(type(mm) is not int or mm <= 0 for mm in bar_lengths_mm):
            raise ValueError("bar_lengths_mm must contain positive whole-millimetre lengths")
        self.bar_lengths_mm = tuple(bar_lengths_mm)
        super().__init__(
            stem="bar_length",
            task_name="reasoning_pnp_c_build_target_length",
            source_spec_id="055",
            source_spec_name="Build a Target Length",
            kind="bar_length",
            evaluator_name="reasoning_pnp_c_bar_length",
        )
        homes = _home_grid(len(self.bar_lengths_mm), (0.47, 0.60, -0.40, 0.40))
        self.bars = []
        for i, mm in enumerate(self.bar_lengths_mm):
            half_len = (mm / 1000.0) / 2.0
            self.bars.append(
                sb.BarSpec(
                    f"bar_{mm}",
                    (half_len, self.BAR_HALF_W, self.BAR_HALF_H),
                    0.03 + 0.0004 * mm,
                    COLORS["neutral"],
                    homes[i],
                    home_yaw=math.pi / 2.0,  # length along y at home (transverse grasp)
                )
            )
        self.marks = [
            sb.MarkSpec(
                "lane_start", (self.LANE_X, self.LANE_START_Y), self.START_MARK_RADIUS_M, (0.20, 0.70, 0.30, 1.0)
            ),
        ]
        self.regions = [sb.RegionSpec("bar_lane", self.LANE_RECT, (0.55, 0.55, 0.60, 1.0))]

    # Lane translation uses an independent seed axis.
    _LANE_DX = (-0.03, 0.03)
    LANE_RECT = (0.50, 0.61, -0.165, 0.165)

    @classmethod
    def variant(cls, seed: int) -> "BarLengthLayout":
        """The layout of scene variant ``seed``: one of the declared bar sets."""

        return cls(cls.VARIANT_BAR_SETS[seed % len(cls.VARIANT_BAR_SETS)])

    def for_model(self, model: Any) -> "BarLengthLayout":
        """The layout matching the bar lengths compiled into ``model``, in body order."""

        lengths = []
        for joint in range(model.njnt):
            if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            body = model.body(int(model.jnt_bodyid[joint])).name
            half = model.geom_size[model.geom(f"{body}_col").id]
            length_mm = round(2000 * float(half[0]))
            if not math.isclose(2000 * float(half[0]), length_mm, abs_tol=1e-6):
                raise ValueError(f"reasoning_pnp_c bar length: {body} is not a whole-millimetre length")
            if not np.allclose(half[1:], (self.BAR_HALF_W, self.BAR_HALF_H), atol=1e-9):
                raise ValueError(f"reasoning_pnp_c bar length: {body} has an unexpected cross-section {half[1:]}")
            lengths.append(length_mm)
        return self if tuple(lengths) == self.bar_lengths_mm else type(self)(tuple(lengths))

    def _achievable_targets(self) -> dict[int, list[tuple[int, ...]]]:
        """Map each 2-or-3-bar subset sum that fits the lane to the subsets achieving it (mm)."""

        lengths = list(self.bar_lengths_mm)
        sums: dict[int, list[tuple[int, ...]]] = {}
        for r in (2, 3):
            for combo in combinations(lengths, r):
                if sum(combo) <= self.LANE_CAPACITY_MM:
                    sums.setdefault(sum(combo), []).append(combo)
        return sums

    def generate(self, seed: int) -> Instance:
        rng = np.random.default_rng(seed)
        targets = sorted(self._achievable_targets())
        target_mm = targets[seed % len(targets)]
        lane_dx = float(_axis_rng(seed, 1).uniform(*self._LANE_DX))
        lane_x = self.LANE_X + lane_dx
        lane_rect = _shift_rect(self.LANE_RECT, lane_dx, 0.0)
        lane_polygon = footprint_corners(
            np.array([lane_x, (lane_rect[2] + lane_rect[3]) / 2]),
            (self.LANE_HALF_X, (lane_rect[3] - lane_rect[2]) / 2),
            0.0,
        )
        for _layout_try in range(MAX_LAYOUT_TRIES):
            placements: dict[str, tuple[float, float, float, float]] = {}
            footprints: list[np.ndarray] = []
            for mm in self.bar_lengths_mm:
                for _try in range(MAX_SCATTER_TRIES):
                    x = float(rng.uniform(SUPPLY_RECT[0], SUPPLY_RECT[1]))
                    y = float(rng.uniform(SUPPLY_RECT[2], SUPPLY_RECT[3]))
                    yaw = float(rng.uniform(-math.pi, math.pi))
                    footprint = footprint_corners(np.array([x, y]), (mm / 2000, self.BAR_HALF_W), yaw)
                    if _footprints_overlap(footprint, lane_polygon, clearance=0.005):
                        continue
                    if any(_footprints_overlap(footprint, previous, clearance=0.015) for previous in footprints):
                        continue
                    footprints.append(footprint)
                    placements[f"bar_{mm}_joint"] = (x, y, TABLE_TOP_Z + self.BAR_HALF_H, yaw)
                    break
                else:
                    break
            if len(placements) == len(self.bar_lengths_mm):
                if np.all(np.ptp([p[:2] for p in placements.values()], axis=0) >= (0.06, 0.12)):
                    break
        else:
            raise RandomizationSamplingError("bar length: no collision-free scattered layout")
        order = _axis_rng(seed, 3).permutation(len(self.BAR_PALETTE))
        color_names = {b.name: self.BAR_PALETTE[int(k)] for b, k in zip(self.bars, order)}
        return self._build_instance(seed, target_mm, lane_x, placements, color_names)

    def generate_explicit(self, configuration: dict[str, Any], *, seed: int = 0) -> Instance:
        """Build a complete selected configuration without sampling or substitution.

        Numeric coordinates use closed supply bounds; random sampling excludes
        the upper endpoint. Every rotated footprint must retain the native
        lane/inter-bar clearance and the complete supply pool's minimum span.
        """
        required = {"bar_lengths_mm", "target_mm", "lane_x_m", "colors", "poses"}
        if not isinstance(configuration, dict) or set(configuration) != required:
            raise ValueError(f"configuration must contain exactly {sorted(required)}")
        lengths = configuration["bar_lengths_mm"]
        if not isinstance(lengths, list) or any(type(mm) is not int for mm in lengths):
            raise ValueError("bar_lengths_mm must be a list of integer lengths")
        if tuple(lengths) not in self.VARIANT_BAR_SETS or tuple(lengths) != self.bar_lengths_mm:
            raise ValueError("bar_lengths_mm must match a declared set and the compiled scene")
        target = configuration["target_mm"]
        if type(target) is not int or target not in self._achievable_targets():
            raise ValueError("target_mm must be an achievable two-or-three-bar sum at most 300 mm")
        lane_x = configuration["lane_x_m"]
        if type(lane_x) not in (float, int) or not math.isfinite(lane_x) or not 0.525 <= lane_x <= 0.585:
            raise ValueError("lane_x_m must be a finite number in [0.525, 0.585]")
        colors = configuration["colors"]
        if (
            not isinstance(colors, list)
            or len(colors) != len(lengths)
            or any(not isinstance(color, str) or color not in self.BAR_PALETTE for color in colors)
            or len(set(colors)) != len(colors)
        ):
            raise ValueError("colors must assign five distinct declared palette colors, in bar-length order")
        poses = configuration["poses"]
        if (
            not isinstance(poses, list)
            or len(poses) != len(lengths)
            or any(
                not isinstance(pose, list)
                or len(pose) != 3
                or any(type(value) not in (float, int) or not math.isfinite(value) for value in pose)
                for pose in poses
            )
        ):
            raise ValueError("poses must contain five finite [x_m, y_m, yaw_rad] triples in bar-length order")
        lane_rect = _shift_rect(self.LANE_RECT, lane_x - self.LANE_X, 0.0)
        lane_polygon = footprint_corners(
            np.array([lane_x, (lane_rect[2] + lane_rect[3]) / 2]),
            (self.LANE_HALF_X, (lane_rect[3] - lane_rect[2]) / 2),
            0.0,
        )
        footprints = []
        placements = {}
        for mm, (x, y, yaw) in zip(lengths, poses):
            if not SUPPLY_RECT[0] <= x <= SUPPLY_RECT[1] or not SUPPLY_RECT[2] <= y <= SUPPLY_RECT[3]:
                raise ValueError(f"bar {mm}: supply center must be within X [0.46, 0.65], Y [-0.45, 0.45] m")
            if not -math.pi <= yaw <= math.pi:
                raise ValueError(f"bar {mm}: yaw must be within [-pi, pi] radians")
            footprint = footprint_corners(np.array([x, y]), (mm / 2000, self.BAR_HALF_W), yaw)
            if _footprints_overlap(footprint, lane_polygon, clearance=0.005):
                raise ValueError(f"bar {mm}: rotated supply footprint must clear the lane by 5 mm")
            if any(_footprints_overlap(footprint, other, clearance=0.015) for other in footprints):
                raise ValueError(f"bar {mm}: rotated supply footprint must clear every other bar by 15 mm")
            footprints.append(footprint)
            placements[f"bar_{mm}_joint"] = (float(x), float(y), TABLE_TOP_Z + self.BAR_HALF_H, float(yaw))
        if np.any(np.ptp(np.asarray(poses)[:, :2], axis=0) < (0.06, 0.12)):
            raise ValueError("supply centers must span at least 60 mm in X and 120 mm in Y")
        instance = self._build_instance(seed, target, float(lane_x), placements, dict(zip(self.object_names, colors)))
        instance.goal["explicit_configuration"] = deepcopy(configuration)
        return instance

    def _build_instance(self, seed, target_mm, lane_x, placements, color_names) -> Instance:
        """Assemble the native prompt, goal, and visuals from fully resolved values."""
        lane_rect = _shift_rect(self.LANE_RECT, lane_x - self.LANE_X, 0.0)
        colors = {name: COLORS[color] for name, color in color_names.items()}
        marker_positions = {
            "lane_start": (lane_x, self.LANE_START_Y),
            **_region_bar_moves("bar_lane", lane_rect),
        }
        goal = self._base_goal()
        goal.update(
            {
                "target_mm": int(target_mm),
                "bar_lengths_mm": {f"bar_{mm}_joint": mm for mm in self.bar_lengths_mm},
                "bar_half_w": self.BAR_HALF_W,
                "bar_half_h": self.BAR_HALF_H,
                "lane_start_y": self.LANE_START_Y,
                "lane_x": lane_x,
                "lane_half_x": self.LANE_HALF_X,
                "lane_rect": list(lane_rect),
                "active_joints": list(self.object_joints),
                "face_tol_m": 0.003,
                "start_lateral_tol_m": self.START_LATERAL_TOL_M,
                "gap_tol_m": 0.002,
                "yaw_tol_rad": math.radians(5.0),
                "lane_axis": "y",
            }
        )
        prompt = (
            f"Lay bars end to end along the marked lane, starting at the green start mark, to "
            f"build a line exactly {int(target_mm)} mm long. "
            "The bars are: "
            + ", ".join(f"{color_names[f'bar_{mm}']} {mm} mm" for mm in self.bar_lengths_mm)
            + ". Pick bars whose lengths sum to the target, align them with no gaps, and release. "
            "Leave unused bars aside."
        )
        return self._instance(seed, prompt, goal, placements, colors, marker_positions, empty_regions=[lane_rect])


# ===========================================================================
# 043 — Complete a Ten-Frame
# ===========================================================================


def _grid_marks(
    prefix: str,
    origin_xy: tuple[float, float],
    rows: int,
    cols: int,
    pitch: float,
    rgba: tuple[float, float, float, float],
    *,
    cell_half_xy: tuple[float, float] | None = None,
) -> tuple[list[sb.MarkSpec], list[tuple[float, float]]]:
    """Row-major marks starting at ``origin`` stepping +x by row, +y by col."""

    marks: list[sb.MarkSpec] = []
    coords: list[tuple[float, float]] = []
    ox, oy = origin_xy
    idx = 0
    for r in range(rows):
        for c in range(cols):
            x = ox + r * pitch
            y = oy + c * pitch
            marks.append(sb.MarkSpec(f"{prefix}_{idx}", (x, y), MARK_RADIUS_M, rgba, half_xy=cell_half_xy))
            coords.append((x, y))
            idx += 1
    return marks, coords


class TenFrameLayout(Layout):
    N_POOL = 12  # 10 cells + 2 spare distractors
    PITCH = 0.09
    ORIGIN = (0.495, -0.18)  # 2 rows x 5 cols
    FRAME_RECT = (0.466, 0.614, -0.215, 0.215)
    # Prefilled count, cell permutation, and whole-frame pose vary independently.
    _K_VALUES = (3, 4, 5, 6, 7)
    # The frame may slide far enough to either side that the supply sits mostly on one side.
    _FRAME_DY = (-0.12, 0.12)
    COLOR_PALETTE = TEN_FRAME_COLORS

    def __init__(self) -> None:
        super().__init__(
            stem="ten_frame",
            task_name="reasoning_pnp_c_complete_ten_frame",
            source_spec_id="043",
            source_spec_name="Complete a Ten-Frame",
            kind="ten_frame",
            evaluator_name="reasoning_pnp_c_cube_region",
        )
        homes = _home_grid(self.N_POOL, HOME_RECT)
        self.cubes = [
            sb.CubeSpec(f"tf_cube_{i}", CUBE_HALF_M, CUBE_MASS, COLORS["neutral"], homes[i]) for i in range(self.N_POOL)
        ]
        self.marks, self._cells = _grid_marks(
            "tf_cell", self.ORIGIN, 2, 5, self.PITCH, (0.25, 0.45, 0.85, 1.0), cell_half_xy=(0.029, 0.029)
        )
        self.regions = [sb.RegionSpec("tf_frame", self.FRAME_RECT, GRID_RGBA)]

    def generate(self, seed: int, *, configuration: dict[str, Any] | None = None) -> Instance:
        """Generate a seeded scene or apply a complete explicit configuration exactly.

        Configurations specify prefilled cells in cube-index order, one shared
        counting color, frame translation in metres, and every loose cube's
        ``[x, y, yaw]``. Invalid selections raise before the scene is applied.
        """
        rng = np.random.default_rng(seed)
        k = self._K_VALUES[seed % len(self._K_VALUES)]
        prefilled_cells = sorted(int(i) for i in _axis_rng(seed, 2).permutation(10)[:k])
        dy = float(_axis_rng(seed, 1).uniform(*self._FRAME_DY))
        color = _counting_color(seed, len(self._K_VALUES))
        if configuration is not None:
            if not isinstance(configuration, dict) or set(configuration) != {
                "prefilled_cells",
                "color",
                "frame_dy_m",
                "supply_poses",
            }:
                raise ValueError("configuration requires prefilled_cells, color, frame_dy_m, supply_poses")
            prefilled_cells = configuration["prefilled_cells"]
            if not isinstance(prefilled_cells, list) or len(prefilled_cells) not in self._K_VALUES:
                raise ValueError("prefilled_cells must contain 3–7 cell indices")
            if any(type(cell) is not int or cell not in range(10) for cell in prefilled_cells):
                raise ValueError("prefilled cell indices must be integers from 0 to 9")
            if len(set(prefilled_cells)) != len(prefilled_cells):
                raise ValueError("prefilled cells must be distinct")
            k = len(prefilled_cells)
            color = configuration["color"]
            if color not in self.COLOR_PALETTE:
                raise ValueError(f"color must be one of {self.COLOR_PALETTE}")
            dy = float(configuration["frame_dy_m"])
            if not math.isfinite(dy) or not self._FRAME_DY[0] <= dy <= self._FRAME_DY[1]:
                raise ValueError("frame_dy_m must be finite and within [-0.12, 0.12]")
        cells = [(x, y + dy) for x, y in self._cells]
        frame_rect = _shift_rect(self.FRAME_RECT, 0.0, dy)
        prefilled_joints = [f"tf_cube_{i}_joint" for i in range(k)]
        supply_joints = [f"tf_cube_{i}_joint" for i in range(k, self.N_POOL)]

        placements: dict[str, tuple[float, float, float, float]] = {}
        prefilled_start: dict[str, list[float]] = {}
        for jj, cell in zip(prefilled_joints, prefilled_cells):
            cx, cy = cells[cell]
            placements[jj] = (cx, cy, CUBE_Z, 0.0)
            prefilled_start[jj] = [cx, cy]

        if configuration is None:
            supply = _scatter(rng, SUPPLY_RECT, len(supply_joints), min_sep=SUPPLY_MIN_SEP_M, exclusions=[frame_rect])
            for jj, xy in zip(supply_joints, supply):
                yaw = float(rng.uniform(-math.pi, math.pi))
                placements[jj] = (xy[0], xy[1], CUBE_Z, yaw)
        else:
            poses = configuration["supply_poses"]
            if not isinstance(poses, dict) or set(poses) != set(supply_joints):
                raise ValueError(f"supply_poses must contain exactly {supply_joints}")
            margin = math.sqrt(2) * CUBE_HALF_M + REGION_CLEARANCE_M
            centers = []
            for joint in supply_joints:
                pose = np.asarray(poses[joint], dtype=float)
                if pose.shape != (3,) or not np.isfinite(pose).all():
                    raise ValueError(f"{joint} requires finite [x, y, yaw]")
                x, y, yaw = map(float, pose)
                if not (SUPPLY_RECT[0] <= x <= SUPPLY_RECT[1] and SUPPLY_RECT[2] <= y <= SUPPLY_RECT[3]):
                    raise ValueError(f"{joint} center must be within x=[0.46,0.65], y=[-0.45,0.45] metres")
                if not -math.pi <= yaw <= math.pi:
                    raise ValueError(f"{joint} yaw must be within [-pi, pi] radians")
                if (
                    frame_rect[0] - margin <= x <= frame_rect[1] + margin
                    and frame_rect[2] - margin <= y <= frame_rect[3] + margin
                ):
                    raise ValueError(f"{joint} must remain outside the frame plus its native footprint margin")
                if any(math.hypot(x - px, y - py) < SUPPLY_MIN_SEP_M for px, py in centers):
                    raise ValueError("loose cube centers must be separated by at least 65 mm")
                centers.append((x, y))
                placements[joint] = (x, y, CUBE_Z, yaw)
            if np.any(np.ptp(centers, axis=0) < (0.06, 0.12)):
                raise ValueError("loose supply must span at least 60 mm in X and 120 mm in Y")

        colors = {c.name: COLORS[color] for c in self.cubes}
        goal = self._base_goal()
        goal.update(
            {
                "resolved_configuration": {
                    "prefilled_cells": list(prefilled_cells),
                    "color": color,
                    "frame_dy_m": dy,
                    "supply_poses": {j: [placements[j][0], placements[j][1], placements[j][3]] for j in supply_joints},
                },
                "cells": [list(c) for c in cells],
                "frame_rect": list(frame_rect),
                "active_joints": list(self.object_joints),
                "spare_count": 2,
                "prefilled_joints": prefilled_joints,
                "prefilled_start": prefilled_start,
                "disturb_tol_m": 0.008,
            }
        )
        prompt = (
            "Complete the ten-frame: put one cube flat on every empty marked cell so all ten "
            "cells are filled. Do not move the cubes that are already placed. Any loose cube "
            "may fill an empty cell; leave exactly two unused cubes outside the frame. Release each cube."
        )
        marker_positions = _region_bar_moves("tf_frame", frame_rect)
        marker_positions.update({f"tf_cell_{i}": xy for i, xy in enumerate(cells)})
        return self._instance(seed, prompt, goal, placements, colors, marker_positions, empty_regions=[frame_rect])


# ===========================================================================
# 049 — Build a Multiplication Array
# ===========================================================================


class ArrayLayout(Layout):
    SUPPLY_CENTER_BOUNDS = (0.46, 0.65, -0.45, 0.45)
    N_POOL = 12
    PITCH = 0.09
    ORIGIN = (0.46, -0.135)  # 3 rows x 4 cols, upper-left origin
    BOARD_RECT = (0.431, 0.669, -0.17, 0.17)
    # Row count, column count, and whole-board pose vary independently.
    _ROWS = (2, 3)
    _COLS = (2, 3, 4)
    _BOARD_DY = (-0.06, -0.02, 0.02, 0.06)

    def __init__(self) -> None:
        super().__init__(
            stem="array",
            task_name="reasoning_pnp_c_multiplication_array",
            source_spec_id="049",
            source_spec_name="Build a Multiplication Array",
            kind="array",
            evaluator_name="reasoning_pnp_c_cube_region",
        )
        homes = _home_grid(self.N_POOL, (0.47, 0.58, -0.42, 0.42))
        self.cubes = [
            sb.CubeSpec(f"ar_cube_{i}", CUBE_HALF_M, CUBE_MASS, COLORS["neutral"], homes[i]) for i in range(self.N_POOL)
        ]
        self.marks, self._cells = _grid_marks(
            "ar_cell", self.ORIGIN, 3, 4, self.PITCH, (0.25, 0.45, 0.85, 1.0), cell_half_xy=(0.029, 0.029)
        )
        # Mark the origin cell distinctly.
        self.marks[0] = sb.MarkSpec(
            "ar_cell_0", self._cells[0], MARK_RADIUS_M + 0.004, (0.20, 0.70, 0.30, 1.0), half_xy=(0.029, 0.029)
        )
        self.regions = [sb.RegionSpec("ar_board", self.BOARD_RECT, GRID_RGBA)]

    def generate(self, seed: int, *, overrides: dict[str, Any] | None = None) -> Instance:
        from ora.sim.abc.tasks.reasoning_pnp.group_c.array_options import validate_array_options

        options = validate_array_options(overrides)
        rng = np.random.default_rng(seed)
        rows = options.get("rows", self._ROWS[seed % len(self._ROWS)])
        cols = options.get("cols", self._COLS[seed % len(self._COLS)])
        color_name = options.get("color", _counting_color(seed, len(self._ROWS) * len(self._COLS)))
        color = COLORS[color_name]
        dy = options.get("board_dy", float(_axis_rng(seed, 1).uniform(self._BOARD_DY[0], self._BOARD_DY[-1])))
        board_rect = _shift_rect(self.BOARD_RECT, 0.0, dy)
        # The origin sits in any of the four board corners; cells are listed row-major from it.
        corner = options.get("origin_corner", int(_axis_rng(seed, 2).integers(4)))
        flip_x, flip_y = bool(corner & 1), bool(corner & 2)
        cells = [
            (
                self._cells[(2 - r if flip_x else r) * 4 + (3 - c if flip_y else c)][0],
                self._cells[(2 - r if flip_x else r) * 4 + (3 - c if flip_y else c)][1] + dy,
            )
            for r in range(3)
            for c in range(4)
        ]
        # cell (r,c) index in row-major 3x4
        target_cells = [r * 4 + c for r in range(rows) for c in range(cols)]
        explicit_supply = options.get("supply")
        if explicit_supply is not None:
            from ora.sim.abc.tasks.reasoning_pnp.group_c.array_options import validate_array_supply

            validate_array_supply(explicit_supply, board_rect)
            supply = [pose[:2] for pose in explicit_supply]
        else:
            supply = _scatter(rng, SUPPLY_RECT, self.N_POOL, min_sep=SUPPLY_MIN_SEP_M, exclusions=[board_rect])
        placements: dict[str, tuple[float, float, float, float]] = {}
        for i in range(self.N_POOL):
            yaw = float(rng.uniform(-math.pi, math.pi)) if explicit_supply is None else explicit_supply[i][2]
            placements[f"ar_cube_{i}_joint"] = (supply[i][0], supply[i][1], CUBE_Z, yaw)
        colors = {c.name: color for c in self.cubes}
        marker_positions = _region_bar_moves("ar_board", board_rect)
        marker_positions.update({f"ar_cell_{i}": cells[i] for i in range(len(cells))})
        goal = self._base_goal()
        goal.update(
            {
                "resolved_options": {
                    "rows": rows,
                    "cols": cols,
                    "color": color_name,
                    "board_dy": dy,
                    "origin_corner": corner,
                    "supply": [[p[0], p[1], p[3]] for p in placements.values()],
                },
                "cells": [list(c) for c in cells],
                "n_rows_grid": 3,
                "n_cols_grid": 4,
                "rows": rows,
                "cols": cols,
                "origin_corner": corner,
                "target_cells": target_cells,
                "board_rect": list(board_rect),
                "active_joints": list(self.object_joints),
            }
        )
        prompt = (
            f"Build a rectangular array of {rows} rows by {cols} columns of cubes on the grid, with one "
            "corner on the green origin cell. Each row runs along the board's long side and holds "
            f"{cols} cubes; the {rows} rows lie side by side along its short side. Put one cube flat on "
            "each cell and release it, leave all other grid cells empty, and keep unused cubes off the board."
        )
        return self._instance(seed, prompt, goal, placements, colors, marker_positions, empty_regions=[board_rect])


# ===========================================================================
# 045 — Find the Difference in Counts
# ===========================================================================


class ColumnsLayout(Layout):
    N_POOL = 10
    PITCH = 0.08
    RED_ROW_ORIGIN = (0.49, -0.24)
    BLUE_ROW_ORIGIN = (0.62, -0.24)
    RESULT_RECT = (0.46, 0.65, 0.24, 0.44)

    def __init__(self) -> None:
        super().__init__(
            stem="columns",
            task_name="reasoning_pnp_c_difference_in_counts",
            source_spec_id="045",
            source_spec_name="Find the Difference in Counts",
            kind="columns",
            evaluator_name="reasoning_pnp_c_cube_region",
        )
        homes = _home_grid(self.N_POOL, HOME_RECT)
        self.cubes = [
            sb.CubeSpec(f"col_cube_{i}", CUBE_HALF_M, CUBE_MASS, COLORS["neutral"], homes[i])
            for i in range(self.N_POOL)
        ]
        self._red_marks, self._red = _grid_marks("col_red", self.RED_ROW_ORIGIN, 1, 5, self.PITCH, COLORS["red"])
        self._blue_marks, self._blue = _grid_marks("col_blue", self.BLUE_ROW_ORIGIN, 1, 5, self.PITCH, COLORS["blue"])
        self.marks = [*self._red_marks, *self._blue_marks]
        self.regions = [sb.RegionSpec("col_result", self.RESULT_RECT, (0.20, 0.55, 0.30, 1.0))]

    def generate(self, seed: int, *, overrides: dict[str, Any] | None = None) -> Instance:
        """Resolve exact overrides; omitted fields retain native seeded sampling."""
        overrides = {} if overrides is None else overrides
        if not isinstance(overrides, dict):
            raise ValueError("columns overrides must be an object")
        allowed = {
            "red_count",
            "blue_count",
            "rows_swapped",
            "mirrored",
            "marker_translation_m",
            "cube_positions_xy",
            "cube_yaws_rad",
        }
        if set(overrides) - allowed:
            raise ValueError(f"unknown columns options: {sorted(set(overrides) - allowed)}")
        for key in ("red_count", "blue_count"):
            if key in overrides and (type(overrides[key]) is not int or not 1 <= overrides[key] <= 5):
                raise ValueError(f"{key} must be an integer from 1 through 5")
        for key in ("rows_swapped", "mirrored"):
            if key in overrides and type(overrides[key]) is not bool:
                raise ValueError(f"{key} must be a boolean")
        if "marker_translation_m" in overrides:
            value = overrides["marker_translation_m"]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not -0.015 <= value <= 0.015
            ):
                raise ValueError("marker_translation_m must be finite and within [-0.015, 0.015] metres")
        rng = np.random.default_rng(seed)
        r = overrides.get("red_count", 1 + seed % 5)
        blue_rng = _axis_rng(seed, 2)
        if "blue_count" in overrides:
            b = overrides["blue_count"]
            if abs(r - b) > 3:
                raise ValueError("absolute red/blue count difference must be at most 3")
        else:
            b = int(blue_rng.integers(1, 6))
            while abs(r - b) > 3:
                b = int(blue_rng.integers(1, 6))
        dy = overrides.get("marker_translation_m", float(_axis_rng(seed, 1).uniform(-0.015, 0.015)))
        red_marks = [(x, y + dy) for x, y in self._red]
        blue_marks = [(x, y + dy) for x, y in self._blue]
        result_rect = _shift_rect(self.RESULT_RECT, 0.0, dy)
        # The red and blue rows trade places, and the whole layout mirrors to the other side.
        swap_rows = overrides.get("rows_swapped", bool(_axis_rng(seed, 3).integers(2)))
        mirror = overrides.get("mirrored", bool(_axis_rng(seed, 4).integers(2)))
        if swap_rows:
            red_marks, blue_marks = (
                [(bx, ry) for (_, ry), (bx, _) in zip(red_marks, blue_marks)],
                [(rx, by) for (rx, _), (_, by) in zip(red_marks, blue_marks)],
            )
        if mirror:
            red_marks = [(x, -y) for x, y in red_marks]
            blue_marks = [(x, -y) for x, y in blue_marks]
            result_rect = _mirror_rect(result_rect)
        n = r + b
        active = list(range(n))
        distractor = list(range(n, self.N_POOL))
        # first r active -> red, next b -> blue
        colors: dict[str, tuple[float, float, float, float]] = {}
        color_by_joint: dict[str, str] = {}
        for idx, i in enumerate(active):
            col = "red" if idx < r else "blue"
            colors[f"col_cube_{i}"] = COLORS[col]
            color_by_joint[f"col_cube_{i}_joint"] = col
        for i in distractor:
            colors[f"col_cube_{i}"] = COLORS["distractor"]

        exclusions = [
            result_rect,
            *[
                (x - CUBE_HALF_M, x + CUBE_HALF_M, y - CUBE_HALF_M, y + CUBE_HALF_M)
                for x, y in (*red_marks, *blue_marks)
            ],
        ]
        if "cube_positions_xy" in overrides:
            points = np.asarray(overrides["cube_positions_xy"], dtype=float)
            if points.shape != (self.N_POOL, 2) or not np.isfinite(points).all():
                raise ValueError("cube_positions_xy must contain ten finite [x, y] coordinates")
            x0, x1, y0, y1 = SUPPLY_RECT
            if np.any((points < [x0, y0]) | (points > [x1, y1])):
                raise ValueError("cube centres must have x in [0.46, 0.65] and y in [-0.45, 0.45] metres")
            for i in range(self.N_POOL):
                if np.any(np.linalg.norm(points[i + 1 :] - points[i], axis=1) < SUPPLY_MIN_SEP_M):
                    raise ValueError("cube centres must be separated by at least 65 mm")
            if np.any(np.ptp(points, axis=0) < [0.06, 0.12]):
                raise ValueError("supply must span at least 60 mm in X and 120 mm in Y")
            margin = math.sqrt(2) * CUBE_HALF_M + REGION_CLEARANCE_M
            for x, y in points:
                if any(
                    x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin for x0, x1, y0, y1 in exclusions
                ):
                    raise ValueError("cube centre intersects a native mark/result exclusion margin")
            scatter = points.tolist()
        else:
            scatter = _scatter(rng, SUPPLY_RECT, self.N_POOL, min_sep=SUPPLY_MIN_SEP_M, exclusions=exclusions)
        explicit_yaws = overrides.get("cube_yaws_rad")
        if "cube_yaws_rad" in overrides:
            explicit_yaws = np.asarray(explicit_yaws, dtype=float)
            if (
                explicit_yaws.shape != (self.N_POOL,)
                or not np.isfinite(explicit_yaws).all()
                or np.any(np.abs(explicit_yaws) > math.pi)
            ):
                raise ValueError("cube_yaws_rad must contain ten finite angles in [-pi, pi]")
            if np.any(explicit_yaws[n:] != 0):
                raise ValueError("distractor yaw is fixed at zero")
        supply, distractor_xy = scatter[:n], scatter[n:]
        placements: dict[str, tuple[float, float, float, float]] = {}
        distractor_start: dict[str, list[float]] = {}
        for k, i in enumerate(active):
            yaw = float(rng.uniform(-math.pi, math.pi) if explicit_yaws is None else explicit_yaws[i])
            placements[f"col_cube_{i}_joint"] = (supply[k][0], supply[k][1], CUBE_Z, yaw)
        for k, i in enumerate(distractor):
            j = f"col_cube_{i}_joint"
            placements[j] = (distractor_xy[k][0], distractor_xy[k][1], CUBE_Z, 0.0)
            distractor_start[j] = [distractor_xy[k][0], distractor_xy[k][1], CUBE_Z]

        goal = self._base_goal()
        goal.update(
            {
                "red_marks": [list(m) for m in red_marks],
                "blue_marks": [list(m) for m in blue_marks],
                "result_rect": list(result_rect),
                "active_joints": [f"col_cube_{i}_joint" for i in active],
                "distractor_joints": [f"col_cube_{i}_joint" for i in distractor],
                "distractor_start": distractor_start,
                "colors_by_joint": color_by_joint,
                "n_matched": min(r, b),
                "resolved_options": {
                    "red_count": r,
                    "blue_count": b,
                    "rows_swapped": swap_rows,
                    "mirrored": mirror,
                    "marker_translation_m": dy,
                    "cube_positions_xy": [list(placements[j][:2]) for j in self.object_joints],
                    "cube_yaws_rad": [placements[j][3] for j in self.object_joints],
                },
                "rows_swapped": swap_rows,
                "mirrored": mirror,
            }
        )
        prompt = (
            "Each matched column has a red mark and a blue mark. Put one red cube and one blue "
            "cube on the marks of each column you use, pairing reds with blues, and move every "
            "left-over cube of the more numerous colour into the result region. If the colours "
            "are equal, leave the result region empty. Leave the dark gray distractor cubes untouched. "
            "Release each cube; do not stack."
        )
        marker_positions = _region_bar_moves("col_result", result_rect)
        marker_positions.update({f"col_red_{i}": xy for i, xy in enumerate(red_marks)})
        marker_positions.update({f"col_blue_{i}": xy for i, xy in enumerate(blue_marks)})
        return self._instance(
            seed,
            prompt,
            goal,
            placements,
            colors,
            marker_positions,
            empty_regions=[
                result_rect,
                *[
                    (x - CUBE_HALF_M, x + CUBE_HALF_M, y - CUBE_HALF_M, y + CUBE_HALF_M)
                    for x, y in (*red_marks, *blue_marks)
                ],
            ],
        )


# ===========================================================================
# 044 — Make Pairs
# ===========================================================================


class PairsLayout(Layout):
    N_POOL = 9
    PAIR_RECTS = (
        (0.458, 0.542, -0.265, -0.115),
        (0.568, 0.652, -0.265, -0.115),
        (0.458, 0.542, -0.075, 0.075),
        (0.568, 0.652, -0.075, 0.075),
        (0.458, 0.542, 0.115, 0.265),
    )
    REMAINDER_RECT = (0.568, 0.652, 0.115, 0.265)
    # Operand count and whole-cluster pose vary independently.
    _N_VALUES = (4, 5, 6, 7, 8, 9)
    _CLUSTER_DY = (-0.06, -0.02, 0.02, 0.06)

    def __init__(self) -> None:
        super().__init__(
            stem="pairs",
            task_name="reasoning_pnp_c_make_pairs",
            source_spec_id="044",
            source_spec_name="Make Pairs",
            kind="pairs",
            evaluator_name="reasoning_pnp_c_cube_region",
        )
        homes = _home_grid(self.N_POOL, HOME_RECT)
        self.cubes = [
            sb.CubeSpec(f"pr_cube_{i}", CUBE_HALF_M, CUBE_MASS, COLORS["neutral"], homes[i]) for i in range(self.N_POOL)
        ]
        self.regions = []
        self._pair_marks: list[list[tuple[float, float]]] = []
        for pi, rect in enumerate(self.PAIR_RECTS):
            self.regions.append(sb.RegionSpec(f"pr_pair_{pi}", rect, GROUP_RGBA))
            x_lo, x_hi, y_lo, y_hi = rect
            cx = (x_lo + x_hi) / 2.0
            m0 = (cx, y_lo + 0.045)
            m1 = (cx, y_hi - 0.045)
            self._pair_marks.append([m0, m1])
            self.marks.append(sb.MarkSpec(f"pr_pair_{pi}_m0", m0, MARK_RADIUS_M, (0.55, 0.55, 0.60, 1.0)))
            self.marks.append(sb.MarkSpec(f"pr_pair_{pi}_m1", m1, MARK_RADIUS_M, (0.55, 0.55, 0.60, 1.0)))
        self.regions.append(sb.RegionSpec("pr_remainder", self.REMAINDER_RECT, REMAINDER_RGBA))

    def generate(self, seed: int) -> Instance:
        return self._generate(seed, None)

    def generate_explicit(self, seed: int, options: dict[str, Any]) -> Instance:
        """Generate exactly the selected options, rejecting invalid supply geometry."""
        from ora.sim.abc.tasks.reasoning_pnp.group_c.pairs_options import validate_pairs_options

        resolved = validate_pairs_options(options)
        return self._generate(seed, resolved)

    def _generate(self, seed: int, options: dict[str, Any] | None) -> Instance:
        rng = np.random.default_rng(seed)
        n = self._N_VALUES[seed % len(self._N_VALUES)] if options is None else options["active_count"]
        dy = (
            float(_axis_rng(seed, 1).uniform(self._CLUSTER_DY[0], self._CLUSTER_DY[-1]))
            if options is None
            else options["cluster_offset_m"]
        )
        # The orange remainder region takes any of the six equal slots; pair regions fill the rest in order.
        slots = [_shift_rect(r, 0.0, dy) for r in (*self.PAIR_RECTS, self.REMAINDER_RECT)]
        remainder_slot = int(_axis_rng(seed, 5).integers(len(slots))) if options is None else options["remainder_slot"]
        remainder_rect = slots.pop(remainder_slot)
        pair_rects = slots
        pair_marks = [[((r[0] + r[1]) / 2.0, r[2] + 0.045), ((r[0] + r[1]) / 2.0, r[3] - 0.045)] for r in pair_rects]
        color_name = _counting_color(seed, len(self._N_VALUES)) if options is None else options["color"]
        color = COLORS[color_name]
        active = list(range(n))
        distractor = list(range(n, self.N_POOL))
        scatter = (
            options["supply_xy_m"]
            if options is not None
            else _scatter(
                rng,
                SUPPLY_RECT,
                self.N_POOL,
                min_sep=SUPPLY_MIN_SEP_M,
                exclusions=list(pair_rects) + [remainder_rect],
            )
        )
        supply, distractor_xy = scatter[:n], scatter[n:]
        placements: dict[str, tuple[float, float, float, float]] = {}
        distractor_start: dict[str, list[float]] = {}
        for k, i in enumerate(active):
            yaw = float(rng.uniform(-math.pi, math.pi)) if options is None else options["yaw_rad"][i]
            placements[f"pr_cube_{i}_joint"] = (supply[k][0], supply[k][1], CUBE_Z, yaw)
        for k, i in enumerate(distractor):
            j = f"pr_cube_{i}_joint"
            placements[j] = (distractor_xy[k][0], distractor_xy[k][1], CUBE_Z, 0.0)
            distractor_start[j] = [distractor_xy[k][0], distractor_xy[k][1], CUBE_Z]
        colors = {c.name: (color if i in active else COLORS["distractor"]) for i, c in enumerate(self.cubes)}
        marker_positions: dict[str, tuple[float, float]] = {}
        for pi, rect in enumerate(pair_rects):
            marker_positions.update(_region_bar_moves(f"pr_pair_{pi}", rect))
            marker_positions[f"pr_pair_{pi}_m0"] = pair_marks[pi][0]
            marker_positions[f"pr_pair_{pi}_m1"] = pair_marks[pi][1]
        marker_positions.update(_region_bar_moves("pr_remainder", remainder_rect))
        goal = self._base_goal()
        goal.update(
            {
                "pair_marks": [[list(m) for m in pm] for pm in pair_marks],
                "pair_rects": [list(r) for r in pair_rects],
                "remainder_rect": list(remainder_rect),
                "active_joints": [f"pr_cube_{i}_joint" for i in active],
                "distractor_joints": [f"pr_cube_{i}_joint" for i in distractor],
                "distractor_start": distractor_start,
                "n_pairs": n // 2,
                "n_remainder": n % 2,
                "remainder_slot": remainder_slot,
                "resolved_options": {
                    "active_count": n,
                    "color": color_name,
                    "cluster_offset_m": dy,
                    "remainder_slot": remainder_slot,
                    "supply_xy_m": [list(xy) for xy in scatter],
                    "yaw_rad": [placements[j][3] for j in self.object_joints],
                },
            }
        )
        prompt = (
            "Form as many complete pairs as possible from the colored cubes: each green pair region "
            "you use must hold exactly two cubes, one on each of its two marks. Put the single "
            "left-over cube, if there is one, in the orange remainder region, otherwise leave it empty. "
            "Leave the dark gray distractor cubes untouched and release every cube."
        )
        return self._instance(
            seed,
            prompt,
            goal,
            placements,
            colors,
            marker_positions,
            empty_regions=[*pair_rects, remainder_rect],
        )


# ===========================================================================
# 050 — Divide with a Remainder
# ===========================================================================


_DIVIDE_REGIONS = tuple(
    (x - 0.042, x + 0.042, y - 0.0825, y + 0.0825) for y in (-0.19, 0.0, 0.19) for x in (0.50, 0.61)
)


class DivideLayout(Layout):
    SUPPLY_CENTER_BOUNDS = (0.46, 0.65, -0.45, 0.45)
    N_POOL = 12
    GROUP_RECTS = _DIVIDE_REGIONS[:5]
    REMAINDER_RECT = _DIVIDE_REGIONS[5]
    SUPPLY_RECT = (0.46, 0.65, -0.45, 0.45)
    # Group size, operand count, and region pose vary independently.
    _G_VALUES = (2, 3)
    _N_VALUES = (7, 8, 9, 10, 11)
    _GROUP_DX = (-0.03, 0.03)

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        if options is not None and not isinstance(options, dict):
            raise ValueError("divide options must be a mapping")
        self.options = deepcopy({} if options is None else options)
        super().__init__(
            stem="divide",
            task_name="reasoning_pnp_c_divide_with_remainder",
            source_spec_id="050",
            source_spec_name="Divide with a Remainder",
            kind="divide",
            evaluator_name="reasoning_pnp_c_cube_region",
        )
        homes = _home_grid(self.N_POOL, (0.47, 0.59, -0.42, 0.42))
        self.cubes = [
            sb.CubeSpec(f"dv_cube_{i}", CUBE_HALF_M, CUBE_MASS, COLORS["neutral"], homes[i]) for i in range(self.N_POOL)
        ]
        for gi, rect in enumerate(self.GROUP_RECTS):
            self.regions.append(sb.RegionSpec(f"dv_group_{gi}", rect, GROUP_RGBA))
        self.regions.append(sb.RegionSpec("dv_remainder", self.REMAINDER_RECT, REMAINDER_RGBA))

    def generate(self, seed: int, *, configuration: dict[str, Any] | None = None) -> Instance:
        rng = np.random.default_rng(seed)
        if configuration is not None:
            required = {"group_size", "active_count", "color", "region_dx", "remainder_slot", "supply_poses"}
            if not isinstance(configuration, dict) or set(configuration) != required:
                raise ValueError("explicit divide configuration must contain exactly " + ", ".join(sorted(required)))
        options = self.options if configuration is None else configuration
        unknown = set(options) - {"group_size", "active_count", "color", "region_dx", "remainder_slot", "supply_poses"}
        if unknown:
            raise ValueError(f"unknown divide options: {sorted(unknown)}")
        g = options.get("group_size", self._G_VALUES[seed % len(self._G_VALUES)])
        n = options.get("active_count", self._N_VALUES[seed % len(self._N_VALUES)])
        if type(g) is not int or g not in self._G_VALUES or type(n) is not int or n not in self._N_VALUES:
            raise ValueError("group_size must be 2 or 3; active_count must be an integer from 7 to 11")
        combos = len(self._G_VALUES) * len(self._N_VALUES)
        color_name = options.get("color", _counting_color(seed, combos))
        if color_name not in COUNTING_COLORS:
            raise ValueError(f"color must be one of {COUNTING_COLORS}")
        color = COLORS[color_name]
        dx = float(options.get("region_dx", _axis_rng(seed, 1).uniform(*self._GROUP_DX)))
        if not np.isfinite(dx) or not self._GROUP_DX[0] <= dx <= self._GROUP_DX[1]:
            raise ValueError("region_dx must be finite and between -0.03 and 0.03 metres")
        # The orange remainder region takes any of the six equal slots; group regions fill the rest in order.
        slots = [_shift_rect(r, dx, 0.0) for r in (*self.GROUP_RECTS, self.REMAINDER_RECT)]
        remainder_slot = options.get("remainder_slot", int(_axis_rng(seed, 5).integers(len(slots))))
        if type(remainder_slot) is not int or remainder_slot not in range(6):
            raise ValueError("remainder_slot must be an integer from 0 to 5")
        remainder_rect = slots.pop(remainder_slot)
        group_rects = slots
        active = list(range(n))
        distractor = list(range(n, self.N_POOL))
        if "supply_poses" in options:
            poses = np.asarray(options["supply_poses"], dtype=float)
            if poses.shape != (self.N_POOL, 3) or not np.isfinite(poses).all():
                raise ValueError("supply_poses must contain 12 finite [x, y, yaw] rows")
            xy = poses[:, :2]
            if np.any(xy < [0.46, -0.45]) or np.any(xy > [0.65, 0.45]):
                raise ValueError("supply centres must be within x=[0.46,0.65], y=[-0.45,0.45] metres")
            if np.any(abs(poses[:, 2]) > math.pi) or np.any(poses[n:, 2] != 0):
                raise ValueError("active yaw must be within [-pi,pi]; distractor yaw must be zero")
            distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
            np.fill_diagonal(distances, np.inf)
            if distances.min() < SUPPLY_MIN_SEP_M:
                raise ValueError("supply centres must be at least 65 mm apart")
            if np.any(np.ptp(xy, axis=0) < [0.06, 0.12]):
                raise ValueError("supply span must be at least 60 mm in X and 120 mm in Y")
            margin = math.sqrt(2) * CUBE_HALF_M + REGION_CLEARANCE_M
            for rect in [*group_rects, remainder_rect]:
                inside = (xy[:, 0] >= rect[0] - margin) & (xy[:, 0] <= rect[1] + margin)
                inside &= (xy[:, 1] >= rect[2] - margin) & (xy[:, 1] <= rect[3] + margin)
                if inside.any():
                    raise ValueError("supply cubes must remain outside destination regions plus footprint clearance")
            scatter = xy.tolist()
        else:
            scatter = _scatter(
                rng,
                self.SUPPLY_RECT,
                self.N_POOL,
                min_sep=SUPPLY_MIN_SEP_M,
                exclusions=[*group_rects, remainder_rect],
            )
        supply, distractor_xy = scatter[:n], scatter[n:]
        placements: dict[str, tuple[float, float, float, float]] = {}
        distractor_start: dict[str, list[float]] = {}
        for k, i in enumerate(active):
            yaw = float(poses[i, 2]) if "supply_poses" in options else float(rng.uniform(-math.pi, math.pi))
            placements[f"dv_cube_{i}_joint"] = (supply[k][0], supply[k][1], CUBE_Z, yaw)
        for k, i in enumerate(distractor):
            j = f"dv_cube_{i}_joint"
            placements[j] = (distractor_xy[k][0], distractor_xy[k][1], CUBE_Z, 0.0)
            distractor_start[j] = [distractor_xy[k][0], distractor_xy[k][1], CUBE_Z]
        colors = {c.name: (color if i in active else COLORS["distractor"]) for i, c in enumerate(self.cubes)}
        marker_positions: dict[str, tuple[float, float]] = {}
        for gi, rect in enumerate(group_rects):
            marker_positions.update(_region_bar_moves(f"dv_group_{gi}", rect))
        marker_positions.update(_region_bar_moves("dv_remainder", remainder_rect))
        goal = self._base_goal()
        goal.update(
            {
                "group_rects": [list(r) for r in group_rects],
                "remainder_rect": list(remainder_rect),
                "group_size": g,
                "active_joints": [f"dv_cube_{i}_joint" for i in active],
                "distractor_joints": [f"dv_cube_{i}_joint" for i in distractor],
                "distractor_start": distractor_start,
                "n_groups": n // g,
                "n_remainder": n % g,
                "remainder_slot": remainder_slot,
                "region_tolerance_m": 0.0,
                "resolved_options": {
                    "group_size": g,
                    "active_count": n,
                    "color": color_name,
                    "region_dx": dx,
                    "remainder_slot": remainder_slot,
                    "supply_poses": [[p[0], p[1], p[3]] for p in placements.values()],
                },
            }
        )
        prompt = (
            f"Make as many complete groups of {g} cubes as possible using the colored cubes: each "
            f"green group region you use must hold exactly {g} cubes. Put the left-over cubes (fewer "
            f"than {g}) in the orange remainder region, and leave unused green regions empty. Leave the "
            "dark gray distractor cubes untouched and release every cube."
        )
        return self._instance(
            seed,
            prompt,
            goal,
            placements,
            colors,
            marker_positions,
            empty_regions=[*group_rects, remainder_rect],
        )


# ===========================================================================
# 046 — Complete a Multicolor Order
# ===========================================================================


class OrderLayout(Layout):
    SUPPLY_CENTER_BOUNDS = (0.46, 0.65, -0.45, 0.45)
    N_POOL = 12
    DELIVERY_RECT = (0.465, 0.645, -0.215, 0.215)
    # Each order names three distinct colors; none matches the green delivery outline.
    ORDER_PALETTE = CUBE_PALETTE
    _COLOR_TRIPLES = tuple(combinations(ORDER_PALETTE, 3))
    _MAX_EXTRA = 3

    def __init__(self) -> None:
        super().__init__(
            stem="order",
            task_name="reasoning_pnp_c_multicolor_order",
            source_spec_id="046",
            source_spec_name="Complete a Multicolor Order",
            kind="order",
            evaluator_name="reasoning_pnp_c_cube_region",
        )
        homes = _home_grid(self.N_POOL, (0.47, 0.60, -0.42, 0.42))
        self.cubes = [
            sb.CubeSpec(f"or_cube_{i}", CUBE_HALF_M, CUBE_MASS, COLORS["red"], homes[i]) for i in range(self.N_POOL)
        ]
        self.regions = [sb.RegionSpec("or_delivery", self.DELIVERY_RECT, (0.20, 0.55, 0.30, 1.0))]

    def generate(self, seed: int, *, configuration: dict[str, Any] | None = None) -> Instance:
        from ora.sim.abc.tasks.reasoning_pnp.group_c.order_options import validate_options, validate_poses

        options = validate_options(configuration)
        rng = np.random.default_rng(seed)
        dy = float(options.get("delivery_offset_y", _axis_rng(seed, 1).uniform(-0.06, 0.06)))
        delivery_rect = _shift_rect(self.DELIVERY_RECT, 0.0, dy)
        order_rng = _axis_rng(seed, 2)
        prefill_rng = _axis_rng(seed, 3)
        color_sets = _axis_rng(0, 5).permutation(len(self._COLOR_TRIPLES))
        order_colors = self._COLOR_TRIPLES[int(color_sets[seed % len(color_sets)])]
        order_colors = tuple(order_colors[int(k)] for k in _axis_rng(seed, 6).permutation(3))
        order_colors = tuple(options.get("colors", order_colors))
        counts = options.get("counts", [int(order_rng.integers(1, 4)) for _ in order_colors])
        order = dict(zip(order_colors, counts, strict=True))
        # One to three loose spare cubes per color, as many as the fixed pool allows.
        extra_rng = _axis_rng(seed, 7)
        while True:
            extras = {col: int(extra_rng.integers(1, self._MAX_EXTRA + 1)) for col in order_colors}
            if "extras" in options:
                extras = dict(zip(order_colors, options["extras"], strict=True))
            if sum(order.values()) + sum(extras.values()) <= self.N_POOL:
                break
            if "extras" in options:
                raise ValueError("Ordered counts plus spares must fit the 12-cube pool")
        # Pre-filled nonempty proper subset of the order (per colour, 0..order-1, not all full).
        for _ in range(200):
            prefill = {col: int(prefill_rng.integers(0, order[col] + 1)) for col in order_colors}
            if "prefilled" in options:
                prefill = dict(zip(order_colors, options["prefilled"], strict=True))
                if any(prefill[col] > order[col] for col in order_colors):
                    raise ValueError("Prefilled count cannot exceed the corresponding ordered count")
            total_pre = sum(prefill.values())
            total_order = sum(order.values())
            if 1 <= total_pre < total_order:
                break
            if "prefilled" in options:
                raise ValueError("Prefilled cubes must form a nonempty proper subset of the order")
        else:
            raise RandomizationSamplingError("reasoning_pnp_c order: could not sample a proper prefill subset")

        # Assign pool cubes: prefilled (in delivery), supply = deficit + the sampled spares per colour.
        assign: list[tuple[str, str]] = []  # (role, color)
        for col in order_colors:
            for _ in range(prefill[col]):
                assign.append(("prefilled", col))
        for col in order_colors:
            deficit = order[col] - prefill[col]
            for _ in range(deficit + extras[col]):
                assign.append(("supply", col))
        # Remaining pool cubes are distractor distractors (neutral/distractor).
        while len(assign) < self.N_POOL:
            assign.append(("distractor", "distractor"))
        if len(assign) > self.N_POOL:
            raise RandomizationSamplingError("reasoning_pnp_c order: assignment exceeds pool size")

        _axis_rng(seed, 4).shuffle(assign)
        if "assignments" in options:
            from collections import Counter

            requested = [(item["role"], item["color"]) for item in options["assignments"]]
            if Counter(requested) != Counter(assign):
                raise ValueError(
                    "Cube assignments must match the selected per-color prefilled, supply and distractor counts"
                )
            assign = requested
        placements: dict[str, tuple[float, float, float, float]] = {}
        colors: dict[str, tuple[float, float, float, float]] = {}
        color_by_joint: dict[str, str] = {}
        prefilled_joints: list[str] = []
        prefilled_start: dict[str, list[float]] = {}
        supply_joints: list[str] = []
        distractor_joints: list[str] = []
        distractor_start: dict[str, list[float]] = {}

        # delivery marks grid for prefilled placement (generic, capacity > order)
        del_x_lo, del_x_hi, del_y_lo, del_y_hi = delivery_rect
        explicit_poses = options.get("poses", {})
        all_explicit = set(explicit_poses) == set(self.object_joints)
        pre_cells = (
            [(0.0, 0.0)] * sum(prefill.values())
            if all_explicit
            else _scatter(
                np.random.default_rng(seed + 991),
                (del_x_lo + 0.03, del_x_hi - 0.03, del_y_lo + 0.03, del_y_hi - 0.03),
                sum(prefill.values()),
                min_sep=0.060,
                min_span_xy=(0.0, 0.0),
            )
        )
        supply_count = sum(1 for role, _ in assign if role == "supply")
        distractor_count = sum(1 for role, _ in assign if role == "distractor")
        # Keep spare/reset cubes outside the coarse placement region at every yaw.
        coarse_delivery_rect = (del_x_lo - 0.030, del_x_hi + 0.030, del_y_lo - 0.030, del_y_hi + 0.030)
        scatter = (
            [(0.0, 0.0)] * (supply_count + distractor_count)
            if all_explicit
            else _scatter(
                rng,
                SUPPLY_RECT,
                supply_count + distractor_count,
                min_sep=SUPPLY_MIN_SEP_M,
                exclusions=[coarse_delivery_rect],
            )
        )
        supply_xy, distractor_xy = scatter[:supply_count], scatter[supply_count:]

        pre_i = sup_i = distractor_i = 0
        for idx, (role, col) in enumerate(assign):
            j = f"or_cube_{idx}_joint"
            colors[f"or_cube_{idx}"] = COLORS[col if col != "distractor" else "distractor"]
            if col != "distractor":
                color_by_joint[j] = col
            if role == "prefilled":
                cx, cy = pre_cells[pre_i]
                pre_i += 1
                placements[j] = (cx, cy, CUBE_Z, 0.0)
                prefilled_joints.append(j)
                prefilled_start[j] = [cx, cy]
            elif role == "supply":
                x, y = supply_xy[sup_i]
                sup_i += 1
                placements[j] = (x, y, CUBE_Z, float(rng.uniform(-math.pi, math.pi)))
                supply_joints.append(j)
            else:
                x, y = distractor_xy[distractor_i]
                distractor_i += 1
                placements[j] = (x, y, CUBE_Z, 0.0)
                distractor_joints.append(j)
                distractor_start[j] = [x, y, CUBE_Z]

        for joint, pose in explicit_poses.items():
            placements[joint] = (float(pose[0]), float(pose[1]), CUBE_Z, float(pose[2]))
        validate_poses(placements, assign, delivery_rect)
        prefilled_start = {j: list(placements[j][:2]) for j in prefilled_joints}
        distractor_start = {j: list(placements[j][:3]) for j in distractor_joints}
        resolved = {
            "delivery_offset_y": dy,
            "colors": list(order_colors),
            "counts": [order[col] for col in order_colors],
            "prefilled": [prefill[col] for col in order_colors],
            "extras": [extras[col] for col in order_colors],
            "assignments": [{"role": role, "color": col} for role, col in assign],
            "poses": {j: [pose[0], pose[1], pose[3]] for j, pose in placements.items()},
        }
        goal = self._base_goal()
        goal["resolved_configuration"] = resolved
        goal.update(
            {
                "delivery_rect": list(delivery_rect),
                "region_placement_tol_m": 0.0,
                "order": dict(order),
                "order_colors": list(order_colors),
                "extras": dict(extras),
                "colors_by_joint": color_by_joint,
                "active_joints": [*prefilled_joints, *supply_joints],
                "prefilled_joints": prefilled_joints,
                "prefilled_start": prefilled_start,
                "distractor_joints": distractor_joints,
                "distractor_start": distractor_start,
                "disturb_tol_m": 0.008,
            }
        )
        order_txt = ", ".join(f"{order[c]} {c}" for c in order_colors)
        prompt = (
            f"Complete the order so the delivery area ends with exactly {order_txt} cubes. Some "
            "are already delivered — do not move them. Add cubes of the right colours from the "
            "supply, leave extra cubes in the supply, and leave dark gray distractors untouched. "
            "Release each placed cube. Do not stack."
        )
        marker_positions = _region_bar_moves("or_delivery", delivery_rect)
        return self._instance(seed, prompt, goal, placements, colors, marker_positions, empty_regions=[delivery_rect])


# ---------------------------------------------------------------------------
# small arithmetic helper
# ---------------------------------------------------------------------------


def _subset_sum_exists(values: list[int], target: int) -> bool:
    reachable = {0}
    for v in values:
        reachable |= {r + v for r in reachable}
    return target in reachable


# ---------------------------------------------------------------------------
# Registry of all layouts (construction has no model/GPU side effects).
# ---------------------------------------------------------------------------

ALL_LAYOUTS: list[Layout] = [
    QuantityLayout(),
    TenFrameLayout(),
    PairsLayout(),
    ColumnsLayout(),
    OrderLayout(),
    SplitLayout(),
    BalanceLayout(),
    ArrayLayout(),
    DivideLayout(),
    BarLengthLayout(),
]

LAYOUT_BY_TASK: dict[str, Layout] = {layout.task_name: layout for layout in ALL_LAYOUTS}
