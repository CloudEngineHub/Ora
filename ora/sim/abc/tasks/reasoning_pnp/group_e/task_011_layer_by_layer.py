"""Assemble Layer by Layer.

Six cubes form three marked stacks whose heights follow one of ten profiles
(any order of 3/2/1 or 3/3/0, or 2/2/2). Each cube's color is drawn freely from
ten hues; the marked row of three columns translates and turns by up to 30
degrees, keeping its left-to-right order in the camera. The prompt, painted
identities, layer targets, and reference poses derive from one sampled
instance. Scoring requires the stated colors at each supported layer, release.
"""

from __future__ import annotations

from itertools import permutations
from typing import TYPE_CHECKING, Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations, rests_on, rests_on_surface
from ora.sim.abc.tasks.reasoning_pnp.group_e.common import (
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    ScatterRandomizer,
    SceneDef,
    apply_colors,
    compiled_half,
    from_frame,
    marker_poses,
    region_marker,
    yaw_quat,
)
from ora.sim.abc.tasks.reasoning_pnp.group_e.scene_builder import build_scene_xml
from ora.sim.abc.tasks.reasoning_pnp.protocol import Region

if TYPE_CHECKING:
    from ora.sim.abc.tasks.reasoning_pnp.group_e.layer_by_layer_parameters import LayerParameters


STEM = "layer_by_layer"
NAME = f"reasoning_pnp_e_{STEM}"

_CUBE_HALF = (0.0175, 0.0175, 0.0175)  # 35 mm cubes
_CUBE_MASS = 0.05
_DECAL_MARGIN = 0.004  # decal half-extent beyond the cube's

_CX, _CY = 0.55, 0.00
_PITCH = 0.08  # open grid pitch between the three columns
# Top and overhead camera image-right points along world -y, so the row's local +y is "left".
_LOCAL_SITES = ((0.0, _PITCH), (0.0, 0.0), (0.0, -_PITCH))
_SITES = tuple((_CX + x, _CY + y) for x, y in _LOCAL_SITES)
_COL_NAMES = ("left", "middle", "right")
_LAYER_NAMES = ("bottom", "middle", "top")

_PALETTE = ("red", "green", "blue", "amber", "purple", "cyan", "orange", "pink", "lime", "navy")
# Six cubes over three columns; no column is taller than three (the raised grasp envelope).
_HEIGHT_PROFILES = (
    *sorted(set(permutations((3, 2, 1)))),
    *sorted(set(permutations((3, 3, 0)))),
    (2, 2, 2),
)
_MIN_DISTINCT_COLORS = 3
_SHIFT_X = 0.010
_SHIFT_Y = 0.100
_YAW_MAX = float(np.deg2rad(30.0))

CUBE_JOINTS = tuple(f"s30e_{STEM}_c{k}_joint" for k in range(6))
_CUBE_BODIES = tuple(f"s30e_{STEM}_c{k}" for k in range(6))
_MARKER_BODIES = tuple(f"s30e_marker_col{i}" for i in range(3))
# Nominal poses; each reset scatters all six cubes across the supply envelope.
_SUPPLY_XY = (
    (0.50, -0.17),
    (0.60, -0.17),
    (0.64, -0.17),
    (0.50, -0.30),
    (0.60, -0.30),
    (0.64, -0.30),
)

_XY_TOL = 0.012  # a cube 12 mm off its 43 mm decal still visibly stands on it
_SUPPORT_GAP = 0.010
_SUPPORT_PEN = 0.006
_SUPPORT_XY_MARGIN = 0.006
_REFERENCE_SETTLE_SECONDS = 3.0
_MAX_DRIFT_M = 0.003


def _target(seed: int) -> tuple[int, int, int]:
    """Height profile of the three columns (left, middle, right)."""

    return _HEIGHT_PROFILES[int(seed) % len(_HEIGHT_PROFILES)]


def _cube_colors(seed: int) -> list[str]:
    """Six freely drawn cube colors with at least three distinct hues."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 11, 1]))
    while True:
        colors = [str(c) for c in rng.choice(_PALETTE, size=6)]
        if len(set(colors)) >= _MIN_DISTINCT_COLORS:
            return colors


def _grid_pose(seed: int) -> tuple[np.ndarray, float]:
    """Row centre and yaw, independent of the height profile and colors."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 11, 2]))
    shift = rng.uniform([-_SHIFT_X, -_SHIFT_Y], [_SHIFT_X, _SHIFT_Y])
    yaw = float(rng.uniform(-_YAW_MAX, _YAW_MAX))
    return np.asarray((_CX, _CY)) + shift, yaw


def _scene(cube_half: tuple[float, float, float] = _CUBE_HALF) -> SceneDef:
    # Dedicated per-cube materials (colour "") so the randomizer paints them per seed.
    boxes = tuple(Box(_CUBE_BODIES[k], CUBE_JOINTS[k], cube_half, "", _CUBE_MASS, _SUPPLY_XY[k]) for k in range(6))
    decal_half = (cube_half[0] + _DECAL_MARGIN, cube_half[1] + _DECAL_MARGIN)
    markers = "".join(region_marker(f"col{i}", site, decal_half, "slate") for i, site in enumerate(_SITES))
    return SceneDef(STEM, f"yam_reasoning_pnp_e_{STEM}", boxes, markers)


SCENE: SceneDef = _scene()

# Scene variants include every whole-millimetre side and the 35 mm registry size.
_CUBE_SIDE_RANGE_MM = (30, 40)
_CUBE_SIDES_MM = tuple(range(_CUBE_SIDE_RANGE_MM[0], _CUBE_SIDE_RANGE_MM[1] + 1))


def variant_cube_half(seed: int | None = None) -> tuple[float, float, float]:
    """Cube half-extents of the compiled scene; ``seed`` selects one scene variant (``None``: 35 mm)."""

    if seed is None:
        return _CUBE_HALF
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 11, 9]))
    half = float(rng.choice(_CUBE_SIDES_MM)) / 2000
    return (half, half, half)


def layer_by_layer_scene(seed: int | None = None) -> SceneDef:
    """The task scene; ``seed`` selects the compiled cube size and matching column decals."""

    return _scene(variant_cube_half(seed))


def _compiled_cube_half(model: Any) -> tuple[float, float, float]:
    """Read the cube size back from the compiled model, refusing mixed sizes or mismatched decals."""

    halves = {compiled_half(model, f"{body}_col") for body in _CUBE_BODIES}
    if len(halves) != 1:
        raise ValueError(f"layer_by_layer cubes must share one size, got {sorted(halves)}")
    (half,) = halves
    decal = (half[0] + _DECAL_MARGIN, half[1] + _DECAL_MARGIN, 0.001)
    for k in range(3):
        if not np.allclose(compiled_half(model, f"s30e_mk_col{k}"), decal):
            raise ValueError(f"column decal {k} does not match {half} cubes")
    return half


def instance(
    seed: int,
    cube_half: tuple[float, float, float] = _CUBE_HALF,
    *,
    parameters: LayerParameters | None = None,
) -> Instance:
    """Sample one layer target for cubes of half-extents ``cube_half``."""

    if parameters is None:
        heights = _target(seed)
        colors = _cube_colors(seed)
        center, yaw = _grid_pose(seed)
    else:
        if not np.allclose(cube_half, parameters.half, rtol=0, atol=1e-12):
            raise ValueError("explicit cube dimensions must match the instance")
        heights = tuple(parameters.heights)
        colors = list(parameters.colors)
        center = np.array([_CX + parameters.shift_x, _CY + parameters.shift_y])
        yaw = float(np.deg2rad(parameters.yaw_degrees))
    sites = from_frame(np.asarray(_LOCAL_SITES), center, yaw)
    cube_full_h = 2.0 * cube_half[2]
    quat = yaw_quat(yaw)
    ref: dict[str, dict[str, list[float]]] = {}
    layer_colors: list[list[str]] = [[] for _ in range(3)]
    k = 0
    for col in range(3):
        for level in range(heights[col]):
            layer_colors[col].append(colors[k])
            z = TABLE_TOP_Z + cube_full_h * (level + 0.5)
            ref[CUBE_JOINTS[k]] = {"pos": [float(sites[col][0]), float(sites[col][1]), float(z)], "quat": quat}
            k += 1

    lines = []
    layer_names = _LAYER_NAMES if max(heights) == 3 else ("bottom", "top")
    for level, lname in enumerate(layer_names):
        cells = [f"{_COL_NAMES[c]}={layer_colors[c][level]}" for c in range(3) if heights[c] > level]
        lines.append(f"  {lname} layer: {', '.join(cells)}")
    empty = [_COL_NAMES[c] for c in range(3) if heights[c] == 0]
    empty_text = "".join(f"Leave the {name} column empty. " for name in empty)
    prompt = (
        f"Build the {max(heights)}-layer target over the three marked columns (left, middle, right) "
        "using all six supply cubes. The target is given as top-down layer diagrams:\n"
        + "\n".join(lines)
        + f"\n{empty_text}Stack cubes so each layer matches the shown colours and occupancy, with each upper "
        "cube resting squarely on the one below. Release and keep the stacks standing."
    )
    goal = {
        "kind": "layer_by_layer",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "heights": list(heights),
        "sites": sites.tolist(),
        "grid_yaw": yaw,
        "marker_bodies": marker_poses({f"col{i}": p for i, p in enumerate(sites)}),
        "marker_quats": {body: quat for body in _MARKER_BODIES},
        "layer_colors": [list(lc) for lc in layer_colors],
        "cube_colors": colors,
        "cube_half": list(cube_half),
        "xy_tol_m": _XY_TOL,
        "table_top_z": TABLE_TOP_Z,
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("xy_tol_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return CUBE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._sites = np.asarray(goal["sites"], dtype=np.float64)
        self._layer_colors = [list(lc) for lc in goal["layer_colors"]]
        self._colors = list(goal["cube_colors"])
        self._half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._xy_tol = float(goal["xy_tol_m"])
        self._table_z = float(goal["table_top_z"])
        if not np.allclose(_compiled_cube_half(self.model), self._half):
            raise ValueError(f"goal cube half {goal['cube_half']} does not match the compiled cubes")

    def _column_supported(self, pos: np.ndarray, yaws: np.ndarray, order: list[int]) -> bool:
        if not bool(
            rests_on_surface(
                pos[order[0]], self._half, self._table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN
            )
        ):
            return False
        for level in range(1, len(order)):
            up, lo = order[level], order[level - 1]
            if not bool(
                rests_on(
                    pos[up],
                    self._half,
                    pos[lo],
                    self._half,
                    yaws[lo],
                    z_gap_max_m=_SUPPORT_GAP,
                    z_pen_max_m=_SUPPORT_PEN,
                    xy_margin_m=_SUPPORT_XY_MARGIN,
                )
            ):
                return False
        return True

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_correct = np.zeros(batch, np.int64)
        n_sites = len(self._layer_colors)
        for b in range(batch):
            xy = positions[b, :, :2]
            eligible = self._placement_nonpenetrating(positions[b], yaws[b], self._half, quats=quats[b])
            eligible &= ~grasped[b]
            site_cubes: list[list[int]] = [[] for _ in range(n_sites)]
            unassigned = 0
            for k in range(xy.shape[0]):
                if grasped[b, k]:
                    unassigned += 1
                    continue
                d = np.linalg.norm(self._sites - xy[k], axis=1)
                j = int(np.argmin(d))
                if d[j] <= self._xy_tol:
                    site_cubes[j].append(k)
                else:
                    unassigned += 1
            correct = 0
            credited = 0
            ok = True
            for s in range(n_sites):
                target = self._layer_colors[s]
                cubes = site_cubes[s]
                order = sorted(cubes, key=lambda k: float(positions[b, k, 2]))
                for level, member in enumerate(order[: len(target)]):
                    if (
                        not eligible[member]
                        or self._colors[member] != target[level]
                        or not self._column_supported(positions[b], yaws[b], order[: level + 1])
                    ):
                        break
                    credited += 1
                credited -= max(len(cubes) - len(target), 0)
                if len(cubes) != len(target):
                    ok = False
                    continue
                if not target:
                    # An empty target column is satisfied by holding no cube.
                    continue
                order = sorted(cubes, key=lambda k: float(positions[b, k, 2]))
                col_ok = bool(eligible[order].all()) and self._column_supported(positions[b], yaws[b], order)
                colors_ok = all(self._colors[k] == target[level] for level, k in enumerate(order))
                if col_ok and colors_ok:
                    correct += 1
                else:
                    ok = False
            n_built = sum(1 for target in self._layer_colors if target)
            n_correct[b] = correct
            all_ok = ok and unassigned == 0 and correct == n_built
            goal_now[b] = bool(all_ok and released[b])
            shaping[b] = max(credited, 0) / sum(len(target) for target in self._layer_colors)
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"layers_correct": n_correct}


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's cube size."""

        return build_scene_xml(layer_by_layer_scene(seed))

    def make_instance(self, model: Any, seed: int) -> Instance:
        """Sample the episode for the cube size read back from the compiled model."""

        return instance(seed, _compiled_cube_half(model))

    SAMPLED_ATTRIBUTES = ("heights", "sites", "grid_yaw", "layer_colors", "cube_colors")
    LOOSE_JOINTS = CUBE_JOINTS

    def regions(self, inst):
        return tuple(Region(tuple(site), (0.03, 0.03), inst.goal["grid_yaw"]) for site in inst.goal["sites"])

    def apply_scene(self, model, data, inst):
        super().apply_scene(model, data, inst)
        for body, quat in inst.goal["marker_quats"].items():
            model.body_quat[model.body(body).id] = quat
        apply_colors(model, dict(zip(_CUBE_BODIES, inst.goal["cube_colors"])))


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "011",
    "source_spec_name": "Assemble Layer by Layer",
    "max_chunks": 36,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "fixed_axes": (
        "Six cubes and the three-column pitch stay fixed to define supported layer diagrams; the height "
        "profile, cube colors, and the row's position and yaw vary."
    ),
    "success_definition": (
        "Three columns (left/middle/right) hold stacks matching the per-seed per-layer colour target "
        "(heights any order of 3/2/1 or 3/3/0, or 2/2/2); every cube within 30 mm of its column centre, "
        "each elevated cube actually supported (bottom on table, each higher cube resting on the one "
        "below), an empty column left empty, no extra/unassigned cube, released. "
        "The legacy success predicate retains its 12 mm centre tolerance."
    ),
    "reward_definition": (
        "Placement reward: 0.3 times the sum of remaining-work progress at 30, 15 and 5 mm XY. "
        "Each precision tier credits released, supported color prefixes. Holding another cube retains "
        "independent columns; holding a support removes its dependent prefix. Final success requires release. "
        "Reset scores zero; the precise complete structure scores 0.9."
    ),
    "simplifications": (
        "Six same-size cubes form up to three ordered stack columns. Ten height profiles, free per-cube "
        "colors from ten hues, and the row's translation and yaw (within 30 degrees, so left/middle/right "
        "keep their camera order) vary independently. All loose cubes scatter across the declared "
        "footprint envelope."
    ),
    "seed_params": (
        "Height profile (seed mod 10), free six-cube coloring with at least three hues, row translation "
        "(x within 10 mm, y within 100 mm) and yaw, and full-area scatter."
    ),
}
