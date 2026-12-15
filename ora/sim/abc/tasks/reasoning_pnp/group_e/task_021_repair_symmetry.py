"""Repair the Symmetry.

Three colored pairs form a reflected 2 x 3 grid with one displaced cube. The
displaced cube is pushed either away from the axis (off the grid's side) or
along the axis (out of its row, for an end row); the reflection axis runs along
world y or world x; row colors are three distinct hues in random order. The
whole puzzle and its marked axis translate per seed. The grid remains
structured because its single erroneous cell is the visual clue. Scoring
requires exactly one moved cube, correctly reflected color pairs, on-table
support, release.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations, rests_on_surface
from ora.sim.abc.tasks.reasoning_pnp.group_e.common import (
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    ScatterRandomizer,
    SceneDef,
    apply_colors,
    from_frame,
    line_marker,
    marker_poses,
    pose,
    yaw_quat,
    z_on_table,
)

STEM = "repair_symmetry"
NAME = f"reasoning_pnp_e_{STEM}"

_CUBE_HALF = (0.0175, 0.0175, 0.0175)  # 35 mm cubes
_CUBE_MASS = 0.05

_CX, _CY = 0.564, 0.00  # registry nominal centre
_PITCH = 0.038  # cube centre distance from the axis
_ROW_PITCH = 0.065  # row spacing along the axis
_ALONG_SHIFT = 0.035  # an along-axis error pushes an end-row cube this far out of its row
_AXIS_LENGTH = 0.17  # spans the three rows; stays inside the workspace when the axis runs along x

# Fixed topology: six cubes in a 2-column (across the axis) x 3-row grid. Body c -> cell.
_ROW_OF = (0, 0, 1, 1, 2, 2)  # cube -> row index
_SIDE_OF = (-1, 1, -1, 1, -1, 1)  # cube -> side of the axis
_ROW_Y = (_ROW_PITCH, 0.0, -_ROW_PITCH)  # local row coordinate along the axis
# (cube, kind): "out" pushes the cube away from the axis, "along" pushes an end-row cube out of its row.
_ERRORS = tuple((c, "out") for c in range(6)) + tuple((c, "along") for c in range(6) if _ROW_OF[c] != 1)
# The axis runs along local +y; yaw pi/2 turns it to world x.
_AXIS_YAWS = (0.0, float(np.pi / 2))

# Cube centres stay in the tested grasp neighbourhood with footprints inside the workspace.
_CENTER_X = (0.46 + _CUBE_HALF[0], 0.65)
_CENTER_Y_SHIFT = 0.12

CUBE_JOINTS = tuple(f"s30e_{STEM}_c{k}_joint" for k in range(6))
_CUBE_BODIES = tuple(f"s30e_{STEM}_c{k}" for k in range(6))
_AXIS_BODY = "s30e_marker_sym_axis"

_PALETTE = ("red", "green", "blue", "amber", "purple", "cyan", "orange", "pink", "lime", "navy")

_MOVE_TOL = 0.003  # > 3 mm counts as a move
_SYM_TOL = 0.005  # 5 mm pair-symmetry tolerance (spec)
_SUPPORT_GAP = 0.010
_SUPPORT_PEN = 0.006
_REFERENCE_SETTLE_SECONDS = 2.0
_MAX_DRIFT_M = 0.003


def _correct_local(cube: int) -> tuple[float, float]:
    return (_SIDE_OF[cube] * _PITCH, _ROW_Y[_ROW_OF[cube]])


def _displaced_local(cube: int, kind: str) -> tuple[float, float]:
    x, y = _correct_local(cube)
    if kind == "out":
        return (2 * x, y)
    return (x, y + np.sign(y) * _ALONG_SHIFT)


def _layout(seed: int) -> tuple[tuple[str, ...], int, str, float]:
    """Row colors, displaced cube, error kind and axis yaw, each from its own part of the seed."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 21, 1]))
    rows = tuple(str(c) for c in rng.permutation(_PALETTE)[:3])
    disp, kind = _ERRORS[int(seed) % len(_ERRORS)]
    yaw = _AXIS_YAWS[(int(seed) // len(_ERRORS)) % len(_AXIS_YAWS)]
    cube_colors = tuple(rows[_ROW_OF[c]] for c in range(6))
    return cube_colors, disp, kind, yaw


def center_bounds(displaced_cube: int, error_kind: str, axis_degrees: int) -> tuple[float, float]:
    """Inclusive world-X centre bounds in metres for this error and axis."""
    if (
        type(displaced_cube) is not int
        or not isinstance(error_kind, str)
        or (displaced_cube, error_kind) not in _ERRORS
    ):
        raise ValueError("Choose cube 0–5; along-axis errors are only valid for end-row cubes 0, 1, 4, 5.")
    if type(axis_degrees) is not int or axis_degrees not in (0, 90):
        raise ValueError("Axis rotation must be 0 or 90 degrees.")
    correct = np.asarray([_correct_local(k) for k in range(6)])
    reset = correct.copy()
    reset[displaced_cube] = _displaced_local(displaced_cube, error_kind)
    world = from_frame(np.vstack([correct, reset]), np.zeros(2), np.deg2rad(axis_degrees))
    return float(_CENTER_X[0] - world[:, 0].min()), float(_CENTER_X[1] - world[:, 0].max())


@dataclass(frozen=True)
class Configuration:
    """Exact native reset choices; centre coordinates are world metres.

    Row colors follow local +axis, centre, -axis order. All three must differ.
    Centre X bounds depend on the displaced cube, error kind and axis rotation.
    """

    row_colors: tuple[str, str, str]
    displaced_cube: int
    error_kind: str
    axis_degrees: int
    center_x: float
    center_y: float

    def __post_init__(self) -> None:
        if not isinstance(self.row_colors, (tuple, list)) or len(self.row_colors) != 3:
            raise ValueError("Choose three distinct row colors.")
        if any(not isinstance(color, str) or color not in _PALETTE for color in self.row_colors):
            raise ValueError(f"Row colors must be drawn from {_PALETTE}.")
        if len(set(self.row_colors)) != 3:
            raise ValueError("Choose three distinct row colors.")
        object.__setattr__(self, "row_colors", tuple(self.row_colors))
        lo, hi = center_bounds(self.displaced_cube, self.error_kind, self.axis_degrees)
        for name, value, lower, upper in (
            ("Centre X", self.center_x, lo, hi),
            ("Centre Y", self.center_y, -_CENTER_Y_SHIFT, _CENTER_Y_SHIFT),
        ):
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite real number in metres.")
            if not lower <= value <= upper:
                raise ValueError(f"{name} must be within [{lower}, {upper}] metres for this error and axis.")


def _center(seed: int, local_points: np.ndarray, yaw: float) -> np.ndarray:
    """Puzzle centre keeping every reset and reference cube centre inside the grasp neighbourhood."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 21, 2]))
    world = from_frame(local_points, np.zeros(2), yaw)
    lo = _CENTER_X[0] - world[:, 0].min()
    hi = _CENTER_X[1] - world[:, 0].max()
    if lo > hi:
        raise ValueError(f"seed {seed}: the symmetry grid is deeper than the grasp neighbourhood")
    return np.asarray((rng.uniform(lo, hi), _CY + rng.uniform(-_CENTER_Y_SHIFT, _CENTER_Y_SHIFT)))


def _scene() -> SceneDef:
    # Dedicated per-cube materials (colour "") so the randomizer paints them per seed.
    # Scene nominal = the correct (undisplaced) grid — the randomizer repositions to
    # the per-seed reset layout at runtime.
    boxes = tuple(
        Box(
            _CUBE_BODIES[k],
            CUBE_JOINTS[k],
            _CUBE_HALF,
            "",
            _CUBE_MASS,
            (_CX + _correct_local(k)[0], _CY + _correct_local(k)[1]),
        )
        for k in range(6)
    )
    markers = line_marker("sym_axis", (_CX, _CY), along="y", length=_AXIS_LENGTH, color="slate")
    return SceneDef(STEM, f"yam_reasoning_pnp_e_{STEM}", boxes, markers)


SCENE: SceneDef = _scene()


def instance(seed: int, configuration: Configuration | None = None) -> Instance:
    if configuration is None:
        cube_colors, disp, kind, yaw = _layout(seed)
    elif isinstance(configuration, Configuration):
        cube_colors = tuple(configuration.row_colors[_ROW_OF[c]] for c in range(6))
        disp, kind = configuration.displaced_cube, configuration.error_kind
        yaw = float(np.deg2rad(configuration.axis_degrees))
    else:
        raise ValueError("configuration must be a Configuration instance or None")
    correct = np.asarray([_correct_local(k) for k in range(6)])
    reset_local = correct.copy()
    reset_local[disp] = _displaced_local(disp, kind)
    center = (
        _center(seed, np.vstack([correct, reset_local]), yaw)
        if configuration is None
        else np.asarray((configuration.center_x, configuration.center_y))
    )
    z = z_on_table(_CUBE_HALF[2])
    reset_poses = [[float(x), float(y), z] for x, y in from_frame(reset_local, center, yaw)]
    # Reference: the displaced cube moved back to its correct mirror cell; all six
    # cubes end at their symmetric positions (one cube moved from reset).
    ref = {CUBE_JOINTS[k]: pose(*xy, z) for k, xy in enumerate(from_frame(correct, center, yaw).tolist())}
    normal = from_frame(np.asarray([1.0, 0.0]), np.zeros(2), yaw)

    prompt = (
        "Three pairs of coloured cubes should be mirror-symmetric about the "
        "marked line, but one cube is in the wrong cell. Relocate exactly ONE cube so "
        "that each colour pair is symmetric across the axis. Move only a single cube, keep every "
        "cube flat on the table (no stacking), release, and let the scene settle."
    )
    goal = {
        "kind": "repair_symmetry",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "axis_point": center.tolist(),
        "axis_yaw": yaw,
        "error_kind": kind,
        "displaced_cube": disp,
        "marker_bodies": marker_poses({"sym_axis": center}),
        "marker_quats": {_AXIS_BODY: yaw_quat(yaw)},
        "structured_poses": {CUBE_JOINTS[k]: pose(*reset_poses[k]) for k in range(6)},
        "axis_normal": [float(v) for v in normal],
        "cube_colors": list(cube_colors),
        "cube_half": list(_CUBE_HALF),
        "reset_poses": reset_poses,
        "move_tol_m": _MOVE_TOL,
        "sym_tol_m": _SYM_TOL,
        "table_top_z": TABLE_TOP_Z,
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    max_drift_m = _MAX_DRIFT_M
    placement_tolerance_keys = ("sym_tol_m",)

    def object_joints(self) -> tuple[str, ...]:
        return CUBE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._axis_p = np.asarray(goal["axis_point"], dtype=np.float64)
        n = np.asarray(goal["axis_normal"], dtype=np.float64)
        self._axis_n = n / np.linalg.norm(n)
        self._colors = list(goal["cube_colors"])
        self._half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._reset = np.asarray(goal["reset_poses"], dtype=np.float64)
        self._move_tol = float(goal["move_tol_m"])
        self._sym_tol = float(goal["sym_tol_m"])
        self._table_z = float(goal["table_top_z"])
        # Colour -> the two cube indices sharing that identity.
        self._pairs: dict[str, tuple[int, int]] = {}
        for color in set(self._colors):
            idx = [k for k, c in enumerate(self._colors) if c == color]
            self._pairs[color] = (idx[0], idx[1])

    def _reflect(self, xy: np.ndarray) -> np.ndarray:
        d = xy - self._axis_p
        return xy - 2.0 * float(d @ self._axis_n) * self._axis_n

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_moved_out = np.zeros(batch, np.int64)
        for b in range(batch):
            pos = positions[b]
            disp = np.linalg.norm(pos - self._reset, axis=1)
            n_moved = int(np.sum(disp > self._move_tol))
            n_moved_out[b] = n_moved
            move_ok = n_moved == 1

            sym_ok = bool(self._placement_nonpenetrating(pos, yaws[b], self._half, quats=quats[b]).all())
            for i, j in self._pairs.values():
                if float(np.linalg.norm(self._reflect(pos[i, :2]) - pos[j, :2])) > self._sym_tol:
                    sym_ok = False
                    break

            on_table = all(
                bool(
                    rests_on_surface(
                        pos[k], self._half, self._table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN
                    )
                )
                for k in range(pos.shape[0])
            )
            goal_now[b] = bool(move_ok and sym_ok and on_table and released[b])
            shaping[b] = float(sym_ok and move_ok and on_table and released[b])
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"num_moved": n_moved_out}


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)
    SAMPLED_ATTRIBUTES = ("axis_point", "axis_yaw", "error_kind", "displaced_cube", "cube_colors", "reset_poses")
    LOOSE_JOINTS = ()

    def __init__(self, configuration: Configuration | None = None) -> None:
        if configuration is not None and not isinstance(configuration, Configuration):
            raise ValueError("configuration must be a Configuration instance or None")
        super().__init__()
        self.configuration = configuration

    def clone(self) -> Randomizer:
        return type(self)(self.configuration)

    def make_instance(self, model: Any, seed: int) -> Instance:
        return instance(seed, self.configuration)

    def prepare_reset(
        self, *, request: Any = None, randomize: bool = True, seed: int | None = None, keep_arm_state: bool = False
    ) -> None:
        """Reject unsupported requests before the environment changes model or data."""
        if request is not None:
            raise ValueError(
                "Repair Symmetry accepts exact choices through Randomizer(configuration), not reset requests"
            )

    def randomize(self, model, data, seed=None, request=None):
        self.prepare_reset(request=request, seed=seed)
        return super().randomize(model, data, seed=seed)

    def regions(self, inst):
        return ()

    def apply_scene(self, model, data, inst):
        super().apply_scene(model, data, inst)
        for body, quat in inst.goal["marker_quats"].items():
            model.body_quat[model.body(body).id] = quat
        apply_colors(model, dict(zip(_CUBE_BODIES, inst.goal["cube_colors"])))


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "021",
    "source_spec_name": "Repair the Symmetry",
    "max_chunks": 30,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "fixed_axes": (
        "Six structured cube starts and pair spacing define the single-move repair constraint, so there is no "
        "loose-supply scatter. Pair colors, displaced identity, error kind, axis direction, and whole-grid "
        "position vary."
    ),
    "success_definition": (
        "All three colour pairs symmetric across the marked axis within the profile tolerance "
        "(legacy: 5 mm; placement: 30 mm), exactly one cube moved >3 mm from its reset pose "
        "(the other five within 3 mm), no stacking, released. Moving the displaced cube's partner "
        "to mirror it also satisfies the prompt and counts."
    ),
    "reward_definition": (
        "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Physical and release conditions gate task work; no additive reset bonuses. "
        "Legacy full valid solution scores 1. The placement profile combines three independent "
        "remaining-progress tiers at 30, 15, and 5 mm with weight 0.3 each, for a maximum of 0.9. "
        "Every tier retains the 3 mm movement-preservation constraint. This single-move repair has no "
        "independent post-reset placement credit: all six cubes participate in the final invariant."
    ),
    "simplifications": (
        "Six fixed-size cubes preserve the reflected grid and one erroneous cell because that structure is "
        "the clue. Ten displacements (any cube away from the axis, or an end-row cube along it), two axis "
        "directions, and three distinct row hues in random order vary independently; the complete puzzle "
        "and reflection axis translate."
    ),
    "seed_params": (
        "Displacement (seed mod 10), axis direction ((seed div 10) mod 2), three distinct row hues in random "
        "order, and whole-puzzle translation."
    ),
}
