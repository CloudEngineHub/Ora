"""Share Pieces Between Two Shapes.

Two 2m x m bars and two m x m squares tile a 2m square and a 2m x m strip
simultaneously, using exactly two pieces per region (m = 50 mm in the registry
scene). Both outlines take an independent position and yaw; coverage and
membership are scored in each outline's own frame. Bar, square and outline
colors are drawn per seed, the outline color differing from both piece colors.
Loose pieces scatter throughout the declared supply footprint envelope outside
the sampled regions. Scoring also requires flat on-table pieces and release.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import product
from typing import Any

import mujoco
import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_e.common import (
    COLORS,
    TABLE_TOP_Z,
    WORKSPACE_FOOTPRINT_BOUNDS,
    Box,
    Instance,
    ReasoningStateEvaluator,
    ScatterRandomizer,
    SceneDef,
    apply_colors,
    compiled_half,
    footprint_coverage,
    from_frame,
    fully_inside_rect,
    on_table,
    rotated_extent,
    to_frame,
    yaw_quat,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_e.scene_builder import build_scene_xml
from ora.sim.abc.tasks.reasoning_pnp.protocol import Region

STEM = "share_pieces"
NAME = f"reasoning_pnp_e_{STEM}"

# Registry module m: bars are 2m x m, squares m x m, all 25 mm thick.
_MODULE = 0.05
_HALF_Z = 0.0125
_BAR_MASS = 0.08
_SQUARE_MASS = 0.04

# Outline centres keep this clearance from the footprint envelope and between their bounding circles.
_REGION_Y_LIMIT = 0.22
_EDGE_CLEARANCE = 0.005
_REGION_CLEARANCE = 0.03
_MAX_LAYOUT_TRIES = 256

# Nominal poses; reset sampling uses the whole declared supply envelope.
_SUPPLY_XY = ((0.52, -0.25), (0.61, -0.25), (0.50, 0.25), (0.63, 0.25))

BAR_JOINTS = tuple(f"s30e_{STEM}_bar{k}_joint" for k in range(2))
SQUARE_JOINTS = tuple(f"s30e_{STEM}_sq{k}_joint" for k in range(2))
PIECE_JOINTS = BAR_JOINTS + SQUARE_JOINTS
_BAR_BODIES = tuple(f"s30e_{STEM}_bar{k}" for k in range(2))
_SQUARE_BODIES = tuple(f"s30e_{STEM}_sq{k}" for k in range(2))
_MARKER_A_BODY = f"s30e_{STEM}_mk_regA"
_MARKER_B_BODY = f"s30e_{STEM}_mk_regB"
_MARKER_MATERIALS = (f"{_MARKER_A_BODY}_mat", f"{_MARKER_B_BODY}_mat")

_HUES = tuple(color for color in COLORS if color != "slate")
MODULE_OPTIONS_MM = tuple(range(38, 57, 2))
PIECE_COLOR_OPTIONS = _HUES
OUTLINE_COLOR_OPTIONS = (*_HUES, "slate")
_MARKER_Z = TABLE_TOP_Z + 0.001

_UNCOVERED_MAX = 0.03
_EXCESS_MAX = 0.03
_OVERLAP_MAX = 0.01
_TILT_MAX_RAD = float(np.deg2rad(5.0))
_REFERENCE_SETTLE_SECONDS = 2.0
_MAX_DRIFT_M = 0.003


def configuration_options() -> dict[str, Any]:
    """Describe selectable native dimensions and their dependent constraints."""
    return {
        "module_mm": list(MODULE_OPTIONS_MM),
        "bar_color": list(PIECE_COLOR_OPTIONS),
        "square_color": list(PIECE_COLOR_OPTIONS),
        "outline_color": list(OUTLINE_COLOR_OPTIONS),
        "region_a_yaw": [-float(np.pi / 4), float(np.pi / 4)],
        "region_b_yaw": [-float(np.pi / 2), float(np.pi / 2)],
        "region_center_x": list(WORKSPACE_FOOTPRINT_BOUNDS[:2]),
        "region_center_y": [-_REGION_Y_LIMIT, _REGION_Y_LIMIT],
        "piece_x": list(ScatterRandomizer.SUPPLY_BOUNDS[:2]),
        "piece_y": list(ScatterRandomizer.SUPPLY_BOUNDS[2:]),
        "piece_yaw": [-float(np.pi), float(np.pi)],
        "piece_joints": list(PIECE_JOINTS),
        "constraints": {
            "distinct_piece_colors": True,
            "outline_differs_from_piece_colors": True,
            "outline_edge_clearance_m": _EDGE_CLEARANCE,
            "outline_bounding_circle_clearance_m": _REGION_CLEARANCE,
            "scatter_clearance_m": ScatterRandomizer.scatter_clearance_m,
            "scatter_min_span_xy_m": list(ScatterRandomizer.scatter_min_span),
            "center_bounds": "Shrink center ranges by each rotated outline's half extents.",
            "piece_bounds": "Whole collision footprints must fit; exclude outlines, other pieces and fixtures.",
            "piece_z_m": z_on_table(_HALF_Z),
            "piece_orientation": "Yaw only; unit wxyz quaternion.",
        },
    }


def _tilt_from_quats(quats: np.ndarray) -> np.ndarray:
    """Tilt of each body's +z axis from world +z (radians), wxyz quats ``(n, 4)``."""

    x, y = quats[:, 1], quats[:, 2]
    zz = 1.0 - 2.0 * (x * x + y * y)
    return np.arccos(np.clip(zz, -1.0, 1.0))


def _marker_body(name: str, half_xy: tuple[float, float], material: str) -> str:
    """A named static body carrying a thin opaque floor decal (reposed and recolored per seed)."""

    return (
        f'    <body name="{name}" pos="0.60 0.00 {_MARKER_Z:.4f}">\n'
        f'      <geom name="{name}_g" type="box" size="{half_xy[0]:.4f} {half_xy[1]:.4f} 0.001" '
        f'contype="0" conaffinity="0" material="{material}"/>\n'
        f"    </body>\n"
    )


def _piece_halves(module: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Bar and square half-extents for module ``module``."""

    return (module, module / 2, _HALF_Z), (module / 2, module / 2, _HALF_Z)


def _scene(module: float = _MODULE) -> SceneDef:
    bar_half, square_half = _piece_halves(module)
    # Every piece owns its material (color "") so each reset paints it.
    boxes = [
        Box(_BAR_BODIES[0], BAR_JOINTS[0], bar_half, "", _BAR_MASS, _SUPPLY_XY[0]),
        Box(_BAR_BODIES[1], BAR_JOINTS[1], bar_half, "", _BAR_MASS, _SUPPLY_XY[1]),
        Box(_SQUARE_BODIES[0], SQUARE_JOINTS[0], square_half, "", _SQUARE_MASS, _SUPPLY_XY[2]),
        Box(_SQUARE_BODIES[1], SQUARE_JOINTS[1], square_half, "", _SQUARE_MASS, _SUPPLY_XY[3]),
    ]
    # Outline A is the 2m square, outline B the 2m x m strip in its own frame; both turn via body_quat.
    markers = _marker_body(_MARKER_A_BODY, (module, module), _MARKER_MATERIALS[0])
    markers += _marker_body(_MARKER_B_BODY, (module, module / 2), _MARKER_MATERIALS[1])
    return SceneDef(STEM, f"yam_reasoning_pnp_e_{STEM}", tuple(boxes), markers, materials=_MARKER_MATERIALS)


SCENE: SceneDef = _scene()

# Scene variants draw the module in whole even millimetres, so every half-extent is whole millimetres.
_MODULE_RANGE_MM = (38, 56)


def variant_module(seed: int | None = None) -> float:
    """Module m of the compiled scene; ``seed`` selects one scene variant (``None``: registry 50 mm)."""

    if seed is None:
        return _MODULE
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 14, 9]))
    return int(rng.integers(_MODULE_RANGE_MM[0] // 2, _MODULE_RANGE_MM[1] // 2 + 1)) * 2 / 1000


def share_pieces_scene(seed: int | None = None) -> SceneDef:
    """The task scene; ``seed`` selects the compiled module of the bars and squares and both outlines."""

    return _scene(variant_module(seed))


def _colors(seed: int) -> tuple[str, str, str]:
    """Bar, square and outline colors; the outline never shares a piece color."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 14, 1]))
    bar, square, *rest = (str(h) for h in rng.permutation(_HUES))
    return bar, square, str(rng.choice([*rest, "slate"]))


def _region_layout(seed: int, module: float) -> tuple[list[float], float, list[float], float]:
    """Centres and yaws of the square and strip outlines, separated and inside the workspace."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 14, 2]))
    halves = ((module, module), (module, module / 2))
    radii = [float(np.hypot(*h)) for h in halves]
    x0, x1, _, _ = WORKSPACE_FOOTPRINT_BOUNDS
    for _ in range(_MAX_LAYOUT_TRIES):
        # The square repeats every quarter turn and the strip every half turn.
        yaws = (float(rng.uniform(-np.pi / 4, np.pi / 4)), float(rng.uniform(-np.pi / 2, np.pi / 2)))
        centers = []
        for half, yaw in zip(halves, yaws, strict=True):
            ex, ey = rotated_extent(half, yaw)
            lo = (x0 + ex + _EDGE_CLEARANCE, -_REGION_Y_LIMIT + ey)
            hi = (x1 - ex - _EDGE_CLEARANCE, _REGION_Y_LIMIT - ey)
            centers.append(rng.uniform(lo, hi))
        if np.linalg.norm(centers[0] - centers[1]) >= sum(radii) + _REGION_CLEARANCE:
            return centers[0].tolist(), yaws[0], centers[1].tolist(), yaws[1]
    raise RuntimeError(f"seed {seed}: could not place two separated outlines for module {module}")


def instance(seed: int, module: float = _MODULE, *, options: dict[str, Any] | None = None) -> Instance:
    """Sample one two-outline puzzle for pieces of module ``module``."""

    bar_half, square_half = _piece_halves(module)
    if module not in tuple(mm / 1000 for mm in MODULE_OPTIONS_MM):
        raise ValueError(f"module must be one of {MODULE_OPTIONS_MM} millimetres")
    if options is None:
        bar_color, square_color, outline_color = _colors(seed)
        ca, yaw_a, cb, yaw_b = _region_layout(seed, module)
    else:
        expected = {
            "region_a_center",
            "region_a_yaw",
            "region_b_center",
            "region_b_yaw",
            "bar_color",
            "square_color",
            "outline_color",
        }
        if set(options) != expected:
            raise ValueError(f"options must contain exactly {sorted(expected)}")
        ca, cb = options["region_a_center"], options["region_b_center"]
        yaw_a, yaw_b = options["region_a_yaw"], options["region_b_yaw"]
        bar_color, square_color, outline_color = (options[k] for k in ("bar_color", "square_color", "outline_color"))
        if bar_color not in _HUES or square_color not in _HUES or bar_color == square_color:
            raise ValueError("bar and square colors must be distinct members of the piece-color palette")
        if outline_color not in (*_HUES, "slate") or outline_color in (bar_color, square_color):
            raise ValueError("outline color must differ from both piece colors")
        for center, yaw, half, limit in (
            (ca, yaw_a, (module, module), np.pi / 4),
            (cb, yaw_b, (module, module / 2), np.pi / 2),
        ):
            center = np.asarray(center, dtype=float)
            if (
                center.shape != (2,)
                or not np.isfinite(center).all()
                or isinstance(yaw, (bool, str))
                or not np.isscalar(yaw)
                or not np.isfinite(yaw)
            ):
                raise ValueError("outline poses must be finite XY pairs and angles")
            if not -limit <= yaw <= limit:
                raise ValueError("outline yaw exceeds its symmetry-reduced range")
            ex, ey = rotated_extent(half, yaw)
            lo = np.array([WORKSPACE_FOOTPRINT_BOUNDS[0] + ex + _EDGE_CLEARANCE, -_REGION_Y_LIMIT + ey])
            hi = np.array([WORKSPACE_FOOTPRINT_BOUNDS[1] - ex - _EDGE_CLEARANCE, _REGION_Y_LIMIT - ey])
            if np.any(center < lo) or np.any(center > hi):
                raise ValueError(f"outline center must lie within {lo.tolist()} to {hi.tolist()} for this size/yaw")
        separation = module * (np.sqrt(2) + np.sqrt(1.25)) + _REGION_CLEARANCE
        if np.linalg.norm(np.asarray(ca) - cb) < separation:
            raise ValueError(f"outline centers require at least {separation:g} m separation")
    ca, cb = list(ca), list(cb)
    square_wh = (2 * module, 2 * module)
    strip_wh = (2 * module, module)

    # Witness tiling: two bars side by side fill the square; two squares fill the strip.
    z = z_on_table(_HALF_Z)
    bar_xy = from_frame(np.asarray([(0.0, -module / 2), (0.0, module / 2)]), ca, yaw_a)
    sq_xy = from_frame(np.asarray([(-module / 2, 0.0), (module / 2, 0.0)]), cb, yaw_b)
    ref = {
        BAR_JOINTS[0]: {"pos": [*bar_xy[0].tolist(), z], "quat": yaw_quat(yaw_a)},
        BAR_JOINTS[1]: {"pos": [*bar_xy[1].tolist(), z], "quat": yaw_quat(yaw_a)},
        SQUARE_JOINTS[0]: {"pos": [*sq_xy[0].tolist(), z], "quat": yaw_quat(yaw_b)},
        SQUARE_JOINTS[1]: {"pos": [*sq_xy[1].tolist(), z], "quat": yaw_quat(yaw_b)},
    }
    side_mm, short_mm = round(2000 * module), round(1000 * module)
    prompt = (
        f"Two {outline_color} outlines are drawn on the table: a {side_mm} mm square and a {side_mm} x "
        f"{short_mm} mm rectangle. Using the two {bar_color} bars and the two {square_color} squares, cover "
        "both outlines at the same time — exactly two pieces fill each outline. Use every piece, keep each "
        "flat and inside one outline, and let go so they rest on the table."
    )
    scene_colors = dict.fromkeys(_BAR_BODIES, bar_color) | dict.fromkeys(_SQUARE_BODIES, square_color)
    goal = {
        "kind": "share_pieces",
        "module_mm": 1000 * module,
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "region_a_center": ca,
        "region_a_yaw": yaw_a,
        "region_a_wh": list(square_wh),
        "region_b_center": cb,
        "region_b_yaw": yaw_b,
        "region_b_wh": list(strip_wh),
        "piece_colors": {"bar": bar_color, "square": square_color},
        "outline_color": outline_color,
        "scene_colors": scene_colors,
        "marker_colors": dict.fromkeys(_MARKER_MATERIALS, outline_color),
        "marker_bodies": {
            _MARKER_A_BODY: [*ca, _MARKER_Z],
            _MARKER_B_BODY: [*cb, _MARKER_Z],
        },
        "marker_quats": {_MARKER_A_BODY: yaw_quat(yaw_a), _MARKER_B_BODY: yaw_quat(yaw_b)},
        "halves": [list(bar_half), list(bar_half), list(square_half), list(square_half)],
        "piece_half_z": _HALF_Z,
        "placement_tolerance_m": 0.030,
        "pieces_per_region": 2,
        "uncovered_frac_max": _UNCOVERED_MAX,
        "excess_frac_max": _EXCESS_MAX,
        "overlap_frac_max": _OVERLAP_MAX,
        "tilt_max_rad": _TILT_MAX_RAD,
        "table_top_z": TABLE_TOP_Z,
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("placement_tolerance_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return PIECE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._placement_tol = float(goal["placement_tolerance_m"])
        self._ca = np.asarray(goal["region_a_center"], dtype=np.float64)
        self._ya = float(goal["region_a_yaw"])
        self._ha = np.asarray(goal["region_a_wh"], dtype=np.float64) / 2.0
        self._cb = np.asarray(goal["region_b_center"], dtype=np.float64)
        self._yb = float(goal["region_b_yaw"])
        self._hb = np.asarray(goal["region_b_wh"], dtype=np.float64) / 2.0
        self._halves = [np.asarray(h, dtype=np.float64) for h in goal["halves"]]
        self._half_z = float(goal["piece_half_z"])
        self._per_region = int(goal["pieces_per_region"])
        self._unc_max = float(goal["uncovered_frac_max"])
        self._exc_max = float(goal["excess_frac_max"])
        self._ovl_max = float(goal["overlap_frac_max"])
        self._tilt_max = float(goal["tilt_max_rad"])
        self._table_z = float(goal["table_top_z"])
        module = _compiled_module(self.model)
        if not np.allclose(goal["halves"][-1][:2], (module / 2, module / 2)):
            raise ValueError(f"goal pieces {goal['halves']} do not match the compiled module {module}")
        self._wa = (float(goal["region_a_wh"][0]), float(goal["region_a_wh"][1]))
        self._wb = (float(goal["region_b_wh"][0]), float(goal["region_b_wh"][1]))

    def _region_cover_ok(self, pos, yaws, members, center, rect_wh, rect_yaw) -> tuple[bool, float, float, float]:
        halves = [self._halves[k] for k in members]
        unc, exc, ovl = footprint_coverage(pos[members], yaws[members], halves, center, rect_wh, rect_yaw=rect_yaw)
        ok = unc <= self._unc_max and exc <= self._exc_max and ovl <= self._ovl_max
        return ok, unc, exc, ovl

    def _score_tier(self, positions, quats, yaws, grasped):
        # All exact tilings: bars split the square along either axis; interchangeable
        # pieces can occupy either slot. Preserve coverage/orientation at each slot.
        batch = len(positions)
        success = np.zeros(batch, bool)
        progress = np.zeros(batch)
        matched = np.zeros(batch, int)
        best_error = np.full(batch, np.inf)
        uncovered = np.ones((batch, 2))
        module = self._wa[0] / 2
        for b in range(batch):
            flat_table = (_tilt_from_quats(quats[b]) <= self._tilt_max) & on_table(
                positions[b, :, 2], self._half_z, self._table_z
            )
            valid = self._placement_nonpenetrating(positions[b], yaws[b], np.asarray(self._halves), quats=quats[b])
            valid &= flat_table & ~grasped[b]
            for axis, reverse_a, reverse_b in product((0, 1), repeat=3):
                offsets = np.array([[-module / 2, 0], [module / 2, 0]])
                bar_offsets = offsets if axis else offsets[:, ::-1]
                ta = from_frame(bar_offsets, self._ca, self._ya)
                tb = from_frame(offsets, self._cb, self._yb)
                targets = np.concatenate((ta[::-1] if reverse_a else ta, tb[::-1] if reverse_b else tb))
                distances = np.linalg.norm(positions[b, :, :2] - targets, axis=1)
                eligible = (distances <= self._placement_tol + 1e-12) & valid
                aligned = positions[b].copy()
                aligned[:, :2] = targets
                a = [k for k in (0, 1) if eligible[k]]
                c = [k for k in (2, 3) if eligible[k]]
                oka, ua, ea, oa = self._region_cover_ok(aligned, yaws[b], a, self._ca, self._wa, self._ya)
                okb, ub, eb, ob = self._region_cover_ok(aligned, yaws[b], c, self._cb, self._wb, self._yb)
                ok = bool(eligible.all() and oka and okb)
                score = (max(1 - ua - ea - oa, 0) + max(1 - ub - eb - ob, 0)) / 2
                if ok:
                    score = 1.0
                success[b] |= ok
                if score > progress[b]:
                    progress[b] = score
                    matched[b] = int(eligible.sum())
                    uncovered[b] = (ua, ub)
                best_error[b] = min(best_error[b], float(distances.max()))
        return (
            success,
            progress,
            {
                "matched_pieces": matched,
                "best_tiling_max_error_m": best_error,
                "aligned_uncovered_a": uncovered[:, 0],
                "aligned_uncovered_b": uncovered[:, 1],
            },
        )

    def _score(self, positions, quats, yaws, released):
        grasped = np.broadcast_to(~released[:, None], positions.shape[:2])
        return self._score_with_grasps(positions, quats, yaws, grasped)

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        if self._placement_is_tier:
            return self._score_tier(positions, quats, yaws, grasped)
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        unc_a = np.zeros(batch, np.float32)
        unc_b = np.zeros(batch, np.float32)
        for b in range(batch):
            xy = positions[b, :, :2]
            flat = _tilt_from_quats(quats[b]) <= self._tilt_max
            table = on_table(positions[b, :, 2], self._half_z, self._table_z)
            eligible = self._physical_nonpenetrating(positions[b], quats[b])
            eligible &= flat & table & ~grasped[b]
            in_a = fully_inside_rect(to_frame(xy, self._ca, self._ya), 0.0, np.zeros(2), self._ha)
            in_b = fully_inside_rect(to_frame(xy, self._cb, self._yb), 0.0, np.zeros(2), self._hb)
            members_a = [k for k in range(xy.shape[0]) if in_a[k] and not in_b[k]]
            members_b = [k for k in range(xy.shape[0]) if in_b[k] and not in_a[k]]
            counts_ok = (
                len(members_a) == self._per_region
                and len(members_b) == self._per_region
                and (len(members_a) + len(members_b)) == xy.shape[0]
            )
            cover_a_ok, unc_a[b], exc_a, ovl_a = self._region_cover_ok(
                positions[b], yaws[b], [k for k in members_a if eligible[k]], self._ca, self._wa, self._ya
            )
            cover_b_ok, unc_b[b], exc_b, ovl_b = self._region_cover_ok(
                positions[b], yaws[b], [k for k in members_b if eligible[k]], self._cb, self._wb, self._yb
            )
            all_flat = bool(np.all(flat))
            all_table = bool(np.all(table))
            ok = counts_ok and cover_a_ok and cover_b_ok and all_flat and all_table and bool(eligible.all())
            goal_now[b] = bool(ok and released[b])
            shaping[b] = (max(1 - unc_a[b] - exc_a - ovl_a, 0) + max(1 - unc_b[b] - exc_b - ovl_b, 0)) / 2
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"uncovered_a": unc_a, "uncovered_b": unc_b}


def _apply_marker_appearance(model: mujoco.MjModel, goal: dict[str, Any]) -> None:
    for body, quat in goal["marker_quats"].items():
        model.body_quat[model.body(body).id] = quat
    for material, color in goal["marker_colors"].items():
        model.mat_rgba[model.material(material).id] = COLORS[color]


def _compiled_module(model: mujoco.MjModel) -> float:
    """Read the module back from the compiled pieces and outlines, refusing an inconsistent scene."""

    module = 2 * compiled_half(model, f"{_SQUARE_BODIES[0]}_col")[0]
    bar_half, square_half = _piece_halves(module)
    expected = {
        **{f"{body}_col": bar_half for body in _BAR_BODIES},
        **{f"{body}_col": square_half for body in _SQUARE_BODIES},
        f"{_MARKER_A_BODY}_g": (module, module, 0.001),
        f"{_MARKER_B_BODY}_g": (module, module / 2, 0.001),
    }
    for geom, half in expected.items():
        if not np.allclose(compiled_half(model, geom), half):
            raise ValueError(f"{geom} is {compiled_half(model, geom)}, expected {half} for module {module}")
    return module


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    def __init__(self, *, options: dict[str, Any] | None = None, piece_poses: dict[str, Any] | None = None):
        super().__init__()
        self.options = deepcopy(options)
        self.piece_poses = deepcopy(piece_poses)

    def clone(self):
        return type(self)(options=self.options, piece_poses=self.piece_poses)

    @staticmethod
    def scene_xml(seed: int, *, module_mm: int | None = None) -> str:
        """Build a complete scene with the seed's module."""

        if module_mm is None:
            return build_scene_xml(share_pieces_scene(seed))
        if module_mm not in MODULE_OPTIONS_MM:
            raise ValueError(f"module_mm must be one of {MODULE_OPTIONS_MM}")
        return build_scene_xml(_scene(module_mm / 1000))

    def make_instance(self, model: mujoco.MjModel, seed: int) -> Instance:
        """Sample the episode for the module read back from the compiled model."""

        return instance(seed, _compiled_module(model), options=self.options)

    def randomize(self, model, data, seed=None, request=None):
        if request is not None:
            raise ValueError(
                "Share Pieces does not accept randomization requests; "
                "configure options and piece_poses on Randomizer instead"
            )
        if self.piece_poses is None:
            return super().randomize(model, data, seed=seed, request=request)
        from abc_sim.randomization.core import RandomizationState

        from ora.sim.abc.tasks.reasoning_pnp.protocol import (
            _collision_geoms,
            _footprints_collide,
            _geom_footprint,
            object_footprints,
            polygons_overlap,
        )

        inst = self.make_instance(model, int(seed) if seed is not None else 0)
        self._validate_object_poses(model, self.piece_poses, "piece_poses")
        original = data.qpos.copy()
        original_velocity = data.qvel.copy()
        original_pos, original_quat, original_rgba = (
            model.body_pos.copy(),
            model.body_quat.copy(),
            model.mat_rgba.copy(),
        )
        try:
            data.qvel[:] = 0
            self.apply_scene(model, data, inst)
            for joint, value in self.piece_poses.items():
                if not np.isclose(value["pos"][2], z_on_table(_HALF_Z), atol=1e-10, rtol=0):
                    raise ValueError("loose pieces must start at the native table height")
                if np.linalg.norm(np.asarray(value["quat"])[1:3]) > 1e-10:
                    raise ValueError("loose pieces may vary yaw only")
                adr = int(model.joint(joint).qposadr[0])
                data.qpos[adr : adr + 7] = [*value["pos"], *value["quat"]]
            mujoco.mj_forward(model, data)
            footprints = object_footprints(model, data, PIECE_JOINTS)
            roots = {int(model.body_rootid[model.joint(j).bodyid[0]]) for j in PIECE_JOINTS}
            obstacles = [
                _geom_footprint(model, data, int(g))
                for g in _collision_geoms(model)
                if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
            ]
            placed = []
            x0, x1, y0, y1 = self.supply_bounds(inst)
            for joint, fps in footprints.items():
                for fp in fps:
                    xy = fp.vertices
                    if not np.all((xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)):
                        raise ValueError(f"{joint}: full footprint must be inside supply bounds")
                    if any(
                        polygons_overlap(xy, r.vertices(), clearance_m=self.scatter_clearance_m)
                        for r in self.regions(inst)
                    ):
                        raise ValueError(f"{joint}: footprint needs 5 mm clearance from both outlines")
                    if any(_footprints_collide(fp, other, self.scatter_clearance_m) for other in (*obstacles, *placed)):
                        raise ValueError(f"{joint}: footprint needs 5 mm clearance from pieces and fixtures")
                placed.extend(fps)
            xy = np.array([self.piece_poses[j]["pos"][:2] for j in PIECE_JOINTS])
            if np.any(np.ptp(xy, axis=0) < self.scatter_min_span):
                raise ValueError("loose centers must span at least 100 mm along both X and Y")
            states = deepcopy(self.piece_poses)
            self.finalize_instance(inst, states)
            self._ensure_certified(model, inst)
            metadata = inst.to_metadata()
            metadata["sampling"] = {
                "mode": "explicit",
                "joints": list(PIECE_JOINTS),
                "bounds": list(self.supply_bounds(inst)),
                "clearance_m": self.scatter_clearance_m,
                "min_span_xy": list(self.scatter_min_span),
                "empty_regions": [
                    {"center_xy": list(r.center_xy), "half_xy": list(r.half_xy), "yaw": r.yaw}
                    for r in self.regions(inst)
                ],
            }
            return self.finalize_state(
                model,
                RandomizationState(seed=int(seed) if seed is not None else 0, object_states=states, metadata=metadata),
            )
        except Exception:
            data.qpos[:] = original
            data.qvel[:] = original_velocity
            model.body_pos[:], model.body_quat[:], model.mat_rgba[:] = original_pos, original_quat, original_rgba
            mujoco.mj_forward(model, data)
            raise

    SAMPLED_ATTRIBUTES = (
        "module_mm",
        "region_a_center",
        "region_a_yaw",
        "region_a_wh",
        "region_b_center",
        "region_b_yaw",
        "region_b_wh",
        "piece_colors",
        "outline_color",
    )
    LOOSE_JOINTS = PIECE_JOINTS

    def regions(self, inst):
        g = inst.goal
        return (
            Region(tuple(g["region_a_center"]), tuple(np.asarray(g["region_a_wh"]) / 2), g["region_a_yaw"]),
            Region(tuple(g["region_b_center"]), tuple(np.asarray(g["region_b_wh"]) / 2), g["region_b_yaw"]),
        )

    def apply_scene(self, model, data, inst):
        _apply_marker_appearance(model, inst.goal)
        apply_colors(model, inst.goal["scene_colors"])
        super().apply_scene(model, data, inst)


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "014",
    "source_spec_name": "Share Pieces Between Two Shapes",
    "max_chunks": 28,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "fixed_axes": (
        "Piece and outline proportions define the exact two-region tiling; colors identify shape types and are "
        "not selection targets. Both outline poses, piece colors and the outline color vary."
    ),
    "success_definition": (
        "Both outlines covered after up to 30 mm radial per-piece alignment to a valid tiling (uncovered & excess "
        "each <= 3 %, overlap <= 1 %), with physical nonpenetration and "
        "exactly two released, flat, on-table pieces assigned to each region and none left over."
    ),
    "reward_definition": (
        "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Only released, flat, supported, nonintersecting pieces contribute coverage; holding another piece "
        "retains their credit. Final success requires every piece released; no additive reset bonuses. "
        "Default reasoning_pnp_placement_v2 combines native coverage progress at 30/15/5 mm with weights 0.3 each. "
        "Success uses the 30 mm tier; full precision scores 0.9. Legacy retains unaligned coverage."
    ),
    "simplifications": (
        "Two bars and two squares tile a square and a strip outline, each with an independent position and "
        "yaw. Membership and coverage follow the sampled geometry in each outline's frame; all loose pieces "
        "scatter outside both regions."
    ),
    "seed_params": (
        "Compiled module in 38..56 mm even steps; both outline centers and yaws, bar/square colors, "
        "an outline color no piece uses, and full-area piece scatter."
    ),
}
