"""Fill the Geometric Gap.

A welded bar (one full row) and a welded block (half of the other row) leave
one exterior corner missing from an outlined rectangle. The robot selects the
candidate that exactly matches the missing cell; two wrongly sized box
distractors stay outside. The rectangle's position and yaw, the bar row, the
missing side, and the colors (three distinct candidate hues plus a welded hue
none of them uses) are sampled per seed before matching reference
certification. Coverage is scored in the rectangle's own frame. All three loose
candidates scatter through the declared footprint envelope.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_e.common import (
    BOUNDARY_BAND,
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

STEM = "fill_gap"
NAME = f"reasoning_pnp_e_{STEM}"

_HALF_Z = 0.0125  # every piece is 25 mm thick

# Movable candidates (half-extents, metres): the first exactly matches the missing cell.
# Registry scene: correct (50x40), oversized (65x55), wrong-shape (70x40).
_CORRECT_HALF = (0.025, 0.02, _HALF_Z)
_OVERSIZED_HALF = (0.0325, 0.0275, _HALF_Z)
_WRONG_HALF = (0.035, 0.02, _HALF_Z)
_CANDIDATE_HALVES = (_CORRECT_HALF, _OVERSIZED_HALF, _WRONG_HALF)
_CANDIDATE_MASS = (0.04, 0.05, 0.05)
_SUPPLY_XY = ((0.61, -0.25), (0.51, -0.25), (0.62, 0.25))

# Rectangle centre: x follows the rotated extent, y is sampled in this band (metres).
_RCY_RANGE = (-0.10, 0.10)
_RECT_EDGE_CLEARANCE = 0.005

CANDIDATE_JOINTS = (
    f"s30e_{STEM}_correct_joint",
    f"s30e_{STEM}_oversized_joint",
    f"s30e_{STEM}_wrong_joint",
)
_CANDIDATE_BODIES = (f"s30e_{STEM}_correct", f"s30e_{STEM}_oversized", f"s30e_{STEM}_wrong")
_BAR_BODY = f"s30e_{STEM}_weld_bar"
_BLOCK_BODY = f"s30e_{STEM}_weld_block"
_MARKER_BODY = f"s30e_{STEM}_mk_rect"

_HUES = ("red", "green", "blue", "amber", "purple", "cyan", "orange", "pink", "lime", "navy")
_SLATE = (0.55, 0.58, 0.62)
_MARKER_Z = TABLE_TOP_Z + 0.001

_UNCOVERED_MAX = 0.03
_EXCESS_MAX = 0.03
_OVERLAP_MAX = 0.01
_TILT_MAX_RAD = float(np.deg2rad(5.0))
_REFERENCE_SETTLE_SECONDS = 2.0
_MAX_DRIFT_M = 0.003


def _tilt_from_quats(quats: np.ndarray) -> np.ndarray:
    """Tilt of each body's +z axis from world +z (radians), wxyz quats ``(n, 4)``."""

    x, y = quats[:, 1], quats[:, 2]
    zz = 1.0 - 2.0 * (x * x + y * y)
    return np.arccos(np.clip(zz, -1.0, 1.0))


def _marker_body(name: str, half_xy: tuple[float, float], color_rgba: tuple[float, float, float]) -> str:
    """A named static body carrying a thin opaque rectangular floor decal (reposed per seed)."""

    r, g, b = color_rgba
    return (
        f'    <body name="{name}" pos="0.60 0.00 {_MARKER_Z:.4f}">\n'
        f'      <geom name="{name}_g" type="box" size="{half_xy[0]:.4f} {half_xy[1]:.4f} 0.001" '
        f'contype="0" conaffinity="0" rgba="{r:.3f} {g:.3f} {b:.3f} 1"/>\n'
        f"    </body>\n"
    )


def _welded_halves(gap_half: tuple[float, ...]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Bar (one full row) and block (one cell) half-extents around a gap cell."""

    return (2 * gap_half[0], gap_half[1], _HALF_Z), (gap_half[0], gap_half[1], _HALF_Z)


def _scene(candidate_halves: tuple[tuple[float, float, float], ...] = _CANDIDATE_HALVES) -> SceneDef:
    bar_half, block_half = _welded_halves(candidate_halves[0])
    boxes = [
        # Welded (no free joint) — the partial pattern cannot move; reposed per seed via body_pos/quat.
        # Every body owns its material (color "") so each reset paints it independently.
        Box(_BAR_BODY, None, bar_half, "", 0.10, (0.60, 0.02)),
        Box(_BLOCK_BODY, None, block_half, "", 0.05, (0.575, -0.02)),
        # Movable candidates in the pickup area.
        *(
            Box(body, joint, half, "", mass, xy)
            for body, joint, half, mass, xy in zip(
                _CANDIDATE_BODIES, CANDIDATE_JOINTS, candidate_halves, _CANDIDATE_MASS, _SUPPLY_XY, strict=True
            )
        ),
    ]
    markers = _marker_body(_MARKER_BODY, (bar_half[0], 2 * bar_half[1]), _SLATE)
    return SceneDef(STEM, f"yam_reasoning_pnp_e_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()

# Scene variants: the gap cell (whole millimetres, wider than deep) and two distractor kinds.
# Every kind differs from the gap by at least 15 mm in some side, so a wrong block is visibly wrong.
_GAP_WIDTH_MM = (44, 60)
_GAP_DEPTH_MM = (36, 48)
_GAP_MIN_ASPECT_MM = 6
_DISTRACTOR_KINDS_MM = {
    "oversized": (15, 15),
    "undersized": (-15, -15),
    "long": (20, 0),
    "narrow": (0, -15),
    "oversized_20": (20, 20),
    "wide_15": (15, 0),
    "deep_15": (0, 15),
    "deep_20": (0, 20),
    "short_15": (-15, 0),
    "undersized_15_10": (-15, -10),
}
_REGISTRY_DISTRACTORS = ("oversized", "long")


def variant_halves(
    seed: int | None = None, *, configuration: dict[str, Any] | None = None
) -> tuple[tuple[float, float, float], ...]:
    """Candidate half-extents (correct first); ``seed`` selects one compiled scene variant.

    The registry scene (``seed=None``) keeps a 50 x 40 mm gap with an oversized and a long
    distractor. A variant draws the gap in whole millimetres and two distinct distractor
    kinds, so the correct block is sometimes the smallest, sometimes neither extreme.
    """

    if configuration is not None:
        from .fill_gap_config import validate_configuration

        c = validate_configuration(configuration)
        w, d = c["gap_width_mm"], c["gap_depth_mm"]
        sides = [(w, d)] + [
            (w + _DISTRACTOR_KINDS_MM[k][0], d + _DISTRACTOR_KINDS_MM[k][1]) for k in c["distractor_kinds"]
        ]
        return tuple((w / 2000, d / 2000, _HALF_Z) for w, d in sides)
    if seed is None:
        return _CANDIDATE_HALVES
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 15, 9]))
    while True:
        width = int(rng.integers(_GAP_WIDTH_MM[0], _GAP_WIDTH_MM[1] + 1))
        depth = int(rng.integers(_GAP_DEPTH_MM[0], _GAP_DEPTH_MM[1] + 1))
        if width - depth >= _GAP_MIN_ASPECT_MM:
            break
    kinds = [str(k) for k in rng.choice(list(_DISTRACTOR_KINDS_MM), size=2, replace=False)]
    sides = [(width, depth)] + [(width + _DISTRACTOR_KINDS_MM[k][0], depth + _DISTRACTOR_KINDS_MM[k][1]) for k in kinds]
    return tuple((w / 2000, d / 2000, _HALF_Z) for w, d in sides)


def fill_gap_scene(seed: int | None = None, *, configuration: dict[str, Any] | None = None) -> SceneDef:
    """The task scene; ``seed`` selects the compiled candidate and welded-piece dimensions."""

    return _scene(variant_halves(seed, configuration=configuration))


def _distractor_kinds(candidate_halves) -> list[str]:
    gap = np.asarray(candidate_halves[0][:2]) * 2000
    kinds = []
    for half in candidate_halves[1:]:
        delta = tuple(int(v) for v in np.rint(np.asarray(half[:2]) * 2000 - gap))
        kinds.append(next(k for k, d in _DISTRACTOR_KINDS_MM.items() if d == delta))
    return kinds


def _layout(seed: int, gap_half: tuple[float, ...], configuration: dict[str, Any] | None = None) -> dict[str, Any]:
    """Sample the rectangle pose, bar row, and missing side for a gap cell of ``gap_half``."""

    rng = np.random.default_rng(int(seed))
    bar_top = bool(rng.integers(0, 2))
    gap_left = bool(rng.integers(0, 2))
    pose_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 15, 2]))
    yaw = float(pose_rng.uniform(-np.pi, np.pi))
    if configuration is not None:
        bar_top, gap_left, yaw = configuration["bar_top"], configuration["gap_left"], configuration["rect_yaw"]
    rect_half = (2 * gap_half[0], 2 * gap_half[1])
    ex, _ = rotated_extent(rect_half, yaw)
    x0, x1, _, _ = WORKSPACE_FOOTPRINT_BOUNDS
    lo, hi = x0 + ex + _RECT_EDGE_CLEARANCE, x1 - ex - _RECT_EDGE_CLEARANCE
    if lo > hi:
        raise ValueError(f"a {2 * rect_half[0]:.3f} x {2 * rect_half[1]:.3f} m rectangle does not fit the workspace")
    center = np.asarray((pose_rng.uniform(lo, hi), pose_rng.uniform(*_RCY_RANGE)))
    if configuration is not None:
        center = np.asarray(configuration["rect_center"])
    # Rectangle frame: the bar fills the row at local y = +/- gap_hy, the block one cell of the other.
    row = gap_half[1] if bar_top else -gap_half[1]
    side = -gap_half[0] if gap_left else gap_half[0]
    local = np.asarray([(0.0, row), (-side, -row), (side, -row)])
    bar_xy, block_xy, gap_xy = from_frame(local, center, yaw)
    return {
        "rect_center": center.tolist(),
        "rect_yaw": yaw,
        "rect_half": list(rect_half),
        "bar_pos": bar_xy.tolist(),
        "block_pos": block_xy.tolist(),
        "gap_center": gap_xy.tolist(),
        "gap_center_local": [float(side), float(-row)],
    }


def _colors(seed: int) -> tuple[list[str], str]:
    """Three distinct candidate colors and a welded-piece color none of them uses."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 15, 1]))
    hues = [str(h) for h in rng.permutation(_HUES)]
    return hues[:3], hues[3]


def instance(
    seed: int,
    candidate_halves: tuple[tuple[float, float, float], ...] = _CANDIDATE_HALVES,
    *,
    configuration: dict[str, Any] | None = None,
) -> Instance:
    """Sample one puzzle for candidates of ``candidate_halves`` (the first matches the gap)."""

    if configuration is not None:
        from .fill_gap_config import validate_configuration

        configuration = validate_configuration(configuration)
        if not np.allclose(candidate_halves, variant_halves(configuration=configuration)):
            raise ValueError("explicit configuration dimensions do not match the compiled candidate geometry")
    gap_half = candidate_halves[0]
    bar_half, block_half = _welded_halves(gap_half)
    lay = _layout(seed, gap_half, configuration)
    candidate_colors, weld_color = _colors(seed)
    if configuration is not None:
        candidate_colors, weld_color = configuration["candidate_colors"], configuration["weld_color"]
    scene_colors = {_BAR_BODY: weld_color, _BLOCK_BODY: weld_color}
    scene_colors.update(zip(_CANDIDATE_BODIES, candidate_colors))
    z = z_on_table(_HALF_Z)
    quat = yaw_quat(lay["rect_yaw"])
    gap = lay["gap_center"]
    # Reference: correct candidate fills the gap; distractors stay in supply.
    ref = {
        CANDIDATE_JOINTS[0]: {"pos": [gap[0], gap[1], z], "quat": quat},
        CANDIDATE_JOINTS[1]: {"pos": [*_SUPPLY_XY[1], z], "quat": [1.0, 0.0, 0.0, 0.0]},
        CANDIDATE_JOINTS[2]: {"pos": [*_SUPPLY_XY[2], z], "quat": [1.0, 0.0, 0.0, 0.0]},
    }
    if configuration is not None:
        for joint, (x, y, yaw) in zip(CANDIDATE_JOINTS[1:], configuration["supply_poses"][1:], strict=True):
            ref[joint] = {"pos": [x, y, z], "quat": yaw_quat(yaw)}
    rect_wh = [2 * lay["rect_half"][0], 2 * lay["rect_half"][1]]
    width_mm, height_mm = (round(1000 * v) for v in rect_wh)
    prompt = (
        f"The two fixed {weld_color} pieces fill a {width_mm} x {height_mm} mm outlined rectangle except for "
        "one corner. From the three loose blocks, pick the one that exactly completes the rectangle and place "
        "it flat in the open corner. Leave the wrong-sized blocks outside the outline, do not move the fixed "
        "pieces, and let go so everything rests flat on the table."
    )
    goal = {
        "kind": "fill_gap",
        "placement_xy_tol_m": 0.030,
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "rect_center": lay["rect_center"],
        "rect_yaw": lay["rect_yaw"],
        "rect_wh": rect_wh,
        "scene_colors": scene_colors,
        "candidate_colors": candidate_colors,
        "weld_color": weld_color,
        "marker_bodies": {_MARKER_BODY: [*lay["rect_center"], _MARKER_Z]},
        "marker_quats": {_MARKER_BODY: quat, _BAR_BODY: quat, _BLOCK_BODY: quat},
        "gap_center": lay["gap_center"],
        "gap_center_local": lay["gap_center_local"],
        "gap_wh": [2 * gap_half[0], 2 * gap_half[1]],
        "welded_positions": [[*lay["bar_pos"], z], [*lay["block_pos"], z]],
        "welded_halves": [list(bar_half), list(block_half)],
        "candidate_halves": [list(h) for h in candidate_halves],
        "distractor_kinds": _distractor_kinds(candidate_halves),
        "piece_half_z": _HALF_Z,
        "uncovered_frac_max": _UNCOVERED_MAX,
        "excess_frac_max": _EXCESS_MAX,
        "overlap_frac_max": _OVERLAP_MAX,
        "tilt_max_rad": _TILT_MAX_RAD,
        "table_top_z": TABLE_TOP_Z,
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


def _candidate_outside_rect(xy, yaw, half, rect_half):
    """Require a separating axis between the full candidate and the outlined rectangle."""

    c, s = np.cos(yaw), np.sin(yaw)
    candidate_axes = np.array([[c, s], [-s, c]])
    axes = np.vstack([np.eye(2), candidate_axes])
    center_distance = np.abs(axes @ xy)
    candidate_radius = np.abs(axes @ candidate_axes.T) @ np.asarray(half[:2])
    rectangle_radius = np.abs(axes) @ rect_half
    return bool(np.any(center_distance >= candidate_radius + rectangle_radius + BOUNDARY_BAND))


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("placement_xy_tol_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return CANDIDATE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._rect_center = np.asarray(goal["rect_center"], dtype=np.float64)
        self._rect_yaw = float(goal["rect_yaw"])
        self._placement_tol = float(goal["placement_xy_tol_m"])
        self._rect_half = np.asarray(goal["rect_wh"], dtype=np.float64) / 2.0
        self._rect_wh = (float(goal["rect_wh"][0]), float(goal["rect_wh"][1]))
        self._gap_local = np.asarray(goal["gap_center_local"], dtype=np.float64)
        self._gap_half = np.asarray(goal["gap_wh"], dtype=np.float64) / 2.0
        self._weld_pos = np.asarray(goal["welded_positions"], dtype=np.float64)
        self._weld_halves = [np.asarray(h, dtype=np.float64) for h in goal["welded_halves"]]
        self._cand_halves = [np.asarray(h, dtype=np.float64) for h in goal["candidate_halves"]]
        compiled = _compiled_halves(self.model)
        if not np.allclose(np.asarray(compiled), np.asarray(goal["candidate_halves"] + goal["welded_halves"])):
            raise ValueError(f"fill_gap goal does not describe the compiled pieces: {compiled}")
        self._half_z = float(goal["piece_half_z"])
        self._unc_max = float(goal["uncovered_frac_max"])
        self._exc_max = float(goal["excess_frac_max"])
        self._ovl_max = float(goal["overlap_frac_max"])
        self._tilt_max = float(goal["tilt_max_rad"])
        self._table_z = float(goal["table_top_z"])

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        n_cand = positions.shape[1]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        unc = np.zeros(batch, np.float32)
        exc = np.zeros(batch, np.float32)
        for b in range(batch):
            local = to_frame(positions[b, :, :2], self._rect_center, self._rect_yaw)
            flat = _tilt_from_quats(quats[b]) <= self._tilt_max
            table = on_table(positions[b, :, 2], self._half_z, self._table_z)
            in_gap = fully_inside_rect(local, 0.0, self._gap_local, self._gap_half)
            if self._placement_is_tier:
                in_gap = np.linalg.norm(local - self._gap_local, axis=1) <= self._placement_tol
            out_rect = [
                _candidate_outside_rect(local[k], yaws[b, k] - self._rect_yaw, self._cand_halves[k], self._rect_half)
                for k in range(n_cand)
            ]
            gap_members = [k for k in range(n_cand) if in_gap[k] and not grasped[b, k]]
            exactly_one = len(gap_members) == 1
            others_outside = exactly_one and all(bool(out_rect[k]) for k in range(n_cand) if k != gap_members[0])
            cover_ok = False
            if exactly_one:
                placed = gap_members[0]
                placed_pos = positions[b, placed].copy()
                if self._placement_is_tier:
                    # Shape and yaw must complete the gap when centered at its intended pose.
                    placed_pos[:2] = from_frame(self._gap_local, self._rect_center, self._rect_yaw)
                pos = np.vstack([self._weld_pos, placed_pos])
                yaw = np.concatenate([np.full(self._weld_pos.shape[0], self._rect_yaw), [yaws[b, placed]]])
                halves = [*self._weld_halves, self._cand_halves[placed]]
                u, e, o = footprint_coverage(
                    pos, yaw, halves, self._rect_center, self._rect_wh, rect_yaw=self._rect_yaw
                )
                unc[b], exc[b] = u, e
                cover_ok = u <= self._unc_max and e <= self._exc_max and o <= self._ovl_max
            all_flat = bool(np.all(flat))
            all_table = bool(np.all(table))
            eligible = self._placement_nonpenetrating(
                positions[b],
                yaws[b],
                np.asarray(self._cand_halves),
                fixed_boxes=(
                    self._weld_pos,
                    np.full(len(self._weld_pos), self._rect_yaw),
                    np.asarray(self._weld_halves),
                ),
                quats=quats[b],
            )
            ok = exactly_one and others_outside and cover_ok and all_flat and all_table and bool(np.all(eligible))
            goal_now[b] = bool(ok and released[b])
            placed_valid = exactly_one and bool(
                flat[gap_members[0]] and table[gap_members[0]] and eligible[gap_members[0]]
            )
            remaining_valid = exactly_one and all(
                grasped[b, k] or (out_rect[k] and flat[k] and table[k] and eligible[k])
                for k in range(n_cand)
                if k != gap_members[0]
            )
            shaping[b] = float(placed_valid and cover_ok and remaining_valid)
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"uncovered_frac": unc, "excess_frac": exc}


def _set_body(model: mujoco.MjModel, name: str, xy, z: float, quat) -> None:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        raise ValueError(f"body {name!r} missing from scene")
    model.body_pos[bid] = [float(xy[0]), float(xy[1]), float(z)]
    model.body_quat[bid] = list(quat)


def _compiled_halves(model: mujoco.MjModel) -> list[list[float]]:
    """Compiled candidate halves (correct first) followed by the welded bar and block halves."""

    bodies = (*_CANDIDATE_BODIES, _BAR_BODY, _BLOCK_BODY)
    return [list(compiled_half(model, f"{body}_col")) for body in bodies]


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    def __init__(self, configuration: dict[str, Any] | None = None) -> None:
        from .fill_gap_config import validate_configuration

        super().__init__()
        self.configuration = None if configuration is None else validate_configuration(configuration)

    def clone(self) -> "Randomizer":
        return type(self)(self.configuration)

    def randomize(self, model, data, seed=None, request=None):
        if self.configuration is None:
            return super().randomize(model, data, seed=seed, request=request)
        if request is not None:
            raise ValueError("explicit Fill Gap configurations cannot be combined with a randomization request")
        from .fill_gap_config import apply_reset

        return apply_reset(self, model, data, int(seed) if seed is not None else 0)

    @staticmethod
    def scene_xml(seed: int = 0, *, configuration: dict[str, Any] | None = None) -> str:
        """Build a complete scene with the seed's gap cell and distractor sizes."""

        return build_scene_xml(fill_gap_scene(seed, configuration=configuration))

    def make_instance(self, model: mujoco.MjModel, seed: int) -> Instance:
        """Read the candidate sizes back from the compiled model and check the welded pieces against them."""

        halves = _compiled_halves(model)
        candidates = tuple(tuple(h) for h in halves[:3])
        if not np.allclose(halves[3:], _welded_halves(candidates[0])):
            raise ValueError(f"welded pieces {halves[3:]} do not frame a {candidates[0]} gap")
        return instance(seed, candidates, configuration=self.configuration)

    SAMPLED_ATTRIBUTES = (
        "rect_center",
        "rect_yaw",
        "gap_center",
        "gap_wh",
        "distractor_kinds",
        "candidate_colors",
        "weld_color",
    )
    LOOSE_JOINTS = CANDIDATE_JOINTS

    def regions(self, inst):
        g = inst.goal
        return (Region(tuple(g["rect_center"]), tuple(np.asarray(g["rect_wh"]) / 2), g["rect_yaw"]),)

    def apply_scene(self, model, data, inst):
        goal = inst.goal
        quats = goal["marker_quats"]
        bar_pos, block_pos = goal["welded_positions"]
        _set_body(model, _BAR_BODY, bar_pos[:2], bar_pos[2], quats[_BAR_BODY])
        _set_body(model, _BLOCK_BODY, block_pos[:2], block_pos[2], quats[_BLOCK_BODY])
        _set_body(model, _MARKER_BODY, goal["rect_center"], _MARKER_Z, quats[_MARKER_BODY])
        apply_colors(model, goal["scene_colors"])
        super().apply_scene(model, data, inst)


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "015",
    "source_spec_name": "Fill the Geometric Gap",
    "max_chunks": 14,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "fixed_axes": (
        "Piece dimensions define one exact geometric completion among three sizes; fixed clue pieces cannot "
        "move. The completed rectangle's position and yaw, the missing corner, and all colors vary."
    ),
    "success_definition": (
        "The correctly sized candidate is within 30 mm of the gap center. Its shape and yaw complete the "
        "rectangle when centered in the gap (uncovered & excess each <= 3 %, overlap <= 1 %). Actual solids "
        "must not intersect, distractor footprints stay outside the outline, and all candidates are flat, "
        "on-table and released. Explicit legacy scoring retains actual-pose coverage."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of native remaining-work progress at "
        "30/15/5 mm radial placement tolerances. Coarse completion determines success; a fully precise "
        "valid solution scores 0.9. A released correct candidate retains credit while a distractor is held. "
        "Shape, orientation, support, collision and released-spare constraints apply per tier; "
        "final success requires all candidates released."
    ),
    "simplifications": (
        "Three box candidates complete a sampled gap between two welded pieces. Rectangle position and yaw, "
        "bar row, missing side, and colors vary; loose candidates scatter outside the completed rectangle. "
        "The triangular distractor is represented by a distinct rectangular box."
    ),
    "seed_params": (
        "Rectangle center and yaw, bar row, missing side, three distinct candidate colors with a welded-piece "
        "color none of them uses, and full-area candidate scatter."
    ),
}
