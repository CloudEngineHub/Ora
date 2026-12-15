"""Move exactly one cube of the requested color into a randomized pad.

Per episode seed, each from its own part of the seed, it samples a target colour
(10-colour palette, excludes the green pad), how many target-colour cubes exist
(two to four, so "exactly one" bites), distractor colours drawn independently
from the other nine colours, and the pad POSE (position + yaw within the predeclared reachable
envelope). It then rejection-scatters ALL cubes across the supply (reach box minus
the rotated pad footprint) with a non-degenerate 2D spread. Fixed count: every cube
is active, in-reach, and scored. Fixed topology (mat_rgba recolour + body_pos /
body_quat pad repose + free-joint qpos scatter). Scoring is pure qpos with
rotated-rect containment; the per-seed target colour drives BOTH the prompt and the
scored target identity.

Scene variants (``Randomizer.scene_xml(seed)``) compile one of eleven pad sizes. At
reset the pad size is read back from the compiled model, never from the seed.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationSamplingError, RandomizationState, SceneRandomizer

from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations
from ora.sim.abc.tasks.reasoning_pnp.group_ctrl.common import (
    BOUNDARY_BAND,
    COLORS,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    SceneDef,
    fully_inside_rotated_rect,
    fully_outside_rotated_rect,
    on_table,
    pose,
    region_marker_body,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_ctrl.scene_builder import build_scene_xml
from ora.sim.abc.tasks.reasoning_pnp.placement_reward import (
    footprint_credit,
    footprint_overhang,
    footprint_overlap_areas,
)
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    ReasoningSceneRandomizer,
    ReferenceCertificationCache,
    Region,
    scatter_objects,
)

STEM = "move_one_colored_cube"
NAME = f"reasoning_pnp_ctrl_{STEM}"

_CUBE_HALF = (0.019, 0.019, 0.019)
_CUBE_HALF_XY = max(_CUBE_HALF[0], _CUBE_HALF[1])
_CUBE_MASS = 0.05
# All eight cubes are active and scored; several share the requested color.
_N_CUBES = 8

_PAD_COLOR = "green"
_TARGET_PALETTE = ("red", "blue", "yellow", "orange", "purple", "pink", "gray", "cyan", "white", "black")
# Registry pad half-extents; scene variants compile one of ``_PAD_HALF_VARIANTS``.
_PAD_HALF = (0.07, 0.055)
_PAD_HALF_VARIANTS = tuple((width / 1000, (width / 2 + 20) / 1000) for width in range(60, 81, 2))
_PAD_GEOM = "s30ctrl_mk_pad"
# How many target-colour cubes exist; exactly one of them is moved.
_TARGET_COUNTS = (2, 3, 4)
# Workspace footprint envelope for cubes, references, and the pad.
# Cube-center bounds include the footprint inset; endpoint evidence is separate.
_GRASP_X = (0.46, 0.67)
_GRASP_Y = (-0.32, 0.32)
# The sampled center is inset further by the pad's rotated footprint.
_PAD_X = (0.54, 0.59)
_PAD_Y = (-0.16, 0.16)
_PAD_YAW = (0.0, np.pi / 2)
# Cubes scatter across the grasp box MINUS the pad footprint (rejection).
_SUPPLY_X = (_GRASP_X[0], 0.65 + _CUBE_HALF_XY)
_SUPPLY_Y = _GRASP_Y
_SUPPLY_ROUNDOFF_M = float(np.finfo(np.float32).eps)
_CLEARANCE = 0.012  # minimum gap between square footprints
_SPREAD_FLOOR = 0.12  # min bounding-box span on EACH axis -> non-degenerate 2D scatter

CUBE_JOINTS = tuple(f"s30ctrl_{STEM}_c{k}_joint" for k in range(_N_CUBES))
_CUBE_BODIES = tuple(f"s30ctrl_{STEM}_c{k}" for k in range(_N_CUBES))
_PAD_BODY = "s30ctrl_mk_pad_body"

_REFERENCE_SETTLE_SECONDS = 0.5
_MAX_DRIFT_M = 0.003

_PROMPT_TMPL = (
    "Move exactly one {color} cube into the {pad} area. Leave all other cubes in the "
    "supply area. Once the {color} cube is resting in the area, stop."
)


def pad_half_for_scene(seed: int) -> tuple[float, float]:
    """Pad half-extents (whole millimetres) compiled into scene variant ``seed``."""

    return _PAD_HALF_VARIANTS[int(seed) % len(_PAD_HALF_VARIANTS)]


def _scene(pad_half: tuple[float, float] = _PAD_HALF) -> SceneDef:
    # Colourless cube bodies (per-body material) recoloured per seed; default spread.
    boxes = [
        Box(
            _CUBE_BODIES[k],
            CUBE_JOINTS[k],
            _CUBE_HALF,
            "",
            _CUBE_MASS,
            (0.49 + 0.05 * (k % 4), -0.25 if k < 4 else 0.25),
        )
        for k in range(_N_CUBES)
    ]
    markers = region_marker_body("pad", (0.565, 0.0), pad_half, _PAD_COLOR)
    return SceneDef(STEM, f"yam_reasoning_pnp_ctrl_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def _pad_pose(rng: np.random.Generator, pad_half: tuple[float, float]) -> tuple[float, float, float]:
    ux, uy, uyaw = rng.random(3)
    yaw = float(_PAD_YAW[0] + uyaw * (_PAD_YAW[1] - _PAD_YAW[0]))
    c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
    hx, hy = pad_half
    extent_x, extent_y = hx * c + hy * s, hx * s + hy * c
    xlo, xhi = max(_PAD_X[0], _GRASP_X[0] + extent_x), min(_PAD_X[1], _GRASP_X[1] - extent_x)
    ylo, yhi = max(_PAD_Y[0], _GRASP_Y[0] + extent_y), min(_PAD_Y[1], _GRASP_Y[1] - extent_y)
    if xlo > xhi or ylo > yhi:
        raise ValueError("rotated control pad does not fit its declared envelope")
    return float(xlo + ux * (xhi - xlo)), float(ylo + uy * (yhi - ylo)), yaw


def _scatter_supply(
    rng: np.random.Generator, n: int, pad_center, pad_half, pad_yaw: float
) -> list[tuple[float, float]]:
    """Rejection-sample ``n`` supply XYs in the grasp box, avoiding the pad + mutual
    clearance; RE-DRAW the whole layout until it is non-degenerate (2D spread), and
    fail loud only after exhausting retries."""

    pad_center = np.asarray(pad_center, dtype=np.float64)
    for _outer in range(80):
        pts: list[tuple[float, float]] = []
        placed_all = True
        for _ in range(n):
            for _try in range(400):
                x = float(rng.uniform(_SUPPLY_X[0] + _CUBE_HALF_XY, _SUPPLY_X[1] - _CUBE_HALF_XY))
                y = float(rng.uniform(_SUPPLY_Y[0] + _CUBE_HALF_XY, _SUPPLY_Y[1] - _CUBE_HALF_XY))
                if not bool(
                    fully_outside_rotated_rect(
                        np.array([x, y]), _CUBE_HALF_XY, pad_center, pad_half, pad_yaw, band=_CLEARANCE
                    )
                ):
                    continue
                if any(
                    np.hypot(max(abs(x - px) - 2 * _CUBE_HALF_XY, 0.0), max(abs(y - py) - 2 * _CUBE_HALF_XY, 0.0))
                    < _CLEARANCE
                    for px, py in pts
                ):
                    continue
                pts.append((x, y))
                break
            else:
                placed_all = False
                break
        if not placed_all:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if (max(xs) - min(xs)) < _SPREAD_FLOOR or (max(ys) - min(ys)) < _SPREAD_FLOOR:
            continue
        return pts
    raise RandomizationSamplingError(f"reasoning_pnp_ctrl/{STEM}: no feasible non-degenerate scatter for {n} cubes")


def instance(
    seed: int, pad_half: tuple[float, float] = _PAD_HALF, *, options: dict[str, Any] | None = None
) -> Instance:
    """Sample the episode for ``seed`` on a scene whose compiled pad has ``pad_half``.

    Args:
        seed: Episode seed.
        pad_half: Compiled pad half-extents in metres.
        options: Explicit target, distractor colors, and pad pose. Omitted fields retain seeded sampling.

    Returns:
        The prompt, goal and solved reference poses.
    """

    s = int(seed)
    pad_half = (float(pad_half[0]), float(pad_half[1]))
    options = dict(options or {})
    unknown = set(options) - {"target_color", "target_count", "distractor_colors", "pad_center", "pad_yaw", "supply_xy"}
    if unknown:
        raise ValueError(f"unknown move-one options: {sorted(unknown)}")
    if pad_half not in _PAD_HALF_VARIANTS:
        raise ValueError(f"pad_half must be one of {_PAD_HALF_VARIANTS}")
    target_color = options.get("target_color", _TARGET_PALETTE[s % len(_TARGET_PALETTE)])
    if target_color not in _TARGET_PALETTE:
        raise ValueError(f"target_color must be one of {_TARGET_PALETTE}")
    target_count = options.get("target_count", _TARGET_COUNTS[(s // len(_TARGET_PALETTE)) % len(_TARGET_COUNTS)])
    if type(target_count) is not int or target_count not in _TARGET_COUNTS:
        raise ValueError("target_count must be 2, 3, or 4")
    rng = np.random.default_rng(s)
    pad_x, pad_y, pad_yaw = _pad_pose(rng, pad_half)
    pad_center = np.asarray(options.get("pad_center", (pad_x, pad_y)), dtype=float)
    pad_yaw = float(options.get("pad_yaw", pad_yaw))
    if pad_center.shape != (2,) or not np.isfinite(pad_center).all() or not np.isfinite(pad_yaw):
        raise ValueError("pad_center must contain two finite metres; pad_yaw must be finite radians")
    if not _PAD_YAW[0] <= pad_yaw <= _PAD_YAW[1]:
        raise ValueError("pad_yaw must be within [0, pi/2] radians")
    extent = (
        np.array([[abs(np.cos(pad_yaw)), abs(np.sin(pad_yaw))], [abs(np.sin(pad_yaw)), abs(np.cos(pad_yaw))]])
        @ pad_half
    )
    low = np.maximum([_PAD_X[0], _PAD_Y[0]], [_GRASP_X[0], _GRASP_Y[0]] + extent)
    high = np.minimum([_PAD_X[1], _PAD_Y[1]], [_GRASP_X[1], _GRASP_Y[1]] - extent)
    if np.any(pad_center < low - 1e-12) or np.any(pad_center > high + 1e-12):
        raise ValueError(f"pad_center outside size/yaw-dependent bounds: {low.tolist()} to {high.tolist()}")
    pad_x, pad_y = (float(v) for v in pad_center)

    distractors = [c for c in _TARGET_PALETTE if c != target_color]
    color_rng = np.random.default_rng([s, 1])
    distractor_colors = [distractors[int(i)] for i in color_rng.integers(len(distractors), size=_N_CUBES)]
    selected_distractors = options.get("distractor_colors", distractor_colors[target_count:])
    if len(selected_distractors) != _N_CUBES - target_count or any(c not in distractors for c in selected_distractors):
        raise ValueError("distractor_colors must provide one non-target palette color per remaining cube")
    colors = [target_color] * target_count + list(selected_distractors)
    target_indices = list(range(target_count))

    z = z_on_table(_CUBE_HALF[2])
    # Reference ("solved"): one target cube in the pad centre, all others scattered in supply.
    ref: dict[str, dict[str, list[float]]] = {CUBE_JOINTS[target_indices[0]]: pose(pad_x, pad_y, z)}
    others = [k for k in range(_N_CUBES) if k != target_indices[0]]
    supply_pts = _scatter_supply(rng, len(others), pad_center, pad_half, pad_yaw)
    for k, (x, y) in zip(others, supply_pts):
        ref[CUBE_JOINTS[k]] = pose(x, y, z)

    prompt = _PROMPT_TMPL.format(color=target_color, pad=_PAD_COLOR)
    goal = {
        "kind": "move_one_colored_cube",
        "placement_tolerance_m": 0.0,
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "target_color": target_color,
        "cube_colors": colors,
        "target_indices": target_indices,
        "pad_center": [pad_x, pad_y],
        "pad_half": list(pad_half),
        "pad_yaw": pad_yaw,
        "cube_half": list(_CUBE_HALF),
        "table_top_z": TABLE_TOP_Z,
        "supply_bounds_xy": [list(_SUPPLY_X), list(_SUPPLY_Y)],
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    max_drift_m = _MAX_DRIFT_M
    placement_tolerance_keys = ("placement_tolerance_m",)
    footprint_placement_reward = True

    def object_joints(self) -> tuple[str, ...]:
        return CUBE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        compiled_pad = self.model.geom_size[self.model.geom(_PAD_GEOM).id][:2]
        if not np.allclose(compiled_pad, goal["pad_half"], rtol=0.0, atol=1e-9):
            raise ValueError(f"goal pad_half {goal['pad_half']} disagrees with compiled pad {compiled_pad.tolist()}")
        for body in _CUBE_BODIES:
            compiled_cube = self.model.geom_size[self.model.geom(f"{body}_col").id]
            if not np.allclose(compiled_cube, goal["cube_half"], rtol=0.0, atol=1e-9):
                raise ValueError(f"goal cube_half {goal['cube_half']} disagrees with compiled {body}")
        self._target_color = str(goal["target_color"])
        self._is_target = np.zeros(_N_CUBES, dtype=bool)
        self._is_target[np.asarray(goal["target_indices"], dtype=np.int64)] = True
        self._center = np.asarray(goal["pad_center"], dtype=np.float64)
        self._half = np.asarray(goal["pad_half"], dtype=np.float64)
        self._yaw = float(goal["pad_yaw"])
        self._cube_half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._table_z = float(goal["table_top_z"])
        self._supply_bounds_xy = np.asarray(goal["supply_bounds_xy"], dtype=np.float64)
        self._placement_tolerance = float(goal.get("placement_tolerance_m", 0.0))

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        if not self._uses_footprint_reward:
            return super()._score_with_grasps(positions, quats, yaws, grasped)
        batch = len(positions)
        goal_now = np.zeros(batch, dtype=bool)
        shaping = np.zeros(batch)
        target_in = np.zeros(batch, dtype=np.int64)
        other_in = np.zeros(batch, dtype=np.int64)
        others_in_supply = np.zeros(batch, dtype=bool)
        nonpenetrating = np.zeros(batch, dtype=bool)
        overhangs = footprint_overhang(positions, quats, self._cube_half, self._center, self._half, self._yaw)
        credits = footprint_credit(overhangs)
        for b in range(batch):
            inside = overhangs[b] <= 1e-9
            outside = (
                footprint_overlap_areas(
                    positions[b],
                    quats[b],
                    self._cube_half,
                    [(self._center, self._half + BOUNDARY_BAND, self._yaw)],
                )[:, 0]
                == 0
            )
            rotations = np.empty((_N_CUBES, 9))
            for rotation, quat in zip(rotations, quats[b], strict=True):
                mujoco.mju_quat2Mat(rotation, quat)
            extents = np.abs(rotations.reshape(_N_CUBES, 3, 3)) @ self._cube_half
            table_ok = np.asarray(
                [
                    on_table(position[2], extent[2], self._table_z)
                    for position, extent in zip(positions[b], extents, strict=True)
                ],
                dtype=bool,
            )
            xy = positions[b, :, :2]
            in_supply = np.all(
                (xy - extents[:, :2] >= self._supply_bounds_xy[:, 0] - _SUPPLY_ROUNDOFF_M)
                & (xy + extents[:, :2] <= self._supply_bounds_xy[:, 1] + _SUPPLY_ROUNDOFF_M),
                axis=1,
            )
            physically_clear = self._physical_nonpenetrating(positions[b], quats[b])
            nonpenetrating[b] = bool(physically_clear.all())
            target_in[b] = int((inside & self._is_target).sum())
            other_in[b] = int((inside & ~self._is_target).sum())
            for candidate in np.flatnonzero(self._is_target):
                others = np.arange(_N_CUBES) != candidate
                other_valid = bool(np.all(outside[others] & table_ok[others] & in_supply[others]))
                others_in_supply[b] |= other_valid
                candidate_valid = bool(
                    table_ok[candidate] and not grasped[b, candidate] and nonpenetrating[b] and other_valid
                )
                if candidate_valid:
                    shaping[b] = max(shaping[b], float(credits[b, candidate]))
                    goal_now[b] |= bool(inside[candidate] and not grasped[b].any())
        return (
            goal_now,
            shaping,
            {
                "target_in_pad": target_in,
                "other_in_pad": other_in,
                "others_in_supply": others_in_supply,
                "nonpenetrating": nonpenetrating,
                "target_color": [self._target_color] * batch,
                "pad_center": [list(self._center)] * batch,
                "pad_yaw": [self._yaw] * batch,
                "footprint_overhang_m": overhangs,
                "footprint_placement_credit": credits,
            },
        )

    def _score(self, positions, quats, yaws, released):
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        target_in = np.zeros(batch, np.int64)
        other_in = np.zeros(batch, np.int64)
        undisturbed = np.zeros(batch, bool)
        nonpenetrating = np.zeros(batch, bool)
        ch = float(self._cube_half[0])
        for b in range(batch):
            xy = positions[b, :, :2]
            z = positions[b, :, 2]
            inside = fully_inside_rotated_rect(xy, ch, self._center, self._half, self._yaw, cube_yaw=yaws[b])
            if self._placement_is_tier:
                # Euclidean distance to the valid center region of the full cube footprint.
                c, s = np.cos(self._yaw), np.sin(self._yaw)
                local = (xy - self._center) @ np.array([[c, -s], [s, c]])
                relative = yaws[b] - self._yaw
                extent = ch * (np.abs(np.cos(relative)) + np.abs(np.sin(relative)))
                excess = np.maximum(np.abs(local) - (self._half - extent[:, None] - 0.005), 0.0)
                near = np.linalg.norm(excess, axis=1) <= self._placement_tolerance
                inside = np.where(self._is_target, near, inside)
            outside = fully_outside_rotated_rect(xy, ch, self._center, self._half, self._yaw, cube_yaw=yaws[b])
            table_ok = on_table(z, float(self._cube_half[2]), self._table_z)
            target_in[b] = int((inside & self._is_target).sum())
            other_in[b] = int((inside & (~self._is_target)).sum())
            others = ~inside
            rotations = np.empty((_N_CUBES, 9))
            for rotation, quat in zip(rotations, quats[b], strict=True):
                mujoco.mju_quat2Mat(rotation, quat)
            extent_xy = np.abs(rotations.reshape(_N_CUBES, 3, 3)[:, :2]) @ self._cube_half
            in_supply = np.all(
                (xy - extent_xy >= self._supply_bounds_xy[:, 0] - _SUPPLY_ROUNDOFF_M)
                & (xy + extent_xy <= self._supply_bounds_xy[:, 1] + _SUPPLY_ROUNDOFF_M),
                axis=1,
            )
            others_in_supply = bool(np.all(outside[others] & table_ok[others] & in_supply[others]))
            undisturbed[b] = others_in_supply
            straddle = (~inside) & (~outside)
            exactly_one_target = int(inside.sum()) == 1 and target_in[b] == 1
            placed_on_table = bool(table_ok[inside].all())
            nonpenetrating[b] = bool(self._physical_nonpenetrating(positions[b], quats[b]).all())
            ok = (
                exactly_one_target
                and other_in[b] == 0
                and not bool(straddle.any())
                and others_in_supply
                and placed_on_table
                and nonpenetrating[b]
            )
            goal_now[b] = bool(ok and released[b])
            shaping[b] = float(ok)
        shaping = np.where(goal_now, 1.0, shaping)
        return (
            goal_now,
            shaping,
            {
                "target_in_pad": target_in,
                "other_in_pad": other_in,
                "others_in_supply": undisturbed,
                "nonpenetrating": nonpenetrating,
                "target_color": [self._target_color] * batch,
                "pad_center": [list(self._center)] * batch,
                "pad_yaw": [self._yaw] * batch,
            },
        )


class Randomizer(ReasoningSceneRandomizer):
    """Repose+rotate the pad, recolour the cube pool, rejection-scatter all cubes."""

    def __init__(self) -> None:
        super().__init__()
        self._certification = ReferenceCertificationCache()

    def clone(self) -> "SceneRandomizer":
        return type(self)()

    @staticmethod
    def scene_xml(seed: int, *, pad_half: tuple[float, float] | None = None) -> str:
        """Build a complete scene whose pad has the variant size for scene seed ``seed``."""

        half = pad_half_for_scene(seed) if pad_half is None else tuple(pad_half)
        if half not in _PAD_HALF_VARIANTS:
            raise ValueError(f"pad_half must be one of {_PAD_HALF_VARIANTS}")
        return build_scene_xml(_scene(half))

    @staticmethod
    def make_instance(model: Any, seed: int, *, options: dict[str, Any] | None = None) -> Instance:
        """Sample the episode against the pad size compiled into ``model``."""

        half = model.geom_size[model.geom(_PAD_GEOM).id][:2]
        return instance(seed, (float(half[0]), float(half[1])), options=options)

    def _ensure_certified(self, model: Any, inst: Instance) -> None:
        self._certification.check(
            model,
            inst.reference_poses,
            seconds=float(inst.goal["reference_settle_seconds"]),
            max_drift_m=float(inst.goal["max_drift_m"]),
        )

    @staticmethod
    def _apply_scene(model: Any, inst: Instance) -> None:
        from abc_sim.randomization.core import _quat_from_yaw

        pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _PAD_BODY)
        if pid < 0:
            raise ValueError(f"pad body {_PAD_BODY!r} missing from scene")
        pc = inst.goal["pad_center"]
        model.body_pos[pid] = [pc[0], pc[1], TABLE_TOP_Z + 0.001]
        model.body_quat[pid] = _quat_from_yaw(float(inst.goal["pad_yaw"]))
        for k, color in enumerate(inst.goal["cube_colors"]):
            mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"{_CUBE_BODIES[k]}_mat")
            if mid < 0:
                raise ValueError(f"material {_CUBE_BODIES[k]}_mat missing from scene")
            model.mat_rgba[mid] = COLORS[color]

    @staticmethod
    def _explicit_supply(model: Any, data: Any, inst: Instance, coordinates: Any) -> dict[str, Any]:
        """Validate and apply exact reset centers without resampling any coordinate."""
        xy = np.asarray(coordinates, dtype=float)
        if xy.shape != (_N_CUBES, 2) or not np.isfinite(xy).all():
            raise ValueError("supply_xy must be eight finite [x, y] pairs in metres")
        lo = np.array([_SUPPLY_X[0], _SUPPLY_Y[0]]) + _CUBE_HALF_XY
        hi = np.array([_SUPPLY_X[1], _SUPPLY_Y[1]]) - _CUBE_HALF_XY
        if np.any(xy < lo - 1e-12) or np.any(xy > hi + 1e-12):
            raise ValueError(f"supply centers must lie within {lo.tolist()} to {hi.tolist()}")
        if np.any(np.ptp(xy, axis=0) < _SPREAD_FLOOR):
            raise ValueError("supply centers must span at least 0.12 m on both axes")
        goal = inst.goal
        if not fully_outside_rotated_rect(
            xy, _CUBE_HALF_XY, goal["pad_center"], goal["pad_half"], goal["pad_yaw"], band=_CLEARANCE
        ).all():
            raise ValueError("every reset cube must clear the rotated pad by 12 mm")
        for i in range(_N_CUBES):
            for j in range(i):
                gap = np.maximum(np.abs(xy[i] - xy[j]) - 2 * _CUBE_HALF_XY, 0)
                if np.linalg.norm(gap) < _CLEARANCE - 1e-12:
                    raise ValueError(f"supply cubes {j} and {i} must have at least 12 mm footprint clearance")
        states = {joint: pose(*xy[k], z_on_table(_CUBE_HALF[2])) for k, joint in enumerate(CUBE_JOINTS)}
        original = data.qpos.copy()
        for joint, value in states.items():
            adr = int(model.joint(joint).qposadr[0])
            data.qpos[adr : adr + 7] = [*value["pos"], *value["quat"]]
        mujoco.mj_forward(model, data)
        roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(joint).id]]) for joint in CUBE_JOINTS}
        for contact in data.contact:
            geom_roots = model.body_rootid[model.geom_bodyid[contact.geom]]
            if any(int(root) in roots for root in geom_roots) and contact.dist < -1e-6:
                data.qpos[:] = original
                mujoco.mj_forward(model, data)
                raise ValueError("explicit supply intersects native scene collision geometry")
        return states

    def randomize(self, model, data, seed=None, request=None) -> RandomizationState:
        s = int(seed) if seed is not None else 0
        if request is not None and (not isinstance(request, dict) or set(request) != {"options"}):
            raise ValueError("move-one request must contain exactly an options mapping")
        options = dict(request["options"]) if request is not None else {}
        inst = self.make_instance(model, s, options=options)
        self._apply_scene(model, inst)
        self._ensure_certified(model, inst)
        g = inst.goal
        if "supply_xy" in options:
            object_states = self._explicit_supply(model, data, inst, options["supply_xy"])
        else:
            object_states = scatter_objects(
                model,
                data,
                seed=s + 10_000,
                joints=CUBE_JOINTS,
                bounds=(*_SUPPLY_X, *_SUPPLY_Y),
                regions=(Region(tuple(g["pad_center"]), tuple(g["pad_half"]), float(g["pad_yaw"])),),
                clearance_m=_CLEARANCE,
                min_span_xy=(_SPREAD_FLOOR, _SPREAD_FLOOR),
                yaw_range=(0.0, 0.0),
            )
        metadata = inst.to_metadata()
        metadata["resolved_options"] = {
            "target_color": g["target_color"],
            "target_count": len(g["target_indices"]),
            "distractor_colors": g["cube_colors"][len(g["target_indices"]) :],
            "pad_half": g["pad_half"],
            "pad_center": g["pad_center"],
            "pad_yaw": g["pad_yaw"],
            "supply_xy": [object_states[joint]["pos"][:2] for joint in CUBE_JOINTS],
        }
        metadata["sampling"] = {
            "joints": list(CUBE_JOINTS),
            "bounds": [*_SUPPLY_X, *_SUPPLY_Y],
            "clearance_m": _CLEARANCE,
            "min_span_xy": [_SPREAD_FLOOR, _SPREAD_FLOOR],
            "empty_regions": [{"center_xy": g["pad_center"], "half_xy": list(g["pad_half"]), "yaw": g["pad_yaw"]}],
        }
        return self.finalize_state(model, RandomizationState(seed=s, object_states=object_states, metadata=metadata))


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "control",
    "source_spec_name": "Move One Colored Cube (make_value manipulation control)",
    "max_chunks": 16,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Exactly one cube's full projected footprint fits inside the actual rotated pad boundary and "
        "its colour is the per-seed target colour; no other "
        "cube in the pad; every other cube in the supply area (outside the pad, on the table); the placed "
        "cube on the table and released. All 8 cubes are active, in-reach, and scored "
        "(no parked cubes)."
    ),
    "reward_definition": (
        "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Physical and release conditions gate task work; no additive reset bonuses. "
        "Default placement credit is max(0, 1 - e / 0.030), where e is the maximum perpendicular "
        "overhang of the full oriented cube footprint beyond the actual rotated pad boundary in metres. "
        "No target inset is added. One released, table-supported target contributes credit only when all "
        "other cubes remain outside the pad in the supply area, with no penetration. "
        "Full containment and all release conditions determine success; full valid reward is 0.9. "
        "The explicit legacy profile retains its original strict region containment."
    ),
    "simplifications": (
        "FIXED count = 8 cubes, all active + in-reach + 2D-scattered (no parked/shelf cubes). Per-seed axes, "
        "each from its own part of the seed: target colour (seed % 10, 10-colour palette excl. green) x "
        "target-colour cubes present 2, 3 or 4 ((seed // 10) % 3) x distractor colours drawn independently "
        "from the other nine colours x pad pose "
        "(pos x[0.54,0.59] y[-0.16,0.16], inset by the rotated pad extent, + yaw 0-90deg). Scene variants "
        "compile a 120x100, 140x110 or 160x120 mm pad (scene seed % 3); the registry pad is 140x110 mm and the "
        "goal reads the pad size from the compiled model. FEASIBILITY: all cubes + reference + pad lie in the "
        "reachable grasp box x[0.46,0.67] y[-0.32,0.32]; supply = grasp box MINUS the rotated pad footprint; "
        "scatter re-draws until a non-degenerate 2D spread with 0.012 m between object footprints, else fails "
        "loud. Scoring checks full cube footprints using each cube's relative yaw. Envelope enforced "
        "statically (not per-pose camera/IK)."
    ),
    "seed_params": (
        "seed -> target colour + target-colour cube count + distractor colours + pad pose "
        "(pos+yaw) + full 2D supply scatter; scene seed -> pad size."
    ),
    "randomization_protocol": {
        "seeds": list(range(20)),
        "footprint_bounds": [*_GRASP_X, *_GRASP_Y],
        "clearance_m": _CLEARANCE,
        "min_span_xy": [_SPREAD_FLOOR, _SPREAD_FLOOR],
        "fixed_axes": {
            "count": "All eight cubes remain active; duplicate target colours make exactly-one selection meaningful.",
            "size": "A fixed 38 mm cube preserves the grasp geometry and simulator topology.",
            "reset_yaw": (
                "Cube orientation is irrelevant to the color-selection instruction; scoring supports planar rotation."
            ),
        },
    },
}
