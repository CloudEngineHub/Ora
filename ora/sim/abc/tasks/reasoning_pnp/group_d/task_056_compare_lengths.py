"""Align two same-colored bars in sampled comparison lanes, then move the sampled longer or shorter bar
wholly into the sampled result region.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import mujoco
import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_d.common import (
    BOUNDARY_BAND,
    SUPPLY_BOUNDS,
    SUPPORT_PEN,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    ScatterRandomizer,
    SceneDef,
    StageLatch,
    finish_instance,
    item_color_sets,
    line_marker_body,
    long_axis_yaw,
    marker_body,
    on_table,
    pose,
    sample_item_colors,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_d.scene_builder import build_scene_xml

STEM = "compare_lengths"
NAME = f"reasoning_pnp_d_{STEM}"

# --- geometry -------------------------------------------------------------
# Two bar lengths realised as two distinct bodies; the "long" body is always the
# longer one. The registry scene uses 120/90 mm; compiled scene variants draw the
# pair from ``_LENGTH_PAIRS_MM`` (differences of at least 20 mm).
_LONG_HALF = (0.060, 0.015, 0.0125)  # 120 x 30 x 25 mm (the longer bar)
_SHORT_HALF = (0.045, 0.015, 0.0125)  # 90 x 30 x 25 mm (the shorter bar)
_LENGTH_PAIRS_MM = (
    (120, 90),
    (100, 70),
    (110, 80),
    (130, 100),
    (120, 80),
    (130, 90),
    (100, 80),
    (110, 70),
    (105, 75),
    (115, 85),
    (125, 95),
)
_BAR_MASS = 0.08
_TARGETS = ("longer", "shorter")

_START_Y = -0.10
_LANE_A_CX = 0.45
_LANE_B_CX = 0.59
_LANE_HX = 0.030
_LANE_MARGIN_Y = 0.03  # comparison lanes run this far past the longer bar

# Result region: a distinct patch set well off both comparison lanes (towards +y
# in the lane frame), so moving a bar into it is a genuine transfer away from the
# start-line alignment. Sized to hold the longest variant bar aligned with world
# Y with band margin on every side.
_RESULT_CX = 0.52
_RESULT_CY = 0.27
_RESULT_HX = 0.04
_RESULT_HY = 0.075
_MIN_LANE_RESULT_GAP = 0.02

LONG_JOINT = f"s30d_{STEM}_long_joint"
SHORT_JOINT = f"s30d_{STEM}_short_joint"
_LONG_BODY = f"s30d_{STEM}_long"
_SHORT_BODY = f"s30d_{STEM}_short"
_LANE_GEOM = "s30d_mk_cmp_laneA_g"

_REFERENCE_SETTLE_SECONDS = 0.5
_MAX_DRIFT_M = 0.003
_YAW_MAX = float(np.deg2rad(5.0))
_ALIGN_TOL = 0.003  # near-end to start-line tolerance (m)

# Supply nominals (both bars clear of the lanes and the result patch at reset;
# scatter varies per seed and can make the shorter bar appear to reach farther).
_LONG_SUPPLY = (0.47, -0.30)
_SHORT_SUPPLY = (0.60, -0.30)

_LANE_HALF_Y = _LONG_HALF[0] + _LANE_MARGIN_Y  # registry comparison-lane half-length


@dataclass(frozen=True)
class ExplicitOptions:
    """Exact choices for the compiled scene and every randomized episode dimension.

    Numeric positions are metres; start/result Y are in the measurement frame.
    Supply poses are world-frame XY and yaw degrees. Native footprint bounds,
    destination exclusion, fixture clearance and two-axis spread still apply.
    """

    length_pair_mm: tuple[int, int] = (120, 90)
    target: str = "longer"
    direction: int = 1
    color: str = "blue"
    start_y_frame: float = -0.10
    lane_a_x: float = 0.45
    lane_b_x: float = 0.59
    result_x: float = 0.52
    result_y_frame: float = 0.27
    long_x: float = 0.445
    long_y: float = -0.32
    long_yaw_deg: float = 90.0
    short_x: float = 0.60
    short_y: float = -0.20
    short_yaw_deg: float = 90.0

    def __post_init__(self) -> None:
        if tuple(self.length_pair_mm) not in _LENGTH_PAIRS_MM:
            raise ValueError(f"length_pair_mm must be one of {_LENGTH_PAIRS_MM}")
        if self.target not in _TARGETS or self.direction not in (-1, 1):
            raise ValueError("target must be longer/shorter and direction must be +1/-1")
        if self.color not in explicit_option_schema()["color"]["choices"]:
            raise ValueError("color must be a native look-alike-free bar color")
        for name, spec in explicit_option_schema().items():
            if "minimum" in spec:
                value = getattr(self, name)
                if not np.isfinite(value) or not spec["minimum"] <= value <= spec["maximum"]:
                    raise ValueError(f"{name} must be within [{spec['minimum']}, {spec['maximum']}]")
        high = min(
            0.02,
            self.result_y_frame
            - _RESULT_HY
            - _MIN_LANE_RESULT_GAP
            - 2 * (self.length_pair_mm[0] / 2000 + _LANE_MARGIN_Y),
        )
        if self.start_y_frame > high and not np.isclose(self.start_y_frame, high, rtol=0.0, atol=1e-12):
            raise ValueError(f"start_y_frame must be <= {high:g} for the selected length and result Y")


def explicit_option_schema() -> dict[str, dict[str, Any]]:
    """Enumerate all categorical choices and exact continuous control bounds."""
    result = {
        "length_pair_mm": {"choices": list(_LENGTH_PAIRS_MM), "stage": "compiled scene"},
        "target": {"choices": list(_TARGETS), "stage": "reset"},
        "direction": {"choices": [-1, 1], "stage": "reset"},
        "color": {"choices": [c[0] for c in item_color_sets(1, exclude=("green", "amber", "slate"))], "stage": "reset"},
    }
    for name, low, high, units in (
        ("start_y_frame", -0.12, 0.02, "m"),
        ("lane_a_x", 0.44, 0.46, "m"),
        ("lane_b_x", 0.58, 0.60, "m"),
        ("result_x", 0.49, 0.56, "m"),
        ("result_y_frame", 0.24, 0.30, "m"),
        ("long_x", SUPPLY_BOUNDS[0], SUPPLY_BOUNDS[1], "m"),
        ("long_y", SUPPLY_BOUNDS[2], SUPPLY_BOUNDS[3], "m"),
        ("long_yaw_deg", -180.0, 180.0, "degrees"),
        ("short_x", SUPPLY_BOUNDS[0], SUPPLY_BOUNDS[1], "m"),
        ("short_y", SUPPLY_BOUNDS[2], SUPPLY_BOUNDS[3], "m"),
        ("short_yaw_deg", -180.0, 180.0, "degrees"),
    ):
        result[name] = {"minimum": low, "maximum": high, "units": units, "stage": "reset"}
    return result


def _layout(seed: int, lane_half_y: float) -> tuple[float, float, float, float, float, int, str]:
    """Return ``(start_y, lane_a_x, lane_b_x, result_x, result_y, direction, target)``.

    ``target`` cycles with ``seed % 2``. Other seeds draw the lane frame, the
    measuring direction (lanes grow towards +y or -y from the start line, with the
    result region beyond their far end) and translations from a seeded generator.
    """
    target = _TARGETS[int(seed) % 2]
    if seed == 0:
        return _START_Y, _LANE_A_CX, _LANE_B_CX, _RESULT_CX, _RESULT_CY, 1, target
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 56]))
    result_x = float(rng.uniform(0.49, 0.56))
    result_y = float(rng.uniform(0.24, 0.30))
    start_hi = min(0.02, result_y - _RESULT_HY - _MIN_LANE_RESULT_GAP - 2 * lane_half_y)
    start_y = float(rng.uniform(-0.12, start_hi))
    lane_a = float(rng.uniform(0.44, 0.46))
    lane_b = float(rng.uniform(0.58, 0.60))
    direction = 1 if rng.integers(2) else -1
    return direction * start_y, lane_a, lane_b, result_x, direction * result_y, direction, target


def _scene(long_half=_LONG_HALF, short_half=_SHORT_HALF) -> SceneDef:
    lane_half_y = long_half[0] + _LANE_MARGIN_Y
    boxes = (
        Box(_LONG_BODY, LONG_JOINT, long_half, "blue", _BAR_MASS, _LONG_SUPPLY),
        Box(_SHORT_BODY, SHORT_JOINT, short_half, "blue", _BAR_MASS, _SHORT_SUPPLY),
    )
    lane_cy = _START_Y + lane_half_y
    markers = marker_body("cmp_laneA", (_LANE_A_CX, lane_cy), (_LANE_HX, lane_half_y), "slate")
    markers += marker_body("cmp_laneB", (_LANE_B_CX, lane_cy), (_LANE_HX, lane_half_y), "slate")
    markers += line_marker_body(
        "cmp_start",
        (0.52, _START_Y),
        along="x",
        length=0.22,
        color="amber",
    )
    markers += marker_body("cmp_result", (_RESULT_CX, _RESULT_CY), (_RESULT_HX, _RESULT_HY), "green")
    return SceneDef(STEM, f"yam_reasoning_pnp_d_{STEM}", boxes, markers)


SCENE: SceneDef = _scene()


def scene_for_seed(seed: int) -> SceneDef:
    """Compiled scene variant ``seed``: one bar-length pair, chosen independently of the ``seed % 2`` target."""
    long_mm, short_mm = _LENGTH_PAIRS_MM[(int(seed) // 2) % len(_LENGTH_PAIRS_MM)]
    return _scene(
        (long_mm / 2000.0, _LONG_HALF[1], _LONG_HALF[2]),
        (short_mm / 2000.0, _SHORT_HALF[1], _SHORT_HALF[2]),
    )


def compiled_halves(model: Any) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Read ``(long_half, short_half)`` back from a compiled scene.

    Raises:
        ValueError: If the "long" bar is not longer, the cross-sections differ, or
            the lanes do not match the longer bar.
    """
    long_half = tuple(float(v) for v in model.geom(f"{_LONG_BODY}_col").size)
    short_half = tuple(float(v) for v in model.geom(f"{_SHORT_BODY}_col").size)
    if not long_half[0] > short_half[0] or not np.allclose(long_half[1:], short_half[1:]):
        raise ValueError(
            f"compare_lengths needs a longer and a shorter bar of one cross-section: {long_half}, {short_half}"
        )
    if not np.isclose(float(model.geom(_LANE_GEOM).size[1]), long_half[0] + _LANE_MARGIN_Y):
        raise ValueError("compare_lengths lanes do not match the compiled longer bar")
    if long_half[0] + BOUNDARY_BAND > _RESULT_HY:
        raise ValueError("compare_lengths result region cannot hold the compiled longer bar")
    return long_half, short_half


def instance(
    seed: int,
    halves: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
    *,
    options: ExplicitOptions | None = None,
) -> Instance:
    """Seeded instance for compiled bar ``halves = (long_half, short_half)`` (registry scene by default)."""
    long_half, short_half = halves if halves is not None else (_LONG_HALF, _SHORT_HALF)
    lane_half_y = long_half[0] + _LANE_MARGIN_Y
    start_y, lane_a_cx, lane_b_cx, result_cx, result_cy, direction, target = _layout(seed, lane_half_y)
    if options is not None:
        if not np.allclose([long_half[0] * 2000, short_half[0] * 2000], options.length_pair_mm):
            raise ValueError("explicit length_pair_mm does not match the compiled model")
        start_y, lane_a_cx, lane_b_cx = options.direction * options.start_y_frame, options.lane_a_x, options.lane_b_x
        result_cx, result_cy = options.result_x, options.direction * options.result_y_frame
        direction, target = options.direction, options.target
    z = z_on_table(long_half[2])
    aligned_long_cy = start_y + direction * long_half[0]  # longer bar's near end at the start line (lane A)
    short_cy = start_y + direction * short_half[0]  # shorter bar's near end at the start line (lane B)
    lane_cy = start_y + direction * lane_half_y
    mid_x = (lane_a_cx + lane_b_cx) / 2.0
    moved, kept = (LONG_JOINT, SHORT_JOINT) if target == "longer" else (SHORT_JOINT, LONG_JOINT)

    # The evaluator records the alignment latch when both bars meet the shared start line.
    prestage = {
        LONG_JOINT: pose(lane_a_cx, aligned_long_cy, z, yaw=np.pi / 2),
        SHORT_JOINT: pose(lane_b_cx, short_cy, z, yaw=np.pi / 2),
    }
    # Reference (final): the requested bar transferred wholly into the separate
    # result patch, the other bar still aligned in its lane. This no longer
    # satisfies stage-1 instantaneously, so the latch must already be recorded.
    ref = {kept: dict(prestage[kept]), moved: pose(result_cx, result_cy, z, yaw=np.pi / 2)}
    prompt = (
        "Two blue bars have different lengths. First slide both bars so their near ends meet the amber "
        "start line, one bar in each slate lane, with their axes running straight along the lanes, and let go "
        f"to compare them. Then move the {target} bar fully into the green result box and leave the other bar "
        "aligned at the start line in its lane. Let go and keep both bars resting on the table."
    )
    goal = {
        "kind": "compare_lengths",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "stage_seconds": 0.0,
        "max_drift_m": _MAX_DRIFT_M,
        "target": target,
        "moved_joint": moved,
        "kept_joint": kept,
        "direction": int(direction),
        "start_y": float(start_y),
        "lane_a_cx": float(lane_a_cx),
        "lane_b_cx": float(lane_b_cx),
        "lane_hx": _LANE_HX,
        "long_half": [float(v) for v in long_half],
        "short_half": [float(v) for v in short_half],
        "result_center": [float(result_cx), float(result_cy)],
        "result_half": [_RESULT_HX, _RESULT_HY],
        "align_tol_m": _ALIGN_TOL,
        "placement_tol_m": 0.0,
        "yaw_max_rad": _YAW_MAX,
        "table_top_z": TABLE_TOP_Z,
        "marker_layout": {
            "s30d_mk_cmp_laneA": [float(lane_a_cx), float(lane_cy)],
            "s30d_mk_cmp_laneB": [float(lane_b_cx), float(lane_cy)],
            "s30d_ln_cmp_start": [float(mid_x), float(start_y)],
            "s30d_mk_cmp_result": [float(result_cx), float(result_cy)],
        },
        "prestage_reference_poses": [
            {j: {"pos": list(p["pos"]), "quat": list(p["quat"])} for j, p in prestage.items()}
        ],
    }
    if options is not None:
        goal["explicit_options"] = asdict(options)
    return finish_instance(
        Instance(NAME, int(seed), prompt, goal, ref),
        SCENE,
        regions=(
            ((lane_a_cx, lane_cy), (_LANE_HX, lane_half_y)),
            ((lane_b_cx, lane_cy), (_LANE_HX, lane_half_y)),
            ((result_cx, result_cy), (_RESULT_HX, _RESULT_HY)),
        ),
        marker_colors=("green", "amber", "slate"),
        color_assignment=(
            {"blue": options.color}
            if options is not None
            else sample_item_colors(seed, ("blue",), exclude=("green", "amber", "slate"), salt=556)
        ),
    )


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("align_tol_m", "placement_tol_m")
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return (LONG_JOINT, SHORT_JOINT)

    def _configure(self, goal: dict[str, Any]) -> None:
        long_half, short_half = compiled_halves(self.model)
        if not (np.allclose(goal["long_half"], long_half) and np.allclose(goal["short_half"], short_half)):
            raise ValueError("compare_lengths goal bar sizes do not match the compiled bars")
        joints = self.object_joints()
        self._moved = joints.index(goal["moved_joint"])
        self._kept = joints.index(goal["kept_joint"])
        if {self._moved, self._kept} != {0, 1} or goal["moved_joint"] != (
            LONG_JOINT if goal["target"] == "longer" else SHORT_JOINT
        ):
            raise ValueError("compare_lengths goal must move the requested bar and keep the other")
        # Scoring runs in the lane frame: the lanes grow towards +y from the start line.
        self._direction = int(goal["direction"])
        self._start_y = self._direction * float(goal["start_y"])
        self._lane_a_cx = float(goal["lane_a_cx"])
        self._lane_b_cx = float(goal["lane_b_cx"])
        self._lane_hx = float(goal["lane_hx"])
        self._half_x = np.array([float(goal["long_half"][0]), float(goal["short_half"][0])])
        self._bar_hy = float(goal["long_half"][1])
        self._bar_hz = float(goal["long_half"][2])
        self._result_cx = float(goal["result_center"][0])
        self._result_cy = self._direction * float(goal["result_center"][1])
        self._result_hx = float(goal["result_half"][0])
        self._result_hy = float(goal["result_half"][1])
        self._align_tol = float(goal["align_tol_m"])
        self._yaw_max = float(goal["yaw_max_rad"])
        self._table_z = float(goal["table_top_z"])
        self._band = BOUNDARY_BAND
        self._placement_tol = float(goal["placement_tol_m"])
        self.reset(nworld=self._nworld)

    def reset(self, *, nworld: int = 1) -> None:
        super().reset(nworld=nworld)
        self._stage = StageLatch(nworld)
        self._kept_lane = np.full(nworld, -1, dtype=np.int64)

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        half = np.column_stack((self._half_x, np.full(2, self._bar_hy), np.full(2, self._bar_hz)))
        valid = np.array(
            [
                self._placement_nonpenetrating(p, yaw, half, quats=quat)
                for p, quat, yaw in zip(positions, quats, yaws, strict=True)
            ]
        )
        if self._placement_is_tier:
            w, x, y, z = np.moveaxis(quats, -1, 0)
            vertical_axes = np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=-1)
            lowest_corner = positions[..., 2] - (np.abs(vertical_axes) * half).sum(axis=-1)
            valid &= lowest_corner >= self._table_z - SUPPORT_PEN
        positions = positions.copy()
        positions[..., 1] *= self._direction
        yaws = self._direction * yaws
        axis = long_axis_yaw(yaws)  # (B, 2): long, short
        near = positions[..., 1] - self._half_x * np.cos(axis)
        released_on_table = on_table(positions[..., 2], self._bar_hz, self._table_z) & ~grasped
        on_tab = released_on_table & valid
        straight = np.abs(axis) < self._yaw_max
        extent_x = self._half_x * np.abs(np.sin(axis)) + self._bar_hy * np.abs(np.cos(axis))
        in_lane_a = np.abs(positions[..., 0] - self._lane_a_cx) + extent_x <= self._lane_hx + self._placement_tol
        in_lane_b = np.abs(positions[..., 0] - self._lane_b_cx) + extent_x <= self._lane_hx + self._placement_tol
        alignment_error = np.abs(near - self._start_y)
        aligned = alignment_error <= self._align_tol

        separate_lanes = (in_lane_a[:, 0] & in_lane_b[:, 1]) | (in_lane_b[:, 0] & in_lane_a[:, 1])
        stage_now = (
            aligned.all(axis=1)
            & straight.all(axis=1)
            & separate_lanes
            & on_tab.all(axis=1)
            & released
            & valid.all(axis=1)
        )
        k, m = self._kept, self._moved
        recorded_lane = ((self._kept_lane == 0) & in_lane_a[:, k]) | ((self._kept_lane == 1) & in_lane_b[:, k])
        kept_aligned = aligned[:, k] & straight[:, k] & recorded_lane
        disturbed = self._stage.reached & ~(kept_aligned & released_on_table[:, k])
        self._stage.reached[disturbed] = False

        assignment = np.where(in_lane_a[:, k], 0, 1)
        record = stage_now & ~self._stage.reached
        self._kept_lane[record] = assignment[record]
        reached = self._stage.advance(stage_now)

        extent_y = self._half_x[m] * np.abs(np.cos(axis[:, m])) + self._bar_hy * np.abs(np.sin(axis[:, m]))
        result_excess_x = np.maximum(
            np.abs(positions[:, m, 0] - self._result_cx) + extent_x[:, m] - self._result_hx + self._band, 0.0
        )
        result_excess_y = np.maximum(
            np.abs(positions[:, m, 1] - self._result_cy) + extent_y - self._result_hy + self._band, 0.0
        )
        result_error = np.hypot(result_excess_x, result_excess_y)
        moved_in_result = result_error <= self._placement_tol
        recorded_lane = ((self._kept_lane == 0) & in_lane_a[:, k]) | ((self._kept_lane == 1) & in_lane_b[:, k])
        kept_still_aligned = aligned[:, k] & straight[:, k] & recorded_lane

        goal_now = reached & moved_in_result & kept_still_aligned & on_tab.all(axis=1) & released & valid.all(axis=1)
        retained = reached & on_tab[:, k]
        shaping = 0.5 * retained + 0.5 * (retained & moved_in_result & kept_still_aligned & on_tab[:, m])
        return (
            goal_now,
            shaping,
            {
                "alignment_error_m": alignment_error.copy(),
                "result_error_m": np.maximum(result_error, 0.0),
                "placement_valid": valid.all(axis=1),
                "stage_reached": reached.copy(),
                "stage_observed": self._stage.reached.copy(),
                "kept_lane": self._kept_lane.copy(),
                "moved_in_result": moved_in_result.astype(bool),
            },
        )


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    def __init__(self, options: ExplicitOptions | None = None) -> None:
        super().__init__()
        self.explicit_options = options

    def clone(self) -> "Randomizer":
        return type(self)(self.explicit_options)

    @staticmethod
    def scene_xml(seed: int, *, options: ExplicitOptions | None = None) -> str:
        """Build a complete scene with the selected or sampled bar lengths."""
        if options is None:
            return build_scene_xml(scene_for_seed(seed))
        long_mm, short_mm = options.length_pair_mm
        return build_scene_xml(_scene((long_mm / 2000, *_LONG_HALF[1:]), (short_mm / 2000, *_SHORT_HALF[1:])))

    def make_instance(self, model: Any, seed: int) -> Instance:
        return instance(seed, compiled_halves(model), options=self.explicit_options)

    def randomize(self, model, data, seed=None, request=None):
        if self.explicit_options is None:
            return super().randomize(model, data, seed=seed, request=request)
        from abc_sim.randomization.core import RandomizationState

        from ora.sim.abc.tasks.reasoning_pnp.protocol import (
            _collision_geoms,
            _footprints_collide,
            _geom_footprint,
            object_footprints,
            polygons_overlap,
        )

        seed = 0 if seed is None else int(seed)
        inst = self.make_instance(model, seed)
        self.apply_scene(model, data, inst)
        options = self.explicit_options
        states = {}
        for joint, prefix in ((LONG_JOINT, "long"), (SHORT_JOINT, "short")):
            p = pose(
                getattr(options, f"{prefix}_x"),
                getattr(options, f"{prefix}_y"),
                z_on_table(_LONG_HALF[2]),
                yaw=np.deg2rad(getattr(options, f"{prefix}_yaw_deg")),
            )
            states[joint] = p
            adr = int(model.joint(joint).qposadr[0])
            data.qpos[adr : adr + 7] = [*p["pos"], *p["quat"]]
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        xy = np.array([p["pos"][:2] for p in states.values()])
        if np.any(np.ptp(xy, axis=0) < self.scatter_min_span):
            raise ValueError("supply bar centers must span at least 0.10 m on both X and Y")
        footprints = object_footprints(model, data, tuple(states))
        roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(j).id]]) for j in states}
        obstacles = [
            _geom_footprint(model, data, int(g))
            for g in _collision_geoms(model)
            if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
        ]
        xmin, xmax, ymin, ymax = self.supply_bounds(inst)
        regions = self.destination_regions(inst)
        placed = []
        for joint, items in footprints.items():
            for fp in items:
                if not np.all(
                    (fp.vertices[:, 0] >= xmin)
                    & (fp.vertices[:, 0] <= xmax)
                    & (fp.vertices[:, 1] >= ymin)
                    & (fp.vertices[:, 1] <= ymax)
                ):
                    raise ValueError(f"{joint}: entire rotated supply footprint must fit within {SUPPLY_BOUNDS}")
                if any(
                    polygons_overlap(fp.vertices, r.vertices(), clearance_m=self.scatter_clearance_m) for r in regions
                ):
                    raise ValueError(f"{joint}: supply footprint must clear all destination regions by 5 mm")
                if any(_footprints_collide(fp, other, self.scatter_clearance_m) for other in (*obstacles, *placed)):
                    raise ValueError(f"{joint}: supply footprint collides with a bar or fixture (5 mm clearance)")
                placed.append(fp)
        self._ensure_certified(model, inst)
        metadata = inst.to_metadata()
        metadata["sampling"] = {
            "mode": "explicit",
            "joints": list(states),
            "bounds": list(SUPPLY_BOUNDS),
            "clearance_m": self.scatter_clearance_m,
            "min_span_xy": list(self.scatter_min_span),
            "empty_regions": inst.goal["scatter_regions"],
        }
        return self.finalize_state(model, RandomizationState(seed=seed, object_states=states, metadata=metadata))


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "056",
    "source_spec_name": "Align and Compare Lengths",
    "max_chunks": 32,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Default placement profile uses 30/15/5 mm tiers with independent stage histories. "
        "Practical success uses the 30 mm tier; legacy retains 3 mm alignment and strict containment. "
        "Two stages. Stage (recorded immediately): both bars' near ends within the tier tolerance of "
        "the shared start line, one bar in each lane with either assignment, each yaw under 5 degrees, "
        "both released and table-supported. Final: the recorded stage AND the requested (physically "
        "longer or shorter) bar inside the result region within the tier tolerance AND the other bar "
        "still aligned in its "
        "recorded lane, both table-supported, all released. Moving the kept bar out of that alignment requires "
        "repeating the alignment stage. A requested-bar-in-result config that never recorded alignment fails."
    ),
    "reward_version": "reasoning_pnp_placement_v2",
    "placement_tiers_m": (0.030, 0.015, 0.005),
    "reward_definition": (
        "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Only released, supported, nonpenetrating objects contribute placement work; no additive reset bonuses. "
        "Default reasoning_pnp_placement_v2 sums native tier progress with weight 0.3 each; "
        "full precision scores 0.9. Alignment, lane footprint and result footprint use 30/15/5 mm tiers. "
        "Result-footprint distance is radial; start-line alignment and lane width remain "
        "independent one-dimensional checks. "
        "Recorded alignment credit persists while the requested bar moves; disturbing or regrasping the kept bar "
        "revokes it. Completion retains order, support, release and orientation requirements."
    ),
    "simplifications": (
        "Two bars of one cross-section; 120/90 mm in the registry scene and eight length pairs with "
        "differences of 20-40 mm in compiled scene variants. Both share one sampled color so color cannot "
        "reveal the answer. Per seed, the prompt asks for the longer or the shorter bar; the lane frame "
        "(measuring towards +y or -y), marker translations and supply placements vary."
    ),
    "seed_params": (
        "Independent per-seed semantic parameters, visible color roles, continuous welded-marker "
        "translations, and full-area footprint-aware supply scatter; fixed topology."
    ),
    "randomization_protocol": {
        "colors": "one look-alike-free color shared by both bars, drawn per seed (sample_item_colors)",
        "topology": (
            "fixed bodies and joints; the two bar lengths are one of 8 length pairs per compiled scene seed "
            "(120/90, 100/70, 110/80, 130/100, 120/80, 130/90, 100/80, 110/70 mm)"
        ),
    },
}
