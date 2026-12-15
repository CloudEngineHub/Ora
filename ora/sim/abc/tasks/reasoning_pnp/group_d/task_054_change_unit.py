"""Represent a span with long bars and then short bars in two sampled lanes. Neighboring end faces must
meet in both planar dimensions.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_d.common import (
    SUPPLY_BOUNDS,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    ScatterRandomizer,
    SceneDef,
    StageLatch,
    finish_instance,
    flat_on_table,
    fully_inside_rect,
    fully_outside_rect,
    item_color_sets,
    line_marker_body,
    long_axis_yaw,
    marker_body,
    pose,
    sample_item_colors,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_d.scene_builder import build_scene_xml

STEM = "change_unit"
NAME = f"reasoning_pnp_d_{STEM}"

# --- geometry -------------------------------------------------------------
_LONG_HALF = (0.04, 0.015, 0.0125)  # registry: 80 x 30 x 25 mm bars
_SHORT_HALF = (0.02, 0.015, 0.0125)  # registry: 40 x 30 x 25 mm bars
_LONG_MASS = 0.06
_SHORT_MASS = 0.03
_N_LONG = 3  # pool of long bars (needed + spares)
_N_SHORT = 6  # pool of short bars (needed + spares)

# Compiled unit pairs ``(long_mm, short_mm)``. The span equals two long bars, and a
# whole number of short bars (fewer than the pool) tiles it.
_UNIT_PAIRS_MM = (
    (80, 40),
    (90, 60),
    (60, 40),
    (100, 50),
    (90, 45),
    (75, 50),
    (100, 40),
    (84, 42),
    (88, 44),
    (92, 46),
    (96, 48),
)
_N_LONG_NEEDED = 2

# Shared start line and target line; two parallel lanes along Y. The start line,
# the measuring direction (+y or -y), which side each lane takes, and each lane's
# transverse x vary per seed; the span and the bar inventory are compiled, so the
# lane markers keep their compiled size and are merely reposed to match the goal.
_SPAN = 0.160
_START_Y = -0.10
_END_Y = _START_Y + _SPAN
_LANE_LONG_X = 0.45
_LANE_SHORT_X = 0.59
_LANE_MARGIN_Y = 0.01
_LANE_HALF_Y = _SPAN / 2.0 + _LANE_MARGIN_Y
_LANE_CENTER_Y = (_START_Y + _END_Y) / 2.0
_LANE_HALF_X = 0.022
_LINE_LEN = 0.22
# Every sampled lane lies in this y window, clear of the spare reference poses.
_LANE_Y_WINDOW = (-0.235, 0.215)
_LANE_X_RANGES = ((0.44, 0.46), (0.58, 0.60))


def _layout(seed: int, span: float) -> tuple[float, float, float, int]:
    """Return ``(start_y, long_lane_x, short_lane_x, direction)`` for a span of ``span``."""
    if seed == 0:
        return _START_Y, _LANE_LONG_X, _LANE_SHORT_X, 1
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 54]))
    lane_len = span + 2 * _LANE_MARGIN_Y
    lane_lo = float(rng.uniform(_LANE_Y_WINDOW[0], _LANE_Y_WINDOW[1] - lane_len))
    direction = 1 if rng.integers(2) else -1
    start_y = lane_lo + _LANE_MARGIN_Y if direction > 0 else lane_lo + lane_len - _LANE_MARGIN_Y
    near, far = (float(rng.uniform(*band)) for band in _LANE_X_RANGES)
    long_x, short_x = (far, near) if rng.integers(2) else (near, far)
    return start_y, long_x, short_x, direction


# Reachable, separated supply poses (below the lanes in y for long bars, above for short bars).
_LONG_SUPPLY_XY = ((0.44, -0.30), (0.52, -0.30), (0.60, -0.30))
_SHORT_SUPPLY_XY = tuple((x, y) for y in (0.25, 0.34) for x in (0.44, 0.52, 0.60))

LONG_JOINTS = tuple(f"s30d_{STEM}_l{k}_joint" for k in range(_N_LONG))
SHORT_JOINTS = tuple(f"s30d_{STEM}_s{k}_joint" for k in range(_N_SHORT))
_LONG_BODIES = tuple(f"s30d_{STEM}_l{k}" for k in range(_N_LONG))
_SHORT_BODIES = tuple(f"s30d_{STEM}_s{k}" for k in range(_N_SHORT))
_LANE_GEOMS = ("s30d_mk_cu_lane_long_g", "s30d_mk_cu_lane_short_g")

_X_BAND_M = _LANE_HALF_X  # full transverse footprint must fit the visible lane
_YAW_TOL_RAD = np.deg2rad(5.0)
_END_TOL_M = 0.003  # start/endpoint alignment tolerance
_GAP_TOL_M = 0.002  # max inter-bar gap
_OVERLAP_TOL_M = 0.002  # max (negative gap) overlap allowed
_REFERENCE_SETTLE_SECONDS = 0.5
_MAX_DRIFT_M = 0.003
_MARKER_COLORS = ("green", "amber", "slate", "red")


ORIGINAL_PROMPT = (
    "A slate start line and a red target line mark two lanes. First fill the green lane with long purple "
    "bars laid end to end from the start line to the target line. Then, keeping the long bars in place, fill "
    "the amber lane with short blue bars laid end to end from the start line to the same target line. Extra "
    "bars are provided; leave the extras outside both lanes. Let go and keep every bar resting flat on the "
    "table."
)


def _scene(long_half=_LONG_HALF, short_half=_SHORT_HALF) -> SceneDef:
    span = _N_LONG_NEEDED * 2 * long_half[0]
    lane_half_y = span / 2.0 + _LANE_MARGIN_Y
    lane_cy = _START_Y + span / 2.0
    boxes = [
        Box(_LONG_BODIES[k], LONG_JOINTS[k], long_half, "purple", _LONG_MASS, _LONG_SUPPLY_XY[k])
        for k in range(_N_LONG)
    ]
    boxes += [
        Box(_SHORT_BODIES[k], SHORT_JOINTS[k], short_half, "blue", _SHORT_MASS, _SHORT_SUPPLY_XY[k])
        for k in range(_N_SHORT)
    ]
    markers = marker_body("cu_lane_long", (_LANE_LONG_X, lane_cy), (_LANE_HALF_X, lane_half_y), "green")
    markers += marker_body("cu_lane_short", (_LANE_SHORT_X, lane_cy), (_LANE_HALF_X, lane_half_y), "amber")
    markers += line_marker_body("cu_start", (0.52, _START_Y), along="x", length=_LINE_LEN, color="slate")
    markers += line_marker_body("cu_end", (0.52, _START_Y + span), along="x", length=_LINE_LEN, color="red")
    return SceneDef(STEM, f"yam_reasoning_pnp_d_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def scene_for_seed(seed: int) -> SceneDef:
    """Compiled scene variant ``seed``: one unit pair from ``_UNIT_PAIRS_MM``."""
    long_mm, short_mm = _UNIT_PAIRS_MM[int(seed) % len(_UNIT_PAIRS_MM)]
    return _scene(
        (long_mm / 2000.0, _LONG_HALF[1], _LONG_HALF[2]),
        (short_mm / 2000.0, _SHORT_HALF[1], _SHORT_HALF[2]),
    )


def compiled_units(model: Any) -> tuple[tuple[float, ...], tuple[float, ...], float]:
    """Read ``(long_half, short_half, span)`` back from a compiled scene.

    Raises:
        ValueError: If bars of one class differ, the lanes disagree, or the span
            is not tiled by two long bars and a whole number of short bars.
    """
    halves = []
    for bodies in (_LONG_BODIES, _SHORT_BODIES):
        sizes = {tuple(float(v) for v in model.geom(f"{body}_col").size) for body in bodies}
        if len(sizes) != 1:
            raise ValueError(f"change_unit bars of one class must share a size, got {sorted(sizes)}")
        halves.append(sizes.pop())
    lane_half_y = {float(model.geom(name).size[1]) for name in _LANE_GEOMS}
    if len(lane_half_y) != 1:
        raise ValueError("change_unit lanes must share one length")
    span = 2.0 * (lane_half_y.pop() - _LANE_MARGIN_Y)
    long_half, short_half = halves
    if not np.isclose(span, _N_LONG_NEEDED * 2 * long_half[0]):
        raise ValueError(f"span {span} is not {_N_LONG_NEEDED} long bars of half {long_half[0]}")
    n_short = span / (2 * short_half[0])
    if not np.isclose(n_short, round(n_short)) or not 0 < round(n_short) < _N_SHORT:
        raise ValueError(f"span {span} is not tiled by fewer than {_N_SHORT} short bars of half {short_half[0]}")
    return long_half, short_half, float(span)


def _lane_ref(
    start_y: float, lane_x: float, half_x: float, n: int, z: float, gap: float, direction: int = 1
) -> list[dict[str, list[float]]]:
    """End-to-end reference poses from the start line, with a tiny inter-bar gap."""

    poses = []
    y = half_x
    for _ in range(n):
        poses.append(pose(lane_x, start_y + direction * y, z, yaw=np.pi / 2))
        y += 2.0 * half_x + gap
    return poses


def instance(
    seed: int,
    units: tuple[tuple[float, ...], tuple[float, ...], float] | None = None,
    *,
    configuration: dict[str, Any] | None = None,
) -> Instance:
    """Seeded instance for compiled ``units = (long_half, short_half, span)`` (registry scene by default)."""
    long_half, short_half, span = units if units is not None else (_LONG_HALF, _SHORT_HALF, _SPAN)
    n_long = _N_LONG_NEEDED
    n_short = int(round(span / (2 * short_half[0])))
    start_y, long_x, short_x, direction = _layout(seed, span)
    if configuration is not None:
        config = validate_configuration(configuration)
        if not np.allclose([long_half[0] * 2000, short_half[0] * 2000], config["unit_pair_mm"]):
            raise ValueError("selected unit pair does not match the compiled scene")
        direction = config["direction"]
        start_y = config["lane_min_y"] + _LANE_MARGIN_Y + (span if direction < 0 else 0)
        long_x, short_x = config["near_x"], config["far_x"]
        if config["long_side"] == "far":
            long_x, short_x = short_x, long_x
    end_y = start_y + direction * span
    lane_center_y = start_y + direction * span / 2.0
    lane_half_y = span / 2.0 + _LANE_MARGIN_Y
    mid_x = (long_x + short_x) / 2.0

    # The first reference contains only the long representation. The final
    # reference adds the short representation while preserving the long bars.
    z = z_on_table(long_half[2])
    ref: dict[str, dict[str, list[float]]] = {}
    long_poses = _lane_ref(start_y, long_x, long_half[0], n_long, z, gap=0.0005, direction=direction)
    for k in range(_N_LONG):
        ref[LONG_JOINTS[k]] = (
            long_poses[k] if k < n_long else pose(_LONG_SUPPLY_XY[k][0], _LONG_SUPPLY_XY[k][1], z, yaw=np.pi / 2)
        )
    short_poses = _lane_ref(start_y, short_x, short_half[0], n_short, z, gap=0.0005, direction=direction)
    for k in range(_N_SHORT):
        ref[SHORT_JOINTS[k]] = (
            short_poses[k] if k < n_short else pose(_SHORT_SUPPLY_XY[k][0], _SHORT_SUPPLY_XY[k][1], z, yaw=np.pi / 2)
        )
    prestage = deepcopy(ref)
    for k, joint in enumerate(SHORT_JOINTS):
        prestage[joint] = pose(*_SHORT_SUPPLY_XY[k], z, yaw=np.pi / 2)

    prompt = ORIGINAL_PROMPT
    goal = {
        "kind": "change_unit",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "stage_seconds": 0.0,
        "max_drift_m": _MAX_DRIFT_M,
        "direction": int(direction),
        "span_m": float(span),
        "start_y": float(start_y),
        "end_y": float(end_y),
        "lane_long_x": float(long_x),
        "lane_short_x": float(short_x),
        "long_half": [float(v) for v in long_half],
        "short_half": [float(v) for v in short_half],
        "n_long": n_long,
        "n_short": n_short,
        "x_band_m": _X_BAND_M,
        "lane_half_y": float(lane_half_y),
        "yaw_tol_rad": float(_YAW_TOL_RAD),
        "flat_tol_rad": float(_YAW_TOL_RAD),
        "end_tol_m": _END_TOL_M,
        "gap_tol_m": _GAP_TOL_M,
        "overlap_tol_m": _OVERLAP_TOL_M,
        "table_top_z": TABLE_TOP_Z,
        "prestage_reference_poses": [prestage],
        "marker_layout": {
            "s30d_mk_cu_lane_long": [float(long_x), float(lane_center_y)],
            "s30d_mk_cu_lane_short": [float(short_x), float(lane_center_y)],
            "s30d_ln_cu_start": [float(mid_x), float(start_y)],
            "s30d_ln_cu_end": [float(mid_x), float(end_y)],
        },
    }
    lane_half = (_LANE_HALF_X, lane_half_y)
    return finish_instance(
        Instance(NAME, int(seed), prompt, goal, ref),
        SCENE,
        regions=(((long_x, lane_center_y), lane_half), ((short_x, lane_center_y), lane_half)),
        marker_colors=_MARKER_COLORS,
        color_assignment=(
            {"purple": config["long_color"], "blue": config["short_color"]}
            if configuration is not None
            else sample_item_colors(seed, ("purple", "blue"), exclude=_MARKER_COLORS, salt=540)
        ),
    )


def configuration_schema() -> dict[str, Any]:
    """Return the finite choices and continuous domains used by explicit generation."""
    pairs = item_color_sets(2, exclude=_MARKER_COLORS)
    return {
        "unit_pairs_mm": [list(pair) for pair in _UNIT_PAIRS_MM],
        "directions": [-1, 1],
        "long_sides": ["near", "far"],
        "colors": sorted({color for pair in pairs for color in pair}),
        "color_pairs": [list(pair) for pair in pairs],
        "near_x": list(_LANE_X_RANGES[0]),
        "far_x": list(_LANE_X_RANGES[1]),
        "lane_y_window": list(_LANE_Y_WINDOW),
        "lane_margin_y": _LANE_MARGIN_Y,
        "supply_bounds": list(SUPPLY_BOUNDS),
        "supply_yaw": [-float(np.pi), float(np.pi)],
        "supply_joints": list(LONG_JOINTS + SHORT_JOINTS),
        "clearance_m": Randomizer.scatter_clearance_m,
        "minimum_spread_m": list(Randomizer.scatter_min_span),
    }


def validate_configuration(configuration: dict[str, Any]) -> dict[str, Any]:
    """Validate exact explicit choices; reject invalid values without resampling."""
    config = deepcopy(configuration)
    expected = {
        "unit_pair_mm",
        "direction",
        "long_side",
        "near_x",
        "far_x",
        "lane_min_y",
        "long_color",
        "short_color",
        "supplies",
    }
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError(f"configuration requires exactly {sorted(expected)}")
    if not isinstance(config["unit_pair_mm"], (list, tuple)) or tuple(config["unit_pair_mm"]) not in _UNIT_PAIRS_MM:
        raise ValueError(f"unit_pair_mm must be one of {_UNIT_PAIRS_MM}")
    if type(config["direction"]) is not int or config["direction"] not in (-1, 1):
        raise ValueError("direction must be -1 or +1")
    if config["long_side"] not in ("near", "far"):
        raise ValueError("long_side must be near or far")
    allowed_colors = item_color_sets(2, exclude=_MARKER_COLORS)
    if not any(set(pair) == {config["long_color"], config["short_color"]} for pair in allowed_colors):
        raise ValueError("long/short colors must be distinct, non-marker and non-look-alike native colors")

    def bounded(value, low, high, name):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError(f"{name} must be finite in [{low}, {high}]")

    bounded(config["near_x"], *_LANE_X_RANGES[0], "near_x")
    bounded(config["far_x"], *_LANE_X_RANGES[1], "far_x")
    span = 2 * config["unit_pair_mm"][0] / 1000
    bounded(
        config["lane_min_y"], _LANE_Y_WINDOW[0], round(_LANE_Y_WINDOW[1] - span - 2 * _LANE_MARGIN_Y, 12), "lane_min_y"
    )
    supplies = config["supplies"]
    if not isinstance(supplies, dict) or set(supplies) != set(LONG_JOINTS + SHORT_JOINTS):
        raise ValueError("supplies must specify x, y and yaw for all nine named bars")
    for joint, values in supplies.items():
        if not isinstance(values, dict) or set(values) != {"x", "y", "yaw"}:
            raise ValueError(f"{joint} requires exactly x, y, yaw")
        bounded(values["x"], *SUPPLY_BOUNDS[:2], f"{joint}.x")
        bounded(values["y"], *SUPPLY_BOUNDS[2:], f"{joint}.y")
        bounded(values["yaw"], -np.pi, np.pi, f"{joint}.yaw")
    return config


def scene_for_configuration(configuration: dict[str, Any]) -> SceneDef:
    """Compile the selected native unit pair independently of a random seed."""
    config = validate_configuration(configuration)
    long_mm, short_mm = config["unit_pair_mm"]
    return _scene((long_mm / 2000, *_LONG_HALF[1:]), (short_mm / 2000, *_SHORT_HALF[1:]))


def configuration_from_state(model: Any, state: Any) -> dict[str, Any]:
    """Export every native sampled choice for exact explicit regeneration."""
    goal = state.metadata["goal"]
    long_half, short_half, _ = compiled_units(model)
    config = {
        "unit_pair_mm": [round(long_half[0] * 2000), round(short_half[0] * 2000)],
        "direction": goal["direction"],
        "long_side": "near" if goal["lane_long_x"] < goal["lane_short_x"] else "far",
        "near_x": min(goal["lane_long_x"], goal["lane_short_x"]),
        "far_x": max(goal["lane_long_x"], goal["lane_short_x"]),
        "lane_min_y": min(goal["start_y"], goal["end_y"]) - _LANE_MARGIN_Y,
        "long_color": goal["object_colors"][LONG_JOINTS[0]],
        "short_color": goal["object_colors"][SHORT_JOINTS[0]],
        "supplies": {
            joint: {"x": p["pos"][0], "y": p["pos"][1], "yaw": float(2 * np.arctan2(p["quat"][3], p["quat"][0]))}
            for joint, p in state.object_states.items()
        },
    }
    return validate_configuration(config)


def _lane_contiguous(
    centers: np.ndarray,
    yaw: np.ndarray,
    half_x: float,
    start_y: float,
    end_y: float,
    end_tol: float,
    gap_tol: float,
    overlap_tol: float,
    *,
    lane_x: float | None = None,
) -> bool:
    """Whether sorted bar centres tile ``[start_y, end_y]`` end to end."""

    order = np.argsort(centers[:, 1])
    along = centers[order, 1]
    across = centers[order, 0]
    angles = yaw[order]
    near = along[0] - half_x * np.cos(angles[0])
    far = along[-1] + half_x * np.cos(angles[-1])
    near_ok = abs(near - start_y) <= end_tol
    far_ok = abs(far - end_y) <= end_tol
    gaps = along[1:] - half_x * np.cos(angles[1:]) - (along[:-1] + half_x * np.cos(angles[:-1]))
    lateral_gaps = across[1:] - half_x * np.sin(angles[1:]) - (across[:-1] + half_x * np.sin(angles[:-1]))
    if lane_x is not None:
        near_x = across[0] - half_x * np.sin(angles[0])
        far_x = across[-1] + half_x * np.sin(angles[-1])
        near_ok = np.hypot(near_x - lane_x, near - start_y) <= end_tol
        far_ok = np.hypot(far_x - lane_x, far - end_y) <= end_tol
        joins_ok = np.all(np.hypot(gaps, lateral_gaps) <= gap_tol)
        return bool(near_ok and far_ok and joins_ok and np.all(gaps >= -overlap_tol))
    gaps_ok = bool(np.all((gaps <= gap_tol) & (gaps >= -overlap_tol))) if gaps.size else True
    return bool(near_ok and far_ok and gaps_ok and np.all(np.abs(lateral_gaps) <= gap_tol))


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("end_tol_m", "gap_tol_m")
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return LONG_JOINTS + SHORT_JOINTS

    def reset(self, *, nworld: int = 1) -> None:
        super().reset(nworld=nworld)
        self._stage = StageLatch(nworld)
        self._stage_long_members = np.zeros((nworld, self._pool_long), dtype=bool)
        self._stage_long_positions = np.zeros((nworld, self._pool_long, 3))
        self._stage_long_axes = np.zeros((nworld, self._pool_long))

    def _configure(self, goal: dict[str, Any]) -> None:
        long_half, short_half, span = compiled_units(self.model)
        if not (
            np.allclose(goal["long_half"], long_half)
            and np.allclose(goal["short_half"], short_half)
            and np.isclose(goal["span_m"], span)
        ):
            raise ValueError("change_unit goal bar sizes or span do not match the compiled scene")
        # Scoring runs in the lane frame: y measured from the start line along the
        # measuring direction, so both chains always grow towards +y.
        self._direction = int(goal["direction"])
        self._start_y = float(goal["start_y"])
        self._end_y = self._start_y + float(goal["span_m"])
        self._lane_long_x = float(goal["lane_long_x"])
        self._lane_short_x = float(goal["lane_short_x"])
        self._long_half = np.asarray(goal["long_half"], dtype=np.float64)
        self._short_half = np.asarray(goal["short_half"], dtype=np.float64)
        self._n_long = int(goal["n_long"])
        self._n_short = int(goal["n_short"])
        self._x_band = float(goal["x_band_m"])
        self._lane_half = np.array([self._x_band, float(goal["lane_half_y"])])
        self._lane_center_y = (self._start_y + self._end_y) / 2.0
        self._yaw_tol = float(goal["yaw_tol_rad"])
        self._flat_tol = float(goal["flat_tol_rad"])
        self._end_tol = float(goal["end_tol_m"])
        self._gap_tol = float(goal["gap_tol_m"])
        self._overlap_tol = float(goal["overlap_tol_m"])
        self._table_z = float(goal["table_top_z"])

    def _in_lane(self, pos: np.ndarray, yaw: np.ndarray, half: np.ndarray, lane_x: float) -> np.ndarray:
        center = np.array([lane_x, self._lane_center_y])
        if self._placement_is_tier:
            # The precision budget is the Euclidean excess of the rotated
            # footprint beyond the ideal lane, including its start/end corners.
            cosine, sine = np.abs(np.cos(yaw)), np.abs(np.sin(yaw))
            extent = np.stack((half[0] * cosine + half[1] * sine, half[0] * sine + half[1] * cosine), axis=-1)
            ideal_half = np.array([half[1], (self._end_y - self._start_y) / 2])
            excess = np.maximum(np.abs(pos[:, :2] - center) + extent - ideal_half, 0.0)
            return np.linalg.norm(excess, axis=-1) <= self._end_tol
        return fully_inside_rect(pos[:, :2], half[:2], center, self._lane_half, band=0.0, yaw=yaw)

    def _outside_lane(self, pos: np.ndarray, yaw: np.ndarray, half: np.ndarray, lane_x: float) -> np.ndarray:
        return fully_outside_rect(
            pos[:, :2], half[:2], np.array([lane_x, self._lane_center_y]), self._lane_half, yaw=yaw
        )

    def _lane_valid(self, lane_pos, lane_yaw, lane_half, other_pos, other_yaw, other_half, lane_x, n) -> bool:
        in_lane = self._in_lane(lane_pos, lane_yaw, lane_half, lane_x)
        outside = self._outside_lane(lane_pos, lane_yaw, lane_half, lane_x)
        other_outside = self._outside_lane(other_pos, other_yaw, other_half, lane_x)
        if int(in_lane.sum()) != n or not bool((in_lane | outside).all()) or not bool(other_outside.all()):
            return False
        aligned_yaw = long_axis_yaw(lane_yaw[in_lane])
        if not bool(np.all(np.abs(aligned_yaw) <= self._yaw_tol)):
            return False
        return _lane_contiguous(
            lane_pos[in_lane],
            aligned_yaw,
            float(lane_half[0]),
            self._start_y,
            self._end_y,
            self._end_tol,
            self._gap_tol,
            self._overlap_tol,
            lane_x=lane_x if self._placement_is_tier else None,
        )

    def _end_contact_allowances(self, positions, yaws, supported):
        allowance = np.zeros((len(positions), len(positions)))
        for start, stop, half, lane_x in (
            (0, self._pool_long, self._long_half, self._lane_long_x),
            (self._pool_long, len(positions), self._short_half, self._lane_short_x),
        ):
            members = (
                np.flatnonzero(
                    self._in_lane(positions[start:stop], yaws[start:stop], half, lane_x) & supported[start:stop]
                )
                + start
            )
            order = members[np.argsort(positions[members, 1])]
            angles = long_axis_yaw(yaws[order])
            along, across = positions[order, 1], positions[order, 0]
            gaps = along[1:] - half[0] * np.cos(angles[1:]) - (along[:-1] + half[0] * np.cos(angles[:-1]))
            lateral = across[1:] - half[0] * np.sin(angles[1:]) - (across[:-1] + half[0] * np.sin(angles[:-1]))
            joined = (
                (gaps >= -self._overlap_tol - 1e-9)
                & (gaps <= self._gap_tol + 1e-9)
                & (np.abs(lateral) <= self._gap_tol + 1e-9)
                & (np.abs(angles[:-1]) <= self._yaw_tol)
                & (np.abs(angles[1:]) <= self._yaw_tol)
            )
            if self._placement_is_tier:
                joined &= np.hypot(gaps, lateral) <= self._gap_tol + 1e-9
            first, second = order[:-1][joined], order[1:][joined]
            allowance[first, second] = allowance[second, first] = self._overlap_tol
        return allowance

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        world_positions, world_yaws = positions, yaws
        positions = positions.copy()
        positions[..., 1] = self._start_y + self._direction * (positions[..., 1] - self._start_y)
        yaws = self._direction * yaws
        batch = positions.shape[0]
        stage1_ready = np.zeros(batch, bool)
        final_geom = np.zeros(batch, bool)
        long_ok_arr = np.zeros(batch, bool)
        short_ok_arr = np.zeros(batch, bool)
        long_members = np.zeros((batch, self._pool_long), bool)
        long_flat_on_table = flat_on_table(
            positions[:, : self._pool_long, 2],
            quats[:, : self._pool_long],
            float(self._long_half[2]),
            self._table_z,
            max_tilt_rad=self._flat_tol,
        )
        short_flat_on_table = flat_on_table(
            positions[:, self._pool_long :, 2],
            quats[:, self._pool_long :],
            float(self._short_half[2]),
            self._table_z,
            max_tilt_rad=self._flat_tol,
        )
        half = np.concatenate(
            (
                np.tile(self._long_half, (self._pool_long, 1)),
                np.tile(self._short_half, (len(SHORT_JOINTS), 1)),
            )
        )
        half[:, 0] -= self._overlap_tol / 2
        supported = np.concatenate((long_flat_on_table, short_flat_on_table), axis=1) & ~grasped
        for b in range(batch):
            eligible = self._placement_nonpenetrating(
                world_positions[b],
                world_yaws[b],
                half,
                quats=quats[b],
                xy_pen_max_m=self._end_contact_allowances(positions[b], yaws[b], supported[b]),
                xy_pen_axis=(0.0, float(self._direction)),
            )
            long_flat_on_table[b] &= eligible[: self._pool_long]
            short_flat_on_table[b] &= eligible[self._pool_long :]
        all_bars_flat_on_table = long_flat_on_table.all(axis=1) & short_flat_on_table.all(axis=1)
        long_eligible = long_flat_on_table & ~grasped[:, : self._pool_long]
        short_eligible = short_flat_on_table & ~grasped[:, self._pool_long :]
        long_complete = np.zeros(batch, bool)
        short_complete = np.zeros(batch, bool)
        for b in range(batch):
            long_pos, long_yaw = positions[b, : self._pool_long], yaws[b, : self._pool_long]
            short_pos, short_yaw = positions[b, self._pool_long :], yaws[b, self._pool_long :]
            long_ok = self._lane_valid(
                long_pos,
                long_yaw,
                self._long_half,
                short_pos,
                short_yaw,
                self._short_half,
                self._lane_long_x,
                self._n_long,
            )
            short_ok = self._lane_valid(
                short_pos,
                short_yaw,
                self._short_half,
                long_pos,
                long_yaw,
                self._long_half,
                self._lane_short_x,
                self._n_short,
            )
            long_ok_arr[b] = long_ok
            short_ok_arr[b] = short_ok
            long_complete[b] = self._lane_valid(
                long_pos[supported[b, : self._pool_long]],
                long_yaw[supported[b, : self._pool_long]],
                self._long_half,
                short_pos[supported[b, self._pool_long :]],
                short_yaw[supported[b, self._pool_long :]],
                self._short_half,
                self._lane_long_x,
                self._n_long,
            )
            short_complete[b] = self._lane_valid(
                short_pos[supported[b, self._pool_long :]],
                short_yaw[supported[b, self._pool_long :]],
                self._short_half,
                long_pos[supported[b, : self._pool_long]],
                long_yaw[supported[b, : self._pool_long]],
                self._long_half,
                self._lane_short_x,
                self._n_short,
            )
            short_members = self._in_lane(short_pos, short_yaw, self._short_half, self._lane_short_x)
            short_members &= supported[b, self._pool_long :]
            short_complete[b] &= bool((~short_members | short_eligible[b]).all())
            long_members[b] = self._in_lane(long_pos, long_yaw, self._long_half, self._lane_long_x)
            short_lane_empty = bool(
                self._outside_lane(short_pos, short_yaw, self._short_half, self._lane_short_x).all()
                and self._outside_lane(long_pos, long_yaw, self._long_half, self._lane_short_x).all()
            )
            stage1_ready[b] = long_ok and short_lane_empty and all_bars_flat_on_table[b] and released[b]
            final_geom[b] = long_ok and short_ok and all_bars_flat_on_table[b]

        long_positions = positions[:, : self._pool_long]
        long_axes = long_axis_yaw(yaws[:, : self._pool_long])
        stage_reference = (self._stage_long_members, self._stage_long_positions, self._stage_long_axes)
        kept = self._same_long_arrangement(long_members, long_positions, long_axes, long_eligible, stage_reference)
        # Moving a selected long bar requires demonstrating the long-only phase
        # again before the short representation can count.
        disturbed = self._stage.reached & ~kept
        self._stage.reached[disturbed] = False
        record = stage1_ready & ~self._stage.reached
        self._stage_long_members[record] = long_members[record]
        self._stage_long_positions[record] = long_positions[record]
        self._stage_long_axes[record] = long_axes[record]
        kept = self._same_long_arrangement(long_members, long_positions, long_axes, long_eligible, stage_reference)
        stage1_now = stage1_ready & kept
        reached = self._stage.advance(stage1_now)
        goal_now = final_geom & reached & kept & released

        shaping = np.clip(
            0.5 * reached + 0.5 * (reached & kept & long_complete & short_complete),
            0.0,
            1.0,
        )
        return (
            goal_now,
            shaping,
            {
                "long_valid": long_ok_arr.copy(),
                "short_valid": short_ok_arr.copy(),
                "stage1_reached": reached.copy(),
                "stage1_observed": self._stage.reached.copy(),
                "long_arrangement_preserved": (reached & kept).copy(),
                "all_bars_flat_on_table": all_bars_flat_on_table,
            },
        )

    def _same_long_arrangement(self, members, positions, axes, flat_supported, reference):
        selected, reference_positions, reference_axes = reference
        still = np.linalg.norm(positions - reference_positions, axis=2) <= self.max_drift_m
        same_axis = np.abs(axes - reference_axes) <= self._yaw_tol
        valid_bar = members & flat_supported & still & same_axis & (np.abs(axes) <= self._yaw_tol)
        preserved = (selected.sum(axis=1) == self._n_long) & (~selected | valid_bar).all(axis=1)
        # Retention belongs to the recorded long representation. Moving a short
        # bar or an unused long bar does not change that representation.
        for world in np.flatnonzero(preserved):
            preserved[world] = _lane_contiguous(
                positions[world, selected[world]],
                axes[world, selected[world]],
                float(self._long_half[0]),
                self._start_y,
                self._end_y,
                self._end_tol,
                self._gap_tol,
                self._overlap_tol,
                lane_x=self._lane_long_x if self._placement_is_tier else None,
            )
        return preserved

    @property
    def _pool_long(self) -> int:
        return len(LONG_JOINTS)


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    def randomize_explicit(self, model: Any, data: Any, configuration: dict[str, Any]):
        """Apply exact choices using native scatter geometry and replay metadata.

        Every bar footprint must fit the supply envelope, clear both destinations
        and collision fixtures by the native margin, and retain native XY spread.
        Invalid combinations raise ValueError rather than changing the choices.
        """
        import mujoco
        from abc_sim.randomization.core import RandomizationState

        from ora.sim.abc.tasks.reasoning_pnp.protocol import (
            _collision_geoms,
            _footprints_collide,
            _geom_footprint,
            _joint_root,
            object_footprints,
            polygons_overlap,
        )

        config = validate_configuration(configuration)
        inst = instance(0, compiled_units(model), configuration=config)
        self.apply_scene(model, data, inst)
        joints = LONG_JOINTS + SHORT_JOINTS
        trial = mujoco.MjData(model)
        trial.qpos[:] = data.qpos
        states = {}
        for joint in joints:
            _, adr = _joint_root(model, joint)
            selected = config["supplies"][joint]
            half = inst.goal["long_half"] if joint in LONG_JOINTS else inst.goal["short_half"]
            p = pose(selected["x"], selected["y"], z_on_table(half[2]), yaw=selected["yaw"])
            trial.qpos[adr : adr + 7] = [*p["pos"], *p["quat"]]
            states[joint] = p
        mujoco.mj_forward(model, trial)
        footprints = object_footprints(model, trial, joints)
        roots = {_joint_root(model, joint)[0] for joint in joints}
        obstacles = [
            _geom_footprint(model, trial, int(g))
            for g in _collision_geoms(model)
            if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
        ]
        regions = self.destination_regions(inst)
        xmin, xmax, ymin, ymax = self.supply_bounds(inst)
        placed = []
        for joint, pieces in footprints.items():
            for fp in pieces:
                v = fp.vertices
                if not np.all((v[:, 0] >= xmin) & (v[:, 0] <= xmax) & (v[:, 1] >= ymin) & (v[:, 1] <= ymax)):
                    raise ValueError(f"{joint}: entire rotated footprint must fit supply bounds")
                if any(
                    polygons_overlap(v, region.vertices(), clearance_m=self.scatter_clearance_m) for region in regions
                ):
                    raise ValueError(f"{joint}: supply footprint must clear both visible lanes by 5 mm")
                if any(_footprints_collide(fp, other, self.scatter_clearance_m) for other in (*obstacles, *placed)):
                    raise ValueError(f"{joint}: supply footprint collides with a bar or fixture within 5 mm clearance")
            placed.extend(pieces)
        xy = np.asarray([[s["x"], s["y"]] for s in config["supplies"].values()])
        if np.any(np.ptp(xy, axis=0) < self.scatter_min_span):
            raise ValueError("supplies must span at least 100 mm on both X and Y")
        self._ensure_certified(model, inst)
        data.qpos[:] = trial.qpos
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        metadata = inst.to_metadata()
        metadata["explicit_configuration"] = config
        return self.finalize_state(model, RandomizationState(seed=0, object_states=states, metadata=metadata))

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the variant's long and short bar lengths."""
        return build_scene_xml(scene_for_seed(seed))

    def make_instance(self, model: Any, seed: int) -> Instance:
        return instance(seed, compiled_units(model))


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "054",
    "source_spec_name": "Change the Measuring Unit",
    "max_chunks": 36,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Two-stage: first a valid long representation in the long lane (exactly two long bars, flat and "
        "table-supported, end to end with the near end at the start line and the far end at the target line "
        "within the default 30 mm coarse tolerance, with gaps and lateral end-face offsets at most "
        "30 mm radially and no wrong-unit intruders) is released "
        "while the short lane is empty. The selected long representation must remain valid, flat "
        "and table-supported throughout the short phase. Final success requires the same long bars preserved "
        "within 3 mm and BOTH representations valid simultaneously — long lane plus "
        "a short lane of exactly span / short-length short bars tiling the same start-to-target span. Every bar "
        "must rest flat within 5 degrees on the table, and spares must be wholly outside both lanes; all "
        "released. Short-first and final-only traces never complete the task; disturbing "
        "the selected long bars requires demonstrating the long-only phase again."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of native reset-normalized "
        "progress at 30/15/5 mm radial lane, endpoint and join tolerances. Each tier independently "
        "records the long-first stage; coarse completion defines success. Exact completion "
        "scores 0.9. Counts, orientation, release, support, overlap rejection and 3 mm "
        "long-bar retention remain required. Recorded long-stage credit persists while short or spare bars move; "
        "regrasping a recorded long bar revokes it. The explicit legacy profile retains strict tolerances."
    ),
    "simplifications": (
        "The span is two long bars. The registry scene uses 80 mm/40 mm bars and a 160 mm span; compiled "
        "scene variants use unit pairs 80/40, 90/60, 60/40, 100/50, 90/45, 75/50 and 100/40 mm, so three to "
        "five short bars are needed. Per seed, the long and short bar colors are drawn independently from "
        "look-alike-free pairs; the measuring direction, which side each lane takes, lane translations and "
        "supply placements vary."
    ),
    "seed_params": (
        "Independent per-seed semantic parameters, visible color roles, continuous welded-marker "
        "translations, and full-area footprint-aware supply scatter; fixed topology."
    ),
    "randomization_protocol": {
        "colors": (
            "look-alike-free long and short bar colors drawn per seed (sample_item_colors), excluding the "
            "lane and line marker colors"
        ),
        "topology": (
            "fixed bodies and joints; the long/short bar lengths are one of 7 unit pairs per compiled scene "
            "seed (80/40, 90/60, 60/40, 100/50, 90/45, 75/50, 100/40 mm), with the lanes and target line "
            "sized to a two-long-bar span"
        ),
    },
}
