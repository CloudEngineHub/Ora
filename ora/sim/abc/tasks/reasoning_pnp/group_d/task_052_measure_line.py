"""Measure a sampled lane with three, four, or five identical bars. Success requires full lane containment
and a connected end-to-end chain.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_d.common import (
    BOUNDARY_BAND,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    ScatterRandomizer,
    SceneDef,
    finish_instance,
    flat_on_table,
    fully_inside_rect,
    fully_outside_rect,
    line_marker_body,
    long_axis_yaw,
    marker_body,
    pose,
    sample_item_colors,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_d.measure_line_config import Configuration
from ora.sim.abc.tasks.reasoning_pnp.group_d.scene_builder import build_scene_xml

STEM = "measure_line"
NAME = f"reasoning_pnp_d_{STEM}"

# --- geometry -------------------------------------------------------------
_BAR_HALF = (0.020, 0.015, 0.0125)  # registry bar: 40 x 30 x 25 mm (length along local +x)
_BAR_HX = _BAR_HALF[0]
_BAR_MASS = 0.06
_N_BARS = 6
_UNIT_LEN = 2 * _BAR_HX  # one bar-length "unit" in the registry scene
# Compiled scene variants choose the bar length (the measuring unit) in whole millimetres.
_UNIT_CHOICES_MM = (40, 50, 60, 42, 44, 46, 48, 52, 54, 56, 58)

# Measurement lane. Its start line, transverse position, measuring direction
# (+y or -y from the start line) and the required unit count vary per seed; the
# lane visual always spans the maximum five-unit corridor from its start.
_START_Y = -0.10
_LANE_CX = 0.52
_LANE_HX = 0.030  # lane half-width (membership zone); bar is 15 mm half-wide
_MAX_UNITS = 5
_LANE_LEN = _MAX_UNITS * _UNIT_LEN  # registry lane corridor length (5 units)
# Every sampled lane lies inside this y window, clear of the spare reference poses.
_LANE_Y_WINDOW = (-0.24, 0.26)
_LANE_X_RANGE = (0.46, 0.60)


def _unit_mm_for_scene(seed: int) -> int:
    """Bar length of compiled scene variant ``seed`` (independent of the unit count digit)."""
    return _UNIT_CHOICES_MM[(int(seed) // 3) % len(_UNIT_CHOICES_MM)]


def _layout(seed: int, lane_len: float) -> tuple[float, float, int, int]:
    """Return ``(start_y, lane_x, units, direction)`` for a lane of length ``lane_len``."""
    units = 3 + int(seed) % 3
    if seed == 0:
        return _START_Y, _LANE_CX, units, 1
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 52]))
    lane_lo = float(rng.uniform(_LANE_Y_WINDOW[0], _LANE_Y_WINDOW[1] - lane_len))
    lane_x = float(rng.uniform(*_LANE_X_RANGE))
    direction = 1 if rng.integers(2) else -1
    start_y = lane_lo if direction > 0 else lane_lo + lane_len
    return start_y, lane_x, units, direction


# Separated, reachable supply poses (two rows clear of the lane).
_SUPPLY_XY = tuple((x, y) for y in (-0.28, 0.32) for x in (0.44, 0.52, 0.60))

BAR_JOINTS = tuple(f"s30d_{STEM}_b{k}_joint" for k in range(_N_BARS))
_BAR_BODIES = tuple(f"s30d_{STEM}_b{k}" for k in range(_N_BARS))
_LANE_GEOM = "s30d_mk_mline_lane_g"

_REFERENCE_SETTLE_SECONDS = 0.5
_MAX_DRIFT_M = 0.003
_YAW_MAX = float(np.deg2rad(5.0))
_END_TOL = 0.003  # start/endpoint face tolerance (m)
_GAP_TOL = 0.002  # adjacent end gap/penetration tolerance (m)
_REF_GAP = 0.0  # adjacent faces touch while the complete reference remains inside the lane


def _scene(bar_half: tuple[float, float, float] = _BAR_HALF) -> SceneDef:
    lane_len = _MAX_UNITS * 2 * bar_half[0]
    boxes = [Box(_BAR_BODIES[k], BAR_JOINTS[k], bar_half, "amber", _BAR_MASS, _SUPPLY_XY[k]) for k in range(_N_BARS)]
    # Repositionable visual markers: the 5-unit lane corridor plus a start line
    # (both welded bodies reposed per seed to match the goal lane pose).
    lane_cy = _START_Y + lane_len / 2.0
    markers = marker_body("mline_lane", (_LANE_CX, lane_cy), (_LANE_HX, lane_len / 2.0), "green")
    markers += line_marker_body("mline_start", (_LANE_CX, _START_Y), along="x", length=2 * _LANE_HX, color="slate")
    return SceneDef(STEM, f"yam_reasoning_pnp_d_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def scene_for_seed(seed: int) -> SceneDef:
    """Compiled scene variant ``seed``: bars of the variant's unit length and a matching lane."""
    half_mm = _unit_mm_for_scene(seed) / 2
    return _scene((half_mm / 1000.0, _BAR_HALF[1], _BAR_HALF[2]))


def instance(
    seed: int, bar_half: tuple[float, float, float] = _BAR_HALF, *, configuration: Configuration | None = None
) -> Instance:
    """Seeded measurement instance for bars of compiled half-extents ``bar_half``."""
    bar_hx = float(bar_half[0])
    unit = 2 * bar_hx
    lane_len = _MAX_UNITS * unit
    if configuration is None:
        start_y, lane_cx, units, direction = _layout(seed, lane_len)
    else:
        if not np.isclose(configuration.unit_mm / 1000, unit):
            raise ValueError("explicit unit length must match the compiled scene")
        start_y, lane_cx, units, direction = (
            configuration.start_y,
            configuration.lane_x,
            configuration.units,
            configuration.direction,
        )
    end_y = start_y + direction * units * unit
    lane_cy = start_y + direction * lane_len / 2.0

    # Reference bars meet at their end faces; the remaining bars stay in supply.
    ref: dict[str, dict[str, list[float]]] = {}
    z = z_on_table(bar_half[2])
    for k in range(units):
        cy = start_y + direction * (bar_hx + k * (2 * bar_hx + _REF_GAP))
        ref[BAR_JOINTS[k]] = pose(lane_cx, cy, z, yaw=np.pi / 2)
    for k in range(units, _N_BARS):
        ref[BAR_JOINTS[k]] = pose(_SUPPLY_XY[k][0], _SUPPLY_XY[k][1], z, yaw=np.pi / 2)

    if configuration is not None:
        for k in range(units, _N_BARS):
            x, y, yaw = configuration.supply[k]
            ref[BAR_JOINTS[k]] = pose(x, y, z, yaw=np.deg2rad(yaw))
    unit_mm = round(unit * 1000)
    prompt = (
        f"Measure a length of {units} bar-units ({units * unit_mm} mm) along the green lane. Lay exactly "
        f"{units} amber bars flat end to end, the first bar's near end at the slate start line and each bar "
        "touching the next with no gaps. Leave every other bar in the supply area. Let go and keep "
        "every bar resting flat on the table."
    )
    goal = {
        "kind": "measure_line",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "units": int(units),
        "unit_m": float(unit),
        "direction": int(direction),
        "start_y": float(start_y),
        "end_y": float(end_y),
        "lane_cx": float(lane_cx),
        "lane_hx": _LANE_HX,
        "lane_len_m": float(lane_len),
        "lane_y_lo": float(min(start_y, start_y + direction * lane_len)),
        "lane_y_hi": float(max(start_y, start_y + direction * lane_len)),
        "bar_half": [float(v) for v in bar_half],
        "placement_tol_m": 0.003,
        "end_tol_m": _END_TOL,
        "gap_tol_m": _GAP_TOL,
        "yaw_max_rad": _YAW_MAX,
        "flat_tol_rad": _YAW_MAX,
        "table_top_z": TABLE_TOP_Z,
        "marker_layout": {
            "s30d_mk_mline_lane": [float(lane_cx), float(lane_cy)],
            "s30d_ln_mline_start": [float(lane_cx), float(start_y)],
        },
    }
    if configuration is not None:
        goal["explicit_configuration"] = configuration.to_dict()
    return finish_instance(
        Instance(NAME, int(seed), prompt, goal, ref),
        SCENE,
        regions=(((lane_cx, lane_cy), (_LANE_HX, lane_len / 2)),),
        marker_colors=("green", "slate"),
        color_assignment=(
            {"amber": configuration.color}
            if configuration is not None
            else sample_item_colors(seed, ("amber",), exclude=("green", "slate"), salt=552)
        ),
    )


def compiled_bar_half(model: Any) -> tuple[float, float, float]:
    """Half-extents shared by every compiled bar; raises if the bars or lane disagree."""
    halves = {tuple(float(v) for v in model.geom(f"{body}_col").size) for body in _BAR_BODIES}
    if len(halves) != 1:
        raise ValueError(f"measure_line bars must share one size, got {sorted(halves)}")
    (half,) = halves
    lane_half_len = float(model.geom(_LANE_GEOM).size[1])
    if not np.isclose(lane_half_len, _MAX_UNITS * half[0]):
        raise ValueError(f"lane half-length {lane_half_len} does not span {_MAX_UNITS} bars of half {half[0]}")
    return half


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("placement_tol_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return BAR_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        if not np.allclose(goal["bar_half"], compiled_bar_half(self.model)):
            raise ValueError("measure_line goal bar size does not match the compiled bars")
        self._placement_tol = float(goal["placement_tol_m"])
        self._units = int(goal["units"])
        self._direction = int(goal["direction"])
        self._start_y = float(goal["start_y"])
        # Scoring runs in the lane frame: y measured from the start line along the
        # measuring direction, so the chain always grows towards +y.
        self._end_y = self._start_y + self._units * float(goal["unit_m"])
        self._lane_cx = float(goal["lane_cx"])
        self._lane_hx = float(goal["lane_hx"])
        self._lane_y_lo = self._start_y
        self._lane_y_hi = self._start_y + float(goal["lane_len_m"])
        self._bar_hx = float(goal["bar_half"][0])
        self._bar_hy = float(goal["bar_half"][1])
        self._bar_hz = float(goal["bar_half"][2])
        self._end_tol = float(goal["end_tol_m"])
        self._gap_tol = float(goal["gap_tol_m"])
        self._yaw_max = float(goal["yaw_max_rad"])
        self._flat_tol = float(goal["flat_tol_rad"])
        self._table_z = float(goal["table_top_z"])
        self._band = BOUNDARY_BAND
        self._lane_center = np.array([self._lane_cx, (self._lane_y_lo + self._lane_y_hi) / 2])
        self._lane_half = np.array([self._lane_hx, (self._lane_y_hi - self._lane_y_lo) / 2])

    def _end_contact_allowances(self, positions, yaws, order):
        allowance = np.zeros((len(positions), len(positions)))
        angles = long_axis_yaw(yaws[order])
        along, across = positions[order, 1], positions[order, 0]
        near = along - self._bar_hx * np.cos(angles)
        far = along + self._bar_hx * np.cos(angles)
        lateral_near = across - self._bar_hx * np.sin(angles)
        lateral_far = across + self._bar_hx * np.sin(angles)
        joined = (
            (np.abs(near[1:] - far[:-1]) <= self._gap_tol + 1e-9)
            & (np.abs(lateral_near[1:] - lateral_far[:-1]) <= self._gap_tol + 1e-9)
            & (np.abs(angles[:-1]) < self._yaw_max)
            & (np.abs(angles[1:]) < self._yaw_max)
        )
        first, second = order[:-1][joined], order[1:][joined]
        allowance[first, second] = allowance[second, first] = self._gap_tol
        return allowance

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        if self._placement_is_tier:
            return self._score_placement(positions, quats, yaws, grasped)
        batch = positions.shape[0]
        world_positions = positions
        physical = np.zeros(batch, bool)
        positions = positions.copy()
        positions[..., 1] = self._start_y + self._direction * (positions[..., 1] - self._start_y)
        yaws = self._direction * yaws
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_member = np.zeros(batch, np.int64)
        count_closeness = np.zeros(batch)
        connected_units = np.zeros(batch, np.int64)
        end_aligned = np.zeros(batch, bool)
        flat = flat_on_table(positions[..., 2], quats, self._bar_hz, self._table_z, max_tilt_rad=self._flat_tol)
        all_bars_flat_on_table = flat.all(axis=1)
        for b in range(batch):
            along = positions[b, :, 1]
            across = positions[b, :, 0]
            yaw = long_axis_yaw(yaws[b])

            inside = fully_inside_rect(
                positions[b, :, :2],
                (self._bar_hx, self._bar_hy),
                self._lane_center,
                self._lane_half + [0.0, self._end_tol],
                band=(self._band, 0.0),
                yaw=yaws[b],
            )
            outside = fully_outside_rect(
                positions[b, :, :2],
                (self._bar_hx, self._bar_hy),
                self._lane_center,
                self._lane_half,
                yaw=yaws[b],
            )
            ambiguous = (~inside) & (~outside)
            no_ambiguous = not bool(ambiguous.any())

            n_member[b] = int(inside.sum())
            members = np.flatnonzero(inside & flat[b] & ~grasped[b])
            order = members[np.argsort(along[members])]
            solid = self._physical_nonpenetrating(
                world_positions[b],
                quats[b],
                xy_pen_max_m=self._end_contact_allowances(positions[b], yaws[b], order),
                xy_pen_axis=(0.0, float(self._direction)),
            )
            physical[b] = solid.all()
            eligible = flat[b] & solid & ~grasped[b]
            members = np.flatnonzero(inside & eligible)
            order = members[np.argsort(along[members])]
            if len(members):
                near = along[order] - self._bar_hx * np.cos(yaw[order])
                far = along[order] + self._bar_hx * np.cos(yaw[order])
                start_ok = abs(float(near[0]) - self._start_y) <= self._end_tol
                end_aligned[b] = abs(float(far[-1]) - self._end_y) <= self._end_tol
                gaps = near[1:] - far[:-1]
                near_y = across[order] - self._bar_hx * np.sin(yaw[order])
                far_y = across[order] + self._bar_hx * np.sin(yaw[order])
                joined = (np.abs(gaps) <= self._gap_tol) & (np.abs(near_y[1:] - far_y[:-1]) <= self._gap_tol)
                connected = np.concatenate(([start_ok], joined)) & (np.abs(yaw[order]) < self._yaw_max)
                connected_units[b] = np.logical_and.accumulate(connected).sum()

            chain_ok = (
                len(members) == self._units and no_ambiguous and connected_units[b] == self._units and end_aligned[b]
            )
            goal_now[b] = bool(chain_ok and all_bars_flat_on_table[b] and physical[b] and released[b])
            count_closeness[b] = 1.0 - min(abs(len(members) - self._units) / self._units, 1.0)
            coverage = min(connected_units[b], self._units) / self._units
            shaping[b] = (
                coverage
                * count_closeness[b]
                * (0.5 + 0.5 * float(end_aligned[b]))
                * float(not bool((ambiguous & flat[b] & ~grasped[b]).any()))
            )
        shaping = np.where(goal_now, 1.0, shaping)
        return (
            goal_now,
            shaping,
            {
                "num_in_lane": n_member,
                "units": np.full(batch, self._units, np.int64),
                "count_closeness": count_closeness,
                "connected_units": connected_units,
                "end_aligned": end_aligned,
                "all_bars_flat_on_table": all_bars_flat_on_table,
            },
        )

    def _score_placement(self, positions, quats, yaws, grasped):
        """Score radial slot accuracy while retaining connected-chain game constraints.

        Membership uses the native lane plus the coarse target neighbourhood,
        consistently across all tiers. Precision affects target placement only;
        joint gaps, relative alignment, yaw, count, spares and support do not relax.
        The native 2 mm end-penetration allowance is retained in the solid guard.
        """
        released = ~grasped.any(axis=1)
        world_positions, world_yaws = positions, yaws
        positions = positions.copy()
        positions[..., 1] = self._start_y + self._direction * (positions[..., 1] - self._start_y)
        yaws = self._direction * yaws
        targets = np.column_stack(
            (
                np.full(self._units, self._lane_cx),
                self._start_y + (np.arange(self._units) + 0.5) * (2 * self._bar_hx),
            )
        )
        batch = len(positions)
        goal_now = np.zeros(batch, bool)
        progress = np.zeros(batch)
        counts = np.zeros(batch, int)
        connected = np.zeros(batch, int)
        endpoint = np.zeros(batch, bool)
        closeness = np.zeros(batch)
        physical = np.zeros(batch, bool)
        flat = flat_on_table(positions[..., 2], quats, self._bar_hz, self._table_z, max_tilt_rad=self._flat_tol)
        max_error = np.zeros(batch)
        for b in range(batch):
            xy = positions[b, :, :2]
            distance = np.linalg.norm(xy[:, None] - targets[None], axis=-1)
            inside = fully_inside_rect(
                xy,
                (self._bar_hx, self._bar_hy),
                self._lane_center,
                self._lane_half + [0, self._end_tol],
                band=(self._band, 0),
                yaw=yaws[b],
            )
            near = distance.min(axis=1) <= self.placement_coarse_tolerance_m + 1e-9
            members = inside | near
            outside = fully_outside_rect(
                xy, (self._bar_hx, self._bar_hy), self._lane_center, self._lane_half, yaw=yaws[b]
            )
            unambiguous = bool(np.all(members | outside))
            counts[b] = int(members.sum())
            order = np.flatnonzero(members & flat[b] & ~grasped[b])
            order = order[np.argsort(xy[order, 1])]
            # Adjacent faces may penetrate by the pre-existing 2 mm tolerance.
            solid = self._placement_nonpenetrating(
                world_positions[b],
                world_yaws[b],
                np.array([self._bar_hx - self._gap_tol / 2, self._bar_hy, self._bar_hz]),
                quats=quats[b],
                xy_pen_max_m=self._end_contact_allowances(positions[b], yaws[b], order),
                xy_pen_axis=(0.0, float(self._direction)),
            )
            physical[b] = flat[b].all() and unambiguous and solid.all()
            eligible = flat[b] & solid & ~grasped[b]
            partial_unambiguous = bool(np.all(members | outside | ~flat[b] | grasped[b]))
            order = np.flatnonzero(members & eligible)
            order = order[np.argsort(xy[order, 1])]
            closeness[b] = 1 - min(abs(len(order) - self._units) / self._units, 1)
            if not len(order):
                continue
            yaw = long_axis_yaw(yaws[b, order])
            along = xy[order, 1]
            across = xy[order, 0]
            near_end = along - self._bar_hx * np.cos(yaw)
            far_end = along + self._bar_hx * np.cos(yaw)
            lateral_near = across - self._bar_hx * np.sin(yaw)
            lateral_far = across + self._bar_hx * np.sin(yaw)
            joined = (np.abs(near_end[1:] - far_end[:-1]) <= self._gap_tol + 1e-9) & (
                np.abs(lateral_near[1:] - lateral_far[:-1]) <= self._gap_tol + 1e-9
            )
            errors = np.linalg.norm(xy[order] - targets[np.minimum(np.arange(len(order)), self._units - 1)], axis=1)
            matched = errors <= self._placement_tol + 1e-9
            matched[np.arange(len(order)) >= self._units] = False
            chain = np.r_[True, joined] & matched & (np.abs(yaw) < self._yaw_max)
            connected[b] = np.logical_and.accumulate(chain).sum()
            endpoint[b] = np.linalg.norm(xy[order[-1]] - targets[-1]) <= self._placement_tol + 1e-9
            max_error[b] = errors.max()
            goal_now[b] = bool(
                len(order) == self._units
                and connected[b] == self._units
                and endpoint[b]
                and physical[b]
                and released[b]
            )
            progress[b] = (
                min(connected[b], self._units)
                / self._units
                * closeness[b]
                * (0.5 + 0.5 * endpoint[b])
                * partial_unambiguous
            )
        return (
            goal_now,
            np.where(goal_now, 1.0, progress),
            {
                "num_in_lane": counts,
                "units": np.full(batch, self._units),
                "count_closeness": closeness,
                "connected_units": connected,
                "end_aligned": endpoint,
                "all_bars_flat_on_table": flat.all(axis=1),
                "physical_valid": physical,
                "max_slot_error_m": max_error,
            },
        )


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    def __init__(self, configuration: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.configuration = Configuration.from_dict(configuration) if configuration is not None else None

    def clone(self) -> "Randomizer":
        return type(self)(None if self.configuration is None else self.configuration.to_dict())

    @staticmethod
    def scene_xml(seed: int, configuration: dict[str, Any] | None = None) -> str:
        """Build the native scene for the seed or exact explicit bar length."""
        if configuration is None:
            return build_scene_xml(scene_for_seed(seed))
        cfg = Configuration.from_dict(configuration)
        return build_scene_xml(_scene((cfg.unit_mm / 2000, *_BAR_HALF[1:])))

    def make_instance(self, model: Any, seed: int) -> Instance:
        return instance(seed, compiled_bar_half(model), configuration=self.configuration)

    def randomize(self, model, data, seed=None, request=None) -> RandomizationState:
        """Apply a complete exact configuration without searching or resampling seeds."""
        from .explicit_reset import apply_explicit_instance, configuration_request

        if request is not None:
            if self.configuration is not None:
                raise ValueError("explicit configuration cannot be combined with another randomization request")
            return type(self)(configuration_request(request)).randomize(model, data, seed=seed)
        if self.configuration is None:
            return super().randomize(model, data, seed=seed)
        cfg = self.configuration
        inst = self.make_instance(model, int(seed) if seed is not None else 0)
        states = {
            joint: pose(x, y, z_on_table(_BAR_HALF[2]), yaw=float(np.deg2rad(yaw)))
            for joint, (x, y, yaw) in zip(BAR_JOINTS, cfg.supply, strict=True)
        }
        return apply_explicit_instance(self, model, data, inst, states)


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "052",
    "source_spec_name": "Measure a Line with Blocks",
    "max_chunks": 36,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Default placement_v2: exactly the requested bars form an ordered end-to-end chain at the "
        "lane's ideal unit slots, each centre within 30 mm radially of its slot. Joint gap/penetration "
        "and lateral alignment remain within 2 mm; chain yaw and broad-face tilt stay within 5 degrees. "
        "Every bar is table-supported and released, with spare bars outside the native lane and target "
        "neighbourhood. Physical intersection beyond the existing end-penetration allowance fails. "
        "Explicit legacy retains full lane containment and 3 mm endpoint tolerances."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of independently reset-normalized "
        "native progress at 30/15/5 mm radial target tolerances; success uses the 30 mm tier. "
        "Progress counts the connected prefix of released, flat, nonpenetrating bars; moving a spare preserves "
        "that credit. Final completion retains all physical and release rules. "
        "Maximum 0.9; explicit legacy retains strict lane scoring."
    ),
    "simplifications": (
        "Identical bars define the measurement unit: 40 mm in the registry scene, eleven lengths from 40 to 60 mm "
        "in compiled "
        "scene variants. The lane runs along world Y; its translation, measuring direction (+y or -y from the "
        "start line), the required count, the bars' shared color and supply placements vary."
    ),
    "seed_params": (
        "Independent per-seed semantic parameters, visible color roles, continuous welded-marker "
        "translations, and full-area footprint-aware supply scatter; fixed topology."
    ),
    "randomization_protocol": {
        "colors": "look-alike-free item colors drawn per seed (sample_item_colors)",
        "topology": (
            "fixed bodies and joints; the bar length (measuring unit) comes from eleven lengths in 40..60 mm "
            "per compiled scene "
            "seed, with the lane sized to five bars"
        ),
    },
}
