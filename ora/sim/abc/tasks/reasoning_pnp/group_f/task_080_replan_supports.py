"""Replan Around Fixed Supports.

A walkway must connect two fixed endpoint towers across two marked immovable
support piers that sit between them. The four welded piers (two towers + two
supports) stand in a row with three gaps of different widths, and three movable
caps of clearly different lengths must each bridge one gap, resting on the two
neighbouring pier tops. The widest gap is wider than the middle cap is long and the
middle gap wider than the short cap, so only one assignment of caps to gaps works,
and it changes with the gap order. A valid route is the whole chain (towers,
supports and the three caps) forming one connected, table-rooted, supported span,
every cap flat and released.

Reset variation: the gap widths (5 mm steps inside their bands) and their order
along the row, the row translation and yaw, and the support and cap colours. All
four piers and their decals are reposed via ``model.body_pos`` / ``model.body_quat``
within fixed topology; pickup scatter of the caps is additive on top.

Scene variants: ``Randomizer.scene_xml(seed)`` compiles the pier size and height
and the three cap lengths in whole millimetres; ``make_instance`` reads them back.
"""

from __future__ import annotations

from functools import cache
from itertools import permutations, product
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_a.layout import _schedule
from ora.sim.abc.tasks.reasoning_pnp.group_f import castle_route as castle
from ora.sim.abc.tasks.reasoning_pnp.group_f.common import (
    COLORS,
    MARKER_Z,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    Region,
    SceneDef,
    TaskRandomizer,
    bearing_supports,
    pose,
    region_marker,
    support_graph_status,
)
from ora.sim.abc.tasks.reasoning_pnp.group_f.scene_builder import build_scene_xml

STEM = "replan_supports"
NAME = f"reasoning_pnp_f_{STEM}"

_CX, _CY = 0.555, 0.00

_CAP_WIDTH = 0.050
_CAP_THICKNESS = 0.015
_CAP_MASS = 0.07
_PIER_MASS = 0.5

# Compiled scene-variant options (full sizes, whole millimetres).
PIER_SPANS = tuple(mm / 1000 for mm in range(50, 61))
PIER_HEIGHTS = tuple(mm / 1000 for mm in range(30, 51, 2))
CAP_LENGTH_SETS = (
    (0.060, 0.090, 0.120),
    (0.050, 0.080, 0.110),
    (0.050, 0.090, 0.130),
    *(tuple((mm + offset) / 1000 for mm in (50, 80, 110)) for offset in range(1, 8)),
)
DEFAULT_GEOMETRY = {
    "pier_half": (0.030, 0.030, 0.020),
    "cap_halves": tuple((length / 2, _CAP_WIDTH / 2, _CAP_THICKNESS / 2) for length in CAP_LENGTH_SETS[0]),
}

_GAP_STEP = 0.005
_MIN_GAP = 0.015
_BEARING = 0.010  # smallest cap overlap on each pier in the reference
_EXCLUDE = 0.005  # a gap meant for a longer cap is at least this much wider than the shorter cap
_ROW_YAW_MAX = 0.35
_REGION_MARGIN = (0.005, 0.012)

# Pier bodies in row order: towerA, support1, support2, towerB.
_PIER_BODIES = (
    f"s30f_{STEM}_towerA",
    f"s30f_{STEM}_support1",
    f"s30f_{STEM}_support2",
    f"s30f_{STEM}_towerB",
)
_PIER_MARKERS = tuple(f"s30f_marker_pad{i}" for i in range(4))
_SUPPORT_INDICES = (1, 2)
CAP_JOINTS = tuple(f"s30f_{STEM}_c{k}_joint" for k in range(3))
_CAP_BODIES = tuple(f"s30f_{STEM}_c{k}" for k in range(3))
_CAP_SUPPLY = ((_CX, -0.27), (_CX, 0.27), (0.60, -0.18))
_SUPPORT_PALETTE = castle.PIECE_PALETTE

_REFERENCE_SETTLE_SECONDS = 1.0
_MAX_DRIFT_M = 0.004
_FLAT_TOL_RAD = np.deg2rad(5.0)


def _mm(value: float) -> float:
    return round(float(value), 4)


def _steps(low: float, high: float) -> list[float]:
    count = int(np.floor((high - low) / _GAP_STEP + 1e-9)) + 1
    return [_mm(low + _GAP_STEP * k) for k in range(max(count, 0))]


def gap_bands(geometry: dict) -> tuple[list[float], list[float], list[float]]:
    """Narrow, middle and wide clear-gap options for the compiled cap lengths.

    The short cap spans the narrow gap with ``_BEARING`` on each pier; the middle
    gap is wider than the short cap and the wide gap wider than the middle cap, so
    each needs at least the next longer cap.
    """

    short, middle, long_ = (2 * half[0] for half in geometry["cap_halves"])
    narrow = _steps(_MIN_GAP, short - 2 * _BEARING)
    mid = _steps(_mm(short + _EXCLUDE), middle - 2 * _BEARING)
    wide = _steps(_mm(middle + _EXCLUDE), long_ - 2 * _BEARING)
    return narrow, mid, wide


@cache
def scene_geometries() -> list[dict]:
    """Every compiled pier/cap combination with at least one width per gap band."""

    out = []
    for span, height, lengths in product(PIER_SPANS, PIER_HEIGHTS, CAP_LENGTH_SETS):
        geometry = {
            "pier_half": (_mm(span / 2), _mm(span / 2), _mm(height / 2)),
            "cap_halves": tuple((_mm(length / 2), _CAP_WIDTH / 2, _CAP_THICKNESS / 2) for length in lengths),
        }
        if all(gap_bands(geometry)):
            out.append(geometry)
    return out


def scene_geometry(seed: int | None = None) -> dict:
    """The compiled geometry for scene seed ``seed`` (``None``: the registry scene)."""

    return DEFAULT_GEOMETRY if seed is None else _schedule(seed, scene_geometries())


def _scene(geometry: dict = DEFAULT_GEOMETRY) -> SceneDef:
    pier = geometry["pier_half"]
    pitch = 2 * pier[1] + 0.01
    nominal_y = tuple(_CY + (i - 1.5) * pitch for i in range(4))
    boxes = []
    for i, (name, y) in enumerate(zip(_PIER_BODIES, nominal_y, strict=True)):
        color = "" if i in _SUPPORT_INDICES else "slate"
        boxes.append(Box(name, None, pier, color, _PIER_MASS, (_CX, y)))
    for k in range(3):
        boxes.append(Box(_CAP_BODIES[k], CAP_JOINTS[k], geometry["cap_halves"][k], "", _CAP_MASS, _CAP_SUPPLY[k]))
    markers = "".join(region_marker(f"pad{i}", (_CX, nominal_y[i]), pier[:2], "slate") for i in range(4))
    return SceneDef(STEM, f"yam_reasoning_pnp_f_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def _problems(geometry: dict) -> list[tuple[tuple[int, int, int], float, float, float]]:
    """Every (gap order, narrow, middle, wide) combination for the compiled geometry."""

    narrow, mid, wide = gap_bands(geometry)
    return [(order, n, m, w) for order in permutations(range(3)) for n, m, w in product(narrow, mid, wide)]


def instance(seed: int, geometry: dict = DEFAULT_GEOMETRY, *, options: dict | None = None) -> Instance:
    pier = geometry["pier_half"]
    cap_halves = geometry["cap_halves"]
    order, *widths = _schedule(seed, _problems(geometry))
    # order[k] is the band (0 narrow, 1 middle, 2 wide) of the k-th gap along the row.
    gaps = [widths[band] for band in order]
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 80]))
    support_color = str(rng.choice(_SUPPORT_PALETTE))
    cap_palette = [c for c in castle.PIECE_PALETTE if c != support_color]
    cap_colors = [str(c) for c in rng.choice(cap_palette, size=3, replace=False)]

    if options is not None:
        order = options["gap_order"]
        gaps = [options["gap_widths_m"][band] for band in order]
        support_color = options["support_color"]
        cap_colors = options["cap_colors"]

    offsets = [0.0]
    for gap in gaps:
        offsets.append(offsets[-1] + 2 * pier[1] + gap)
    middle = offsets[-1] / 2
    half = (middle + pier[1] + _REGION_MARGIN[0], max(pier[0], _CAP_WIDTH / 2) + _REGION_MARGIN[1])
    if options is None:
        center, yaw = castle.sample_row_pose(half, rng, yaw_max=_ROW_YAW_MAX)
    else:
        center, yaw = np.asarray(options["row_center_m"]), options["row_yaw_rad"]
    axis = np.asarray([np.cos(yaw), np.sin(yaw)])
    pier_z = TABLE_TOP_Z + pier[2]
    pier_positions = [[*(center + (offset - middle) * axis), pier_z] for offset in offsets]
    pier_positions = [[float(v) for v in p] for p in pier_positions]
    cap_z = TABLE_TOP_Z + 2 * pier[2] + _CAP_THICKNESS / 2
    seams = [(np.asarray(pier_positions[i][:2]) + pier_positions[i + 1][:2]) / 2 for i in range(3)]
    # Cap k (k-th shortest) belongs on the gap whose band is k.
    ref = {CAP_JOINTS[band]: pose(*seams[k], cap_z, yaw=yaw) for k, band in enumerate(order)}
    support_positions = [pier_positions[i] for i in _SUPPORT_INDICES]
    goal = {
        "kind": "replan_supports",
        "placement_tolerance_m": 0.030,
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "cap_joints": list(CAP_JOINTS),
        "cap_halves": [list(h) for h in cap_halves],
        "cap_lengths_mm": [round(2000 * h[0], 4) for h in cap_halves],
        "flat_tol_rad": float(_FLAT_TOL_RAD),
        "pier_bodies": list(_PIER_BODIES),
        "pier_positions": pier_positions,
        "row_yaw": float(yaw),
        "gap_widths_m": gaps,
        "marker_bodies": {name: [p[0], p[1], MARKER_Z] for name, p in zip(_PIER_MARKERS, pier_positions, strict=True)},
        "marker_yaws": {name: float(yaw) for name in _PIER_MARKERS},
        "region_center": [float(v) for v in center],
        "region_half": [float(v) for v in half],
        "pier_half": list(pier),
        "pier_size_mm": [round(2000 * v, 4) for v in pier],
        "support_indices": list(_SUPPORT_INDICES),
        "support_positions": support_positions,
        "support_color": support_color,
        "cap_colors": cap_colors,
        "material_colors": {
            **{f"{_PIER_BODIES[i]}_mat": support_color for i in _SUPPORT_INDICES},
            **{f"{body}_mat": color for body, color in zip(_CAP_BODIES, cap_colors, strict=True)},
        },
        "table_top_z": TABLE_TOP_Z,
    }
    prompt = (
        f"Replan the walkway around the fixed supports: the two gray towers and the two {support_color} "
        "support piers stand in a row with three gaps of different widths. The three caps have different "
        "lengths. Lay one cap across each gap so it rests on both neighbouring pier tops, choosing which cap "
        "goes where, to link the towers through the supports in one continuous span without moving the piers. "
        "Let go so the walkway stands on its own."
    )
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("placement_tolerance_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return CAP_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._placement_tolerance = float(goal["placement_tolerance_m"])
        self._flat_tol = float(goal["flat_tol_rad"])
        self._pier_positions = np.asarray(goal["pier_positions"], dtype=np.float64)
        self._pier_yaws = np.full(self._pier_positions.shape[0], float(goal["row_yaw"]))
        pier_half = np.asarray(goal["pier_half"], dtype=np.float64)
        self._n_pier = self._pier_positions.shape[0]
        self._n_cap = len(goal["cap_joints"])
        self._table_z = float(goal["table_top_z"])
        self._halves = np.concatenate(
            [np.asarray(goal["cap_halves"], dtype=np.float64), np.tile(pier_half, (self._n_pier, 1))], axis=0
        )

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        connected = np.zeros(batch, bool)
        caps_on_seams = np.zeros(batch, bool)
        flat = np.abs(1.0 - 2.0 * (quats[..., 1] ** 2 + quats[..., 2] ** 2)) >= np.cos(self._flat_tol)
        caps_flat = flat.all(axis=1)
        for b in range(batch):
            all_pos = np.concatenate([positions[b], self._pier_positions], axis=0)
            all_yaw = np.concatenate([yaws[b], self._pier_yaws], axis=0)
            bearings = bearing_supports(all_pos, all_yaw, self._halves)
            single, supported = support_graph_status(all_pos, self._halves, self._table_z, bearings)
            route_ok = bool(single and supported)
            on_piers = bearings[: self._n_cap, self._n_cap :]
            on_seams = on_piers[:, :-1] & on_piers[:, 1:]
            eligible = self._placement_nonpenetrating(
                positions[b],
                yaws[b],
                self._halves[: self._n_cap],
                fixed_boxes=(self._pier_positions, self._pier_yaws, self._halves[self._n_cap :]),
                quats=quats[b],
            )
            eligible &= flat[b] & ~grasped[b]
            on_seams &= eligible[:, None]
            route_ok = route_ok and bool(eligible.all())
            connected[b] = route_ok
            if self._placement_is_tier:
                seams = (self._pier_positions[:-1, :2] + self._pier_positions[1:, :2]) / 2
                distance = np.linalg.norm(positions[b, :, None, :2] - seams[None], axis=-1)
                on_seams &= distance <= self._placement_tolerance
            caps_on_seams[b] = any(
                all(on_seams[cap, seam] for cap, seam in enumerate(assignment))
                for assignment in permutations(range(self._n_pier - 1))
            )
            goal_now[b] = bool(route_ok and caps_on_seams[b] and caps_flat[b] and released[b])
            matching_caps = max(
                sum(int(on_seams[cap, seam]) for cap, seam in enumerate(assignment))
                for assignment in permutations(range(self._n_pier - 1))
            )
            route_credit = route_ok and (not self._placement_is_tier or caps_on_seams[b])
            shaping[b] = (matching_caps + int(route_credit)) / (self._n_cap + 1)
        shaping = np.where(goal_now, 1.0, shaping)
        return (
            goal_now,
            shaping,
            {
                "route_connected": connected,
                "caps_on_seams": caps_on_seams,
                "caps_flat": caps_flat,
            },
        )


class Randomizer(TaskRandomizer):
    SAMPLED_GOAL_KEYS = (
        "cap_joints",
        "cap_halves",
        "cap_lengths_mm",
        "pier_positions",
        "pier_half",
        "pier_size_mm",
        "row_yaw",
        "gap_widths_m",
        "support_color",
        "cap_colors",
        "flat_tol_rad",
    )
    STEM = STEM
    GENERATOR = staticmethod(instance)
    LOOSE_JOINTS = CAP_JOINTS
    # A 450 mm row leaves the caps less room; centres stay at x <= 0.65.
    SUPPLY_BOUNDS = (0.44, 0.6675, -0.38, 0.38)

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's pier size and cap lengths."""
        return build_scene_xml(_scene(scene_geometry(seed)))

    def randomize(self, model, data, seed=None, request=None):
        if request is not None:
            from ora.sim.abc.tasks.reasoning_pnp.group_f.replan_configuration import apply_configuration

            if not isinstance(request, dict) or set(request) != {"configuration"}:
                raise ValueError("explicit reset request must contain only configuration")
            return apply_configuration(self, model, data, request["configuration"], seed=seed)
        return super().randomize(model, data, seed=seed, request=request)

    def make_instance(self, model: Any, seed: int) -> Instance:
        piers = {castle.compiled_half(model, body) for body in _PIER_BODIES}
        if len(piers) != 1:
            raise ValueError(f"replan piers must share one compiled size, got {piers}")
        caps = tuple(castle.compiled_half(model, body) for body in _CAP_BODIES)
        if [c[0] for c in caps] != sorted({c[0] for c in caps}):
            raise ValueError(f"replan caps must have three increasing compiled lengths, got {caps}")
        return instance(seed, {"pier_half": piers.pop(), "cap_halves": caps})

    def destination_regions(self, inst: Instance) -> tuple[Region, ...]:
        goal = inst.goal
        return (Region(tuple(goal["region_center"]), tuple(goal["region_half"]), goal["row_yaw"]),)

    def apply_scene(self, model, data, inst: Instance) -> None:
        super().apply_scene(model, data, inst)
        goal = inst.goal
        quat = [np.cos(goal["row_yaw"] / 2), 0.0, 0.0, np.sin(goal["row_yaw"] / 2)]
        for name, pos in zip(_PIER_BODIES, goal["pier_positions"], strict=True):
            model.body_pos[model.body(name).id] = pos
            model.body_quat[model.body(name).id] = quat
        for name in _PIER_MARKERS:
            model.body_quat[model.body(name).id] = quat
        for material, color in goal["material_colors"].items():
            model.mat_rgba[model.material(material).id] = COLORS[color]


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "080",
    "source_spec_name": "Replan Around Fixed Supports",
    "max_chunks": 30,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Each of the three adjacent-pier gaps has one cap bearing directly on both neighbouring pier tops. "
        "The caps and four fixed piers form one connected, table-rooted, supported span; every cap flat "
        "within 5 degrees, released. Default coarse placement also requires cap centres within "
        "30 mm of their gap midpoints. Gap widths admit only one assignment of the three cap lengths."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times native remaining-work progress at "
        "30/15/5 mm cap-centre distances from gap midpoints, with direct bearing, flatness, "
        "nonpenetration and release applied per contributing cap. Completed seams retain credit while another "
        "cap is held; the route share requires every cap to be eligible. Coarse native completion defines success; "
        "full precision scores 0.9. Explicit legacy retains untiered support scoring."
    ),
    "simplifications": (
        "Four welded piers form a row with three gaps in a narrow, middle and wide band; three caps of clearly "
        "different lengths bridge them. Gap order and widths, row pose and colours vary per seed; pier size and "
        "cap lengths are compiled scene variants. Caps scatter across the free supply area."
    ),
    "seed_params": "gap order and widths; row translation and yaw; support and cap colours; loose supply XY/yaw.",
    "randomization_protocol": {
        "seeds": list(range(20)),
        "topology": "fixed",
        "object_count": "fixed",
        "supply_bounds": list(Randomizer.SUPPLY_BOUNDS),
        "clearance_m": Randomizer.scatter_clearance_m,
        "min_span_xy": list(Randomizer.scatter_min_span),
        "placement": "full-area footprint rejection, applied to data.qpos",
        "varying_axes": [
            "gap order along the row",
            "gap widths (5 mm steps per band)",
            "row translation",
            "row yaw (up to 20 degrees)",
            "support and cap colours",
            "loose supply XY/yaw",
            "scene variants: pier size and height, cap lengths",
        ],
        "fixed_axes": {
            "construction_depth": (
                "The whole row footprint stays within x 0.465-0.645 m, inside the measured table-height workspace."
            ),
            "count": "The reasoning puzzle uses a fixed physical inventory; optional roles never remove bodies.",
            "scale": "Within one compiled scene the geometry is fixed; sizes vary only between scene variants.",
        },
    },
}
