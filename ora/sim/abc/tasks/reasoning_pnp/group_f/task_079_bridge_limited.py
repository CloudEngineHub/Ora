"""Build a Bridge with Limited Pieces.

Two fixed endpoint towers plus a challenge inventory of exactly three required
pieces (two beams + one plate) and two distractors. A valid bridge uses every
required piece exactly once and no distractor: one beam rests on each tower with
its centre over the tower top, the inner ends meet over the clear gap, the plate
bears on both beams across that joint, and every piece lies flat. Both
distractors stay outside the white build area. Success = that bridge is complete,
both distractors are outside the build area, every piece released.

Reset variation: the clear gap (2 mm steps the compiled beams can bridge), the row
and build-area translation and rotation, and the colours of the required pieces and
distractors (the distractors never share a required colour). The prompt names the
required pieces by colour and never names a distractor.

Scene variants: ``Randomizer.scene_xml(seed)`` compiles tower, beam and plate
sizes as in Castle Path, plus a distractor shape that can pass for a required
piece: tiles, shorter beams or a second plate in ten distinct box geometries. The build area is compiled
large enough for the widest gap of the compiled geometry. ``make_instance`` reads
every size back from the compiled model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_f import castle_route as castle
from ora.sim.abc.tasks.reasoning_pnp.group_f.common import (
    MARKER_Z,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    Region,
    SceneDef,
    TaskRandomizer,
    pose,
    region_marker,
    route_progress,
)
from ora.sim.abc.tasks.reasoning_pnp.group_f.scene_builder import build_scene_xml
from ora.sim.abc.tasks.reasoning_pnp.protocol import polygons_overlap

STEM = "bridge_limited"
NAME = f"reasoning_pnp_f_{STEM}"

_PIECE_MASS = 0.08
_TOWER_MASS = 0.5
_PAD_LIFT = 0.001  # tower pads sit above the build area they overlap

_TOWER_BODIES = (f"s30f_{STEM}_towerA", f"s30f_{STEM}_towerB")
_MARKER_BODIES = ("s30f_marker_padA", "s30f_marker_padB")
_ZONE_MARKER = "s30f_marker_build_area"
REQUIRED_JOINTS = tuple(f"s30f_{STEM}_r{k}_joint" for k in range(3))
DISTRACTOR_JOINTS = tuple(f"s30f_{STEM}_d{k}_joint" for k in range(2))
PIECE_JOINTS = REQUIRED_JOINTS + DISTRACTOR_JOINTS
_REQUIRED_BODIES = tuple(f"s30f_{STEM}_r{k}" for k in range(3))
_DISTRACTOR_BODIES = tuple(f"s30f_{STEM}_d{k}" for k in range(2))
_REQUIRED_SUPPLY = ((castle._CX, -0.26), (castle._CX, 0.26), (0.60, -0.17))
_DISTRACTOR_SUPPLY = ((0.60, 0.17), (0.50, -0.17))

# Each preset changes a physical box footprint. The first three preserve the
# original tile, shortened beam and plate; the extra tiles have narrower widths.
_TILE_VARIANTS = {
    "tile_36x30": (0.018, 0.015, castle._THICKNESS / 2),
    "tile_40x30": (0.020, 0.015, castle._THICKNESS / 2),
    "tile_44x30": (0.022, 0.015, castle._THICKNESS / 2),
    "tile_48x30": (0.024, 0.015, castle._THICKNESS / 2),
    "tile_52x30": (0.026, 0.015, castle._THICKNESS / 2),
    "tile_56x30": (0.028, 0.015, castle._THICKNESS / 2),
    "tile_60x30": (0.030, 0.015, castle._THICKNESS / 2),
}
DISTRACTOR_SHAPES = ("tile", "short_beam", "plate", *_TILE_VARIANTS)
_TILE_HALF = (0.025, 0.025, castle._THICKNESS / 2)
_SHORT_BEAM_DELTA = 0.030  # a short beam is this much shorter than a required beam
_ZONE_MARGIN = 0.005  # build area beyond the widest route footprint

_REFERENCE_SETTLE_SECONDS = 1.0
_MAX_DRIFT_M = 0.004


def distractor_half(geometry: dict, shape: str) -> tuple[float, float, float]:
    """Half-extents of a distractor that passes for a tile, a short beam or the plate."""

    if shape == "tile":
        return _TILE_HALF
    if shape == "short_beam":
        beam = geometry["beam_half"]
        return (castle._mm(beam[0] - _SHORT_BEAM_DELTA / 2), beam[1], beam[2])
    if shape == "plate":
        return tuple(geometry["plate_half"])
    if shape not in _TILE_VARIANTS:
        raise ValueError(f"unknown distractor shape {shape!r}; expected one of {DISTRACTOR_SHAPES}")
    return _TILE_VARIANTS[shape]


def zone_half(geometry: dict) -> tuple[float, float]:
    """Build-area half-extents covering the route at the compiled geometry's widest gap."""

    along, across = castle.route_region_half(geometry, max(castle.valid_gaps(geometry)))
    return (castle._mm(along + _ZONE_MARGIN), castle._mm(across + _ZONE_MARGIN))


DEFAULT_GEOMETRY = {**castle.DEFAULT_GEOMETRY, "distractor_shape": "tile"}


def scene_geometry(seed: int | None = None) -> dict:
    """The compiled geometry for scene seed ``seed`` (``None``: the registry scene)."""

    if seed is None:
        return DEFAULT_GEOMETRY
    route = castle.scene_geometry(seed)
    return {**route, "distractor_shape": DISTRACTOR_SHAPES[(seed // 7) % len(DISTRACTOR_SHAPES)]}


def _scene(geometry: dict = DEFAULT_GEOMETRY) -> SceneDef:
    boxes = castle.tower_boxes(STEM, geometry)
    halves = (geometry["beam_half"], geometry["beam_half"], geometry["plate_half"])
    for k in range(3):
        boxes.append(Box(_REQUIRED_BODIES[k], REQUIRED_JOINTS[k], halves[k], "", _PIECE_MASS, _REQUIRED_SUPPLY[k]))
    half = distractor_half(geometry, geometry["distractor_shape"])
    for k in range(2):
        boxes.append(Box(_DISTRACTOR_BODIES[k], DISTRACTOR_JOINTS[k], half, "", _PIECE_MASS, _DISTRACTOR_SUPPLY[k]))
    markers = castle.tower_markers(geometry, lift=_PAD_LIFT)
    markers += region_marker("build_area", (castle._CX, castle._CY), zone_half(geometry), "white")
    return SceneDef(STEM, f"yam_reasoning_pnp_f_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def instance(
    seed: int,
    geometry: dict = DEFAULT_GEOMETRY,
    zone: tuple[float, float] | None = None,
    *,
    explicit: dict[str, Any] | None = None,
) -> Instance:
    zone = zone_half(geometry) if zone is None else zone
    sample = castle.sample_route(seed, geometry, 79)
    rng = sample["rng"]
    others = [c for c in castle.PIECE_PALETTE if c not in (sample["beam_color"], sample["plate_color"])]
    distractor_colors = [str(c) for c in rng.choice(others, size=2, replace=False)]
    row_pose = None
    if explicit is not None:
        from ora.sim.abc.tasks.reasoning_pnp.group_f.bridge_configuration import validate_configuration

        resolved_geometry = validate_configuration(explicit)
        if geometry != resolved_geometry:
            raise ValueError("Explicit configuration dimensions must match the compiled scene")
        sample.update(
            gap=explicit["gap_mm"] / 1000, beam_color=explicit["beam_color"], plate_color=explicit["plate_color"]
        )
        distractor_colors = [explicit["d0_color"], explicit["d1_color"]]
        row_pose = (np.asarray([explicit["center_x_m"], explicit["center_y_m"]]), explicit["yaw_rad"])
    lay = castle.route_layout(geometry, sample["gap"], rng, region_half=zone, row_pose=row_pose)
    yaw = lay["yaw"]
    d_half = distractor_half(geometry, geometry["distractor_shape"])
    ref = {
        REQUIRED_JOINTS[0]: pose(*lay["beam_xy"][0], lay["beam_z"], yaw=yaw),
        REQUIRED_JOINTS[1]: pose(*lay["beam_xy"][1], lay["beam_z"], yaw=yaw),
        REQUIRED_JOINTS[2]: pose(*lay["center"], lay["plate_z"], yaw=yaw),
        DISTRACTOR_JOINTS[0]: pose(*_DISTRACTOR_SUPPLY[0], TABLE_TOP_Z + d_half[2]),
        DISTRACTOR_JOINTS[1]: pose(*_DISTRACTOR_SUPPLY[1], TABLE_TOP_Z + d_half[2]),
    }
    required_halves = (geometry["beam_half"], geometry["beam_half"], geometry["plate_half"])
    goal = {
        "kind": "bridge_limited",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "required_joints": list(REQUIRED_JOINTS),
        "distractor_joints": list(DISTRACTOR_JOINTS),
        "required_halves": [list(h) for h in required_halves],
        "distractor_half": list(d_half),
        "distractor_shape": geometry["distractor_shape"],
        "tower_bodies": list(_TOWER_BODIES),
        "tower_positions": lay["tower_positions"],
        "tower_yaws": [yaw, yaw],
        "row_yaw": yaw,
        "clear_gap_m": sample["gap"],
        "marker_bodies": {
            **{
                name: [p[0], p[1], MARKER_Z + _PAD_LIFT]
                for name, p in zip(_MARKER_BODIES, lay["tower_positions"], strict=True)
            },
            _ZONE_MARKER: [*lay["center"], MARKER_Z],
        },
        "marker_yaws": {name: yaw for name in (*_MARKER_BODIES, _ZONE_MARKER)},
        "tower_half": list(geometry["tower_half"]),
        "zone_center": lay["center"],
        "zone_half": list(zone),
        "zone_yaw": yaw,
        "table_top_z": TABLE_TOP_Z,
        "end_gap_max_m": castle._END_GAP_MAX_M,
        "flat_tol_rad": float(castle._FLAT_TOL_RAD),
        "beam_color": sample["beam_color"],
        "plate_color": sample["plate_color"],
        "distractor_colors": distractor_colors,
        "material_colors": {
            f"{_REQUIRED_BODIES[0]}_mat": sample["beam_color"],
            f"{_REQUIRED_BODIES[1]}_mat": sample["beam_color"],
            f"{_REQUIRED_BODIES[2]}_mat": sample["plate_color"],
            f"{_DISTRACTOR_BODIES[0]}_mat": distractor_colors[0],
            f"{_DISTRACTOR_BODIES[1]}_mat": distractor_colors[1],
        },
        **castle._geometry_mm(geometry),
        "distractor_size_mm": [round(2000 * v, 4) for v in d_half],
    }
    beam, plate = castle.color_name(sample["beam_color"]), castle.color_name(sample["plate_color"])
    prompt = (
        f"Build a bridge between the two gray towers using only the two {beam} beams and the {plate} plate: "
        "lay one beam on each tower so their inner ends meet over the gap, then set the plate across that "
        "joint on both beams. Keep every other piece outside the white build area. Let go so the bridge "
        "stands on its own."
    )
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("end_gap_max_m",)
    placement_coarse_tolerance_m = castle._END_GAP_MAX_M

    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return PIECE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._n_required = len(goal["required_joints"])
        self._route = {
            "piece_halves": np.asarray(goal["required_halves"], dtype=np.float64),
            "tower_positions": np.asarray(goal["tower_positions"], dtype=np.float64),
            "tower_yaws": np.asarray(goal["tower_yaws"], dtype=np.float64),
            "tower_half": np.asarray(goal["tower_half"], dtype=np.float64),
            "table_z": float(goal["table_top_z"]),
            "end_gap_max": float(goal["end_gap_max_m"]),
            "flat_tol": float(goal["flat_tol_rad"]),
        }
        self._zone = Region(tuple(goal["zone_center"]), tuple(goal["zone_half"]), float(goal["zone_yaw"])).vertices()
        self._distractor_half = tuple(goal["distractor_half"][:2])
        self._halves = np.vstack(
            (
                self._route["piece_halves"],
                np.broadcast_to(goal["distractor_half"], (len(self.object_joints()) - self._n_required, 3)),
            )
        )

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        keys = ("route_connected", "beams_on_towers", "inner_ends_meet", "plate_on_both_beams", "pieces_flat")
        metrics = {key: np.zeros(batch, bool) for key in (*keys, "distractors_clear")}
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n = self._n_required
        for b in range(batch):
            status = castle.route_status(
                positions[b, :n],
                quats[b, :n],
                yaws[b, :n],
                require_opposing_end_normals=False,
                **self._route,
            )
            clear = all(
                not polygons_overlap(Region(tuple(xy), self._distractor_half, float(yaw)).vertices(), self._zone)
                for xy, yaw in zip(positions[b, n:, :2], yaws[b, n:])
            )
            for key in keys:
                metrics[key][b] = status[key]
            metrics["distractors_clear"][b] = clear
            goal_now[b] = bool(all(status.values()) and clear and released[b])
            eligible = self._placement_nonpenetrating(
                positions[b],
                yaws[b],
                self._halves,
                fixed_boxes=(self._route["tower_positions"], self._route["tower_yaws"], self._route["tower_half"]),
                quats=quats[b],
            )[:n]
            goal_now[b] &= eligible.all()
            route, beams, ends, plate = route_progress(
                positions[b, :n], quats[b, :n], yaws[b, :n], eligible & ~grasped[b, :n], self._route, status
            )
            shaping[b] = (
                0.25 * bool(route and clear and released[b]) + 0.15 * beams + 0.15 * ends + 0.15 * bool(plate and route)
            ) / 0.70
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, metrics


class Randomizer(TaskRandomizer):
    SAMPLED_GOAL_KEYS = (
        "required_joints",
        "distractor_joints",
        "required_halves",
        "distractor_half",
        "distractor_shape",
        "tower_positions",
        "tower_yaws",
        "clear_gap_m",
        "tower_half",
        "zone_center",
        "zone_half",
        "zone_yaw",
        "beam_color",
        "plate_color",
        "distractor_colors",
        "tower_size_mm",
        "beam_size_mm",
        "plate_size_mm",
        "distractor_size_mm",
    )
    STEM = STEM
    GENERATOR = staticmethod(instance)
    LOOSE_JOINTS = PIECE_JOINTS
    # Five pieces up to 160 mm long need the wider table envelope; centres stay at x <= 0.65.
    SUPPLY_BOUNDS = (0.44, 0.6675, -0.38, 0.38)

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's route sizes and distractor shape."""
        return build_scene_xml(_scene(scene_geometry(seed)))

    def make_instance(self, model: Any, seed: int) -> Instance:
        geometry = {
            "tower_half": castle.compiled_half(model, _TOWER_BODIES[0]),
            "beam_half": castle.compiled_half(model, _REQUIRED_BODIES[0]),
            "plate_half": castle.compiled_half(model, _REQUIRED_BODIES[2]),
        }
        d_half = castle.compiled_half(model, _DISTRACTOR_BODIES[0])
        shapes = [shape for shape in DISTRACTOR_SHAPES if distractor_half(geometry, shape) == d_half]
        if len(shapes) != 1 or castle.compiled_half(model, _DISTRACTOR_BODIES[1]) != d_half:
            raise ValueError(f"bridge distractors {d_half} match no unique compiled distractor shape")
        geometry["distractor_shape"] = shapes[0]
        zone = tuple(castle._mm(v) for v in model.geom_size[model.geom("s30f_mk_build_area").id][:2])
        return instance(seed, geometry, zone)

    def destination_regions(self, inst: Instance) -> tuple[Region, ...]:
        goal = inst.goal
        return (Region(tuple(goal["zone_center"]), tuple(goal["zone_half"]), goal["zone_yaw"]),)

    def apply_scene(self, model, data, inst: Instance) -> None:
        super().apply_scene(model, data, inst)
        castle.apply_route_scene(model, inst.goal)

    def preserved_joints(self, inst: Instance) -> tuple[str, ...]:
        return DISTRACTOR_JOINTS


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "079",
    "source_spec_name": "Build a Bridge with Limited Pieces",
    "max_chunks": 24,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "One required beam rests directly on each fixed tower with its centre over the tower top, the inner end "
        "edges meet within 8 mm over the clear gap, and the required plate bears on both beams across that joint. "
        "The assembly is connected, table-rooted and fully supported, every required piece flat within 5 degrees; "
        "both distractors stay outside the white build area; every piece released."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of native remaining-work progress at "
        "15/8/5 mm inner-end edge distances; practical success uses 8 mm without an end-normal constraint. "
        "Released supported beams retain "
        "partial credit while another piece is manipulated. Distractor exclusion and full release gate "
        "the route-completion share; all actual objects remain collision obstacles. Full precision scores 0.9."
    ),
    "simplifications": (
        "Three required pieces form a flat route between equal-height towers. Two distractors must remain "
        "outside the marked build area. The gap takes 2 mm steps; row and build area translate and rotate "
        "together; loose pieces scatter outside the build area. Sizes and the distractor shape are compiled "
        "scene variants."
    ),
    "seed_params": "clear gap; row and build-area translation and yaw; piece colours; loose supply XY/yaw.",
    "randomization_protocol": {
        "seeds": list(range(20)),
        "topology": "fixed",
        "object_count": "fixed",
        "supply_bounds": list(Randomizer.SUPPLY_BOUNDS),
        "clearance_m": Randomizer.scatter_clearance_m,
        "min_span_xy": list(Randomizer.scatter_min_span),
        "placement": "full-area footprint rejection, applied to data.qpos",
        "varying_axes": [
            "clear tower gap (2 mm steps)",
            "row and build-area translation",
            "row and build-area yaw (about 18 degrees on the registry scene)",
            "required and distractor colours",
            "loose supply XY/yaw",
            "scene variants: tower, beam and plate sizes; distractor shape",
        ],
        "fixed_axes": {
            "construction_depth": (
                "The whole route footprint stays within x 0.465-0.645 m, inside the measured table-height workspace."
            ),
            "count": "The reasoning puzzle uses a fixed physical inventory; optional roles never remove bodies.",
            "scale": "Within one compiled scene the geometry is fixed; sizes vary only between scene variants.",
        },
    },
}
