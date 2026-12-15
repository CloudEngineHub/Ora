"""Complete the Castle Path.

Two fixed endpoint towers stand a sampled gap apart; three movable pieces (two
identical beams + one plate) must complete a supported route linking both towers.
The route is a flat bridge: one beam rests on each tower (its centre over the
tower top), the two inner ends nearly meet over the gap, and the plate lies across
the joint resting on both beams. Success requires these direct support
relationships and meeting end faces over the clear tower gap, with every movable
piece flat, released, and stable.

Reset variation: the clear gap between the towers takes 2 mm steps from the
values the compiled pieces can bridge, the tower row is translated and rotated
(±34° from the robot's left-right axis, less where a long row would leave the
workspace), and the beam and plate colours are drawn per seed and named in the
prompt. The welded towers and their decals are reposed via ``model.body_pos`` /
``model.body_quat`` within fixed topology; pickup scatter of the loose pieces is
additive on top.

Scene variants: ``Randomizer.scene_xml(seed)`` compiles tower width and height,
beam length and width, and plate length from ten candidates each. ``make_instance``
reads them back from the compiled model, so the sampled gap always fits the
rendered pieces.

The geometry helpers and route checks live in ``castle_route``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_f.castle_route import (
    _CX,
    _END_GAP_MAX_M,
    _FLAT_TOL_RAD,
    DEFAULT_GEOMETRY,
    _geometry_mm,
    apply_route_scene,
    color_name,
    compiled_half,
    route_layout,
    route_status,
    sample_route,
    scene_geometry,
    tower_boxes,
    tower_markers,
)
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
    route_progress,
)
from ora.sim.abc.tasks.reasoning_pnp.group_f.scene_builder import build_scene_xml

STEM = "castle_path"
NAME = f"reasoning_pnp_f_{STEM}"

_SPAN_MASS = 0.08
_CAP_MASS = 0.05

_TOWER_BODIES = (f"s30f_{STEM}_towerA", f"s30f_{STEM}_towerB")
_MARKER_BODIES = ("s30f_marker_padA", "s30f_marker_padB")
PIECE_JOINTS = tuple(f"s30f_{STEM}_p{k}_joint" for k in range(3))
_PIECE_BODIES = tuple(f"s30f_{STEM}_p{k}" for k in range(3))

_REFERENCE_SETTLE_SECONDS = 1.0
_MAX_DRIFT_M = 0.004


def _scene(geometry: dict = DEFAULT_GEOMETRY) -> SceneDef:
    boxes = tower_boxes(STEM, geometry)
    halves = (geometry["beam_half"], geometry["beam_half"], geometry["plate_half"])
    nominal = ((_CX, -0.26), (_CX, 0.26), (0.60, -0.17))
    masses = (_SPAN_MASS, _SPAN_MASS, _CAP_MASS)
    for k in range(3):
        boxes.append(Box(_PIECE_BODIES[k], PIECE_JOINTS[k], halves[k], "", masses[k], nominal[k]))
    return SceneDef(STEM, f"yam_reasoning_pnp_f_{STEM}", tuple(boxes), tower_markers(geometry))


SCENE: SceneDef = _scene()


def instance(seed: int, geometry: dict = DEFAULT_GEOMETRY, *, configuration: dict | None = None) -> Instance:
    if configuration is None:
        sample = sample_route(seed, geometry, 77)
        lay = route_layout(geometry, sample["gap"], sample["rng"])
    else:
        from ora.sim.abc.tasks.reasoning_pnp.group_f.castle_configuration import resolve

        config, geometry = resolve(configuration)
        sample = {
            "gap": config["gap_mm"] / 1000,
            "beam_color": config["beam_color"],
            "plate_color": config["plate_color"],
        }
        lay = route_layout(
            geometry,
            sample["gap"],
            np.random.default_rng(0),
            row_pose=(
                np.asarray([config["row_x_m"], config["row_y_m"]]),
                np.pi / 2 + np.deg2rad(config["row_turn_deg"]),
            ),
        )
    yaw = lay["yaw"]
    ref = {
        PIECE_JOINTS[0]: pose(*lay["beam_xy"][0], lay["beam_z"], yaw=yaw),
        PIECE_JOINTS[1]: pose(*lay["beam_xy"][1], lay["beam_z"], yaw=yaw),
        PIECE_JOINTS[2]: pose(*lay["center"], lay["plate_z"], yaw=yaw),
    }
    halves = (geometry["beam_half"], geometry["beam_half"], geometry["plate_half"])
    goal = {
        "kind": "castle_path",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "piece_joints": list(PIECE_JOINTS),
        "piece_halves": [list(h) for h in halves],
        "tower_bodies": list(_TOWER_BODIES),
        "tower_positions": lay["tower_positions"],
        "tower_yaws": [yaw, yaw],
        "row_yaw": yaw,
        "clear_gap_m": sample["gap"],
        "marker_bodies": {
            name: [p[0], p[1], MARKER_Z] for name, p in zip(_MARKER_BODIES, lay["tower_positions"], strict=True)
        },
        "marker_yaws": {name: yaw for name in _MARKER_BODIES},
        "region_center": lay["center"],
        "region_half": lay["region_half"],
        "tower_half": list(geometry["tower_half"]),
        "table_top_z": TABLE_TOP_Z,
        "end_gap_max_m": _END_GAP_MAX_M,
        "flat_tol_rad": float(_FLAT_TOL_RAD),
        "beam_color": sample["beam_color"],
        "plate_color": sample["plate_color"],
        "material_colors": {
            f"{_PIECE_BODIES[0]}_mat": sample["beam_color"],
            f"{_PIECE_BODIES[1]}_mat": sample["beam_color"],
            f"{_PIECE_BODIES[2]}_mat": sample["plate_color"],
        },
        **_geometry_mm(geometry),
    }
    beam, plate = color_name(sample["beam_color"]), color_name(sample["plate_color"])
    prompt = (
        f"Complete the castle path between the two gray towers. Lay one {beam} beam on each tower so the "
        f"two beams' inner ends meet over the gap between the towers, then set the {plate} plate across "
        "that joint so it rests on both beams. Let go so the walkway stands on its own."
    )
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    # Tier the relational end-face distance, not distance to one arbitrary reference.
    placement_tolerance_keys = ("end_gap_max_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return PIECE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._route = {
            "piece_halves": np.asarray(goal["piece_halves"], dtype=np.float64),
            "tower_positions": np.asarray(goal["tower_positions"], dtype=np.float64),
            "tower_yaws": np.asarray(goal["tower_yaws"], dtype=np.float64),
            "tower_half": np.asarray(goal["tower_half"], dtype=np.float64),
            "table_z": float(goal["table_top_z"]),
            "end_gap_max": float(goal["end_gap_max_m"]),
            "flat_tol": float(goal["flat_tol_rad"]),
        }

    def _score(self, positions, quats, yaws, released):
        grasped = np.broadcast_to(~released[:, None], positions.shape[:2])
        return self._score_with_grasps(positions, quats, yaws, grasped)

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        keys = ("route_connected", "beams_on_towers", "inner_ends_meet", "plate_on_both_beams", "pieces_flat")
        metrics = {key: np.zeros(batch, bool) for key in keys}
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        for b in range(batch):
            status = route_status(positions[b], quats[b], yaws[b], **self._route)
            for key in keys:
                metrics[key][b] = status[key]
            eligible = self._placement_nonpenetrating(
                positions[b],
                yaws[b],
                self._route["piece_halves"],
                fixed_boxes=(self._route["tower_positions"], self._route["tower_yaws"], self._route["tower_half"]),
                quats=quats[b],
            )
            available = eligible & ~grasped[b]
            goal_now[b] = bool(all(status.values()) and released[b] and eligible.all())
            route, beams, ends, plate = route_progress(positions[b], quats[b], yaws[b], available, self._route, status)
            shaping[b] = (3 * route + 2 * beams + 2 * ends + 2 * plate) / 9
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, metrics


class Randomizer(TaskRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)
    LOOSE_JOINTS = PIECE_JOINTS
    SAMPLED_GOAL_KEYS = (
        "tower_positions",
        "tower_yaws",
        "clear_gap_m",
        "piece_joints",
        "piece_halves",
        "tower_half",
        "end_gap_max_m",
        "flat_tol_rad",
        "beam_color",
        "plate_color",
        "tower_size_mm",
        "beam_size_mm",
        "plate_size_mm",
    )

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's tower, beam and plate sizes."""
        return build_scene_xml(_scene(scene_geometry(seed)))

    def make_instance(self, model: Any, seed: int) -> Instance:
        geometry = {
            "tower_half": compiled_half(model, _TOWER_BODIES[0]),
            "beam_half": compiled_half(model, _PIECE_BODIES[0]),
            "plate_half": compiled_half(model, _PIECE_BODIES[2]),
        }
        if compiled_half(model, _TOWER_BODIES[1]) != geometry["tower_half"]:
            raise ValueError("castle path towers must share one compiled size")
        if compiled_half(model, _PIECE_BODIES[1]) != geometry["beam_half"]:
            raise ValueError("castle path beams must share one compiled size")
        return instance(seed, geometry)

    def destination_regions(self, inst: Instance) -> tuple[Region, ...]:
        goal = inst.goal
        return (Region(tuple(goal["region_center"]), tuple(goal["region_half"]), goal["row_yaw"]),)

    def apply_scene(self, model, data, inst: Instance) -> None:
        super().apply_scene(model, data, inst)
        apply_route_scene(model, inst.goal)


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "077",
    "source_spec_name": "Complete the Castle Path",
    "max_chunks": 20,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "One interchangeable beam rests directly on each fixed tower, with its centre over the tower top. "
        "The inner end faces meet within 30 mm by default (8 mm with the legacy profile) over the clear tower gap, "
        "and the plate bears on both "
        "beams across that joint. The assembly is connected, table-rooted and fully supported, every "
        "movable piece flat within 5 degrees, released."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of independently reset-normalized "
        "native progress at 30/15/5 mm end-face gaps. Coarse native completion defines success; "
        "full precision scores 0.9. Each beam earns support credit independently; plate and route credit "
        "require their released supports. Physical supports, flatness and release apply per contributing piece. "
        "Explicit legacy retains the 8 mm end-face rule and maximum reward 1."
    ),
    "simplifications": (
        "Three-piece flat route between equal-height welded towers. The clear gap takes 2 mm steps the compiled "
        "beams can bridge; the row is translated and rotated in the tower frame. Loose pieces scatter outside the "
        "route. Tower, beam and plate sizes are compiled scene variants."
    ),
    "seed_params": "clear tower gap; row translation and yaw; beam and plate colours; loose supply XY/yaw.",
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
            "row translation",
            "row yaw (up to 34 degrees where the row fits; about 20 on the registry scene)",
            "beam and plate colours",
            "loose supply XY/yaw",
            "scene variants: tower width/height, beam length/width, plate length",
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
