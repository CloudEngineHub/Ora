"""Task 033 — Insert into a Sorted Row.

Four bars sit packed together at one end of a five-spot row, sorted by length from the arrow; the
fifth spot, at the other end, is free. The loose bar is named by its color, so where it belongs
must be read from the bar lengths, and bars after it have to shift along the row. A reset samples
the loose length, the sort direction, which end is packed, the row heading (arrow toward either
side, tilted up to 10 degrees), the row translation and five distinct hues. Scene variants
compile the shortest length in whole millimetres and the length step in half millimetres.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp import protocol
from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C
from ora.sim.abc.tasks.reasoning_pnp.group_b.scene_build import MODELS_DIR, assemble_scene

SPEC_ID = "033"
SOURCE_NAME = "Insert into a Sorted Row"
TASK_NAME = "reasoning_pnp_b_insert_into_sorted_row"
SCENE_NAME = "reasoning_pnp_b_insert_into_sorted_row"
SCENE_XML_NAME = "yam_reasoning_pnp_b_insert_into_sorted_row.xml"
EVALUATOR_NAME = "reasoning_pnp_b_insert_into_sorted_row"
REFERENCE_SETTLE_SECONDS = 2.0
MAX_CHUNKS = 20
HORIZON_SECONDS = 130.0
SLOT_TOL_M = 0.020
YAW_TOL_RAD = 0.14  # ~8 degrees
MAX_ROW_TILT_RAD = float(np.deg2rad(10.0))
ROW_DX = (-0.025, 0.015)
ROW_DY = (-0.05, 0.05)

_HZ = 0.0125
# Scene variants: shortest bar length and the step between consecutive lengths, on 1 mm and 0.5 mm grids.
MIN_LENGTHS_MM = tuple(range(30, 41))
LENGTH_STEPS_MM = tuple(value / 2 for value in range(32, 45))
DEFAULT_MIN_MM = 40
DEFAULT_STEP_MM = 20


def bar_lengths_mm(min_mm: float, step_mm: float) -> tuple[float, ...]:
    """The five bar lengths, shortest first."""

    return tuple(min_mm + k * step_mm for k in range(5))


def build_pieces(min_mm: float = DEFAULT_MIN_MM, step_mm: float = DEFAULT_STEP_MM) -> tuple[C.BlockSpec, ...]:
    return tuple(
        C.BlockSpec(
            f"s33_bar{k}",
            f"s33_bar{k}_joint",
            "box",
            (length_mm / 2000.0, 0.015, _HZ),
            0.06 + 0.01 * k,
            f"s33_m{k}",
            {"length": length_mm / 1000.0},
        )
        for k, length_mm in enumerate(bar_lengths_mm(min_mm, step_mm))
    )


PIECES: tuple[C.BlockSpec, ...] = build_pieces()
_LENGTHS = tuple(p.attrs["length"] for p in PIECES)
ROW_SLOTS: tuple[C.RowSlotSpec, ...] = tuple(C.RowSlotSpec(f"s33_slot{k}", (0.585, -0.24 + 0.12 * k)) for k in range(5))
_BAR_COLORS = ("red", "blue", "yellow", "green", "orange")
MATERIALS: dict[str, tuple[float, float, float, float]] = {
    **{f"s33_m{k}": C.COLOR_RGBA[_BAR_COLORS[k]] for k in range(5)},
    "s30b_slot": (0.70, 0.70, 0.74, 1.0),
}
_HOME_XY = C.supply_grid([p.joint for p in PIECES], x_lo=0.47, x_hi=0.58, y_lo=-0.24, y_hi=0.24)


def scene_dimensions(seed: int) -> tuple[int, float]:
    """Shortest length and length step (mm) of scene variant ``seed``.

    Uses seed digits disjoint from the episode's loose-bar (``seed % 5``) and direction
    (``seed % 2``) choices, so an exporter passing one seed to both still covers every pairing.
    """

    return (
        MIN_LENGTHS_MM[(int(seed) // 10) % len(MIN_LENGTHS_MM)],
        LENGTH_STEPS_MM[(int(seed) // (10 * len(MIN_LENGTHS_MM))) % len(LENGTH_STEPS_MM)],
    )


def build_scene_xml(min_mm: float = DEFAULT_MIN_MM, step_mm: float = DEFAULT_STEP_MM) -> str:
    """Complete scene XML; the defaults build the committed registry scene."""

    return assemble_scene(
        model_name=SCENE_NAME,
        pieces=build_pieces(min_mm, step_mm),
        home_xy=_HOME_XY,
        materials=MATERIALS,
        row_slots=ROW_SLOTS,
    )


def compiled_pieces(model: Any) -> tuple[C.BlockSpec, ...]:
    """Bars with dimensions and lengths read from the compiled model."""

    return tuple(
        C.BlockSpec(p.name, p.joint, p.shape, p.half_extents, p.mass, p.material, {"length": 2.0 * p.half_extents[0]})
        for p in C.compiled_pieces(model, PIECES)
    )


def compiled_lengths_mm(pieces: Sequence[C.BlockSpec]) -> dict[str, float]:
    """Half-millimetre length of each bar; rejects dimensions off that grid."""

    lengths = {}
    for piece in pieces:
        value = piece.attrs["length"] * 1000.0
        if abs(2 * value - round(2 * value)) > 1e-6:
            raise ValueError(f"{piece.name} length {value} mm is not on the half-millimetre grid")
        lengths[piece.joint] = round(2 * value) / 2
    return lengths


_ORDERS = ("ascending", "descending")


def sample_instance_params(seed: int) -> tuple[int, str, bool]:
    """Loose bar index, sort direction and whether the four bars are packed from the first spot."""

    packed_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3319]))
    return int(seed) % len(PIECES), _ORDERS[int(seed) % 2], bool(packed_rng.integers(2))


def sample_flipped(seed: int) -> bool:
    """Whether the row and arrow point toward -y, from its own stream."""

    return bool(np.random.default_rng(np.random.SeedSequence([int(seed), 3307])).integers(2))


def build_goal(
    order: str = "ascending", lengths_mm: dict[str, float] | None = None, seed: int | None = None
) -> dict[str, Any]:
    goal: dict[str, Any] = {
        "kind": "insert_into_sorted_row",
        "order": order,
        "lengths_mm": dict(lengths_mm if lengths_mm is not None else compiled_lengths_mm(PIECES)),
        "row_yaw": 0.0,
        "stability_seconds": 0.0,
        "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
        "slot_tol_m": SLOT_TOL_M,
    }
    if seed is not None:
        goal = C.oriented_row_goal(
            goal, ROW_SLOTS, seed, flipped=sample_flipped(seed), max_tilt_rad=MAX_ROW_TILT_RAD, dx=ROW_DX, dy=ROW_DY
        )
    return goal


def build_prompt(order: str, loose_color: str) -> str:
    direction = "shortest to longest" if order == "ascending" else "longest to shortest"
    return (
        f"Four bars lie packed at one end of the marked row, sorted {direction} from the arrow, and the spot at "
        f"the other end is free. Insert the {loose_color} bar so that all five bars fill the row, one per spot, "
        f"sorted {direction} starting at the arrow and following its direction, each bar's long axis across "
        "the row. Shift bars along the row where needed."
    )


PROMPT = build_prompt(sample_instance_params(0)[1], _BAR_COLORS[sample_instance_params(0)[0]])


def ranked(pieces: Sequence[C.BlockSpec], order: str) -> list[int]:
    """Piece indices in their required slot order."""

    return sorted(range(len(pieces)), key=lambda i: pieces[i].attrs["length"], reverse=order == "descending")


class InsertIntoSortedRowEvaluator(C.GroupBEvaluator):
    placement_tolerance_keys = ("slot_tol_m",)

    def __init__(self, **kwargs):
        kwargs.setdefault("slot_tol_m", SLOT_TOL_M)
        super().__init__(**kwargs)

    def pieces(self) -> tuple[C.BlockSpec, ...]:
        return compiled_pieces(self.model)

    def row_slot_specs(self) -> tuple[C.RowSlotSpec, ...]:
        return ROW_SLOTS

    def default_goal(self) -> dict[str, Any]:
        return build_goal(lengths_mm=compiled_lengths_mm(self._pieces))

    def configure_from_randomization(self, model, randomization) -> None:
        super().configure_from_randomization(model, randomization)
        self._check_goal_geometry()

    def set_goal(self, goal) -> None:
        super().set_goal(goal)
        self._check_goal_geometry()

    def _check_goal_geometry(self) -> None:
        """Refuse a goal whose recorded dimensions differ from the compiled pieces."""

        goal_lengths = self._active_goal()["lengths_mm"]
        if goal_lengths != compiled_lengths_mm(self._pieces):
            raise ValueError(
                f"geometry differs: goal lengths {goal_lengths} vs compiled scene {compiled_lengths_mm(self._pieces)}"
            )

    def score_world(self, positions, yaws, released, on_table, world, *, quats):
        goal = self._active_goal()
        tol = float(goal.get("slot_tol_m", self.slot_tol_m))
        row_yaw = float(goal["row_yaw"])
        idx = list(range(len(self._pieces)))
        rank_of = {i: r for r, i in enumerate(ranked(self._pieces, goal.get("order", "ascending")))}
        assign, bijection = self.slot_assignment(positions, idx, tol)
        placed = 0
        target_errors = np.zeros(len(idx), dtype=np.float64)
        valid = np.zeros(len(idx), dtype=bool)
        for i in idx:
            slot = assign[i]
            target = self._slot_xy[self.row_slot_specs()[rank_of[i]].name]
            target_errors[i] = np.linalg.norm(positions[i, :2] - target)
            yaw_ok = C.long_axis_yaw_error(float(yaws[i]) - row_yaw) <= YAW_TOL_RAD
            if slot is not None and self.slot_order_index(slot) == rank_of[i] and on_table[i] and yaw_ok:
                placed += 1
                valid[i] = True
        goal_ok = bijection and placed == len(self._pieces) and released
        return (
            goal_ok,
            placed / len(self._pieces),
            {
                "bars_in_sorted_slot": int(placed),
                "placement_target_errors_m": target_errors,
                "placement_valid_mask": valid,
            },
        )


def build_reference(seed: int, goal: dict[str, Any], pieces: Sequence[C.BlockSpec] = PIECES) -> dict:
    order = ranked(pieces, goal["order"])
    return C.oriented_slot_reference([pieces[i] for i in order], ROW_SLOTS, goal["slot_centers"], goal["row_yaw"])


def packed_start(
    pieces: Sequence[C.BlockSpec], goal: dict[str, Any], new_idx: int, packed_at_start: bool
) -> dict[str, dict[str, list[float]]]:
    """Poses of the four row bars, sorted and packed against one end of the row."""

    row = [i for i in ranked(pieces, goal["order"]) if i != new_idx]
    slots = ROW_SLOTS[:4] if packed_at_start else ROW_SLOTS[1:]
    return C.oriented_slot_reference([pieces[i] for i in row], slots, goal["slot_centers"], goal["row_yaw"])


@dataclass(frozen=True)
class ExplicitRowConfig:
    """Fully specified native row instance; no value is inferred from a seed.

    Colors are indexed by increasing bar length. Loose coordinates constrain the
    whole collision footprint, including the native 10 mm obstacle clearance.
    The 40/20 mm pair is the registry geometry and belongs to the seeded
    compiled variants. Numeric endpoints are inclusive for explicit authoring.
    """

    min_length_mm: float
    length_step_mm: float
    loose_index: int
    order: str
    packed_at_start: bool
    row_flipped: bool
    row_tilt_rad: float
    row_dx_m: float
    row_dy_m: float
    colors: tuple[str, ...]
    loose_x_m: float
    loose_y_m: float
    loose_yaw_rad: float

    def __post_init__(self) -> None:
        for name, options in (("min_length_mm", MIN_LENGTHS_MM), ("length_step_mm", LENGTH_STEPS_MM)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value not in options:
                raise ValueError(f"{name} must be one of {options} millimetres")
        if type(self.loose_index) is not int:
            raise ValueError("loose_index must be an integer")
        if self.loose_index not in range(5):
            raise ValueError("loose_index must be 0 through 4 (increasing length)")
        if self.order not in _ORDERS:
            raise ValueError("order must be ascending or descending")
        if type(self.packed_at_start) is not bool or type(self.row_flipped) is not bool:
            raise ValueError("packed_at_start and row_flipped must be booleans")
        if len(self.colors) != 5 or len(set(self.colors)) != 5 or not set(self.colors) <= set(C.DISTINCT_HUES):
            raise ValueError(f"colors must contain five distinct values from {C.DISTINCT_HUES}")
        C.require_compatible_hues(self.colors)
        object.__setattr__(self, "colors", tuple(self.colors))
        bounds = {
            "row_tilt_rad": (-MAX_ROW_TILT_RAD, MAX_ROW_TILT_RAD),
            "row_dx_m": ROW_DX,
            "row_dy_m": ROW_DY,
            "loose_x_m": C.TABLE_BOUNDS[:2],
            "loose_y_m": C.TABLE_BOUNDS[2:],
            "loose_yaw_rad": (-np.pi, np.pi),
        }
        for name, (low, high) in bounds.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if not low <= value <= high:
                raise ValueError(f"{name} must be in [{low}, {high}]")

    def scene_xml(self) -> str:
        """Compile the exact requested bar dimensions through the native builder."""
        return build_scene_xml(self.min_length_mm, self.length_step_mm)


def explicit_goal(config: ExplicitRowConfig) -> dict[str, Any]:
    """Resolve native target geometry from authoritative controls."""
    pieces = build_pieces(config.min_length_mm, config.length_step_mm)
    goal = build_goal(config.order, compiled_lengths_mm(pieces))
    yaw = C.wrap_angle(config.row_tilt_rad + (np.pi if config.row_flipped else 0.0))
    nominal = np.asarray([slot.center_xy for slot in ROW_SLOTS])
    pivot = nominal.mean(axis=0)
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    world = (nominal - pivot) @ rotation.T + pivot + [config.row_dx_m, config.row_dy_m]
    centers = {slot.name: xy.tolist() for slot, xy in zip(ROW_SLOTS, world, strict=True)}
    return {
        **goal,
        "slot_centers": centers,
        "marker_bodies": C.marker_bodies_from_centers(centers),
        "marker_quats": {C.marker_body_name(slot.name): C.yaw_quat(yaw) for slot in ROW_SLOTS},
        "row_yaw": float(yaw),
        "row_flipped": config.row_flipped,
    }


def _validate_explicit_loose(model, data, joint: str, goal: dict[str, Any]) -> None:
    """Apply precisely the native scatter footprint and obstacle constraints."""
    mujoco.mj_forward(model, data)
    footprints = protocol.object_footprints(model, data, [joint])[joint]
    xmin, xmax, ymin, ymax = C.TABLE_BOUNDS
    for fp in footprints:
        if not np.all(
            (fp.vertices[:, 0] >= xmin)
            & (fp.vertices[:, 0] <= xmax)
            & (fp.vertices[:, 1] >= ymin)
            & (fp.vertices[:, 1] <= ymax)
        ):
            raise ValueError("Loose bar's whole collision footprint must fit within x=[0.46,0.65], y=[-0.45,0.45] m")
    for center in goal["slot_centers"].values():
        region = C.Region(tuple(center), (0.07, 0.04), goal["row_yaw"]).vertices()
        if any(protocol.polygons_overlap(fp.vertices, region, clearance_m=0.01) for fp in footprints):
            raise ValueError("Loose bar must clear every row destination region by 10 mm")
    root, _ = protocol._joint_root(model, joint)
    for geom in protocol._collision_geoms(model):
        if int(model.body_rootid[model.geom_bodyid[geom]]) == root:
            continue
        obstacle = protocol._geom_footprint(model, data, int(geom))
        if any(protocol._footprints_collide(fp, obstacle, 0.01) for fp in footprints):
            raise ValueError(f"Loose bar must clear collision geometry {model.geom(int(geom)).name!r} by 10 mm")


class InsertIntoSortedRowRandomizer(C.ScatterRandomizer):
    """Pack the four sorted bars at one end of the row and rejection-sample the loose bar."""

    pieces_spec = PIECES

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's bar lengths."""

        return build_scene_xml(*scene_dimensions(seed))

    def randomize_explicit(self, model, data, config: ExplicitRowConfig) -> RandomizationState:
        """Apply one validated configuration without sampling or changing reward rules."""
        pieces = compiled_pieces(model)
        expected = compiled_lengths_mm(build_pieces(config.min_length_mm, config.length_step_mm))
        if compiled_lengths_mm(pieces) != expected:
            raise ValueError("Explicit configuration does not match compiled bar lengths; compile config.scene_xml()")
        goal = explicit_goal(config)
        goal["max_drift_m"] = 0.004
        C.recolor_blocks(model, {p.material: color for p, color in zip(pieces, config.colors, strict=True)})
        C.apply_marker_bodies(model, goal["marker_bodies"])
        C.apply_marker_quats(model, goal["marker_quats"])
        reference = build_reference(0, goal, pieces)
        start = packed_start(pieces, goal, config.loose_index, config.packed_at_start)
        loose = pieces[config.loose_index]
        start[loose.joint] = {
            "pos": [config.loose_x_m, config.loose_y_m, C.TABLE_TOP_Z + loose.half_extents[2]],
            "quat": C.yaw_quat(config.loose_yaw_rad),
        }
        C.apply_object_poses(model, data, start)
        _validate_explicit_loose(model, data, loose.joint, goal)
        prompt = build_prompt(config.order, config.colors[config.loose_index])
        goal.update(
            loose_joint=loose.joint,
            loose_color=config.colors[config.loose_index],
            packed_at_start=config.packed_at_start,
        )
        C.record_sampled_attributes(goal, model=model, pieces=pieces, seed=0, prompt=prompt)
        length = expected[loose.joint]
        goal["sampled_attributes"]["new_bar_length_mm"] = length
        state = RandomizationState(
            seed=0,
            object_states=start,
            metadata={
                "task_name": TASK_NAME,
                "prompt": prompt,
                "goal": goal,
                "seed": 0,
                "generation_mode": "explicit",
                "resolved_config": asdict(config),
                "new_bar_length_mm": length,
                "reference_poses": reference,
            },
        )
        return self.finalize_state(model, state)

    def randomize(self, model, data, seed=None, request=None) -> RandomizationState:
        s = int(seed) if seed is not None else 0
        pieces = compiled_pieces(model)
        hues = C.sample_hues(s, 591)[: len(PIECES)]
        C.recolor_blocks(model, {p.material: hue for p, hue in zip(PIECES, hues, strict=True)})
        new_idx, order, packed_at_start = sample_instance_params(s)
        goal = build_goal(order, compiled_lengths_mm(pieces), s)
        goal["max_drift_m"] = 0.004
        C.apply_marker_bodies(model, goal["marker_bodies"])
        C.apply_marker_quats(model, goal["marker_quats"])
        reference = build_reference(s, goal, pieces)
        start = packed_start(pieces, goal, new_idx, packed_at_start)
        C.apply_object_poses(model, data, start)
        bounds = C.TABLE_BOUNDS
        regions = [C.Region(tuple(center), (0.07, 0.04), goal["row_yaw"]) for center in goal["slot_centers"].values()]
        loose = C.scatter_objects(
            model,
            data,
            seed=s,
            joints=[PIECES[new_idx].joint],
            bounds=bounds,
            regions=regions,
            clearance_m=0.01,
            min_span_xy=(0.0, 0.0),
        )
        loose_color = hues[new_idx]
        new_length_mm = compiled_lengths_mm(pieces)[PIECES[new_idx].joint]
        prompt = build_prompt(order, loose_color)
        goal["loose_joint"] = PIECES[new_idx].joint
        goal["loose_color"] = loose_color
        goal["packed_at_start"] = packed_at_start
        C.record_sampled_attributes(goal, model=model, pieces=PIECES, seed=s, prompt=prompt)
        goal["sampled_attributes"]["new_bar_length_mm"] = new_length_mm
        state = RandomizationState(
            seed=s,
            object_states={**start, **loose},
            metadata={
                "prompt": prompt,
                "task_name": TASK_NAME,
                "seed": s,
                "goal": goal,
                "new_bar_length_mm": new_length_mm,
                "reference_poses": reference,
                "sampling": C.sampling_record([PIECES[new_idx].joint], bounds, regions, min_span_xy=(0.0, 0.0)),
            },
        )
        return self.finalize_state(model, state)


def group_task() -> C.GroupTask:
    sim_spec = SimTaskSpec(
        name=TASK_NAME,
        env_task=SCENE_NAME,
        prompt=PROMPT,
        max_chunks=MAX_CHUNKS,
        description="Insert a bar into a length-sorted row so all five bars are ordered.",
        evaluator_name=EVALUATOR_NAME,
        aliases=("sim_reasoning_pnp_b_insert_into_sorted_row", "insert into a sorted row"),
    )
    scene_spec = SceneTaskSpec(name=SCENE_NAME, scene_xml=MODELS_DIR / SCENE_XML_NAME)
    return C.GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=InsertIntoSortedRowEvaluator,
        randomizer=InsertIntoSortedRowRandomizer(),
        asset_packages=("i2rt_yam",),
        manifest=MANIFEST,
    )


MANIFEST: dict[str, Any] = {
    "task_id": TASK_NAME,
    "source_spec_id": SPEC_ID,
    "source_spec_name": SOURCE_NAME,
    "prompt": "per-seed new-bar length + row direction (see build_prompt); representative: " + PROMPT,
    "prompt_generator": (
        "randomizer metadata['prompt'] via build_prompt(order, loose_color) from sample_instance_params(seed)"
    ),
    "entrypoint": TASK_NAME,
    "scene_xml": SCENE_XML_NAME,
    "evaluator_name": EVALUATOR_NAME,
    "min_distinct_instances": 20,
    "randomization_protocol": {
        "topology": "fixed",
        "seeds": list(range(20)),
        "marker_translation": "continuous XY, independently seeded",
        "marker_rotation": "row heading flips per seed and tilts up to 10 degrees; slot bodies rotate with it",
        "size": (
            "scene variant: shortest bar 30–40 mm by 1 mm and length step 16–22 mm by 0.5 mm (registry 40 mm, 20 mm)"
        ),
        "reference": "per-instance, table-supported",
        "clearance_m": 0.01,
        "fixed_axes": [
            (
                "Four sorted bars packed at one end of the row are the task premise; only the loose ba"
                "r needs supply scatter."
            ),
            "Bar lengths change only through compiled scene variants; hues vary per reset.",
            "The legacy profile retains a 20 mm slot tolerance; placement tiers use 30, 15 and 5 mm.",
        ],
    },
    "seed_params": {
        "layout": "full region-aware supply scatter; task-essential occupied starts documented below",
        "scene_vars": (
            "Four sorted bars are packed at one end of a translated, rotated row. A seed independe"
            "ntly selects the loose length, sort direction, packed end, row heading, hues and cont"
            "inuous layout; the loose bar is rejection-sampled against the packed bars and the row."
        ),
        "eval_seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    },
    "assets": ["i2rt_yam", "inline box primitives"],
    "success_definition": (
        "All 5 bars one-per-slot in the requested length order (bijective, slot order == length rank), "
        "long axis across the row within ~8 deg of the row heading, resting, released."
    ),
    "reward_version": "reasoning_pnp_placement_v2",
    "placement_tiers_m": (0.030, 0.015, 0.005),
    "reward_definition": (
        "Placement v2: 0.3 times the sum of remaining-work progress at 30, 15 and 5 mm radial XY. "
        "Each tier preserves sorted rank, table support and yaw requirements. "
        "Correctly ranked reset bars enter each tier's baseline; precise completion scores 0.9."
    ),
    "units": {"length": "m", "angle": "rad", "reward": "unitless [0,0.9]"},
    "horizon": {"max_chunks": MAX_CHUNKS, "seconds": HORIZON_SECONDS},
    "simplifications": [
        ("Four sorted bars packed at one end are the task premise; only the one loose bar needs supply scatter."),
        "Bar lengths change only through compiled scene variants; hues vary per reset.",
        "The legacy profile retains a 20 mm slot tolerance; placement tiers use 30, 15 and 5 mm.",
    ],
    "integration_notes": "GROUP_TASKS entry 'reasoning_pnp_b_insert_into_sorted_row'; custom placement randomizer.",
}
