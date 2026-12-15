"""Task 032 — Order Prisms by Height.

A cube and three square prisms stand on their square ends in one marked row, ordered by height
from the arrow. A ball and a cone are unnamed distractors that must stay off the row. Each reset
samples the height direction, the row heading (arrow toward either side, tilted up to 10 degrees),
the row translation and four distinct piece hues. Scene variants compile the base width and the
height step in half millimetres; the shortest solid is always a cube.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C
from ora.sim.abc.tasks.reasoning_pnp.group_b.scene_build import MODELS_DIR, assemble_scene

SPEC_ID = "032"
SOURCE_NAME = "Order Prisms by Height"
TASK_NAME = "reasoning_pnp_b_order_prisms_by_height"
SCENE_NAME = "reasoning_pnp_b_order_prisms_by_height"
SCENE_XML_NAME = "yam_reasoning_pnp_b_order_prisms_by_height.xml"
EVALUATOR_NAME = "reasoning_pnp_b_order_prisms_by_height"
REFERENCE_SETTLE_SECONDS = 3.0
MAX_CHUNKS = 22
HORIZON_SECONDS = 150.0
SLOT_TOL_M = 0.020
_DISTRACTOR_CLEAR_M = 0.055
_UPRIGHT_COS_TOL = float(np.cos(np.deg2rad(15.0)))  # A square end's normal within 15 degrees of vertical.
MAX_ROW_TILT_RAD = float(np.deg2rad(10.0))
ROW_DX = (-0.025, 0.025)
ROW_DY = (-0.10, 0.10)

# Scene variants: square base width and height step between consecutive eligible solids,
# on whole- and half-millimetre grids, respectively. The shortest solid is a cube (height == base width).
BASE_WIDTHS_MM = tuple(range(30, 41))
HEIGHT_STEPS_MM = tuple(value / 2 for value in range(40, 51))
DEFAULT_BASE_MM = 35
DEFAULT_STEP_MM = 20
_ELIGIBLE_NAMES = ("s32_cube", "s32_p1", "s32_p2", "s32_p3")
_ELIGIBLE_MASSES = (0.08, 0.09, 0.10, 0.11)


def eligible_heights_mm(base_mm: float, step_mm: float) -> tuple[float, float, float, float]:
    """Heights of the cube and the three prisms, shortest first."""

    return tuple(base_mm + k * step_mm for k in range(4))


def build_pieces(base_mm: float = DEFAULT_BASE_MM, step_mm: float = DEFAULT_STEP_MM) -> tuple[C.BlockSpec, ...]:
    """The four eligible square solids (cube first) followed by the ball and cone distractors."""

    half_base = base_mm / 2000.0
    eligible = tuple(
        C.BlockSpec(
            name,
            f"{name}_joint",
            "box",
            (half_base, half_base, height_mm / 2000.0),
            mass,
            f"s32_e{k}",
            {"eligible": True, "height": height_mm / 1000.0},
        )
        for k, (name, height_mm, mass) in enumerate(
            zip(_ELIGIBLE_NAMES, eligible_heights_mm(base_mm, step_mm), _ELIGIBLE_MASSES, strict=True)
        )
    )
    return (
        *eligible,
        C.BlockSpec("s32_ball", "s32_ball_joint", "sphere", (0.020, 0.020, 0.020), 0.06, "s32_d", {"eligible": False}),
        C.BlockSpec("s32_cone", "s32_cone_joint", "cone", (0.022, 0.022, 0.025), 0.06, "s32_d", {"eligible": False}),
    )


PIECES: tuple[C.BlockSpec, ...] = build_pieces()
_BASE = DEFAULT_BASE_MM / 2000.0  # registry-scene base half-width
ROW_SLOTS: tuple[C.RowSlotSpec, ...] = (
    C.RowSlotSpec("s32_slot0", (0.585, -0.18)),
    C.RowSlotSpec("s32_slot1", (0.585, -0.06)),
    C.RowSlotSpec("s32_slot2", (0.585, 0.06)),
    C.RowSlotSpec("s32_slot3", (0.585, 0.18)),
)
MATERIALS: dict[str, tuple[float, float, float, float]] = {
    "s32_e0": C.COLOR_RGBA["red"],
    "s32_e1": C.COLOR_RGBA["blue"],
    "s32_e2": C.COLOR_RGBA["yellow"],
    "s32_e3": C.COLOR_RGBA["green"],
    "s32_d": C.COLOR_RGBA["gray"],
    "s30b_slot": (0.70, 0.70, 0.74, 1.0),
}
_ELIGIBLE = tuple(i for i, p in enumerate(PIECES) if p.attrs["eligible"])
_CUBE = 0
_DISTRACTORS = tuple(i for i, p in enumerate(PIECES) if not p.attrs["eligible"])
_HOME_XY = C.supply_grid([p.joint for p in PIECES], x_lo=0.46, x_hi=0.58, y_lo=-0.30, y_hi=0.30)


def scene_dimensions(seed: int) -> tuple[int, float]:
    """Base width and height step (mm) of scene variant ``seed``, from independent seed digits."""

    return BASE_WIDTHS_MM[int(seed) % len(BASE_WIDTHS_MM)], HEIGHT_STEPS_MM[
        (int(seed) // len(BASE_WIDTHS_MM)) % len(HEIGHT_STEPS_MM)
    ]


def build_scene_xml(base_mm: float = DEFAULT_BASE_MM, step_mm: float = DEFAULT_STEP_MM) -> str:
    """Complete scene XML; the defaults build the committed registry scene."""

    return assemble_scene(
        model_name=SCENE_NAME,
        pieces=build_pieces(base_mm, step_mm),
        home_xy=_HOME_XY,
        materials=MATERIALS,
        row_slots=ROW_SLOTS,
    )


def compiled_pieces(model: Any) -> tuple[C.BlockSpec, ...]:
    """Task pieces with box dimensions and heights read from the compiled model."""

    pieces = C.compiled_pieces(model, PIECES)
    out = []
    for piece in pieces:
        attrs = dict(piece.attrs)
        if attrs["eligible"]:
            attrs["height"] = 2.0 * piece.half_extents[2]
        out.append(
            C.BlockSpec(piece.name, piece.joint, piece.shape, piece.half_extents, piece.mass, piece.material, attrs)
        )
    return tuple(out)


def compiled_heights_mm(pieces: Sequence[C.BlockSpec]) -> dict[str, float]:
    """Half-millimetre height of each eligible piece; rejects dimensions off that grid."""

    heights = {}
    for i in _ELIGIBLE:
        value = pieces[i].attrs["height"] * 1000.0
        if abs(2 * value - round(2 * value)) > 1e-6:
            raise ValueError(f"{pieces[i].name} height {value} mm is not on the half-millimetre grid")
        heights[pieces[i].joint] = round(2 * value) / 2
    return heights


_ORDERS = ("ascending", "descending")


def sample_order(seed: int) -> str:
    return _ORDERS[int(seed) % len(_ORDERS)]


def sample_flipped(seed: int) -> bool:
    """Whether the row and arrow point toward -y, from a stream independent of the order."""

    return bool(np.random.default_rng(np.random.SeedSequence([int(seed), 3207])).integers(2))


def build_goal(
    order: str = "ascending", heights_mm: dict[str, float] | None = None, seed: int | None = None
) -> dict[str, Any]:
    goal: dict[str, Any] = {
        "kind": "order_prisms_by_height",
        "order": order,
        "heights_mm": dict(heights_mm if heights_mm is not None else compiled_heights_mm(PIECES)),
        "stability_seconds": 0.0,
        "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
        "slot_tol_m": SLOT_TOL_M,
    }
    if seed is not None:
        goal = C.oriented_row_goal(
            goal, ROW_SLOTS, seed, flipped=sample_flipped(seed), max_tilt_rad=MAX_ROW_TILT_RAD, dx=ROW_DX, dy=ROW_DY
        )
    return goal


def build_prompt(order: str) -> str:
    direction = "shortest to tallest" if order == "ascending" else "tallest to shortest"
    return (
        "Stand the cube and the three square prisms upright on their square ends, one on each marked spot, "
        f"ordered from {direction} starting at the arrow and following its direction."
    )


PROMPT = build_prompt(sample_order(0))  # representative prompt for the static spec


def build_instance(seed: int, pieces: Sequence[C.BlockSpec] = PIECES) -> dict[str, Any]:
    order = sample_order(seed)
    hues = C.sample_hues(seed, 3271)
    recolor = {f"s32_e{k}": hues[k] for k in range(4)}
    return {
        "prompt": build_prompt(order),
        "task_name": TASK_NAME,
        "seed": int(seed),
        "goal": build_goal(order, compiled_heights_mm(pieces), seed),
        "_recolor": recolor,
    }


class OrderPrismsByHeightEvaluator(C.GroupBEvaluator):
    placement_tolerance_keys = ("slot_tol_m",)

    def __init__(self, **kwargs):
        kwargs.setdefault("slot_tol_m", SLOT_TOL_M)
        super().__init__(**kwargs)

    def pieces(self) -> tuple[C.BlockSpec, ...]:
        return compiled_pieces(self.model)

    def row_slot_specs(self) -> tuple[C.RowSlotSpec, ...]:
        return ROW_SLOTS

    def default_goal(self) -> dict[str, Any]:
        return build_goal(heights_mm=compiled_heights_mm(self._pieces))

    def configure_from_randomization(self, model, randomization) -> None:
        super().configure_from_randomization(model, randomization)
        self._check_goal_geometry()

    def set_goal(self, goal) -> None:
        super().set_goal(goal)
        self._check_goal_geometry()

    def _check_goal_geometry(self) -> None:
        """Refuse a goal whose recorded dimensions differ from the compiled pieces."""

        goal_heights = self._active_goal()["heights_mm"]
        if goal_heights != compiled_heights_mm(self._pieces):
            raise ValueError(
                f"geometry differs: goal heights {goal_heights} vs compiled scene {compiled_heights_mm(self._pieces)}"
            )

    def score_world(self, positions, yaws, released, on_table, world, *, quats):
        goal = self._active_goal()
        tol = float(goal.get("slot_tol_m", self.slot_tol_m))
        # Rank eligible pieces by compiled height; reverse for a descending row.
        order = sorted(_ELIGIBLE, key=lambda i: self._pieces[i].attrs["height"])
        if goal.get("order", "ascending") == "descending":
            order = list(reversed(order))
        rank_of = {idx: r for r, idx in enumerate(order)}

        assign, bijection = self.slot_assignment(positions, _ELIGIBLE, tol)
        w, x, y, z = quats.T
        body_axes_world_z = np.stack(
            (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)), axis=-1
        )
        # A prism stands on either square end (its local z axis vertical); every cube face is equivalent.
        upright = np.abs(body_axes_world_z[:, 2]) >= _UPRIGHT_COS_TOL
        upright[_CUBE] = np.max(np.abs(body_axes_world_z[_CUBE])) >= _UPRIGHT_COS_TOL
        correctly_ordered = 0
        for i in _ELIGIBLE:
            slot = assign[i]
            if slot is not None and self.slot_order_index(slot) == rank_of[i] and on_table[i] and upright[i]:
                correctly_ordered += 1

        slot_centers = np.asarray(list(self._slot_xy.values()))
        distractors_clear = 0
        for i in _DISTRACTORS:
            dmin = float(np.min(np.linalg.norm(slot_centers - positions[i, :2], axis=1)))
            if dmin > _DISTRACTOR_CLEAR_M:
                distractors_clear += 1

        goal_ok = (
            bijection and correctly_ordered == len(_ELIGIBLE) and distractors_clear == len(_DISTRACTORS) and released
        )
        progress = (correctly_ordered + distractors_clear) / (len(_ELIGIBLE) + len(_DISTRACTORS))
        return (
            goal_ok,
            progress,
            {"eligible_in_order": int(correctly_ordered), "distractors_clear": int(distractors_clear)},
        )


def build_reference(seed: int, goal: dict[str, Any], pieces: Sequence[C.BlockSpec] = PIECES) -> dict:
    order = sorted(_ELIGIBLE, key=lambda i: pieces[i].attrs["height"], reverse=goal["order"] == "descending")
    return C.oriented_slot_reference([pieces[i] for i in order], ROW_SLOTS, goal["slot_centers"], goal["row_yaw"])


class OrderPrismsByHeightRandomizer(C.ScatterRandomizer):
    pieces_spec = PIECES
    destination_regions = ()
    destination_slots = ROW_SLOTS
    source_region = None
    instance_builder = staticmethod(build_instance)
    reference_builder = staticmethod(build_reference)

    def randomize(self, model, data, seed=None, request=None):
        if isinstance(request, dict) and "configuration" in request:
            from ora.sim.abc.tasks.reasoning_pnp.group_b.order_prisms_configuration import apply_configuration

            if set(request) != {"configuration"}:
                raise ValueError("explicit requests accept only the configuration field")
            return apply_configuration(model, data, request["configuration"], seed=0 if seed is None else int(seed))
        return super().randomize(model, data, seed=seed, request=request)

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's base width and height step."""

        return build_scene_xml(*scene_dimensions(seed))

    def make_instance(self, model: Any, seed: int) -> dict[str, Any]:
        return build_instance(seed, compiled_pieces(model))

    def make_reference(self, model: Any, seed: int, goal: dict[str, Any]) -> dict:
        return build_reference(seed, goal, compiled_pieces(model))


def group_task() -> C.GroupTask:
    sim_spec = SimTaskSpec(
        name=TASK_NAME,
        env_task=SCENE_NAME,
        prompt=PROMPT,
        max_chunks=MAX_CHUNKS,
        description="Select eligible solids and stand them upright in the requested height order.",
        evaluator_name=EVALUATOR_NAME,
        aliases=("sim_reasoning_pnp_b_order_prisms_by_height", "order prisms by height"),
    )
    scene_spec = SceneTaskSpec(name=SCENE_NAME, scene_xml=MODELS_DIR / SCENE_XML_NAME)
    return C.GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=OrderPrismsByHeightEvaluator,
        randomizer=OrderPrismsByHeightRandomizer(),
        asset_packages=("i2rt_yam",),
        manifest=MANIFEST,
    )


MANIFEST: dict[str, Any] = {
    "task_id": TASK_NAME,
    "source_spec_id": SPEC_ID,
    "source_spec_name": SOURCE_NAME,
    "prompt": "per-seed row direction (see build_prompt); representative: " + PROMPT,
    "prompt_generator": "build_instance(seed) -> metadata['prompt'] via sample_order(seed)",
    "entrypoint": TASK_NAME,
    "scene_xml": SCENE_XML_NAME,
    "evaluator_name": EVALUATOR_NAME,
    "min_distinct_instances": 20,
    "randomization_protocol": {
        "topology": "fixed",
        "seeds": list(range(20)),
        "marker_translation": "continuous XY, independently seeded",
        "marker_rotation": "row heading flips per seed and tilts up to 10 degrees; slot bodies rotate with it",
        "size": "scene variant: base width 30–40 mm by 1 mm and height step 20–25 mm by 0.5 mm (registry 35 mm, 20 mm)",
        "reference": "per-instance, table-supported",
        "clearance_m": 0.01,
        "fixed_axes": [
            "Distractor shapes stay fixed; the eligible heights change only through compiled scene variants.",
            "The legacy profile retains a 20 mm slot tolerance; placement tiers use 30, 15 and 5 mm.",
        ],
    },
    "seed_params": {
        "layout": "full region-aware supply scatter; task-essential occupied starts documented below",
        "scene_vars": (
            "Four eligible upright solids and two distractors receive full supply scatter and samp"
            "led distinct hues. Height direction alternates by seed; the row heading flips and til"
            "ts and its position varies continuously. The arrow beside the first slot defines incr"
            "easing slot order."
        ),
        "eval_seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    },
    "assets": ["i2rt_yam", "inline box/sphere/cone primitives"],
    "success_definition": (
        "All 4 eligible solids one-per-slot in the requested ascending/descending height order, "
        "standing on a square end (any face for the cube), its normal within 15 degrees of vertical, "
        "bijective to slots 0..3, both distractors >55 mm from every slot, released."
    ),
    "reward_version": "reasoning_pnp_placement_v2",
    "placement_tiers_m": (0.030, 0.015, 0.005),
    "reward_definition": (
        "Placement reward is 0.3 times the sum of reset-normalized task progress at 30, 15 and 5 mm. "
        "Four correctly ordered placements contribute at most 0.225 each; full precision scores 0.9. "
        "Upright support, release and 55 mm distractor clearance retain their existing predicates."
    ),
    "legacy_reward_definition": (
        "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Physical and release conditions gate task work; no additive reset bonuses. "
        "Full valid solution scores 1."
    ),
    "units": {"length": "m", "reward": "unitless [0,0.9]"},
    "horizon": {"max_chunks": MAX_CHUNKS, "seconds": HORIZON_SECONDS},
    "simplifications": [
        "Distractor shapes stay fixed; the eligible heights change only through compiled scene variants.",
        "The legacy profile retains a 20 mm slot tolerance; placement tiers use 30, 15 and 5 mm.",
    ],
    "integration_notes": "GROUP_TASKS entry 'reasoning_pnp_b_order_prisms_by_height'.",
}
