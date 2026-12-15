"""Task 036 — Sort by Color, Then Length.

Six bars, a short and a long one in each of three colors, are scattered freely for a two-key
ordering task. A reset samples the required color order, the within-color length direction, three
distinct hues, the row heading (arrow toward either side, tilted up to 10 degrees) and the row
translation. Scene variants compile the short and long bar lengths in whole millimetres. The arrow
marks increasing slot order.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Sequence

import mujoco
import numpy as np
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp import protocol as P
from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C
from ora.sim.abc.tasks.reasoning_pnp.group_b.scene_build import MODELS_DIR, assemble_scene

SPEC_ID = "036"
SOURCE_NAME = "Sort by Color, Then Length"
TASK_NAME = "reasoning_pnp_b_sort_by_color_then_length"
SCENE_NAME = "reasoning_pnp_b_sort_by_color_then_length"
SCENE_XML_NAME = "yam_reasoning_pnp_b_sort_by_color_then_length.xml"
EVALUATOR_NAME = "reasoning_pnp_b_sort_by_color_then_length"
REFERENCE_SETTLE_SECONDS = 0.5
MAX_CHUNKS = 24
HORIZON_SECONDS = 160.0
SLOT_TOL_M = 0.020
YAW_TOL_RAD = 0.14
MAX_ROW_TILT_RAD = float(np.deg2rad(10.0))
ROW_DX = (-0.025, 0.02)
ROW_DY = (-0.05, 0.05)

_HZ = 0.0125
# Logical color groups. Body and material names keep these labels; the visible hue of each group
# is sampled per reset and recorded in the goal's ``color_labels``.
_COLORS = ("red", "blue", "yellow")
_SIZES = ("short", "long")
# Scene variants: short bar length and the extra length of the long bar, whole millimetres.
SHORT_LENGTHS_MM = tuple(range(40, 51))
LONG_EXTRA_MM = tuple(range(30, 41))
DEFAULT_SHORT_MM = 45
DEFAULT_LONG_MM = 75
_SHORT, _LONG = DEFAULT_SHORT_MM / 1000.0, DEFAULT_LONG_MM / 1000.0


def build_pieces(short_mm: int = DEFAULT_SHORT_MM, long_mm: int = DEFAULT_LONG_MM) -> tuple[C.BlockSpec, ...]:
    return tuple(
        C.BlockSpec(
            f"s36_{c}_{size}",
            f"s36_{c}_{size}_joint",
            "box",
            (length_mm / 2000.0, 0.015, _HZ),
            0.07,
            f"s36_{c}m",
            {"color": c, "size": size, "length": length_mm / 1000.0},
        )
        for c in _COLORS
        for size, length_mm in zip(_SIZES, (short_mm, long_mm), strict=True)
    )


PIECES: tuple[C.BlockSpec, ...] = build_pieces()
ROW_SLOTS: tuple[C.RowSlotSpec, ...] = tuple(
    C.RowSlotSpec(f"s36_slot{k}", (0.585, -0.2125 + 0.085 * k)) for k in range(6)
)
MATERIALS: dict[str, tuple[float, float, float, float]] = {
    **{f"s36_{c}m": C.COLOR_RGBA[c] for c in _COLORS},
    "s30b_slot": (0.70, 0.70, 0.74, 1.0),
}
_HOME_XY = C.supply_grid([p.joint for p in PIECES], x_lo=0.47, x_hi=0.58, y_lo=-0.26, y_hi=0.26)


def scene_dimensions(seed: int) -> tuple[int, int]:
    """Short and long bar lengths (mm) of scene variant ``seed``, from their own stream."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3631]))
    short_mm = SHORT_LENGTHS_MM[int(rng.integers(len(SHORT_LENGTHS_MM)))]
    return short_mm, short_mm + LONG_EXTRA_MM[int(rng.integers(len(LONG_EXTRA_MM)))]


def build_scene_xml(short_mm: int = DEFAULT_SHORT_MM, long_mm: int = DEFAULT_LONG_MM) -> str:
    """Complete scene XML; the defaults build the committed registry scene."""

    return assemble_scene(
        model_name=SCENE_NAME,
        pieces=build_pieces(short_mm, long_mm),
        home_xy=_HOME_XY,
        materials=MATERIALS,
        row_slots=ROW_SLOTS,
    )


def compiled_pieces(model: Any) -> tuple[C.BlockSpec, ...]:
    """Bars with dimensions and lengths read from the compiled model."""

    return tuple(
        C.BlockSpec(
            p.name, p.joint, p.shape, p.half_extents, p.mass, p.material, {**p.attrs, "length": 2.0 * p.half_extents[0]}
        )
        for p in C.compiled_pieces(model, PIECES)
    )


def compiled_lengths_mm(pieces: Sequence[C.BlockSpec]) -> dict[str, int]:
    """Whole-millimetre short and long lengths; raises if they are not whole or not shared per size."""

    lengths: dict[str, set[float]] = {size: set() for size in _SIZES}
    for piece in pieces:
        lengths[piece.attrs["size"]].add(round(piece.attrs["length"] * 1000.0, 6))
    out = {}
    for size, values in lengths.items():
        if len(values) != 1:
            raise ValueError(f"{size} bars have differing lengths {sorted(values)} mm")
        value = values.pop()
        if abs(value - round(value)) > 1e-6:
            raise ValueError(f"{size} bar length {value} mm is not a whole millimetre")
        out[size] = int(round(value))
    if out["short"] >= out["long"]:
        raise ValueError(f"short bars ({out['short']} mm) must be shorter than long bars ({out['long']} mm)")
    return out


_WITHIN_ORDERS = ("short_first", "long_first")


def sample_instance_params(seed: int) -> tuple[list[str], str, bool]:
    """Logical color order, within-color order and whether the row points toward -y."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3671]))
    flip_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3607]))
    return (
        list(C.balanced_permutation(_COLORS, seed)),
        _WITHIN_ORDERS[int(rng.integers(len(_WITHIN_ORDERS)))],
        bool(flip_rng.integers(2)),
    )


def sample_color_labels(seed: int) -> dict[str, str]:
    """Visible hue of each logical color group, three distinct hues with no look-alike pair."""

    return dict(zip(_COLORS, C.sample_hues(seed, 3613)[: len(_COLORS)], strict=True))


def build_prompt(color_order: list[str], within_order: str) -> str:
    within = (
        "place the shorter bar before the longer one"
        if within_order == "short_first"
        else "place the longer bar before the shorter one"
    )
    return (
        "Starting at the arrow and following its pointing direction, sort the bars into one row by color: "
        + ", ".join(color_order)
        + f". Within each color, {within}, with each bar's long axis across the row."
    )


def build_instance(seed: int, pieces: Sequence[C.BlockSpec] = PIECES) -> dict[str, Any]:
    color_order, within_order, flipped = sample_instance_params(seed)
    color_labels = sample_color_labels(seed)
    color_order = [color_labels[color] for color in color_order]
    goal = C.oriented_row_goal(
        {
            "kind": "sort_by_color_then_length",
            "color_order": color_order,
            "color_labels": color_labels,
            "within_order": within_order,
            "lengths_mm": compiled_lengths_mm(pieces),
            "stability_seconds": 0.0,
            "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
            "slot_tol_m": SLOT_TOL_M,
        },
        ROW_SLOTS,
        seed,
        flipped=flipped,
        max_tilt_rad=MAX_ROW_TILT_RAD,
        dx=ROW_DX,
        dy=ROW_DY,
    )
    return {
        "prompt": build_prompt(color_order, within_order),
        "task_name": TASK_NAME,
        "seed": int(seed),
        "goal": goal,
        "_recolor": {f"s36_{color}m": label for color, label in color_labels.items()},
    }


PROMPT = build_instance(0)["prompt"]


def _size_order(within_order: str) -> tuple[str, str]:
    return ("short", "long") if within_order == "short_first" else ("long", "short")


class SortByColorThenLengthEvaluator(C.GroupBEvaluator):
    placement_tolerance_keys = ("slot_tol_m",)

    def __init__(self, **kwargs):
        kwargs.setdefault("slot_tol_m", SLOT_TOL_M)
        super().__init__(**kwargs)

    def pieces(self) -> tuple[C.BlockSpec, ...]:
        return compiled_pieces(self.model)

    def row_slot_specs(self) -> tuple[C.RowSlotSpec, ...]:
        return ROW_SLOTS

    def default_goal(self) -> dict[str, Any]:
        return {
            "kind": "sort_by_color_then_length",
            "color_order": list(_COLORS),
            "color_labels": dict(zip(_COLORS, _COLORS, strict=True)),
            "within_order": "short_first",
            "lengths_mm": compiled_lengths_mm(self._pieces),
            "row_yaw": 0.0,
            "stability_seconds": 0.0,
            "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
            "slot_tol_m": SLOT_TOL_M,
        }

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
        color_order = goal["color_order"]
        first, second = _size_order(goal.get("within_order", "short_first"))
        tol = float(goal.get("slot_tol_m", self.slot_tol_m))
        row_yaw = float(goal["row_yaw"])
        # Expected (color, size) per slot index.
        expected = {}
        for c_idx, color in enumerate(color_order):
            expected[2 * c_idx] = (color, first)
            expected[2 * c_idx + 1] = (color, second)

        idx = list(range(len(self._pieces)))
        assign, bijection = self.slot_assignment(positions, idx, tol)
        placed = 0
        for i in idx:
            slot = assign[i]
            if slot is None:
                continue
            k = self.slot_order_index(slot)
            exp_color, exp_size = expected[k]
            piece = self._pieces[i]
            yaw_ok = C.long_axis_yaw_error(float(yaws[i]) - row_yaw) <= YAW_TOL_RAD
            if (
                goal["color_labels"][piece.attrs["color"]] == exp_color
                and piece.attrs["size"] == exp_size
                and on_table[i]
                and yaw_ok
            ):
                placed += 1
        goal_ok = bijection and placed == len(self._pieces) and released
        return goal_ok, placed / len(self._pieces), {"bars_in_correct_slot": int(placed)}


def build_reference(seed: int, goal: dict[str, Any], pieces: Sequence[C.BlockSpec] = PIECES) -> dict:
    by_attributes = {(goal["color_labels"][p.attrs["color"]], p.attrs["size"]): p for p in pieces}
    order = [by_attributes[color, size] for color in goal["color_order"] for size in _size_order(goal["within_order"])]
    return C.oriented_slot_reference(order, ROW_SLOTS, goal["slot_centers"], goal["row_yaw"])


class SortByColorThenLengthRandomizer(C.ScatterRandomizer):
    pieces_spec = PIECES
    destination_regions = ()
    destination_slots = ROW_SLOTS
    source_region = None
    instance_builder = staticmethod(build_instance)
    reference_builder = staticmethod(build_reference)

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's short and long bar lengths."""

        return build_scene_xml(*scene_dimensions(seed))

    def make_instance(self, model: Any, seed: int) -> dict[str, Any]:
        return build_instance(seed, compiled_pieces(model))

    def make_reference(self, model: Any, seed: int, goal: dict[str, Any]) -> dict:
        return build_reference(seed, goal, compiled_pieces(model))


def validate_explicit_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate exact task choices without sampling, rounding or substituting values.

    Supply is either ``None`` for native seeded scatter or a complete mapping from
    joint names to ``x_m``, ``y_m`` and ``yaw_deg``. Explicit poses must also pass
    native footprint constraints when applied to the compiled model.
    """
    expected = {
        "colors",
        "color_order",
        "within_order",
        "row_flipped",
        "row_tilt_deg",
        "row_dx_mm",
        "row_dy_mm",
        "short_mm",
        "long_extra_mm",
        "supply",
        "seed",
    }
    if set(config) != expected:
        raise ValueError(f"configuration fields must be exactly {sorted(expected)}")
    out = deepcopy(config)
    colors = out["colors"]
    if not isinstance(colors, list) or len(colors) != 3 or len(set(colors)) != 3:
        raise ValueError("colors must be three distinct visible hues")
    if not set(colors) <= set(C.DISTINCT_HUES):
        raise ValueError(f"colors must come from {C.DISTINCT_HUES}")
    C.require_compatible_hues(colors)
    if not isinstance(out["color_order"], list) or sorted(out["color_order"]) != sorted(_COLORS):
        raise ValueError("color_order must be a permutation of logical groups red, blue, yellow")
    if out["within_order"] not in _WITHIN_ORDERS:
        raise ValueError("within_order must be short_first or long_first")
    if type(out["row_flipped"]) is not bool:
        raise ValueError("row_flipped must be boolean")
    if type(out["seed"]) is not int or not 0 <= out["seed"] <= 2**32 - 1:
        raise ValueError("seed must be an integer in [0, 2**32-1]")
    for name, low, high in (("row_tilt_deg", -10, 10), ("row_dx_mm", -25, 20), ("row_dy_mm", -50, 50)):
        value = out[name]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if not low <= value <= high:
            raise ValueError(f"{name} must be in [{low}, {high}]")
    for name, choices in (("short_mm", SHORT_LENGTHS_MM), ("long_extra_mm", LONG_EXTRA_MM)):
        if type(out[name]) is not int or out[name] not in choices:
            raise ValueError(f"{name} must be one of {choices} millimetres")
    supply = out["supply"]
    if supply is not None:
        if not isinstance(supply, dict) or set(supply) != {p.joint for p in PIECES}:
            raise ValueError("supply must contain all six bar joints")
        for joint, pose in supply.items():
            if not isinstance(pose, dict) or set(pose) != {"x_m", "y_m", "yaw_deg"}:
                raise ValueError(f"{joint}: supply pose needs x_m, y_m, yaw_deg")
            for key, low, high in (("x_m", 0.46, 0.65), ("y_m", -0.45, 0.45), ("yaw_deg", -180, 180)):
                value = pose[key]
                if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value):
                    raise ValueError(f"{joint}.{key} must be finite")
                if not low <= value <= high:
                    raise ValueError(f"{joint}.{key} must be in [{low}, {high}]")
    return out


def build_explicit_instance(config: dict[str, Any]) -> dict[str, Any]:
    """Build prompt, goal and compiled bar dimensions from authoritative choices."""
    config = validate_explicit_config(config)
    pieces = build_pieces(config["short_mm"], config["short_mm"] + config["long_extra_mm"])
    meta = build_instance(config["seed"], pieces)
    labels = dict(zip(_COLORS, config["colors"], strict=True))
    order = [labels[group] for group in config["color_order"]]
    yaw = C.wrap_angle(np.deg2rad(config["row_tilt_deg"]) + (np.pi if config["row_flipped"] else 0.0))
    nominal = np.asarray([slot.center_xy for slot in ROW_SLOTS])
    pivot = nominal.mean(axis=0)
    rotation = np.asarray([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    world = (nominal - pivot) @ rotation.T + pivot + np.asarray([config["row_dx_mm"], config["row_dy_mm"]]) / 1000
    centers = {slot.name: xy.tolist() for slot, xy in zip(ROW_SLOTS, world, strict=True)}
    meta["goal"].update(
        color_labels=labels,
        color_order=order,
        within_order=config["within_order"],
        slot_centers=centers,
        marker_bodies=C.marker_bodies_from_centers(centers),
        marker_quats={C.marker_body_name(slot.name): C.yaw_quat(yaw) for slot in ROW_SLOTS},
        row_yaw=float(yaw),
        row_flipped=config["row_flipped"],
    )
    meta["prompt"] = build_prompt(order, config["within_order"])
    meta["_recolor"] = {f"s36_{color}m": label for color, label in labels.items()}
    meta["explicit_config"] = config
    return meta


def apply_explicit_instance(model: mujoco.MjModel, data: mujoco.MjData, config: dict[str, Any]) -> C.RandomizationState:
    """Apply exact choices and native scatter constraints; reject infeasible supply poses.

    The caller provides a fresh home-state model compiled with the selected dimensions.
    Native task geometry, reward and replay contracts are unchanged. No fallback
    resampling occurs for explicit supply poses.
    """
    meta = build_explicit_instance(config)
    config = meta["explicit_config"]
    pieces = compiled_pieces(model)
    if compiled_lengths_mm(pieces) != meta["goal"]["lengths_mm"]:
        raise ValueError("explicit dimensions do not match the compiled model")
    goal = meta["goal"]
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    probe.qvel[:] = data.qvel
    regions = [P.Region(tuple(goal["slot_centers"][s.name]), (0.055, 0.055), goal["row_yaw"]) for s in ROW_SLOTS]
    joints = [p.joint for p in pieces]
    if config["supply"] is None:
        objects = P.scatter_objects(
            model,
            probe,
            seed=config["seed"],
            joints=joints,
            bounds=C.TABLE_BOUNDS,
            regions=regions,
            clearance_m=0.01,
            max_layout_attempts=100,
        )
    else:
        objects = {
            p.joint: {
                "pos": [
                    config["supply"][p.joint]["x_m"],
                    config["supply"][p.joint]["y_m"],
                    C.TABLE_TOP_Z + p.half_extents[2],
                ],
                "quat": C.yaw_quat(np.deg2rad(config["supply"][p.joint]["yaw_deg"])),
            }
            for p in pieces
        }
        C.apply_object_poses(model, probe, objects)
        mujoco.mj_forward(model, probe)
        footprints = P.object_footprints(model, probe, joints)
        roots = {P._joint_root(model, joint)[0] for joint in joints}
        obstacles = [
            P._geom_footprint(model, probe, int(g))
            for g in P._collision_geoms(model)
            if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
        ]
        placed = []
        for joint in joints:
            for footprint in footprints[joint]:
                xy = footprint.vertices
                if not ((xy[:, 0] >= 0.46) & (xy[:, 0] <= 0.65) & (xy[:, 1] >= -0.45) & (xy[:, 1] <= 0.45)).all():
                    raise ValueError(f"{joint}: whole footprint must lie within table bounds")
                if any(P.polygons_overlap(xy, region.vertices(), clearance_m=0.01) for region in regions):
                    raise ValueError(
                        f"{joint}: supply intersects a destination exclusion region or its 10 mm clearance"
                    )
                if any(P._footprints_collide(footprint, obstacle, 0.01) for obstacle in (*obstacles, *placed)):
                    raise ValueError(f"{joint}: supply violates native fixture/piece 10 mm clearance")
            placed.extend(footprints[joint])
        xy = np.asarray([objects[joint]["pos"][:2] for joint in joints])
        if np.any(np.ptp(xy, axis=0) < 0.10):
            raise ValueError("supply centers must span at least 100 mm on both X and Y")
    C.recolor_blocks(model, meta.pop("_recolor"))
    C.apply_marker_bodies(model, goal["marker_bodies"])
    C.apply_marker_quats(model, goal["marker_quats"])
    data.qvel[:] = 0
    C.apply_object_poses(model, data, objects)
    goal["max_drift_m"] = 0.004
    meta["reference_poses"] = build_reference(config["seed"], goal, pieces)
    meta["sampling"] = C.sampling_record(joints, C.TABLE_BOUNDS, regions, clearance_m=0.01)
    if config["supply"] is None:
        config["supply"] = {
            joint: {
                "x_m": pose["pos"][0],
                "y_m": pose["pos"][1],
                "yaw_deg": float(np.rad2deg(C.yaw_from_quat(np.asarray(pose["quat"])))),
            }
            for joint, pose in objects.items()
        }
    C.record_sampled_attributes(goal, model=model, pieces=pieces, seed=config["seed"], prompt=meta["prompt"])
    state = C.RandomizationState(seed=config["seed"], object_states=objects, metadata=meta)
    return P.ReasoningSceneRandomizer().finalize_state(model, state)


def group_task() -> C.GroupTask:
    sim_spec = SimTaskSpec(
        name=TASK_NAME,
        env_task=SCENE_NAME,
        prompt=PROMPT,
        max_chunks=MAX_CHUNKS,
        description="Two-key sort of six bars: sampled color order, then sampled length direction within each color.",
        evaluator_name=EVALUATOR_NAME,
        aliases=("sim_reasoning_pnp_b_sort_by_color_then_length", "sort by color then length"),
    )
    scene_spec = SceneTaskSpec(name=SCENE_NAME, scene_xml=MODELS_DIR / SCENE_XML_NAME)
    return C.GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=SortByColorThenLengthEvaluator,
        randomizer=SortByColorThenLengthRandomizer(),
        asset_packages=("i2rt_yam",),
        manifest=MANIFEST,
    )


MANIFEST: dict[str, Any] = {
    "task_id": TASK_NAME,
    "source_spec_id": SPEC_ID,
    "source_spec_name": SOURCE_NAME,
    "prompt": "per-seed color order + within-color order (see generator build_instance); representative: " + PROMPT,
    "entrypoint": TASK_NAME,
    "scene_xml": SCENE_XML_NAME,
    "evaluator_name": EVALUATOR_NAME,
    "min_distinct_instances": 20,
    "randomization_protocol": {
        "topology": "fixed",
        "seeds": list(range(20)),
        "marker_translation": "continuous XY, independently seeded",
        "marker_rotation": "row heading flips per seed and tilts up to 10 degrees; slot bodies rotate with it",
        "size": "scene variant: short bar 40-50 mm, long bar 30-40 mm longer in 1 mm steps (registry 45 mm and 75 mm)",
        "reference": "per-instance, table-supported",
        "clearance_m": 0.01,
        "fixed_axes": [
            (
                "Three color groups each contain a short and a long bar. Group count stays fixed; leng"
                "ths change only through compiled scene variants and hues are sampled per reset."
            ),
            "The legacy profile retains a 20 mm slot tolerance; placement tiers use 30, 15 and 5 mm.",
        ],
    },
    "seed_params": {
        "layout": "full region-aware supply scatter; task-essential occupied starts documented below",
        "scene_vars": (
            "Six bars are scattered freely for a two-key ordering task. The required color order, "
            "within-color length direction, hues, row heading and continuous row translation vary "
            "independently across seeds. The arrow marks increasing slot order."
        ),
        "eval_seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    },
    "assets": ["i2rt_yam", "inline box primitives"],
    "success_definition": (
        "All 6 bars bijective to the 6 slots with slot k holding the required "
        "(color_order[k//2], short/long) bar, long axis across the row within ~8 deg of the row heading, "
        "resting, released."
    ),
    "reward_version": "reasoning_pnp_placement_v2",
    "placement_tiers_m": (0.030, 0.015, 0.005),
    "reward_definition": (
        "Placement precision reward: 0.3 times the sum of remaining task progress at 30, 15 and 5 mm. "
        "Each precision score retains color, length, orientation, support and release checks. "
        "Reset earns zero; a precise valid solution scores 0.9."
    ),
    "units": {"length": "m", "angle": "rad", "reward": "unitless [0,0.9]"},
    "horizon": {"max_chunks": MAX_CHUNKS, "seconds": HORIZON_SECONDS},
    "prompt_generator": "build_instance(seed) -> metadata['prompt'] via sample_instance_params(seed)",
    "simplifications": [
        (
            "Three color groups each contain a short and a long bar. Group count stays fixed; "
            "three compatible visible hues vary independently of ordering and row translation. "
            "Lengths vary through compiled scene dimensions."
        ),
        "The legacy profile retains a 20 mm slot tolerance; placement tiers use 30, 15 and 5 mm.",
    ],
    "integration_notes": "GROUP_TASKS entry 'reasoning_pnp_b_sort_by_color_then_length'; prompt is per-seed.",
}
