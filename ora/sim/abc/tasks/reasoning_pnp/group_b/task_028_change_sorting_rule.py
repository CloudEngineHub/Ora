"""Task 028 — Change the Sorting Rule.

The two sorting stages independently vary their order and shape/color assignments. Block hues and
the five region hues come from one draw of a palette without look-alike pairs, so no block shares a
region hue and the prompt names every region by hue. The region block translates and mirrors to
either side of the table. All five regions remain visible. Both stages require released placements
resting on the table and are recorded immediately; the instance declares a physical reference for
each stage.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp.group_b import change_sorting_options as O
from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C
from ora.sim.abc.tasks.reasoning_pnp.group_b.scene_build import MODELS_DIR, assemble_scene

SPEC_ID = "028"
SOURCE_NAME = "Change the Sorting Rule"
TASK_NAME = "reasoning_pnp_b_change_sorting_rule"
SCENE_NAME = "reasoning_pnp_b_change_sorting_rule"
SCENE_XML_NAME = "yam_reasoning_pnp_b_change_sorting_rule.xml"
EVALUATOR_NAME = "reasoning_pnp_b_change_sorting_rule"
REFERENCE_SETTLE_SECONDS = 2.0
MAX_CHUNKS = 50
HORIZON_SECONDS = 200.0
# A resting block sits within a millimetre of its table height; 4 mm rejects a
# block held or floating just above the table.
TABLE_Z_TOL_M = 0.004

_HZ = 0.0125
PIECES: tuple[C.BlockSpec, ...] = (
    C.BlockSpec(
        "s28_r_sq",
        "s28_r_sq_joint",
        "box",
        (0.020, 0.020, _HZ),
        0.06,
        "s28_red",
        {"color": "red", "shape_class": "square"},
    ),
    C.BlockSpec(
        "s28_r_bar",
        "s28_r_bar_joint",
        "box",
        (0.0275, 0.014, _HZ),
        0.06,
        "s28_red",
        {"color": "red", "shape_class": "bar"},
    ),
    C.BlockSpec(
        "s28_r_tri",
        "s28_r_tri_joint",
        "triangular_prism",
        (0.025, 0.025, _HZ),
        0.06,
        "s28_red",
        {"color": "red", "shape_class": "triangle"},
    ),
    C.BlockSpec(
        "s28_b_sq",
        "s28_b_sq_joint",
        "box",
        (0.020, 0.020, _HZ),
        0.06,
        "s28_blue",
        {"color": "blue", "shape_class": "square"},
    ),
    C.BlockSpec(
        "s28_b_bar",
        "s28_b_bar_joint",
        "box",
        (0.0275, 0.014, _HZ),
        0.06,
        "s28_blue",
        {"color": "blue", "shape_class": "bar"},
    ),
    C.BlockSpec(
        "s28_b_tri",
        "s28_b_tri_joint",
        "triangular_prism",
        (0.025, 0.025, _HZ),
        0.06,
        "s28_blue",
        {"color": "blue", "shape_class": "triangle"},
    ),
)
REGIONS: tuple[C.RegionSpec, ...] = (
    C.RegionSpec("s28_red_region", (0.502, 0.365), (0.040, 0.075), "s28_reg0", "red"),
    C.RegionSpec("s28_blue_region", (0.608, 0.365), (0.040, 0.075), "s28_reg1", "blue"),
    C.RegionSpec("s28_sq_region", (0.502, 0.205), (0.040, 0.065), "s28_reg2", "square"),
    C.RegionSpec("s28_bar_region", (0.608, 0.205), (0.040, 0.065), "s28_reg3", "bar"),
    C.RegionSpec("s28_tri_region", (0.555, 0.060), (0.044, 0.065), "s28_reg4", "triangle"),
)
COLOR_TO_REGION = {"red": "s28_red_region", "blue": "s28_blue_region"}
SHAPE_TO_REGION = {"square": "s28_sq_region", "bar": "s28_bar_region", "triangle": "s28_tri_region"}
_COLOR_REGIONS = tuple(COLOR_TO_REGION.values())
_SHAPE_REGIONS = tuple(SHAPE_TO_REGION.values())
REGION_NAMES = tuple(r.name for r in REGIONS)
_COLORS = ("red", "blue")
_SHAPES = ("square", "bar", "triangle")
_SHAPE_PLURAL = {"square": "squares", "bar": "bars", "triangle": "triangles"}
# Each sort key names the block attribute it reads and the region group it fills.
_KEY_ATTR = {"color": "color", "shape": "shape_class"}
_KEY_REGIONS = {"color": _COLOR_REGIONS, "shape": _SHAPE_REGIONS}
_KEY_ORDERS = (("color", "shape"), ("shape", "color"))
# Every region takes its own hue, and no block shares a region hue: the two
# block hues and the five region hues are disjoint slices of one palette draw.
_DEFAULT_REGION_COLORS = dict(zip(REGION_NAMES, ("green", "yellow", "pink", "cyan", "black"), strict=True))
MATERIALS: dict[str, tuple[float, float, float, float]] = {
    "s28_red": C.COLOR_RGBA["red"],
    "s28_blue": C.COLOR_RGBA["blue"],
    **{r.material: C.COLOR_RGBA[_DEFAULT_REGION_COLORS[r.name]] for r in REGIONS},
}
_HOME_XY = C.supply_grid([p.joint for p in PIECES], x_lo=0.47, x_hi=0.73, y_lo=-0.08, y_hi=0.08)


def build_scene_xml() -> str:
    return assemble_scene(model_name=SCENE_NAME, pieces=PIECES, home_xy=_HOME_XY, materials=MATERIALS, regions=REGIONS)


def sample_instance_params(seed: int) -> tuple[tuple[str, str], dict[str, str], dict[str, str]]:
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2871]))
    key_order = _KEY_ORDERS[int(rng.integers(len(_KEY_ORDERS)))]
    colors = C.balanced_permutation(_COLOR_REGIONS, seed)
    shapes = C.balanced_permutation(_SHAPE_REGIONS, seed)
    return key_order, dict(zip(_COLORS, colors, strict=True)), dict(zip(_SHAPES, shapes, strict=True))


def sample_colors(seed: int) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(block color attribute -> hue, region -> hue)`` from one palette draw."""

    hues = C.sample_hues(seed, 2877)
    color_labels = dict(zip(_COLORS, hues[: len(_COLORS)], strict=True))
    region_colors = dict(zip(REGION_NAMES, hues[len(_COLORS) : len(_COLORS) + len(REGIONS)], strict=True))
    return color_labels, region_colors


def sample_mirrored(seed: int) -> bool:
    """Whether the region block sits on the robot-right instead of the robot-left side."""

    return bool(np.random.default_rng(np.random.SeedSequence([int(seed), 2873])).integers(2))


def region_layout(seed: int) -> dict[str, list[float]]:
    """Translate the region block, then mirror it across the table centreline on half the seeds."""

    centers = C.translated_centers(
        {r.name: r.center_xy for r in REGIONS}, C.layout_offset(seed, dx=(-0.001, 0.001), dy=(-0.10, 0.005))
    )
    if sample_mirrored(seed):
        centers = {name: [x, -y] for name, (x, y) in centers.items()}
    return centers


def build_goal(
    key_order: tuple[str, str] = ("color", "shape"),
    color_to_region: dict[str, str] | None = None,
    shape_to_region: dict[str, str] | None = None,
    color_labels: dict[str, str] | None = None,
    region_colors: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "kind": "change_sorting_rule",
        "key_order": list(key_order),
        "color_to_region": dict(color_to_region if color_to_region is not None else COLOR_TO_REGION),
        "shape_to_region": dict(shape_to_region if shape_to_region is not None else SHAPE_TO_REGION),
        "color_labels": dict(color_labels if color_labels is not None else zip(_COLORS, _COLORS, strict=True)),
        "region_colors": dict(region_colors if region_colors is not None else _DEFAULT_REGION_COLORS),
        "stability_seconds": 0.0,
        "region_placement_tol_m": 0.0,
        "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
    }


def _stage_text(key: str, mapping: dict[str, str], region_colors: dict[str, str]) -> str:
    if key == "color":
        where = ", ".join(f"the {val} blocks in the {region_colors[region]} region" for val, region in mapping.items())
        return f"by color ({where})"
    where = ", ".join(
        f"the {_SHAPE_PLURAL[val]} in the {region_colors[region]} region" for val, region in mapping.items()
    )
    return f"by shape ({where})"


def _hue_list(hues: list[str]) -> str:
    return hues[0] if len(hues) == 1 else ", ".join(hues[:-1]) + f" and {hues[-1]}"


def build_prompt(
    key_order: tuple[str, str],
    color_to_region: dict[str, str],
    shape_to_region: dict[str, str],
    region_colors: dict[str, str],
) -> str:
    mapping = {"color": color_to_region, "shape": shape_to_region}
    k1, k2 = key_order
    cleared = _hue_list([region_colors[region] for region in _KEY_REGIONS[k1]])
    return (
        f"First sort the blocks {_stage_text(k1, mapping[k1], region_colors)}. After that arrangement is complete, "
        f"regroup the same blocks {_stage_text(k2, mapping[k2], region_colors)} and leave the {cleared} "
        "regions empty."
    )


def build_instance(seed: int, *, options: dict[str, Any] | None = None) -> dict[str, Any]:
    resolved = O.sample_options(seed) if options is None else O.validate_options(options)
    key_order = tuple(resolved["key_order"])
    color_labels = dict(zip(_COLORS, resolved["hues"][:2], strict=True))
    region_colors = dict(zip(REGION_NAMES, resolved["hues"][2:], strict=True))
    color_to_region = dict(zip(color_labels.values(), resolved["color_regions"], strict=True))
    shape_to_region = dict(zip(_SHAPES, resolved["shape_regions"], strict=True))
    centers = C.translated_centers({r.name: r.center_xy for r in REGIONS}, (resolved["dx"], resolved["dy"]))
    if resolved["mirror"]:
        centers = {name: [x, -y] for name, (x, y) in centers.items()}
    goal = {
        **build_goal(key_order, color_to_region, shape_to_region, color_labels, region_colors),
        "region_centers": centers,
        "marker_bodies": C.marker_bodies_from_centers(centers),
    }
    first_key = key_order[0]
    assignment = {p.joint: goal[f"{first_key}_to_region"][sampled_attribute(p, first_key, goal)] for p in PIECES}
    goal["prestage_reference_poses"] = [C.region_reference(PIECES, assignment, REGIONS, goal["region_centers"])]
    return {
        "prompt": build_prompt(key_order, color_to_region, shape_to_region, region_colors),
        "task_name": TASK_NAME,
        "seed": int(seed),
        "resolved_options": resolved,
        "goal": goal,
        "_recolor": {
            **{f"s28_{color}": label for color, label in color_labels.items()},
            **{r.material: region_colors[r.name] for r in REGIONS},
        },
    }


def sampled_attribute(piece: C.BlockSpec, key: str, goal: dict[str, Any]) -> str:
    value = piece.attrs[_KEY_ATTR[key]]
    return goal["color_labels"][value] if key == "color" else value


PROMPT = build_instance(0)["prompt"]


class ChangeSortingRuleEvaluator(C.GroupBEvaluator):
    """Latch the sampled first sorting key, then require the second sorting key."""

    placement_tolerance_keys = ("region_placement_tol_m",)

    def target_region_distance(self, pos_xy: np.ndarray, quat: np.ndarray, block_idx: int, region_name: str) -> float:
        """Minimum XY translation to fit the full footprint with the native clearance."""
        polygon = self._project_polygon(self._pieces[block_idx], pos_xy, quat)
        center = self._region_center[region_name]
        polygon = C._to_region_frame(polygon, center, self._region_yaw.get(region_name, 0.0))
        half = self._region_half[region_name] - self.region_margin_m
        lower_shift = center - half - polygon.min(axis=0)
        upper_shift = center + half - polygon.max(axis=0)
        if np.any(lower_shift > upper_shift):
            return float("inf")
        shift = np.maximum(lower_shift, np.minimum(0.0, upper_shift))
        return float(np.linalg.norm(shift))

    def _in_target_region(self, pos_xy, quat, block_idx, region_name) -> bool:
        if not self._placement_is_tier:
            return self.in_region(pos_xy, quat, block_idx, region_name)
        return (
            self.target_region_distance(pos_xy, quat, block_idx, region_name)
            <= self._active_goal()["region_placement_tol_m"]
        )

    def __init__(self, *, table_z_tol_m: float = TABLE_Z_TOL_M, **kwargs: Any) -> None:
        super().__init__(table_z_tol_m=table_z_tol_m, **kwargs)

    def pieces(self) -> tuple[C.BlockSpec, ...]:
        return PIECES

    def region_specs(self) -> tuple[C.RegionSpec, ...]:
        return REGIONS

    def default_goal(self) -> dict[str, Any]:
        return build_goal()

    def reset(self, *, nworld: int = 1) -> None:
        super().reset(nworld=nworld)
        self._s1_done = np.zeros((nworld,), dtype=bool)

    def _all_in(self, positions, quats, on_table, mapping, key) -> tuple[int, bool]:
        """Return (#blocks in their mapped region, any_block_in_a_wrong_region)."""
        correct, wrong = 0, False
        regions = set(mapping.values())
        for i, piece in enumerate(self._pieces):
            target = mapping[sampled_attribute(piece, key, self._active_goal())]
            if self._in_target_region(positions[i, :2], quats[i], i, target) and on_table[i]:
                correct += 1
            for region_name in regions:
                if region_name != target and self.in_region(positions[i, :2], quats[i], i, region_name):
                    wrong = True
        return correct, wrong

    def _any_in_regions(self, positions, quats, region_names) -> bool:
        for i in range(len(self._pieces)):
            for region_name in region_names:
                if self.in_region(positions[i, :2], quats[i], i, region_name):
                    return True
        return False

    def score_world(self, positions, yaws, released, on_table, world, *, quats):
        goal = self._active_goal()
        n = len(self._pieces)
        clear = self.nonoverlapping_pieces(positions, quats)
        nonoverlap = bool(clear.all())
        rest_ok = bool(np.all(on_table)) and released and nonoverlap

        key1, key2 = goal["key_order"]
        map1 = goal[f"{key1}_to_region"]
        map2 = goal[f"{key2}_to_region"]

        c1, w1 = self._all_in(positions, quats, on_table & clear, map1, key1)
        stage1_ok = rest_ok and c1 == n and not w1

        self._s1_done[world] |= stage1_ok

        c2, w2 = self._all_in(positions, quats, on_table & clear, map2, key2)
        stage1_regions_empty = not self._any_in_regions(positions, quats, _KEY_REGIONS[key1])
        stage2_ok = rest_ok and c2 == n and not w2 and stage1_regions_empty

        goal_ok = bool(self._s1_done[world]) and stage2_ok
        if self._s1_done[world]:
            progress = 0.5 + 0.5 * (c2 / n)
        else:
            progress = 0.5 * (c1 / n)
        return (
            goal_ok,
            progress,
            {
                "stage1_done": bool(self._s1_done[world]),
                "stage1_observed": bool(self._s1_done[world]),
                "stage1_correct": int(c1),
                "stage2_correct": int(c2),
                "stage1_regions_empty": bool(stage1_regions_empty),
            },
        )


def build_reference(seed: int, goal: dict[str, Any]) -> dict:
    key = goal["key_order"][1]
    assignment = {p.joint: goal[f"{key}_to_region"][sampled_attribute(p, key, goal)] for p in PIECES}
    return C.region_reference(PIECES, assignment, REGIONS, goal["region_centers"])


class ChangeSortingRuleRandomizer(C.ScatterRandomizer):
    def __init__(self, *, options: dict[str, Any] | None = None) -> None:
        self.options = None if options is None else O.validate_options(options, require_supply=True)

    def clone(self) -> "ChangeSortingRuleRandomizer":
        return type(self)(options=self.options)

    def randomize(self, model: Any, data: Any, seed: int | None = None, request: Any | None = None):
        if self.options is None:
            state = super().randomize(model, data, seed=seed, request=request)
            state.metadata["resolved_options"] = O.record_supply(
                state.metadata["resolved_options"], state.object_states
            )
            return state
        s = 0 if seed is None else int(seed)
        meta = build_instance(s, options=self.options)
        goal = meta["goal"]
        objects = O.apply_supply(model, data, self.options, goal)
        C.recolor_blocks(model, meta.pop("_recolor"))
        C.apply_marker_bodies(model, goal["marker_bodies"])
        mujoco.mj_forward(model, data)
        meta["reference_poses"] = build_reference(s, goal)
        goal["max_drift_m"] = 0.004
        C.record_sampled_attributes(goal, model=model, pieces=PIECES, seed=s, prompt=meta["prompt"])
        state = C.RandomizationState(seed=s, object_states=objects, metadata=meta)
        return self.finalize_state(model, state)

    pieces_spec = PIECES
    destination_regions = REGIONS
    destination_slots = ()
    source_region = None
    instance_builder = staticmethod(build_instance)
    reference_builder = staticmethod(build_reference)


def group_task() -> C.GroupTask:
    sim_spec = SimTaskSpec(
        name=TASK_NAME,
        env_task=SCENE_NAME,
        prompt=PROMPT,
        max_chunks=MAX_CHUNKS,
        description="Sort by the first sampled color/shape rule, latch, then regroup by the second rule.",
        evaluator_name=EVALUATOR_NAME,
        aliases=("sim_reasoning_pnp_b_change_sorting_rule", "change the sorting rule"),
    )
    scene_spec = SceneTaskSpec(name=SCENE_NAME, scene_xml=MODELS_DIR / SCENE_XML_NAME)
    return C.GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=ChangeSortingRuleEvaluator,
        randomizer=ChangeSortingRuleRandomizer(),
        asset_packages=("i2rt_yam",),
        manifest=MANIFEST,
    )


_FIXED_AXES = (
    "Two color groups each contain three shapes. Group count stays fixed; the two block hues and the "
    "five region hues are disjoint draws from a palette without look-alike pairs, independent of "
    "region assignments, stage order and the mirrored layout.",
    "All five destination markers are visible from reset; stage order is conveyed by the prompt.",
)

MANIFEST: dict[str, Any] = {
    "task_id": TASK_NAME,
    "source_spec_id": SPEC_ID,
    "source_spec_name": SOURCE_NAME,
    "prompt": "per-seed key order + color/shape->region assignments, regions named by hue (see build_prompt); "
    "representative: " + PROMPT,
    "prompt_generator": "build_instance(seed, options=...) -> metadata['prompt']; seeded options remain the default",
    "explicit_configuration": {
        "entrypoint": "ChangeSortingRuleRandomizer(options=resolved_options)",
        "replay_field": "metadata.resolved_options",
        "dimensions": ["key_order", "color_regions", "shape_regions", "hues", "mirror", "dx", "dy", "supply"],
        "supply_fields": ["x", "y", "yaw"],
        "validation": "Native bounds, full collision footprints, 10 mm clearance, and 100 mm XY center span",
    },
    "entrypoint": TASK_NAME,
    "scene_xml": SCENE_XML_NAME,
    "evaluator_name": EVALUATOR_NAME,
    "min_distinct_instances": 20,
    "randomization_protocol": {
        "topology": "fixed",
        "seeds": list(range(20)),
        "marker_translation": "continuous XY plus a mirror across the table centreline, independently seeded",
        "size": "fixed",
        "reference": "per-instance, table-supported",
        "clearance_m": 0.01,
        "fixed_axes": list(_FIXED_AXES),
    },
    "seed_params": {
        "layout": "full region-aware supply scatter",
        "scene_vars": (
            "The two sorting stages independently vary their order and shape/color assignments. Block and "
            "region hues are sampled without overlap; the region block translates and mirrors. All five "
            "regions remain visible. Both stages require released placements and are recorded "
            "immediately; the instance declares a physical reference for each stage."
        ),
        "eval_seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    },
    "assets": ["i2rt_yam", "inline box/triangular_prism primitives"],
    "success_definition": (
        "Stage 1 (all 6 in the correct key-1 region, released) latched first, THEN "
        "stage 2 (all 6 in the correct key-2 region, key-1 regions empty, released, "
        "resting within 4 mm of table height, non-overlapping). Key order and both assignments are per-seed."
    ),
    "reward_definition": (
        "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Physical and release conditions gate task work; no additive reset bonuses. "
        "Default reasoning_pnp_placement_v2 uses 30/15/5 mm distance to a fully contained footprint. "
        "Reward is 0.3 times the sum of independently normalized native tier progress (maximum 0.9); "
        "success follows the coarse tier. Stage histories are independent; legacy remains explicit."
    ),
    "units": {"length": "m", "reward": "unitless [0,1]"},
    "horizon": {"max_chunks": MAX_CHUNKS, "seconds": HORIZON_SECONDS},
    "simplifications": list(_FIXED_AXES),
    "integration_notes": "GROUP_TASKS entry 'reasoning_pnp_b_change_sorting_rule'.",
}
