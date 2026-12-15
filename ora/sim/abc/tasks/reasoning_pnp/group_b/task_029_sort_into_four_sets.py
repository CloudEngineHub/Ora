"""Task 029 — Sort into Four Sets.

Eight blocks (four triangles, two squares, two bars) are scattered across the free supply. Each seed
samples a key shape, a key hue and which blocks carry the key hue, so every one of the four
(key hue?, key shape?) classes holds one to three blocks. The four regions take hues no block uses
and are named by hue; non-key blocks take decoy hues from the rest of a palette without look-alike
pairs. Region assignment and marker translation vary independently.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C
from ora.sim.abc.tasks.reasoning_pnp.group_b.scene_build import MODELS_DIR, assemble_scene

SPEC_ID = "029"
SOURCE_NAME = "Sort into Four Sets"
TASK_NAME = "reasoning_pnp_b_sort_into_four_sets"
SCENE_NAME = "reasoning_pnp_b_sort_into_four_sets"
SCENE_XML_NAME = "yam_reasoning_pnp_b_sort_into_four_sets.xml"
EVALUATOR_NAME = "reasoning_pnp_b_sort_into_four_sets"
REFERENCE_SETTLE_SECONDS = 2.0
MAX_CHUNKS = 36
HORIZON_SECONDS = 160.0
# A resting block sits within a millimetre of its table height; 4 mm rejects a
# block held or floating just above the table.
TABLE_Z_TOL_M = 0.004

_HZ = 0.0125
_TRI_HALF = (0.028, 0.028, _HZ)
_SQUARE_HALF = (0.024, 0.024, _HZ)
_BAR_HALF = (0.032, 0.016, _HZ)


def _blk(name: str, shape_class: str, index: int) -> C.BlockSpec:
    shape, half = {
        "triangle": ("triangular_prism", _TRI_HALF),
        "square": ("box", _SQUARE_HALF),
        "bar": ("box", _BAR_HALF),
    }[shape_class]
    return C.BlockSpec(name, f"{name}_joint", shape, half, 0.07, f"s29_m{index}", {"shape_class": shape_class})


PIECES: tuple[C.BlockSpec, ...] = (
    _blk("s29_tri0", "triangle", 0),
    _blk("s29_tri1", "triangle", 1),
    _blk("s29_tri2", "triangle", 2),
    _blk("s29_tri3", "triangle", 3),
    _blk("s29_sq0", "square", 4),
    _blk("s29_sq1", "square", 5),
    _blk("s29_bar0", "bar", 6),
    _blk("s29_bar1", "bar", 7),
)
# Each region holds up to three blocks in a row: three triangles need 188 mm.
_RHALF = (0.040, 0.100)
# Four destination regions occupy two columns and two rows. Loose supplies
# use the remaining footprint-aware free area.
REGIONS: tuple[C.RegionSpec, ...] = (
    C.RegionSpec("s29_region0", (0.50, 0.26), _RHALF, "s29_reg0", "region 0"),
    C.RegionSpec("s29_region1", (0.61, 0.26), _RHALF, "s29_reg1", "region 1"),
    C.RegionSpec("s29_region2", (0.50, -0.26), _RHALF, "s29_reg2", "region 2"),
    C.RegionSpec("s29_region3", (0.61, -0.26), _RHALF, "s29_reg3", "region 3"),
)
REGION_NAMES = tuple(r.name for r in REGIONS)
_PREDICATES = ("both", "color_only", "shape_only", "neither")
KEY_SHAPES = ("triangle", "square", "bar")
_SHAPE_PLURAL = {"triangle": "triangles", "square": "squares", "bar": "bars"}
_DEFAULT_KEY_COLORED = ("s29_tri0_joint", "s29_tri1_joint", "s29_sq0_joint", "s29_bar0_joint")
_DEFAULT_REGION_COLORS = dict(zip(REGION_NAMES, ("green", "cyan", "yellow", "pink"), strict=True))
_DEFAULT_PREDICATE_TO_REGION = dict(zip(_PREDICATES, REGION_NAMES, strict=True))
MATERIALS: dict[str, tuple[float, float, float, float]] = {
    **{p.material: C.COLOR_RGBA["red" if p.joint in _DEFAULT_KEY_COLORED else "blue"] for p in PIECES},
    **{r.material: C.COLOR_RGBA[_DEFAULT_REGION_COLORS[r.name]] for r in REGIONS},
}
# Two near-x columns x four rows spanning the table in y: well separated.
_HOME_COLS = (0.47, 0.58)
_HOME_ROWS = (-0.33, -0.11, 0.11, 0.33)
_HOME_XY = {p.joint: (_HOME_COLS[k % 2], _HOME_ROWS[k // 2]) for k, p in enumerate(PIECES)}


def predicate_key(is_key_color: bool, is_key_shape: bool) -> str:
    if is_key_color and is_key_shape:
        return "both"
    if is_key_color:
        return "color_only"
    if is_key_shape:
        return "shape_only"
    return "neither"


def piece_predicate(piece: C.BlockSpec, goal: dict[str, Any]) -> str:
    """The exclusive class of ``piece`` under the goal's key hue and key shape."""

    return predicate_key(piece.joint in goal["key_colored"], piece.attrs["shape_class"] == goal["key_shape"])


def sample_predicate_to_region(seed: int) -> dict[str, str]:
    regions = C.balanced_permutation(REGION_NAMES, seed)
    return dict(zip(_PREDICATES, regions, strict=True))


def sample_key_shape(seed: int) -> str:
    return KEY_SHAPES[int(seed) % len(KEY_SHAPES)]


def sample_key_colored(seed: int, key_shape: str) -> tuple[str, ...]:
    """Choose the key-hue blocks so each of the four classes holds one to three blocks."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2913]))
    chosen: list[str] = []
    for members in (
        [p.joint for p in PIECES if p.attrs["shape_class"] == key_shape],
        [p.joint for p in PIECES if p.attrs["shape_class"] != key_shape],
    ):
        low, high = max(1, len(members) - 3), min(3, len(members) - 1)
        count = int(rng.integers(low, high + 1))
        chosen.extend(str(j) for j in rng.choice(members, size=count, replace=False))
    return tuple(p.joint for p in PIECES if p.joint in chosen)


def sample_colors(seed: int) -> tuple[str, dict[str, str], tuple[str, ...]]:
    """Return ``(key hue, region -> hue, decoy hues)`` as disjoint slices of one palette draw."""

    hues = C.sample_hues(seed, 2911)
    return hues[0], dict(zip(REGION_NAMES, hues[1:5], strict=True)), hues[5:]


def build_scene_xml() -> str:
    return assemble_scene(model_name=SCENE_NAME, pieces=PIECES, home_xy=_HOME_XY, materials=MATERIALS, regions=REGIONS)


def build_goal(
    predicate_to_region: dict[str, str] | None = None,
    *,
    key_color: str = "red",
    key_shape: str = "triangle",
    key_colored: tuple[str, ...] = _DEFAULT_KEY_COLORED,
    region_colors: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "kind": "sort_into_four_sets",
        "predicate_to_region": dict(
            predicate_to_region if predicate_to_region is not None else _DEFAULT_PREDICATE_TO_REGION
        ),
        "key_color": key_color,
        "key_shape": key_shape,
        "key_colored": list(key_colored),
        "region_colors": dict(region_colors if region_colors is not None else _DEFAULT_REGION_COLORS),
        "placement_tolerance_m": 0.005,
        "stability_seconds": 0.0,
        "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
    }


def predicate_text(predicate: str, key_color: str, key_shape: str) -> str:
    shapes = _SHAPE_PLURAL[key_shape]
    return {
        "both": f"the {key_color} {shapes}",
        "color_only": f"the {key_color} blocks that are not {shapes}",
        "shape_only": f"the {shapes} that are not {key_color}",
        "neither": f"the blocks that are neither {key_color} nor {shapes}",
    }[predicate]


def build_prompt(goal: dict[str, Any]) -> str:
    parts = [
        f"{predicate_text(pred, goal['key_color'], goal['key_shape'])} in the "
        f"{goal['region_colors'][goal['predicate_to_region'][pred]]} region"
        for pred in _PREDICATES
    ]
    return f"Sort every block into the region for its group: put {', '.join(parts[:-1])}, and {parts[-1]}."


PROMPT = build_prompt(build_goal())  # representative prompt for the static spec


def build_instance(seed: int) -> dict[str, Any]:
    mapping = sample_predicate_to_region(seed)
    key_shape = sample_key_shape(seed)
    key_colored = sample_key_colored(seed, key_shape)
    key_color, region_colors, decoys = sample_colors(seed)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2917]))
    recolor = {
        p.material: key_color if p.joint in key_colored else str(decoys[int(rng.integers(len(decoys)))]) for p in PIECES
    }
    recolor.update({r.material: region_colors[r.name] for r in REGIONS})
    goal = build_goal(
        mapping, key_color=key_color, key_shape=key_shape, key_colored=key_colored, region_colors=region_colors
    )
    return {
        "prompt": build_prompt(goal),
        "task_name": TASK_NAME,
        "seed": int(seed),
        "goal": C.region_goal(goal, REGIONS, seed, dx=(-0.001, 0.001), dy=(-0.025, 0.025)),
        "_recolor": recolor,
    }


class SortIntoFourSetsEvaluator(C.GroupBEvaluator):
    placement_tolerance_keys = ("placement_tolerance_m",)

    def target_region_distance(self, pos_xy, quat, block_idx, region_name) -> float:
        """Minimum radial XY translation into the strict footprint-clearance region."""
        polygon = self._project_polygon(self._pieces[block_idx], pos_xy, quat)
        center = self._region_center[region_name]
        polygon = C._to_region_frame(polygon, center, self._region_yaw.get(region_name, 0.0))
        half = self._region_half[region_name] - self.region_margin_m
        lower_shift = center - half - polygon.min(axis=0)
        upper_shift = center + half - polygon.max(axis=0)
        if np.any(lower_shift > upper_shift):
            return float("inf")
        return float(np.linalg.norm(np.maximum(lower_shift, np.minimum(0.0, upper_shift))))

    def in_region(self, pos_xy, quat, block_idx, region_name):
        if not self._placement_is_tier:
            return super().in_region(pos_xy, quat, block_idx, region_name)
        return self.target_region_distance(pos_xy, quat, block_idx, region_name) <= float(
            self._active_goal()["placement_tolerance_m"]
        )

    def __init__(self, *, table_z_tol_m: float = TABLE_Z_TOL_M, **kwargs: Any) -> None:
        super().__init__(table_z_tol_m=table_z_tol_m, **kwargs)

    def pieces(self) -> tuple[C.BlockSpec, ...]:
        return PIECES

    def region_specs(self) -> tuple[C.RegionSpec, ...]:
        return REGIONS

    def default_goal(self) -> dict[str, Any]:
        return build_goal()

    def score_world(self, positions, yaws, released, on_table, world, *, quats):
        goal = self._active_goal()
        predicate_to_region = goal["predicate_to_region"]
        clear = self.nonoverlapping_pieces(positions, quats)
        correct, wrong = 0, False
        for i, piece in enumerate(self._pieces):
            target = predicate_to_region[piece_predicate(piece, goal)]
            if self.in_region(positions[i, :2], quats[i], i, target) and on_table[i] and clear[i]:
                correct += 1
            for region_name in REGION_NAMES:
                if region_name != target and super().in_region(positions[i, :2], quats[i], i, region_name):
                    wrong = True
        n = len(self._pieces)
        nonoverlap = bool(clear.all())
        goal_ok = correct == n and not wrong and released and nonoverlap and bool(np.all(on_table))
        return goal_ok, correct / n, {"num_correct_region": int(correct), "any_wrong_region": bool(wrong)}


def build_reference(seed: int, goal: dict[str, Any]) -> dict:
    assignment = {p.joint: goal["predicate_to_region"][piece_predicate(p, goal)] for p in PIECES}
    return C.region_reference(PIECES, assignment, REGIONS, goal["region_centers"])


def explicit_instance(config: dict[str, Any]) -> dict[str, Any]:
    """Validate a complete authoritative configuration and build its native goal."""
    expected = {"key_shape", "key_color", "region_colors", "predicate_to_region", "piece_colors", "offset", "supply"}
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError(f"configuration requires exactly {sorted(expected)}")
    if config["key_shape"] not in KEY_SHAPES or config["key_color"] not in C.DISTINCT_HUES:
        raise ValueError("unknown key shape or key hue")
    regions = config["region_colors"]
    if not isinstance(regions, dict) or set(regions) != set(REGION_NAMES) or len(set(regions.values())) != 4:
        raise ValueError("region_colors requires four distinct region hues")
    if any(h not in C.DISTINCT_HUES or h == config["key_color"] for h in regions.values()):
        raise ValueError("region hues must be palette colors distinct from the key hue")
    mapping = config["predicate_to_region"]
    if not isinstance(mapping, dict) or set(mapping) != set(_PREDICATES) or set(mapping.values()) != set(REGION_NAMES):
        raise ValueError("predicate_to_region must be a bijection over the four regions")
    joints = {p.joint for p in PIECES}
    colors = config["piece_colors"]
    if (
        not isinstance(colors, dict)
        or set(colors) != joints
        or any(h not in C.DISTINCT_HUES or h in regions.values() for h in colors.values())
    ):
        raise ValueError("each piece requires a palette hue unused by regions")
    used_hues = set(colors.values()) | set(regions.values()) | {config["key_color"]}
    C.require_compatible_hues(used_hues)
    if not any(used_hues <= set(palette) for palette in C.HUE_COMBINATIONS):
        raise ValueError("visible hues must fit a native compatible seven-hue palette")
    key_colored = tuple(p.joint for p in PIECES if colors[p.joint] == config["key_color"])
    goal = build_goal(
        mapping,
        key_color=config["key_color"],
        key_shape=config["key_shape"],
        key_colored=key_colored,
        region_colors=regions,
    )
    counts = {pred: sum(piece_predicate(p, goal) == pred for p in PIECES) for pred in _PREDICATES}
    if any(n < 1 or n > 3 for n in counts.values()):
        raise ValueError(f"each logical class must contain 1–3 pieces; got {counts}")
    offset = np.asarray(config["offset"], dtype=float)
    if offset.shape != (2,) or not np.isfinite(offset).all() or np.any(np.abs(offset) > [0.001, 0.025]):
        raise ValueError("offset must be finite [dx,dy] within ±0.001 m and ±0.025 m")
    supply = config["supply"]
    if not isinstance(supply, dict) or set(supply) != joints:
        raise ValueError("supply requires x, y, yaw for all eight pieces")
    for joint, pose in supply.items():
        values = np.asarray(pose, dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError(f"{joint}: supply must be finite [x,y,yaw]")
        x, y, yaw = values
        if not (
            C.TABLE_BOUNDS[0] <= x <= C.TABLE_BOUNDS[1]
            and C.TABLE_BOUNDS[2] <= y <= C.TABLE_BOUNDS[3]
            and -np.pi <= yaw <= np.pi
        ):
            raise ValueError(f"{joint}: supply center or yaw outside native bounds")
    centers = {r.name: (np.asarray(r.center_xy) + offset).tolist() for r in REGIONS}
    goal.update(region_centers=centers, marker_bodies=C.marker_bodies_from_centers(centers), max_drift_m=0.004)
    recolor = {p.material: colors[p.joint] for p in PIECES}
    recolor.update({r.material: regions[r.name] for r in REGIONS})
    return {"prompt": build_prompt(goal), "task_name": TASK_NAME, "goal": goal, "_recolor": recolor}


def explicit_config(state: Any) -> dict[str, Any]:
    """Export all sampled dimensions from a native randomization state."""
    from copy import deepcopy

    if "explicit_config" in state.metadata:
        return deepcopy(state.metadata["explicit_config"])
    goal = state.metadata["goal"]
    rgba = goal["sampled_attributes"]["object_rgba"]
    colors = {p.joint: next(h for h in C.DISTINCT_HUES if np.allclose(rgba[p.joint], C.COLOR_RGBA[h])) for p in PIECES}
    supply = {}
    for joint, pose in state.object_states.items():
        quat = np.asarray(pose["quat"])
        supply[joint] = [*pose["pos"][:2], float(C.yaw_from_quat(quat))]
    return deepcopy(
        dict(
            key_shape=goal["key_shape"],
            key_color=goal["key_color"],
            region_colors=goal["region_colors"],
            predicate_to_region=goal["predicate_to_region"],
            piece_colors=colors,
            offset=(np.asarray(goal["region_centers"][REGIONS[0].name]) - REGIONS[0].center_xy).tolist(),
            supply=supply,
        )
    )


def _prepare_explicit(model: Any, data: Any, config: dict[str, Any], seed: int) -> Any:
    """Apply exact reset choices and reject layouts violating native scatter constraints."""
    from copy import deepcopy

    import mujoco

    from ora.sim.abc.tasks.reasoning_pnp import protocol as P

    meta = explicit_instance(config)
    goal = meta["goal"]
    C.recolor_blocks(model, meta.pop("_recolor"))
    C.apply_marker_bodies(model, goal["marker_bodies"])
    objects = {}
    for piece in PIECES:
        x, y, yaw = config["supply"][piece.joint]
        a = C.free_joint_adr(model, piece.joint)
        pose = dict(pos=[x, y, C.TABLE_TOP_Z + piece.half_extents[2]], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        data.qpos[a : a + 7] = [*pose["pos"], *pose["quat"]]
        objects[piece.joint] = pose
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    footprints = P.object_footprints(model, data, [p.joint for p in PIECES])
    roots = {P._joint_root(model, p.joint)[0] for p in PIECES}
    obstacles = [
        P._geom_footprint(model, data, int(g))
        for g in P._collision_geoms(model)
        if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
    ]
    regions = [P.Region(tuple(goal["region_centers"][r.name]), r.half_xy) for r in REGIONS]
    placed = []
    xmin, xmax, ymin, ymax = C.TABLE_BOUNDS
    for joint, fps in footprints.items():
        for fp in fps:
            xy = fp.vertices
            if np.any((xy[:, 0] < xmin) | (xy[:, 0] > xmax) | (xy[:, 1] < ymin) | (xy[:, 1] > ymax)):
                raise ValueError(f"{joint}: whole footprint must stay inside supply bounds")
            if any(P.polygons_overlap(xy, r.vertices(), clearance_m=0.01) for r in regions):
                raise ValueError(f"{joint}: supply footprint needs 10 mm clearance from destination regions")
            if any(P._footprints_collide(fp, other, 0.01) for other in obstacles + placed):
                raise ValueError(f"{joint}: supply footprint needs 10 mm clearance from other pieces and fixtures")
        placed.extend(fps)
    xy = np.asarray([p["pos"][:2] for p in objects.values()])
    if np.any(np.ptp(xy, axis=0) < 0.10):
        raise ValueError("supply centers must span at least 100 mm on each axis")
    meta.update(
        seed=int(seed),
        explicit_config=deepcopy(config),
        reference_poses=build_reference(seed, goal),
        sampling=C.sampling_record([p.joint for p in PIECES], C.TABLE_BOUNDS, regions),
    )
    C.record_sampled_attributes(goal, model=model, pieces=PIECES, seed=seed, prompt=meta["prompt"])
    state = C.RandomizationState(seed=int(seed), object_states=objects, metadata=meta)
    return state


def apply_explicit(model: Any, data: Any, config: dict[str, Any], seed: int = 0) -> Any:
    """Validate the full request before changing caller-owned model or state."""
    from copy import copy, deepcopy

    import mujoco

    config = deepcopy(config)
    explicit_instance(config)
    staged_model = copy(model)
    staged_data = mujoco.MjData(staged_model)
    mujoco.mj_copyData(staged_data, staged_model, data)
    state = _prepare_explicit(staged_model, staged_data, config, seed)
    randomizer = C.ReasoningSceneRandomizer()
    state = randomizer.finalize_state(staged_model, state)
    randomizer.apply(model, data, state)
    return state


def configuration_options() -> dict[str, Any]:
    """Describe every implemented explicit dimension from the native pools."""
    return {
        "piece_shapes": {p.joint: p.attrs["shape_class"] for p in PIECES},
        "key_shape": list(KEY_SHAPES),
        "key_color": list(C.DISTINCT_HUES),
        "region_colors": {r: list(C.DISTINCT_HUES) for r in REGION_NAMES},
        "predicate_to_region": {p: list(REGION_NAMES) for p in _PREDICATES},
        "piece_colors": {p.joint: list(C.DISTINCT_HUES) for p in PIECES},
        "offset": [[-0.001, 0.001], [-0.025, 0.025]],
        "supply": {
            p.joint: [list(C.TABLE_BOUNDS[:2]), list(C.TABLE_BOUNDS[2:]), [-float(np.pi), float(np.pi)]] for p in PIECES
        },
        "incompatible_hue_pairs": [sorted(pair) for pair in C.INCOMPATIBLE_HUE_PAIRS],
        "compatible_palettes": [list(hues) for hues in C.HUE_COMBINATIONS],
        "constraints": [
            "Four distinct region hues; no region hue appears on a piece.",
            "Visible hues extend to a compatible native seven-hue palette.",
            "Each of both/color_only/shape_only/neither contains 1–3 pieces.",
            "Predicate assignments are a bijection over the four regions.",
            "Supply whole footprints lie within bounds with 10 mm clearance and 100 mm XY center span.",
        ],
    }


class SortIntoFourSetsRandomizer(C.ScatterRandomizer):
    def randomize(self, model, data, seed=None, request=None):
        if request is None:
            return super().randomize(model, data, seed=seed)
        return apply_explicit(model, data, request, 0 if seed is None else int(seed))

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
        description="Two-attribute logical partition of 8 blocks into four hue-named predicate regions.",
        evaluator_name=EVALUATOR_NAME,
        aliases=("sim_reasoning_pnp_b_sort_into_four_sets", "sort into four sets"),
    )
    scene_spec = SceneTaskSpec(name=SCENE_NAME, scene_xml=MODELS_DIR / SCENE_XML_NAME)
    return C.GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=SortIntoFourSetsEvaluator,
        randomizer=SortIntoFourSetsRandomizer(),
        asset_packages=("i2rt_yam",),
        manifest=MANIFEST,
    )


_FIXED_AXES = (
    "The inventory is fixed (four triangles, two squares, two bars). The key shape, key hue, the set "
    "of key-hue blocks (one to three blocks per class), region hues and decoy hues are sampled per "
    "seed; no block shares a region hue and the palette has no look-alike pairs."
)

MANIFEST: dict[str, Any] = {
    "task_id": TASK_NAME,
    "source_spec_id": SPEC_ID,
    "source_spec_name": SOURCE_NAME,
    "prompt": "per-seed key hue, key shape and predicate->region assignment (see build_prompt); representative: "
    + PROMPT,
    "prompt_generator": "build_instance(seed) -> metadata['prompt'] via build_prompt(goal)",
    "entrypoint": TASK_NAME,
    "scene_xml": SCENE_XML_NAME,
    "evaluator_name": EVALUATOR_NAME,
    "min_distinct_instances": 20,
    "randomization_protocol": {
        "topology": "fixed",
        "seeds": list(range(20)),
        "marker_translation": "continuous XY, independently seeded",
        "size": "fixed",
        "reference": "per-instance, table-supported",
        "clearance_m": 0.01,
        "fixed_axes": [_FIXED_AXES],
    },
    "seed_params": {
        "layout": "full region-aware supply scatter",
        "scene_vars": (
            "Eight blocks are scattered across the free supply. Key shape, key hue, key-hue membership "
            "(uneven class counts), region hues, decoy hues, region assignment and marker translation "
            "vary by seed."
        ),
        "eval_seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    },
    "assets": ["i2rt_yam", "inline box/triangular_prism primitives"],
    "success_definition": (
        "All 8 blocks within the coarse 30 mm relaxation of the strict footprint-clearance boundary "
        "of the region matching the exclusive (key hue?, key shape?) "
        "predicate, none in a wrong region, released, resting within 4 mm of table height, non-overlapping."
    ),
    "reward_definition": (
        "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Physical and release conditions gate task work; no additive reset bonuses. "
        "Default reasoning_pnp_placement_v2 sums three native progress tiers weighted 0.3; "
        "30/15/5 mm bound the radial translation into the strict footprint-clearance region. "
        "Fine completion scores 0.9; "
        "coarse completion determines success. Wrong-region containment remains strict."
    ),
    "units": {"length": "m", "reward": "unitless [0,1]"},
    "horizon": {"max_chunks": MAX_CHUNKS, "seconds": HORIZON_SECONDS},
    "simplifications": [_FIXED_AXES],
    "integration_notes": "GROUP_TASKS entry 'reasoning_pnp_b_sort_into_four_sets'.",
}
