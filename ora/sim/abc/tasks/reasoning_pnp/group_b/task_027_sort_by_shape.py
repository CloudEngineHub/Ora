"""Task 027 — Sort by Shape.

Six shape blocks (two squares, two bars, two triangles) start scattered across the free supply.
Each seed samples a shape-to-region mapping, three region hues that no block uses (the prompt names
regions by hue), decoy block hues from the rest of the palette, and an independent pose for every
region: near or far row, a sideways shift and an in-plane rotation. Scene variants compile other
square, bar and triangle dimensions. Relaxed full-footprint distance tiers preserve separation,
release and table-support requirements for all assigned pieces.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C
from ora.sim.abc.tasks.reasoning_pnp.group_b.scene_build import MODELS_DIR, assemble_scene

SPEC_ID = "027"
SOURCE_NAME = "Sort by Shape"
TASK_NAME = "reasoning_pnp_b_sort_by_shape"
SCENE_NAME = "reasoning_pnp_b_sort_by_shape"
SCENE_XML_NAME = "yam_reasoning_pnp_b_sort_by_shape.xml"
EVALUATOR_NAME = "reasoning_pnp_b_sort_by_shape"
REFERENCE_SETTLE_SECONDS = 2.0
MAX_CHUNKS = 30
HORIZON_SECONDS = 120.0
# A resting block sits within a millimetre of its table height; 4 mm rejects a
# block held or floating just above the table.
TABLE_Z_TOL_M = 0.004

_HZ = 0.0125  # 25 mm thickness
# Two of each shape class; distinct footprints within 35-65 mm.
PIECES: tuple[C.BlockSpec, ...] = (
    C.BlockSpec("s27_sq_a", "s27_sq_a_joint", "box", (0.025, 0.025, _HZ), 0.08, "s27_m0", {"shape_class": "square"}),
    C.BlockSpec("s27_sq_b", "s27_sq_b_joint", "box", (0.025, 0.025, _HZ), 0.08, "s27_m1", {"shape_class": "square"}),
    C.BlockSpec("s27_bar_a", "s27_bar_a_joint", "box", (0.0325, 0.015, _HZ), 0.07, "s27_m2", {"shape_class": "bar"}),
    C.BlockSpec("s27_bar_b", "s27_bar_b_joint", "box", (0.0325, 0.015, _HZ), 0.07, "s27_m3", {"shape_class": "bar"}),
    C.BlockSpec(
        "s27_tri_a",
        "s27_tri_a_joint",
        "triangular_prism",
        (0.030, 0.030, _HZ),
        0.07,
        "s27_m4",
        {"shape_class": "triangle"},
    ),
    C.BlockSpec(
        "s27_tri_b",
        "s27_tri_b_joint",
        "triangular_prism",
        (0.030, 0.030, _HZ),
        0.07,
        "s27_m5",
        {"shape_class": "triangle"},
    ),
)
_REGION_HALF = (0.05, 0.08)
REGIONS: tuple[C.RegionSpec, ...] = (
    C.RegionSpec("s27_sq_region", (0.60, 0.29), _REGION_HALF, "s27_reg0", "square"),
    C.RegionSpec("s27_bar_region", (0.60, 0.00), _REGION_HALF, "s27_reg1", "bar"),
    C.RegionSpec("s27_tri_region", (0.60, -0.29), _REGION_HALF, "s27_reg2", "triangle"),
)
SHAPE_TO_REGION = {"square": "s27_sq_region", "bar": "s27_bar_region", "triangle": "s27_tri_region"}
REGION_NAMES = tuple(SHAPE_TO_REGION.values())
_SHAPES = ("square", "bar", "triangle")
_SHAPE_PLURAL = {"square": "squares", "bar": "bars", "triangle": "triangles"}
_DEFAULT_REGION_COLORS = {"s27_sq_region": "green", "s27_bar_region": "pink", "s27_tri_region": "cyan"}
# Region poses. Each region independently takes the near (robot-side) or far
# row, a sideways shift and an in-plane rotation. Rotated footprints stay inside
# the table, in the top view, and keep reference pieces within x <= 0.65.
_REGION_ROW_X = (0.515, 0.595)
_REGION_DY = 0.02
MAX_REGION_YAW = 0.35
MATERIALS: dict[str, tuple[float, float, float, float]] = {
    **{p.material: C.COLOR_RGBA["gray"] for p in PIECES},
    **{r.material: C.COLOR_RGBA[_DEFAULT_REGION_COLORS[r.name]] for r in REGIONS},
}
_HOME_XY = C.supply_grid([p.joint for p in PIECES], x_lo=0.46, x_hi=0.58, y_lo=-0.40, y_hi=0.40)


def build_scene_xml(pieces: tuple[C.BlockSpec, ...] = PIECES) -> str:
    """Return the scene XML for ``pieces`` (the registry inventory by default)."""

    return assemble_scene(
        model_name=SCENE_NAME,
        pieces=pieces,
        home_xy=_HOME_XY,
        materials=MATERIALS,
        regions=REGIONS,
    )


def variant_pieces(seed: int) -> tuple[C.BlockSpec, ...]:
    """Inventory of scene variant ``seed``: per-class dimensions in fractional millimetres."""

    return C.shape_class_variant(PIECES, seed, 2779)


def sample_shape_to_region(seed: int) -> dict[str, str]:
    regions = C.balanced_permutation(REGION_NAMES, seed)
    return dict(zip(_SHAPES, regions, strict=True))


def sample_region_layout(seed: int) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Return per-region centres and yaws; every region is posed independently."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2777]))
    centers, yaws = {}, {}
    for region in REGIONS:
        row_x = _REGION_ROW_X[int(rng.integers(len(_REGION_ROW_X)))]
        centers[region.name] = [float(row_x), float(region.center_xy[1] + rng.uniform(-_REGION_DY, _REGION_DY))]
        yaws[region.name] = float(rng.uniform(-MAX_REGION_YAW, MAX_REGION_YAW))
    return centers, yaws


def sample_colors(seed: int) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(region -> hue, piece material -> hue)``; no block shares a region hue."""

    hues = C.sample_hues(seed, 2771)
    region_colors = dict(zip(REGION_NAMES, hues[: len(REGIONS)], strict=True))
    decoys = hues[len(REGIONS) :]
    order = np.random.default_rng(np.random.SeedSequence([int(seed), 2773])).permutation(len(PIECES))
    piece_colors = {p.material: decoys[int(k) % len(decoys)] for p, k in zip(PIECES, order, strict=True)}
    return region_colors, piece_colors


def build_goal(
    shape_to_region: dict[str, str] | None = None,
    centers: dict[str, list[float]] | None = None,
    yaws: dict[str, float] | None = None,
    region_colors: dict[str, str] | None = None,
    pieces: tuple[C.BlockSpec, ...] = PIECES,
) -> dict[str, Any]:
    goal: dict[str, Any] = {
        "kind": "sort_by_shape",
        "region_placement_tol_m": 0.0,
        "shape_to_region": dict(shape_to_region if shape_to_region is not None else SHAPE_TO_REGION),
        "region_colors": dict(region_colors if region_colors is not None else _DEFAULT_REGION_COLORS),
        "piece_half_extents": {p.joint: list(p.half_extents) for p in pieces},
        "stability_seconds": 0.0,
        "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
    }
    if centers is not None:
        goal["region_centers"] = {k: list(v) for k, v in centers.items()}
        goal["marker_bodies"] = C.marker_bodies_from_centers(centers)
    if yaws is not None:
        goal["region_yaws"] = dict(yaws)
        goal["marker_quats"] = C.marker_quats_from_yaws(yaws)
    return goal


def build_prompt(shape_to_region: dict[str, str], region_colors: dict[str, str]) -> str:
    parts = [f"the {_SHAPE_PLURAL[shape]} in the {region_colors[shape_to_region[shape]]} region" for shape in _SHAPES]
    return f"Sort every block by its shape: put {', '.join(parts[:-1])} and {parts[-1]}. Ignore the block colors."


PROMPT = build_prompt(sample_shape_to_region(0), sample_colors(0)[0])  # representative prompt for the static spec


def build_instance(seed: int, pieces: tuple[C.BlockSpec, ...] = PIECES) -> dict[str, Any]:
    mapping = sample_shape_to_region(seed)
    centers, yaws = sample_region_layout(seed)
    region_colors, piece_colors = sample_colors(seed)
    recolor = {**piece_colors, **{r.material: region_colors[r.name] for r in REGIONS}}
    return {
        "prompt": build_prompt(mapping, region_colors),
        "task_name": TASK_NAME,
        "seed": int(seed),
        "goal": build_goal(mapping, centers, yaws, region_colors, pieces),
        "_recolor": recolor,
    }


class SortByShapeEvaluator(C.GroupBEvaluator):
    """Score radial full-footprint distance to the shape region and reject wrong regions."""

    placement_tolerance_keys = ("region_placement_tol_m",)

    def target_region_distance(self, pos_xy, quat, block_idx, region_name) -> float:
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
        return C.compiled_solids(self.model, PIECES)

    def region_specs(self) -> tuple[C.RegionSpec, ...]:
        return REGIONS

    def default_goal(self) -> dict[str, Any]:
        return build_goal(pieces=self._pieces)

    def _adopt_goal_geometry(self) -> None:
        super()._adopt_goal_geometry()
        C.require_piece_dimensions(self._goal, self._pieces)

    def score_world(self, positions, yaws, released, on_table, world, *, quats):
        goal = self._active_goal()
        shape_to_region = goal["shape_to_region"]
        clear = self.nonoverlapping_pieces(positions, quats)
        correct = 0
        wrong = False
        for i, piece in enumerate(self._pieces):
            target = shape_to_region[piece.attrs["shape_class"]]
            if self._in_target_region(positions[i, :2], quats[i], i, target) and on_table[i] and clear[i]:
                correct += 1
            for region_name in REGION_NAMES:
                if region_name == target:
                    continue
                if self.in_region(positions[i, :2], quats[i], i, region_name):
                    wrong = True
        progress = correct / len(self._pieces)
        nonoverlap = bool(clear.all())
        goal_ok = correct == len(self._pieces) and not wrong and released and nonoverlap and bool(np.all(on_table))
        return goal_ok, progress, {"num_correct_region": int(correct), "any_wrong_region": bool(wrong)}


def build_reference(seed: int, goal: dict[str, Any], pieces: tuple[C.BlockSpec, ...] = PIECES) -> dict:
    assignment = {p.joint: goal["shape_to_region"][p.attrs["shape_class"]] for p in pieces}
    return C.region_reference(pieces, assignment, REGIONS, goal["region_centers"], yaws=goal["region_yaws"])


def configuration_from_state(state: Any) -> dict[str, Any]:
    """Export every resolved diversification choice, including exact supply poses."""
    from copy import deepcopy

    goal = state.metadata["goal"]
    attributes = goal["sampled_attributes"]
    return {
        "shape_to_region": deepcopy(goal["shape_to_region"]),
        "region_colors": deepcopy(goal["region_colors"]),
        "piece_colors": {
            p.material: next(
                hue for hue in C.DISTINCT_HUES if np.allclose(attributes["object_rgba"][p.joint], C.COLOR_RGBA[hue])
            )
            for p in PIECES
        },
        "region_centers": deepcopy(goal["region_centers"]),
        "region_yaws": deepcopy(goal["region_yaws"]),
        "half_extents_mm": {
            shape: [
                round(1000 * v, 8)
                for v in goal["piece_half_extents"][next(p.joint for p in PIECES if p.attrs["shape_class"] == shape)]
            ][:2]
            for shape in _SHAPES
        },
        "supply": {
            name: [*pose["pos"][:2], float(C.yaw_from_quat(np.asarray(pose["quat"])))]
            for name, pose in state.object_states.items()
        },
    }


def configured_pieces(configuration: dict[str, Any]) -> tuple[C.BlockSpec, ...]:
    """Build exactly selected class dimensions from the native fractional pools."""
    sizes = configuration["half_extents_mm"]
    if set(sizes) != set(_SHAPES):
        raise ValueError("half_extents_mm must specify square, bar, triangle")
    for shape, pair in sizes.items():
        values = np.asarray(pair, dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all():
            raise ValueError(f"{shape}: dimensions must be two finite millimetre values")
        x, y = values
        if shape == "bar":
            valid = (
                x in C.SHAPE_DIMENSION_OPTIONS_MM["bar_length"]
                and y in C.SHAPE_DIMENSION_OPTIONS_MM["bar_width"]
                and x >= 1.8 * y
            )
        else:
            valid = x == y and x in C.SHAPE_DIMENSION_OPTIONS_MM[shape]
        if not valid:
            raise ValueError(f"{shape}: dimensions outside native options or aspect ratio")
    return tuple(
        C.BlockSpec(
            p.name,
            p.joint,
            p.shape,
            (*[v / 1000 for v in sizes[p.attrs["shape_class"]]], _HZ),
            p.mass,
            p.material,
            dict(p.attrs),
        )
        for p in PIECES
    )


def _apply_configuration_checked(model: Any, data: Any, configuration: dict[str, Any], seed: int = 0) -> Any:
    """Apply exact native choices without resampling; reject infeasible supply geometry."""
    from collections import Counter
    from copy import deepcopy

    import mujoco
    from abc_sim.randomization.core import RandomizationState

    from ora.sim.abc.tasks.reasoning_pnp import protocol as P

    cfg = deepcopy(configuration)
    expected = {
        "shape_to_region",
        "region_colors",
        "piece_colors",
        "region_centers",
        "region_yaws",
        "half_extents_mm",
        "supply",
    }
    if set(cfg) != expected:
        raise ValueError(f"configuration must contain exactly {sorted(expected)}")
    pieces = configured_pieces(cfg)
    compiled = C.compiled_solids(model, PIECES)
    if any(
        not np.allclose(a.half_extents, b.half_extents, atol=1e-10, rtol=0)
        for a, b in zip(pieces, compiled, strict=True)
    ):
        raise ValueError(
            "Selected dimensions do not match compiled scene; compile build_scene_xml(configured_pieces(config))"
        )
    if set(cfg["shape_to_region"]) != set(_SHAPES) or set(cfg["shape_to_region"].values()) != set(REGION_NAMES):
        raise ValueError("Shape assignment must be a permutation of the three regions")
    for key in ("region_colors", "region_centers", "region_yaws"):
        if set(cfg[key]) != set(REGION_NAMES):
            raise ValueError(f"{key} must specify every region")
    hues = list(cfg["region_colors"].values())
    if len(set(hues)) != 3 or not set(hues) <= set(C.DISTINCT_HUES):
        raise ValueError("Region hues must be three distinct native palette colors")
    if set(cfg["piece_colors"]) != {p.material for p in PIECES}:
        raise ValueError("piece_colors must specify all six materials")
    counts = Counter(cfg["piece_colors"].values())
    if set(counts) & set(hues) or sorted(counts.values()) != [1, 1, 2, 2]:
        raise ValueError("Block hues must use the four non-region hues with multiplicities 1,1,2,2")
    C.require_compatible_hues([*hues, *counts])
    for region in REGIONS:
        xy = np.asarray(cfg["region_centers"][region.name], dtype=float)
        yaw = float(cfg["region_yaws"][region.name])
        if (
            xy.shape != (2,)
            or not np.isfinite(xy).all()
            or xy[0] not in _REGION_ROW_X
            or abs(xy[1] - region.center_xy[1]) > _REGION_DY + 1e-12
        ):
            raise ValueError(f"{region.name}: choose row 0.515/0.595 m and nominal y ±0.02 m")
        if not np.isfinite(yaw) or abs(yaw) > MAX_REGION_YAW:
            raise ValueError(f"{region.name}: yaw must be within ±0.35 radians")
    if set(cfg["supply"]) != {p.joint for p in PIECES}:
        raise ValueError("Supply must specify x, y, yaw for all six pieces")
    objects = {}
    for p in pieces:
        pose = np.asarray(cfg["supply"][p.joint], dtype=float)
        if pose.shape != (3,) or not np.isfinite(pose).all() or abs(pose[2]) > np.pi:
            raise ValueError(f"{p.joint}: supply needs finite x,y,yaw with yaw in [-pi,pi]")
        objects[p.joint] = {"pos": [*pose[:2], C.TABLE_TOP_Z + _HZ], "quat": list(C.yaw_quat(pose[2]))}
    goal = build_goal(cfg["shape_to_region"], cfg["region_centers"], cfg["region_yaws"], cfg["region_colors"], pieces)
    C.recolor_blocks(model, {**cfg["piece_colors"], **{r.material: cfg["region_colors"][r.name] for r in REGIONS}})
    C.apply_marker_bodies(model, goal["marker_bodies"])
    C.apply_marker_quats(model, goal["marker_quats"])
    C.apply_object_poses(model, data, objects)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    regions = [P.Region(tuple(cfg["region_centers"][r.name]), r.half_xy, cfg["region_yaws"][r.name]) for r in REGIONS]
    roots = {P._joint_root(model, p.joint)[0] for p in pieces}
    geom_roots = model.body_rootid[model.geom_bodyid]
    collision = P._collision_geoms(model)
    obstacles = [P._geom_footprint(model, data, int(g)) for g in collision if int(geom_roots[g]) not in roots]
    placed = []
    xmin, xmax, ymin, ymax = C.TABLE_BOUNDS
    for p in pieces:
        root = P._joint_root(model, p.joint)[0]
        footprints = [P._geom_footprint(model, data, int(g)) for g in collision if int(geom_roots[g]) == root]
        for fp in footprints:
            xy = fp.vertices
            if not np.all((xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)):
                raise ValueError(f"{p.joint}: full supply footprint must lie inside {C.TABLE_BOUNDS}")
            if any(P.polygons_overlap(xy, r.vertices(), clearance_m=0.01) for r in regions):
                raise ValueError(f"{p.joint}: supply intersects a destination or its 10 mm clearance")
            if any(P._footprints_collide(fp, other, 0.01) for other in (*obstacles, *placed)):
                raise ValueError(f"{p.joint}: supply collides with a fixture/piece or its 10 mm clearance")
        placed.extend(footprints)
    if np.any(np.ptp(np.asarray([p["pos"][:2] for p in objects.values()]), axis=0) < 0.10):
        raise ValueError("Supply must span at least 0.10 m on both XY axes")
    goal["max_drift_m"] = 0.004
    prompt = build_prompt(cfg["shape_to_region"], cfg["region_colors"])
    C.record_sampled_attributes(goal, model=model, pieces=pieces, seed=seed, prompt=prompt)
    metadata = {
        "goal": goal,
        "prompt": prompt,
        "task_name": TASK_NAME,
        "seed": seed,
        "configuration": cfg,
        "reference_poses": build_reference(seed, goal, pieces),
        "sampling": C.sampling_record([p.joint for p in pieces], C.TABLE_BOUNDS, regions),
    }
    return SortByShapeRandomizer().finalize_state(
        model, RandomizationState(seed=seed, object_states=objects, metadata=metadata)
    )


def apply_configuration(model: Any, data: Any, configuration: dict[str, Any], seed: int = 0) -> Any:
    """Validate the complete selection on private state before touching the caller's scene."""
    from copy import copy

    import mujoco

    candidate_model = copy(model)
    candidate_data = mujoco.MjData(candidate_model)
    candidate_data.qpos[:] = data.qpos
    state = _apply_configuration_checked(candidate_model, candidate_data, configuration, seed)
    SortByShapeRandomizer().apply(model, data, state)
    return state


class SortByShapeRandomizer(C.ScatterRandomizer):
    pieces_spec = PIECES
    destination_regions = REGIONS
    destination_slots = ()
    source_region = None
    instance_builder = staticmethod(build_instance)
    reference_builder = staticmethod(build_reference)

    def randomize(self, model: Any, data: Any, seed: int | None = None, request: Any | None = None) -> Any:
        if request is not None:
            if not isinstance(request, dict) or set(request) != {"configuration"}:
                raise ValueError("Sort by Shape request must contain exactly configuration")
            return apply_configuration(model, data, request["configuration"], 0 if seed is None else int(seed))
        return super().randomize(model, data, seed=seed)

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Complete scene XML for scene variant ``seed`` (compiled piece dimensions)."""

        return build_scene_xml(variant_pieces(seed))

    def make_instance(self, model: Any, seed: int) -> dict[str, Any]:
        return build_instance(seed, C.compiled_solids(model, PIECES))

    def make_reference(self, model: Any, seed: int, goal: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
        pieces = C.compiled_solids(model, PIECES)
        C.require_piece_dimensions(goal, pieces)
        return build_reference(seed, goal, pieces)


def group_task() -> C.GroupTask:
    sim_spec = SimTaskSpec(
        name=TASK_NAME,
        env_task=SCENE_NAME,
        prompt=PROMPT,
        max_chunks=MAX_CHUNKS,
        description="Sort six mixed-shape blocks into hue-named shape regions (block color irrelevant).",
        evaluator_name=EVALUATOR_NAME,
        aliases=("sim_reasoning_pnp_b_sort_by_shape", "sort by shape"),
    )
    scene_spec = SceneTaskSpec(name=SCENE_NAME, scene_xml=MODELS_DIR / SCENE_XML_NAME)
    return C.GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=SortByShapeEvaluator,
        randomizer=SortByShapeRandomizer(),
        asset_packages=("i2rt_yam",),
        manifest=MANIFEST,
    )


_FIXED_AXES = (
    "Shape classes are fixed physical identities (two squares, two bars, two triangles). Region hues, "
    "decoy block hues, region poses and the shape-to-region mapping vary independently per seed; "
    "scene variants compile other square, bar and triangle dimensions."
)

MANIFEST: dict[str, Any] = {
    "task_id": TASK_NAME,
    "source_spec_id": SPEC_ID,
    "source_spec_name": SOURCE_NAME,
    "prompt": "per-seed shape->region assignment, regions named by hue (see build_prompt); representative: " + PROMPT,
    "prompt_generator": "build_instance(seed) -> metadata['prompt'] via sample_shape_to_region and sample_colors",
    "entrypoint": TASK_NAME,
    "scene_xml": SCENE_XML_NAME,
    "evaluator_name": EVALUATOR_NAME,
    "min_distinct_instances": 20,
    "randomization_protocol": {
        "topology": "fixed",
        "seeds": list(range(20)),
        "marker_translation": "per-region near/far row, sideways shift and in-plane yaw, independently seeded",
        "size": "fixed per compiled scene; scene_xml(seed) compiles fractional-millimetre dimension variants",
        "reference": "per-instance, table-supported, rows along each rotated region",
        "clearance_m": 0.01,
        "fixed_axes": [_FIXED_AXES],
    },
    "seed_params": {
        "layout": "full region-aware supply scatter",
        "scene_vars": (
            "Six shape blocks are scattered across the free supply. Each seed samples the shape-to-region "
            "mapping, three region hues no block uses, decoy block hues, and each region's row, shift "
            "and rotation."
        ),
        "eval_seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    },
    "assets": ["i2rt_yam", "inline box/triangular_prism primitives"],
    "success_definition": (
        "All 6 blocks within 30 mm XY translation of full containment in their shape region (3 mm "
        "margin, full footprint in the rotated region's frame), none in a wrong region, all released, "
        "resting on the table (within 4 mm of table height), non-overlapping."
    ),
    "reward_definition": (
        "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Physical and release conditions gate task work; no additive reset bonuses. "
        "Default reasoning_pnp_placement_v2 weights the independently normalized 30/15/5 mm "
        "full-footprint translation tiers by 0.3 each. Full precision scores 0.9; coarse tier defines success. "
        "Explicit legacy profile retains strict containment."
    ),
    "units": {"length": "m", "reward": "unitless [0,1]"},
    "horizon": {"max_chunks": MAX_CHUNKS, "seconds": HORIZON_SECONDS},
    "simplifications": [_FIXED_AXES],
    "integration_notes": "GROUP_TASKS entry 'reasoning_pnp_b_sort_by_shape'; evaluator keyed by evaluator_name.",
}
