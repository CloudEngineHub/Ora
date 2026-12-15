"""Select an optimal feasible subset of individually color-identified items using their per-seed disclosed
weight-score table.

Item colors come from a look-alike-free set; the answer area's position and
orientation vary per seed, and scene variants change its size.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations
from ora.sim.abc.tasks.reasoning_pnp.group_d.common import (
    BOUNDARY_BAND,
    TABLE_TOP_Z,
    WIDE_ITEM_PALETTE,
    Box,
    Instance,
    ReasoningStateEvaluator,
    RotatedRegionRandomizer,
    SceneDef,
    compiled_marker_half,
    finish_instance,
    on_table,
    pose,
    region_marker,
    region_membership,
    region_slots,
    rotated_half,
    sample_item_colors,
    sample_marker_half,
    sample_region_pose,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_d.scene_builder import build_scene_xml

STEM = "knapsack"
NAME = f"reasoning_pnp_d_{STEM}"

# --- geometry -------------------------------------------------------------
_CUBE_HALF = (0.019, 0.019, 0.019)  # 38 mm cubes
_CUBE_MASS = 0.05

# Canonical item table: index -> (weight, score). Each seed samples a disclosed
# table and gives every item a distinct, look-alike-free visible color.
# ``_ITEM_COLORS`` are the scene's material names.
_WEIGHTS = (2, 3, 4, 5, 2, 1)
_SCORES = (3, 5, 6, 8, 4, 1)
_CAPACITY = 7
_ITEM_COLORS = ("red", "blue", "amber", "purple", "slate", "cyan")

# Single oversized answer region (does not impose an accidental geometric capacity).
# Scene variants draw whole-millimetre half-extents that hold the reference slots.
_REGION_CENTER = (0.52, 0.19)
_REGION_HALF = (0.12, 0.09)
_REGION_HALF_X_MM = (105, 125)
_REGION_HALF_Y_MM = (62, 90)
_REGION_Y_RANGE = (0.14, 0.21)
_MARKER = "knap_answer"
_MARKER_BODY = f"s30d_mk_{_MARKER}"
_MARKER_GEOM = f"{_MARKER_BODY}_g"
_MARKER_COLOR = "green"
# Reference slots in the area's own frame.
_SLOT_OFFSETS = ((-0.08, 0.0), (-0.027, 0.0), (0.027, 0.0), (0.08, 0.0))
_N_PROBLEMS = 120

# Separated, reachable supply poses (two rows of three, below the region).
_SUPPLY_XY = tuple((x, y) for y in (-0.09, -0.22) for x in (0.42, 0.52, 0.63))

CUBE_JOINTS = tuple(f"s30d_{STEM}_c{k}_joint" for k in range(6))
_CUBE_BODIES = tuple(f"s30d_{STEM}_c{k}" for k in range(6))

_REFERENCE_SETTLE_SECONDS = 0.5
_MAX_DRIFT_M = 0.003


def _optimum_and_subsets(
    weights: tuple[int, ...], scores: tuple[int, ...], capacity: int
) -> tuple[int, list[tuple[int, ...]]]:
    """Enumerate all subsets; return the max feasible score and every tied optimum."""

    best_score = 0
    best_subsets: list[tuple[int, ...]] = [()]
    for r in range(1, 7):
        for combo in combinations(range(6), r):
            w = sum(weights[k] for k in combo)
            if w > capacity:
                continue
            s = sum(scores[k] for k in combo)
            if s > best_score:
                best_score = s
                best_subsets = [combo]
            elif s == best_score:
                best_subsets.append(combo)
    return best_score, best_subsets


# Module-level optimum for the canonical (seed-0) attributes; the task-specific test
# references these directly (and expects >= 2 tied optima).
_OPTIMUM, _OPTIMAL_SUBSETS = _optimum_and_subsets(_WEIGHTS, _SCORES, _CAPACITY)


def _problem_list() -> list[tuple[tuple[int, ...], tuple[int, ...], int]]:
    """Ordered distinct (weights, scores, capacity); seed 0 pinned to the canonical table.

    Each entry has a well-defined optimum whose first tied subset fits the four
    reference region slots (so the certifiable reference lay never overflows).
    """

    out: list[tuple[tuple[int, ...], tuple[int, ...], int]] = [(tuple(_WEIGHTS), tuple(_SCORES), _CAPACITY)]
    seen = {out[0]}
    rng = np.random.default_rng(6161)
    while len(out) < _N_PROBLEMS:
        weights = tuple(int(rng.integers(1, 6)) for _ in range(6))
        scores = tuple(int(rng.integers(1, 10)) for _ in range(6))
        capacity = int(rng.integers(5, 10))
        key = (weights, scores, capacity)
        if key in seen:
            continue
        _opt, subsets = _optimum_and_subsets(weights, scores, capacity)
        if not subsets[0] or len(subsets[0]) > 4:
            continue  # keep the reference lay within the four region slots
        seen.add(key)
        out.append(key)
    return out


_PROBLEMS: list[tuple[tuple[int, ...], tuple[int, ...], int]] = _problem_list()


def _scene(region_half: tuple[float, float] = _REGION_HALF) -> SceneDef:
    boxes = []
    for k in range(6):
        boxes.append(Box(_CUBE_BODIES[k], CUBE_JOINTS[k], _CUBE_HALF, _ITEM_COLORS[k], _CUBE_MASS, _SUPPLY_XY[k]))
    markers = region_marker(_MARKER, _REGION_CENTER, region_half, _MARKER_COLOR)
    return SceneDef(STEM, f"yam_reasoning_pnp_d_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def region_half_for(scene_seed: int) -> tuple[float, float]:
    """Answer-area half-extents compiled into scene variant ``scene_seed``."""

    return sample_marker_half(scene_seed, _REGION_HALF, x_mm=_REGION_HALF_X_MM, y_mm=_REGION_HALF_Y_MM, salt=6103)


def instance(
    seed: int, region_half: tuple[float, float] = _REGION_HALF, *, configuration: dict[str, Any] | None = None
) -> Instance:
    """Seeded prompt, goal and reference for an answer area of ``region_half``."""

    explicit = None
    if configuration is None:
        region_center, region_yaw = sample_region_pose(
            seed, _REGION_CENTER, region_half, y_range=_REGION_Y_RANGE, salt=61
        )
        weights, scores, capacity = _PROBLEMS[int(seed) % len(_PROBLEMS)]
    else:
        from ora.sim.abc.tasks.reasoning_pnp.group_d.knapsack_config import KnapsackConfiguration

        explicit = KnapsackConfiguration.model_validate(configuration)
        region_half = explicit.region_half
        region_center = (explicit.region_center_x, explicit.region_center_y)
        region_yaw = float(np.deg2rad(explicit.region_yaw_deg))
        weights = tuple(item.weight for item in explicit.items)
        scores = tuple(item.score for item in explicit.items)
        capacity = explicit.capacity
    optimum, subsets = _optimum_and_subsets(weights, scores, capacity)
    chosen = list(subsets[0])  # one optimal subset for the reference layout

    ref: dict[str, dict[str, list[float]]] = {}
    z = z_on_table(_CUBE_HALF[2])
    slots = region_slots(region_center, region_yaw, _SLOT_OFFSETS)
    for slot_i, k in enumerate(chosen):
        x, y = slots[slot_i]
        ref[CUBE_JOINTS[k]] = pose(x, y, z, yaw=region_yaw)
    for k in range(6):
        if k not in chosen:
            if explicit is None:
                ref[CUBE_JOINTS[k]] = pose(_SUPPLY_XY[k][0], _SUPPLY_XY[k][1], z)
            else:
                item = explicit.items[k]
                ref[CUBE_JOINTS[k]] = pose(item.supply_x, item.supply_y, z, yaw=float(np.deg2rad(item.supply_yaw_deg)))

    if explicit is None:
        listing = np.random.default_rng(np.random.SeedSequence([int(seed), 6105])).permutation(6) if seed else range(6)
    else:
        listing = sorted(range(6), key=lambda k: explicit.items[k].prompt_rank)
    table = "; ".join(f"{_ITEM_COLORS[k]} cube = weight {weights[k]}, score {scores[k]}" for k in listing)
    prompt = (
        f"Each cube is an item with an abstract weight and score. Item table: {table}. The knapsack capacity "
        f"is {capacity}. Place cubes into the {_MARKER_COLOR} answer area so their total weight is at most {capacity} "
        f"and their total score is as high as possible. Leave every other cube out of the area. Let go and "
        f"keep them resting on the table."
    )
    goal = {
        "marker_layout": {_MARKER_BODY: list(region_center)},
        "marker_yaws": {_MARKER_BODY: region_yaw},
        "kind": "knapsack",
        "placement_tol_m": 0.030,
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "weights": list(weights),
        "scores": list(scores),
        "capacity": int(capacity),
        "optimum": int(optimum),
        "region_center": list(region_center),
        "region_half": list(region_half),
        "region_yaw": region_yaw,
        "cube_half": list(_CUBE_HALF),
        "table_top_z": TABLE_TOP_Z,
    }
    if explicit is not None:
        goal["resolved_configuration"] = explicit.model_dump(mode="json")
    goal["listing_order"] = [int(k) for k in listing]
    if explicit is None:
        assignment = sample_item_colors(
            seed, _ITEM_COLORS, exclude=(_MARKER_COLOR,), salt=6101, palette=WIDE_ITEM_PALETTE
        )
    else:
        assignment = {role: item.color for role, item in zip(_ITEM_COLORS, explicit.items, strict=True)}
    return finish_instance(
        Instance(NAME, int(seed), prompt, goal, ref),
        SCENE,
        regions=((region_center, rotated_half(region_half, region_yaw)),),
        marker_colors=(_MARKER_COLOR,),
        color_assignment=assignment,
    )


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("placement_tol_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return CUBE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._weights = np.asarray(goal["weights"], dtype=np.int64)
        self._scores = np.asarray(goal["scores"], dtype=np.int64)
        self._capacity = int(goal["capacity"])
        self._optimum = int(goal["optimum"])
        self._center = np.asarray(goal["region_center"], dtype=np.float64)
        self._half = np.asarray(goal["region_half"], dtype=np.float64)
        self._region_yaw = float(goal["region_yaw"])
        if not np.allclose(self._half, compiled_marker_half(self.model, _MARKER_GEOM)):
            raise ValueError(f"goal region_half {self._half.tolist()} does not match the compiled answer area")
        self._cube_half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._table_z = float(goal["table_top_z"])
        self._placement_tol = float(goal["placement_tol_m"])

    def _containment_error(self, xy: np.ndarray, yaws: np.ndarray) -> np.ndarray:
        """Euclidean distance to the valid footprint-centre rectangle in the area frame."""
        cosine, sine = np.cos(self._region_yaw), np.sin(self._region_yaw)
        offset = xy - self._center
        local = np.stack(
            (offset[:, 0] * cosine + offset[:, 1] * sine, -offset[:, 0] * sine + offset[:, 1] * cosine), axis=-1
        )
        angle = yaws - self._region_yaw
        extent = self._cube_half[0] * (np.abs(np.cos(angle)) + np.abs(np.sin(angle)))
        limit = self._half - extent[:, None] - BOUNDARY_BAND
        return np.linalg.norm(np.maximum(np.abs(local) - limit, 0.0), axis=-1)

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        sel_weight = np.zeros(batch, np.int64)
        sel_score = np.zeros(batch, np.int64)
        placed_score = np.zeros(batch, np.int64)
        errors = np.zeros((batch, len(CUBE_JOINTS)))
        for b in range(batch):
            xy = positions[b, :, :2]
            z = positions[b, :, 2]
            inside, outside = region_membership(
                xy, float(self._cube_half[0]), self._center, self._half, region_yaw=self._region_yaw, yaw=yaws[b]
            )
            errors[b] = self._containment_error(xy, yaws[b])
            selected = inside
            placed = inside
            if self._placement_is_tier:
                # Every tier evaluates the same coarse-selected subset. An overweight
                # item cannot disappear from the capacity check at a finer tier.
                selected = errors[b] <= self.placement_coarse_tolerance_m
                placed = selected & (errors[b] <= self._placement_tol)
            ambiguous = (~selected) & (~outside)
            table_ok = on_table(z, float(self._cube_half[2]), self._table_z)
            nonpenetrating = self._placement_nonpenetrating(positions[b], yaws[b], self._cube_half, quats=quats[b])
            released_on_table = table_ok & ~grasped[b]
            eligible = released_on_table & nonpenetrating
            selected = selected & released_on_table
            placed = placed & eligible
            weight = int(self._weights[selected].sum())
            score = int(self._scores[placed].sum())
            sel_weight[b] = weight
            sel_score[b] = int(self._scores[selected].sum())
            placed_score[b] = score
            no_ambiguous = not bool(ambiguous.any())
            all_on_table = bool((table_ok & nonpenetrating).all())
            weight_ok = weight <= self._capacity
            score_ok = score == self._optimum
            goal_now[b] = bool(weight_ok and score_ok and no_ambiguous and all_on_table and released[b])
            score_close = 1.0 - min(abs(score - self._optimum) / max(self._optimum, 1), 1.0)
            shaping[b] = score_close * float(weight_ok and not bool((ambiguous & released_on_table).any()))
        shaping = np.where(goal_now, 1.0, shaping)
        return (
            goal_now,
            shaping,
            {
                "selected_weight": sel_weight,
                "selected_score": sel_score,
                "placed_score": placed_score,
                "containment_error_m": errors,
                "optimum": np.full(batch, self._optimum, np.int64),
            },
        )


class Randomizer(RotatedRegionRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    @staticmethod
    def scene_xml(seed: int = 0, *, configuration: dict[str, Any] | None = None) -> str:
        """Complete scene XML with scene variant ``seed``'s answer-area size."""

        if configuration is not None:
            from ora.sim.abc.tasks.reasoning_pnp.group_d.knapsack_config import KnapsackConfiguration

            return build_scene_xml(_scene(KnapsackConfiguration.model_validate(configuration).region_half))
        return build_scene_xml(_scene(region_half_for(seed)))

    def randomize(self, model, data, seed=None, request=None):
        if request is None:
            return super().randomize(model, data, seed=seed)
        from ora.sim.abc.tasks.reasoning_pnp.group_d.explicit_reset import (
            apply_explicit_instance,
            configuration_request,
        )

        config = configuration_request(request)
        inst = instance(0 if seed is None else int(seed), configuration=config)
        if tuple(inst.goal["region_half"]) != compiled_marker_half(model, _MARKER_GEOM):
            raise ValueError("Explicit region dimensions require compiling Randomizer.scene_xml(configuration=...)")
        states = {
            joint: pose(
                item["supply_x"],
                item["supply_y"],
                z_on_table(_CUBE_HALF[2]),
                yaw=float(np.deg2rad(item["supply_yaw_deg"])),
            )
            for joint, item in zip(CUBE_JOINTS, config["items"], strict=True)
        }
        return apply_explicit_instance(self, model, data, inst, states)

    def make_instance(self, model: Any, seed: int) -> Instance:
        return instance(seed, compiled_marker_half(model, _MARKER_GEOM))


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "061",
    "source_spec_name": "Pack the Best Knapsack",
    "max_chunks": 30,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Default reasoning_pnp_placement_v2: cubes within 30 mm Euclidean distance of valid "
        "footprint containment in the rotated answer area form the selected subset. Its sampled "
        "weight must be within capacity and its sampled score must equal the enumerated optimum. "
        "Every other cube must be wholly outside; all cubes table-supported, nonpenetrating and released. "
        "Any tied optimum is accepted; no added stability dwell. Explicit legacy retains strict containment."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of native reset-normalized score progress "
        "at 30/15/5 mm containment error. Each tier uses the same coarse-selected subset for capacity "
        "and ambiguity checks, and sums the scores of its released, supported, nonpenetrating items. "
        "Moving another item preserves this credit; practical success comes from the 30 mm tier. Full precision "
        "scores 0.9."
    ),
    "simplifications": (
        "Six separately color-identified items preserve finite-inventory optimization. Visible colors "
        "form a look-alike-free set that excludes the answer-region color; weight-score attributes, "
        "capacity, table listing order, region position and orientation (along x or a tilted quarter "
        "turn), and supplies vary per seed; scene variants change the region's size."
    ),
    "seed_params": (
        "Independent per-seed semantic parameters, visible color roles, continuous welded-marker "
        "translations, and full-area footprint-aware supply scatter; fixed topology."
    ),
    "randomization_protocol": {
        "topology": (
            "fixed bodies and joints; scene variants compile the answer area's half-extents "
            "(whole millimetres, x 105-125 mm, y 62-90 mm; scene seed 0 is the registry scene)"
        ),
        "colors": "look-alike-free item colors drawn per seed (sample_item_colors)",
        "region_pose": (
            "continuous translation; the area lies along x or turns a quarter turn within +/-20 degrees "
            "on about half the seeds"
        ),
    },
}
