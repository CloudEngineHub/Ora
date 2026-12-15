"""Select individually color-identified items covering food, tool, and clothing within the sampled budget.

Every item price is grounded to a unique, look-alike-free visible color. The
budget always binds: at least one one-item-per-category purchase exceeds it.
The shopping area's position and orientation vary per seed; scene variants
change its size.
"""

from __future__ import annotations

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
    looks_alike,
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

STEM = "shop_budget"
NAME = f"reasoning_pnp_d_{STEM}"

# --- geometry -------------------------------------------------------------
_CUBE_HALF = (0.019, 0.019, 0.019)  # 38 mm cubes
_CUBE_MASS = 0.05

# Canonical item table: each individual color names its disclosed category and
# price. Prices, budget and look-alike-free colors vary per seed while category
# multiplicities stay fixed. ``_ITEM_COLORS`` are the scene's material names.
_CATEGORIES = ("food", "food", "tool", "tool", "clothing", "clothing")
_PRICES = (2, 4, 3, 5, 1, 4)
_ITEM_COLORS = ("blue", "cyan", "amber", "orange", "purple", "pink")
_CAT_ORDER = ("food", "tool", "clothing")

# Single shopping region (oversized; its shape does not encode the subset).
# Scene variants draw whole-millimetre half-extents that hold the reference slots.
_REGION_CENTER = (0.52, 0.19)
_REGION_HALF = (0.12, 0.085)
_REGION_HALF_X_MM = (100, 125)
_REGION_HALF_Y_MM = (62, 90)
_REGION_Y_RANGE = (0.14, 0.21)
_MARKER = "shop_answer"
_MARKER_BODY = f"s30d_mk_{_MARKER}"
_MARKER_GEOM = f"{_MARKER_BODY}_g"
_MARKER_COLOR = "green"
# Reference slots in the area's own frame.
_SLOT_OFFSETS = ((-0.07, 0.0), (0.0, 0.0), (0.07, 0.0))
_N_PROBLEMS = 120

# Separated, reachable supply poses (two rows of three, below the region).
_SUPPLY_XY = tuple((x, y) for y in (-0.09, -0.22) for x in (0.42, 0.52, 0.63))

CUBE_JOINTS = tuple(f"s30d_{STEM}_c{k}_joint" for k in range(6))
_CUBE_BODIES = tuple(f"s30d_{STEM}_c{k}" for k in range(6))

_REFERENCE_SETTLE_SECONDS = 0.5
_MAX_DRIFT_M = 0.003


def _scene(region_half: tuple[float, float] = _REGION_HALF) -> SceneDef:
    boxes = []
    for k in range(6):
        color = _ITEM_COLORS[k]
        boxes.append(Box(_CUBE_BODIES[k], CUBE_JOINTS[k], _CUBE_HALF, color, _CUBE_MASS, _SUPPLY_XY[k]))
    markers = region_marker(_MARKER, _REGION_CENTER, region_half, _MARKER_COLOR)
    return SceneDef(STEM, f"yam_reasoning_pnp_d_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def region_half_for(scene_seed: int) -> tuple[float, float]:
    """Shopping-area half-extents compiled into scene variant ``scene_seed``."""

    return sample_marker_half(scene_seed, _REGION_HALF, x_mm=_REGION_HALF_X_MM, y_mm=_REGION_HALF_Y_MM, salt=5903)


def _cheapest_cover(prices: tuple[int, ...]) -> list[int]:
    """Indices of the cheapest item in each category (covers all three)."""

    chosen: list[int] = []
    for cat in _CAT_ORDER:
        members = [k for k in range(6) if _CATEGORIES[k] == cat]
        chosen.append(min(members, key=lambda k: prices[k]))
    return chosen


def _min_cover_cost(prices: tuple[int, ...]) -> int:
    return sum(prices[k] for k in _cheapest_cover(prices))


def _max_cover_cost(prices: tuple[int, ...]) -> int:
    """Cost of the dearest one-item-per-category purchase."""

    return sum(max(prices[k] for k in range(6) if _CATEGORIES[k] == cat) for cat in _CAT_ORDER)


def _problem_list() -> list[tuple[tuple[int, ...], int]]:
    """Ordered distinct (prices, budget) pairs; seed 0 pinned to the canonical table.

    Every budget is feasible (at least the cheapest cover) and binding (below the
    dearest one-item-per-category purchase), so not every choice is affordable.
    """

    out: list[tuple[tuple[int, ...], int]] = [(tuple(_PRICES), 6)]
    seen = set(out)
    rng = np.random.default_rng(5909)
    while len(out) < _N_PROBLEMS:
        prices = tuple(int(rng.integers(1, 6)) for _ in range(6))
        low, high = _min_cover_cost(prices), _max_cover_cost(prices)
        if high == low:
            continue
        budget = int(rng.integers(low, min(low + 4, high)))
        pair = (prices, budget)
        if pair in seen:
            continue
        seen.add(pair)
        out.append(pair)
    return out


_PROBLEMS: list[tuple[tuple[int, ...], int]] = _problem_list()


def instance(
    seed: int, region_half: tuple[float, float] = _REGION_HALF, *, explicit: dict[str, Any] | None = None
) -> Instance:
    """Seeded prompt, goal and reference for a shopping area of ``region_half``."""

    if explicit is None:
        region_center, region_yaw = sample_region_pose(
            seed, _REGION_CENTER, region_half, y_range=_REGION_Y_RANGE, salt=59
        )
        prices, budget = _PROBLEMS[int(seed) % len(_PROBLEMS)]
    else:
        explicit = validate_explicit_config(explicit)
        region_half = tuple(v / 1000 for v in explicit["region_half_mm"])
        region_center = tuple(explicit["region_center_m"])
        region_yaw = float(np.deg2rad(explicit["region_yaw_degrees"]))
        prices, budget = tuple(explicit["prices"]), explicit["budget"]
    chosen = _cheapest_cover(prices)  # min covering cost <= budget -> always feasible
    if not _min_cover_cost(prices) <= budget < _max_cover_cost(prices):
        raise ValueError(f"budget {budget} must be feasible and binding for prices {prices}")

    # Reference: the per-category covering set inside the region, rest in supply.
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
                x, y, yaw = explicit["supply_xy_yaw_degrees"][k]
                ref[CUBE_JOINTS[k]] = pose(x, y, z, yaw=float(np.deg2rad(yaw)))

    if explicit is None:
        listing = np.random.default_rng(np.random.SeedSequence([int(seed), 5905])).permutation(6) if seed else range(6)
    else:
        listing = explicit["listing_order"]
    table = "; ".join(f"{_ITEM_COLORS[k]} cube = {_CATEGORIES[k]} costing {prices[k]}" for k in listing)
    prompt = (
        "Each cube is a shopping item; its color identifies the individual item. "
        f"Item table: {table}. Your budget is "
        f"{budget}. Place cubes into the {_MARKER_COLOR} shopping area so your purchase covers all three categories "
        f"(food, tool, clothing) and the total price is at most {budget}. Extra affordable items are fine. "
        f"Leave every other cube out of the area. Let go and keep them resting on the table."
    )
    goal = {
        "marker_layout": {_MARKER_BODY: list(region_center)},
        "marker_yaws": {_MARKER_BODY: region_yaw},
        "kind": "shop_budget",
        "placement_tolerance_m": 0.030,
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "categories": list(_CATEGORIES),
        "prices": list(prices),
        "cat_order": list(_CAT_ORDER),
        "budget": int(budget),
        "region_center": list(region_center),
        "region_half": list(region_half),
        "region_yaw": region_yaw,
        "cube_half": list(_CUBE_HALF),
        "table_top_z": TABLE_TOP_Z,
    }
    return finish_instance(
        Instance(NAME, int(seed), prompt, goal, ref),
        SCENE,
        regions=((region_center, rotated_half(region_half, region_yaw)),),
        marker_colors=(_MARKER_COLOR,),
        color_assignment=(
            sample_item_colors(seed, _ITEM_COLORS, exclude=(_MARKER_COLOR,), salt=5901, palette=WIDE_ITEM_PALETTE)
            if explicit is None
            else dict(zip(_ITEM_COLORS, explicit["colors"], strict=True))
        ),
    )


def validate_explicit_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate a complete explicit configuration without substituting any values."""
    from copy import deepcopy

    keys = {
        "prices",
        "budget",
        "colors",
        "listing_order",
        "region_half_mm",
        "region_center_m",
        "region_yaw_degrees",
        "supply_xy_yaw_degrees",
    }
    if not isinstance(config, dict) or set(config) != keys:
        raise ValueError(f"explicit configuration requires exactly {sorted(keys)}")
    config = deepcopy(config)
    prices = config["prices"]
    if len(prices) != 6 or any(type(v) is not int or not 1 <= v <= 5 for v in prices):
        raise ValueError("prices must contain six integers in [1, 5]")
    budget = config["budget"]
    low, high = _min_cover_cost(tuple(prices)), _max_cover_cost(tuple(prices))
    if type(budget) is not int or not low <= budget <= min(low + 3, high - 1):
        raise ValueError(f"budget must be an integer in [{low}, {min(low + 3, high - 1)}] for these prices")
    colors = config["colors"]
    if len(colors) != 6 or len(set(colors)) != 6 or any(c not in WIDE_ITEM_PALETTE for c in colors):
        raise ValueError("colors must be six distinct members of WIDE_ITEM_PALETTE")
    if any(looks_alike(a, b) for i, a in enumerate(colors) for b in colors[i + 1 :]):
        raise ValueError("selected item colors contain a forbidden look-alike pair")
    order = config["listing_order"]
    if len(order) != 6 or any(type(v) is not int for v in order) or sorted(order) != list(range(6)):
        raise ValueError("listing_order must be a permutation of item indices 0 through 5")
    half_mm = config["region_half_mm"]
    if len(half_mm) != 2 or any(type(v) is not int for v in half_mm):
        raise ValueError("region_half_mm requires two integer millimetre half-extents")
    if not (100 <= half_mm[0] <= 125 and 62 <= half_mm[1] <= 90):
        raise ValueError("region half-extents must be x=100..125 mm and y=62..90 mm")
    center = np.asarray(config["region_center_m"], dtype=float)
    yaw = config["region_yaw_degrees"]
    supply = np.asarray(config["supply_xy_yaw_degrees"], dtype=float)
    if center.shape != (2,) or supply.shape != (6, 3) or not np.isfinite(center).all() or not np.isfinite(supply).all():
        raise ValueError("center must have two finite coordinates; supply requires six finite [x, y, yaw] triples")
    if not isinstance(yaw, (int, float)) or not np.isfinite(yaw) or not (yaw == 0 or 70 <= yaw <= 110):
        raise ValueError("region yaw must be zero or between 70 and 110 degrees")
    half = np.asarray(half_mm) / 1000
    bx, by = rotated_half(half, float(np.deg2rad(yaw)))
    if not (0.40 + bx - 1e-12 <= center[0] <= 0.65 - bx + 1e-12):
        raise ValueError("whole rotated shopping area must fit x envelope [0.40, 0.65] m")
    low_y, high_y = (0.14, 0.21) if yaw == 0 else (0.14 - half[1] + by, 0.42 - by)
    if not low_y - 1e-12 <= center[1] <= high_y + 1e-12:
        raise ValueError(f"region center y must be in [{low_y}, {high_y}] m for this size and yaw")
    if np.any(np.abs(supply[:, 2]) > 180):
        raise ValueError("supply yaw must be within [-180, 180] degrees")
    return config


def explicit_config_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Export the exact semantic, geometric and reset choices of a native episode."""
    goal = metadata["goal"]
    colors = [goal["object_colors"][joint] for joint in CUBE_JOINTS]
    prompt = metadata["prompt"]
    order = sorted(range(6), key=lambda k: prompt.index(f"{colors[k]} cube ="))
    supply = []
    for joint in CUBE_JOINTS:
        p = metadata["initial_object_poses"][joint]
        w, _, _, z = p["quat"]
        supply.append([*p["pos"][:2], float(np.rad2deg(2 * np.arctan2(z, w)))])
    return {
        "prices": list(goal["prices"]),
        "budget": goal["budget"],
        "colors": colors,
        "listing_order": order,
        "region_half_mm": [round(v * 1000) for v in goal["region_half"]],
        "region_center_m": list(goal["region_center"]),
        "region_yaw_degrees": float(np.rad2deg(goal["region_yaw"])),
        "supply_xy_yaw_degrees": supply,
    }


class Evaluator(ReasoningStateEvaluator):
    max_drift_m = _MAX_DRIFT_M
    placement_tolerance_keys = ("placement_tolerance_m",)

    def object_joints(self) -> tuple[str, ...]:
        return CUBE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._placement_tolerance = float(goal["placement_tolerance_m"])
        self._categories = list(goal["categories"])
        self._prices = np.asarray(goal["prices"], dtype=np.int64)
        self._cat_order = list(goal["cat_order"])
        self._budget = int(goal["budget"])
        self._center = np.asarray(goal["region_center"], dtype=np.float64)
        self._half = np.asarray(goal["region_half"], dtype=np.float64)
        self._region_yaw = float(goal["region_yaw"])
        if not np.allclose(self._half, compiled_marker_half(self.model, _MARKER_GEOM)):
            raise ValueError(f"goal region_half {self._half.tolist()} does not match the compiled shopping area")
        self._cube_half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._table_z = float(goal["table_top_z"])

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
        sel_cost = np.zeros(batch, np.int64)
        sel_cats = np.zeros(batch, np.int64)
        for b in range(batch):
            xy = positions[b, :, :2]
            z = positions[b, :, 2]
            inside, outside = region_membership(
                xy, float(self._cube_half[0]), self._center, self._half, region_yaw=self._region_yaw, yaw=yaws[b]
            )
            selected = inside
            if self._placement_is_tier:
                # Every precision tier bills the same coarse-selected purchase.
                errors = self._containment_error(xy, yaws[b])
                selected = errors <= self.placement_coarse_tolerance_m + 1e-12
                inside = selected & (errors <= self._placement_tolerance + 1e-12)
            ambiguous = (~selected) & (~outside)
            table_ok = on_table(z, float(self._cube_half[2]), self._table_z)
            if self._placement_is_tier:
                # Reject true table penetration even when a tilted cube has
                # the nominal upright center height. Do not impose a new yaw
                # or tilt requirement on otherwise supported purchases.
                w, x, y, qz = quats[b].T
                vertical_axes = np.stack((2 * (x * qz - w * y), 2 * (y * qz + w * x), 1 - 2 * (x * x + y * y)), axis=-1)
                bottom_gap = z - np.abs(vertical_axes) @ self._cube_half - self._table_z
                table_ok &= bottom_gap >= -0.006
            released_on_table = table_ok & ~grasped[b]
            table_ok &= self._placement_nonpenetrating(positions[b], yaws[b], self._cube_half, quats=quats[b])
            placed = table_ok & ~grasped[b]
            cost = int(self._prices[selected & released_on_table].sum())
            covered = {self._categories[k] for k in range(len(self._categories)) if inside[k] and placed[k]}
            n_cats = len(covered & set(self._cat_order))
            sel_cost[b] = cost
            sel_cats[b] = n_cats
            no_ambiguous = not bool(ambiguous.any())
            all_on_table = bool(table_ok.all())
            cover_ok = n_cats == len(self._cat_order)
            budget_ok = cost <= self._budget
            goal_now[b] = bool(cover_ok and budget_ok and no_ambiguous and all_on_table and released[b])
            shaping[b] = (
                n_cats / len(self._cat_order) * float(budget_ok and not bool((ambiguous & released_on_table).any()))
            )
        shaping = np.where(goal_now, 1.0, shaping)
        return (
            goal_now,
            shaping,
            {
                "selected_cost": sel_cost,
                "categories_covered": sel_cats,
                "budget": np.full(batch, self._budget, np.int64),
            },
        )


class Randomizer(RotatedRegionRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    def randomize(self, model, data, seed=None, request=None):
        if request is None:
            return super().randomize(model, data, seed=seed)
        from .explicit_reset import configuration_request

        return self.randomize_explicit(
            model, data, configuration_request(request), seed=0 if seed is None else int(seed)
        )

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Complete scene XML with scene variant ``seed``'s shopping-area size."""

        return build_scene_xml(_scene(region_half_for(seed)))

    def make_instance(self, model: Any, seed: int) -> Instance:
        return instance(seed, compiled_marker_half(model, _MARKER_GEOM))

    @staticmethod
    def explicit_scene_xml(config: dict[str, Any]) -> str:
        """Compile the exact selected shopping-area dimensions."""
        config = validate_explicit_config(config)
        return build_scene_xml(_scene(tuple(v / 1000 for v in config["region_half_mm"])))

    def randomize_explicit(self, model: Any, data: Any, config: dict[str, Any], *, seed: int = 0):
        """Apply a complete authoritative layout after native reset validation."""
        from .explicit_reset import apply_explicit_instance

        config = validate_explicit_config(config)
        inst = instance(seed, explicit=config)
        if tuple(inst.goal["region_half"]) != compiled_marker_half(model, _MARKER_GEOM):
            raise ValueError("explicit region size does not match the compiled scene")
        states = {
            joint: pose(x, y, z_on_table(_CUBE_HALF[2]), yaw=float(np.deg2rad(yaw)))
            for joint, (x, y, yaw) in zip(CUBE_JOINTS, config["supply_xy_yaw_degrees"], strict=True)
        }
        return apply_explicit_instance(self, model, data, inst, states, metadata={"explicit_config": config})


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "059",
    "source_spec_name": "Shop Within a Budget",
    "max_chunks": 24,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Cubes within 30 mm radially of full-footprint containment (including the 5 mm inset) "
        "in the shopping region's own frame cover all "
        "three categories (food/tool/clothing, disclosed per visible item) at a summed per-seed price "
        "within the per-seed "
        "budget; no unclassified boundary cube or interpenetration; all table-supported and released. Extra "
        "affordable items are allowed (minimum cost is never required)."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of native remaining-category "
        "progress at 30/15/5 mm radial distance from inset footprint containment. "
        "Practical success uses 30 mm. Every tier bills the same coarse-selected purchase; "
        "released, supported selected items contribute cost; only nonpenetrating items contribute categories. "
        "Budget and boundary "
        "ambiguity still gate progress. "
        "Full precise completion scores 0.9; explicit legacy retains strict containment."
    ),
    "simplifications": (
        "Two items per category preserve alternatives at independently sampled prices; the budget always "
        "binds. Every item has a unique sampled color from a look-alike-free set; the prompt maps that color "
        "to its category and price, listed in a per-seed order. Region position and orientation (along x or "
        "a tilted quarter turn) and supply placements vary per seed; scene variants change the region's size."
    ),
    "seed_params": (
        "Independent per-seed semantic parameters, visible color roles, continuous welded-marker "
        "translations, and full-area footprint-aware supply scatter; fixed topology."
    ),
    "randomization_protocol": {
        "topology": (
            "fixed bodies and joints; scene variants compile the shopping area's half-extents "
            "(whole millimetres, x 100-125 mm, y 62-90 mm; scene seed 0 is the registry scene)"
        ),
        "colors": "look-alike-free item colors drawn per seed (sample_item_colors)",
        "region_pose": (
            "continuous translation; the area lies along x or turns a quarter turn within +/-20 degrees "
            "on about half the seeds"
        ),
    },
}
