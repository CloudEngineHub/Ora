"""Partition color-coded stock into two sampled delivery regions using independently covered Team-A and
Team-B orders.

Per seed the stock takes look-alike-free colors, the green and purple areas swap
sides independently of which team each serves, and both areas move; scene
variants change each area's size.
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
    ScatterRandomizer,
    SceneDef,
    compiled_marker_half,
    finish_instance,
    fully_inside_rect,
    fully_outside_rect,
    on_table,
    pose,
    region_marker,
    sample_center,
    sample_item_colors,
    sample_marker_half,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_d.scene_builder import build_scene_xml

STEM = "allocate_teams"
NAME = f"reasoning_pnp_d_{STEM}"

# --- geometry -------------------------------------------------------------
_CUBE_HALF = (0.019, 0.019, 0.019)  # 38 mm cubes
_CUBE_MASS = 0.05

# Shared stock: index -> color role. Three red, two blue, three amber roles, each
# shown in a look-alike-free color per seed.
_COLORS = ("red", "red", "red", "blue", "blue", "amber", "amber", "amber")
_ORDER_COLORS = ("red", "blue", "amber")
# Canonical orders leave one surplus amber cube; other seeds sample both orders.
_ORDER_A = {"red": 2, "blue": 1, "amber": 0}
_ORDER_B = {"red": 1, "blue": 1, "amber": 2}
_N_CUBES = len(_COLORS)

# Two disjoint delivery regions + the implicit supply area. The registry scene
# (and seed 0) puts the green Team-A area on the upper side and the purple Team-B
# area on the lower side; other seeds draw which marker takes which side and which
# team each marker serves independently.
_REGION_A_CENTER = (0.53, 0.18)
_REGION_A_HALF = (0.12, 0.07)
_REGION_B_CENTER = (0.53, -0.035)
_REGION_B_HALF = (0.12, 0.07)
_UPPER_Y_RANGE = (0.17, 0.23)
_LOWER_Y_RANGE = (-0.06, -0.015)
# Scene-variant half-extents (whole millimetres) that hold the reference slots
# and keep the two sides disjoint.
_REGION_HALF_X_MM = (85, 120)
_REGION_HALF_Y_MM = (60, 80)
# Marker bodies by color; the scene's teamA body is green and its teamB body purple.
_MARKER_BODIES = {"green": "s30d_mk_teamA", "purple": "s30d_mk_teamB"}

# Separated, reachable supply poses (two rows of four, below the regions).
_SUPPLY_XY = tuple((x, y) for y in (-0.20, -0.28) for x in (0.42, 0.49, 0.56, 0.63))

CUBE_JOINTS = tuple(f"s30d_{STEM}_c{k}_joint" for k in range(_N_CUBES))
_CUBE_BODIES = tuple(f"s30d_{STEM}_c{k}" for k in range(_N_CUBES))

_REFERENCE_SETTLE_SECONDS = 0.5
_MAX_DRIFT_M = 0.003


def _scene(
    green_half: tuple[float, float] = _REGION_A_HALF, purple_half: tuple[float, float] = _REGION_B_HALF
) -> SceneDef:
    boxes = []
    for k in range(_N_CUBES):
        boxes.append(Box(_CUBE_BODIES[k], CUBE_JOINTS[k], _CUBE_HALF, _COLORS[k], _CUBE_MASS, _SUPPLY_XY[k]))
    markers = region_marker("teamA", _REGION_A_CENTER, green_half, "green") + region_marker(
        "teamB", _REGION_B_CENTER, purple_half, "purple"
    )
    return SceneDef(STEM, f"yam_reasoning_pnp_d_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def region_halves_for(scene_seed: int) -> dict[str, tuple[float, float]]:
    """Green and purple area half-extents compiled into scene variant ``scene_seed``."""

    return {
        "green": sample_marker_half(
            scene_seed, _REGION_A_HALF, x_mm=_REGION_HALF_X_MM, y_mm=_REGION_HALF_Y_MM, salt=6003
        ),
        "purple": sample_marker_half(
            scene_seed, _REGION_B_HALF, x_mm=_REGION_HALF_X_MM, y_mm=_REGION_HALF_Y_MM, salt=6004
        ),
    }


def _compiled_halves(model: Any) -> dict[str, tuple[float, float]]:
    return {color: compiled_marker_half(model, f"{body}_g") for color, body in _MARKER_BODIES.items()}


def _area_layout(seed: int) -> tuple[str, str]:
    """``(team A's marker color, upper-side marker color)``; seed 0 keeps green Team A on the upper side."""

    if seed == 0:
        return "green", "green"
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 6007]))
    colors = ("green", "purple")
    return colors[int(rng.integers(2))], colors[int(rng.integers(2))]


_STOCK = {c: _COLORS.count(c) for c in _ORDER_COLORS}  # {red:3, blue:2, amber:3}
_A_SLOTS = 3  # reference layout capacity for region A (order A total <= 3)
_B_SLOTS = 4  # reference layout capacity for region B (order B total <= 4)


def _fulfilment_indices(
    order_a: dict[str, int] = _ORDER_A, order_b: dict[str, int] = _ORDER_B
) -> tuple[list[int], list[int]]:
    """Cube indices delivered to A and to B to satisfy both orders."""

    by_color: dict[str, list[int]] = {c: [] for c in _ORDER_COLORS}
    for k in range(_N_CUBES):
        by_color[_COLORS[k]].append(k)
    to_a: list[int] = []
    to_b: list[int] = []
    for color in _ORDER_COLORS:
        pool = list(by_color[color])
        for _ in range(order_a[color]):
            to_a.append(pool.pop(0))
        for _ in range(order_b[color]):
            to_b.append(pool.pop(0))
    return to_a, to_b


def _problem_list() -> list[tuple[dict[str, int], dict[str, int]]]:
    """Ordered distinct (order_a, order_b) partitions; seed 0 pinned to the canonical orders.

    Both orders are nonempty; per-colour deliveries never exceed the shared stock;
    at least one cube is left surplus; order A totals <= 3 and order B totals <= 4
    so both fit the fixed reference region layouts.
    """

    canonical = (dict(_ORDER_A), dict(_ORDER_B))
    out: list[tuple[dict[str, int], dict[str, int]]] = [canonical]
    seen = {_order_key(*canonical)}
    reds, blues, ambers = _STOCK["red"], _STOCK["blue"], _STOCK["amber"]
    for a_r in range(reds + 1):
        for a_b in range(blues + 1):
            for a_a in range(ambers + 1):
                for b_r in range(reds - a_r + 1):
                    for b_b in range(blues - a_b + 1):
                        for b_a in range(ambers - a_a + 1):
                            order_a = {"red": a_r, "blue": a_b, "amber": a_a}
                            order_b = {"red": b_r, "blue": b_b, "amber": b_a}
                            ta, tb = sum(order_a.values()), sum(order_b.values())
                            if not (1 <= ta <= _A_SLOTS and 1 <= tb <= _B_SLOTS):
                                continue
                            if ta + tb > _N_CUBES - 1:  # keep >= 1 surplus cube
                                continue
                            key = _order_key(order_a, order_b)
                            if key in seen:
                                continue
                            seen.add(key)
                            out.append((order_a, order_b))
    groups = {}
    for pair in out[1:]:
        groups.setdefault(tuple(pair[0].values()), []).append(pair)
    rng = np.random.default_rng(6001)
    groups = {key: [options[i] for i in rng.permutation(len(options))] for key, options in groups.items()}
    interleaved = [out[0]]
    for index in range(max(map(len, groups.values()))):
        interleaved.extend(options[index] for options in groups.values() if index < len(options))
    return interleaved


def _order_key(order_a: dict[str, int], order_b: dict[str, int]) -> tuple[int, ...]:
    return tuple(order_a[c] for c in _ORDER_COLORS) + tuple(order_b[c] for c in _ORDER_COLORS)


_PROBLEMS: list[tuple[dict[str, int], dict[str, int]]] = _problem_list()


def instance(
    seed: int, halves: dict[str, tuple[float, float]] | None = None, *, configuration: dict | None = None
) -> Instance:
    """Seeded prompt, goal and reference for green and purple areas of ``halves`` (registry sizes by default)."""

    if halves is None:
        halves = {"green": _REGION_A_HALF, "purple": _REGION_B_HALF}
    if configuration is not None:
        from ora.sim.abc.tasks.reasoning_pnp.group_d.allocate_teams_configuration import validate_configuration

        configuration = validate_configuration(configuration)
        halves = {color: tuple(value) for color, value in configuration["marker_halves"].items()}
    color_a, upper = (
        _area_layout(seed)
        if configuration is None
        else (configuration["team_a_marker_color"], configuration["upper_marker_color"])
    )
    color_b = "purple" if color_a == "green" else "green"
    lower = "purple" if upper == "green" else "green"
    centers = {
        upper: sample_center(seed, _REGION_A_CENTER, halves[upper], y_range=_UPPER_Y_RANGE, salt=600),
        lower: sample_center(seed, _REGION_B_CENTER, halves[lower], y_range=_LOWER_Y_RANGE, salt=601),
    }
    if configuration is not None:
        centers = configuration["marker_centers"]
    center_a, center_b = centers[color_a], centers[color_b]
    half_a, half_b = halves[color_a], halves[color_b]
    order_a, order_b = _PROBLEMS[int(seed) % len(_PROBLEMS)]
    if configuration is not None:
        order_a = dict(zip(_ORDER_COLORS, configuration["order_a"], strict=True))
        order_b = dict(zip(_ORDER_COLORS, configuration["order_b"], strict=True))
    to_a, to_b = _fulfilment_indices(order_a, order_b)

    ref: dict[str, dict[str, list[float]]] = {}
    z = z_on_table(_CUBE_HALF[2])
    a_slots = [(center_a[0] + dx, center_a[1]) for dx in (-0.05, 0.0, 0.05)]
    b_slots = [(center_b[0] + dx, center_b[1] + dy) for dy in (0.035, -0.035) for dx in (-0.045, 0.045)]
    for slot_i, k in enumerate(to_a):
        x, y = a_slots[slot_i]
        ref[CUBE_JOINTS[k]] = pose(x, y, z)
    for slot_i, k in enumerate(to_b):
        x, y = b_slots[slot_i]
        ref[CUBE_JOINTS[k]] = pose(x, y, z)
    placed = set(to_a) | set(to_b)
    for k in range(_N_CUBES):
        if k not in placed:
            ref[CUBE_JOINTS[k]] = pose(_SUPPLY_XY[k][0], _SUPPLY_XY[k][1], z)

    order_a_txt = ", ".join(f"{order_a[c]} {c}" for c in _ORDER_COLORS if order_a[c])
    order_b_txt = ", ".join(f"{order_b[c]} {c}" for c in _ORDER_COLORS if order_b[c])
    n_surplus = _N_CUBES - len(placed)
    prompt = (
        "Split the shared stock of resource cubes (3 red, 2 blue, 3 amber) between two teams. "
        f"Deliver to the {color_a} Team-A area exactly: {order_a_txt}. Deliver to the {color_b} Team-B area "
        f"exactly: {order_b_txt}. Leave the {n_surplus} leftover cube(s) outside both areas. Cubes of the same "
        "colour are interchangeable. Let go and keep every cube resting on the table."
    )
    goal = {
        "marker_layout": {_MARKER_BODIES[color]: list(centers[color]) for color in ("green", "purple")},
        "team_a_marker_color": color_a,
        "team_b_marker_color": color_b,
        "upper_marker_color": upper,
        "kind": "allocate_teams",
        "placement_tolerance_m": 0.0,
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "colors": list(_COLORS),
        "order_colors": list(_ORDER_COLORS),
        "order_a": [int(order_a[c]) for c in _ORDER_COLORS],
        "order_b": [int(order_b[c]) for c in _ORDER_COLORS],
        "region_a_center": list(center_a),
        "region_a_half": list(half_a),
        "region_b_center": list(center_b),
        "region_b_half": list(half_b),
        "cube_half": list(_CUBE_HALF),
        "table_top_z": TABLE_TOP_Z,
    }
    return finish_instance(
        Instance(NAME, int(seed), prompt, goal, ref),
        SCENE,
        regions=((center_a, half_a), (center_b, half_b)),
        marker_colors=("green", "purple"),
        color_fields=("colors", "order_colors"),
        color_assignment=(
            dict(zip(_ORDER_COLORS, configuration["colors"], strict=True))
            if configuration is not None
            else sample_item_colors(
                seed, _ORDER_COLORS, exclude=("green", "purple"), salt=6005, palette=WIDE_ITEM_PALETTE
            )
        ),
    )


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("placement_tolerance_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return CUBE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._placement_tolerance = float(goal["placement_tolerance_m"])
        self._colors = list(goal["colors"])
        self._order_colors = list(goal["order_colors"])
        self._order_a = np.asarray(goal["order_a"], dtype=np.int64)
        self._order_b = np.asarray(goal["order_b"], dtype=np.int64)
        self._a_center = np.asarray(goal["region_a_center"], dtype=np.float64)
        self._a_half = np.asarray(goal["region_a_half"], dtype=np.float64)
        self._b_center = np.asarray(goal["region_b_center"], dtype=np.float64)
        self._b_half = np.asarray(goal["region_b_half"], dtype=np.float64)
        self._cube_half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._table_z = float(goal["table_top_z"])
        self._color_mask = {c: np.asarray([cc == c for cc in self._colors]) for c in self._order_colors}
        compiled = _compiled_halves(self.model)
        for team, half in (("a", self._a_half), ("b", self._b_half)):
            if not np.allclose(half, compiled[goal[f"team_{team}_marker_color"]]):
                raise ValueError(f"goal region_{team}_half {half.tolist()} does not match the compiled area")

    def _counts(self, mask: np.ndarray) -> np.ndarray:
        return np.asarray([int((mask & self._color_mask[c]).sum()) for c in self._order_colors], dtype=np.int64)

    def _inside_delivery_region(self, xy, yaws, center, half):
        """Contain the entire rotated footprint within a radial region tolerance."""
        if not self._placement_is_tier:
            return fully_inside_rect(xy, float(self._cube_half[0]), center, half, band=BOUNDARY_BAND, yaw=yaws)
        corners = np.asarray(((-1, -1), (-1, 1), (1, -1), (1, 1))) * self._cube_half[:2]
        cosine, sine = np.cos(yaws)[:, None], np.sin(yaws)[:, None]
        offsets = np.stack(
            (
                cosine * corners[:, 0] - sine * corners[:, 1],
                sine * corners[:, 0] + cosine * corners[:, 1],
            ),
            axis=-1,
        )
        vertices = xy[:, None, :] + offsets
        excess = np.maximum(np.abs(vertices - center) - half, 0.0)
        return np.linalg.norm(excess, axis=-1).max(axis=-1) <= self._placement_tolerance

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        for b in range(batch):
            xy = positions[b, :, :2]
            z = positions[b, :, 2]
            ch = float(self._cube_half[0])
            in_a = self._inside_delivery_region(xy, yaws[b], self._a_center, self._a_half)
            in_b = self._inside_delivery_region(xy, yaws[b], self._b_center, self._b_half)
            out_a = fully_outside_rect(xy, ch, self._a_center, self._a_half, yaw=yaws[b])
            out_b = fully_outside_rect(xy, ch, self._b_center, self._b_half, yaw=yaws[b])
            cat_a = in_a & out_b
            cat_b = in_b & out_a
            cat_supply = out_a & out_b & ~in_a & ~in_b
            clean = cat_a | cat_b | cat_supply
            ambiguous = ~clean
            table_ok = on_table(z, float(self._cube_half[2]), self._table_z)
            nonpenetrating = self._placement_nonpenetrating(positions[b], yaws[b], self._cube_half, quats=quats[b])
            released_on_table = table_ok & ~grasped[b]
            placed = released_on_table & nonpenetrating
            counts_a = self._counts(cat_a & placed)
            counts_b = self._counts(cat_b & placed)
            a_ok = bool(np.array_equal(counts_a, self._order_a))
            b_ok = bool(np.array_equal(counts_b, self._order_b))
            no_ambiguous = not bool(ambiguous.any())
            all_on_table = bool(table_ok.all() and nonpenetrating.all())
            goal_now[b] = bool(a_ok and b_ok and no_ambiguous and all_on_table and released[b])
            match_frac = 1.0 - min(
                float(np.abs(counts_a - self._order_a).sum() + np.abs(counts_b - self._order_b).sum())
                / float(self._order_a.sum() + self._order_b.sum()),
                1.0,
            )
            shaping[b] = match_frac * float(not bool((ambiguous & released_on_table).any()))
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {}


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Complete scene XML with scene variant ``seed``'s two area sizes."""

        halves = region_halves_for(seed)
        return build_scene_xml(_scene(halves["green"], halves["purple"]))

    def make_instance(self, model: Any, seed: int) -> Instance:
        return instance(seed, _compiled_halves(model))


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "060",
    "source_spec_name": "Allocate Resources to Two Teams",
    "max_chunks": 30,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Per-colour cube counts in region A match Team A's per-seed order and in region B "
        "match Team B's per-seed order; each cube is classified inside-A / inside-B / supply by footprint "
        "containment within 30 mm radial full-footprint distance in the default profile; same-colour "
        "cubes interchangeable; every leftover cube wholly in supply — a surplus cube in either region fails; "
        "nothing stacked; released."
    ),
    "reward_definition": (
        "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Only released, supported, nonpenetrating objects contribute placement work; no additive reset bonuses. "
        "Default reasoning_pnp_placement_v2 sums independently normalized native progress at "
        "30/15/5 mm radial full-footprint tolerances with weight 0.3 each; maximum 0.9. "
        "Success uses the 30 mm tier; explicit legacy retains strict containment."
    ),
    "simplifications": (
        "Stock multiplicities stay fixed, but look-alike-free stock colors, both requested orders, which "
        "side the green and purple areas take, which team each area serves, area translations, and supply "
        "placements vary per seed; scene variants change both area sizes. Identically colored items are "
        "interchangeable."
    ),
    "seed_params": (
        "Independent per-seed semantic parameters, visible color roles, continuous welded-marker "
        "translations, and full-area footprint-aware supply scatter; fixed topology."
    ),
    "randomization_protocol": {
        "topology": (
            "fixed bodies and joints; scene variants compile the green and purple areas' half-extents "
            "independently (whole millimetres, x 85-120 mm, y 60-80 mm; scene seed 0 is the registry scene)"
        ),
        "colors": "look-alike-free stock colors drawn per seed (sample_item_colors)",
        "region_pose": (
            "continuous translation; table-axis orientation fixed; per seed the green and purple areas "
            "independently draw which side (upper or lower) they take and which team (A or B) each serves"
        ),
    },
}
