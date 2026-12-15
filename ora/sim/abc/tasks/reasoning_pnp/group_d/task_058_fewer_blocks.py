"""Select a minimum-cardinality exact-value subset of the disclosed color-coded stock.

The first two semantic cases preserve targets five and six. Look-alike-free role
colors and the answer area's position and orientation vary per seed; scene
variants change the area's size.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import combinations
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations
from ora.sim.abc.tasks.reasoning_pnp.group_d.common import (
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

STEM = "fewer_blocks"
NAME = f"reasoning_pnp_d_{STEM}"

# --- geometry -------------------------------------------------------------
_N_CUBES = 8
_CUBE_HALF = (0.019, 0.019, 0.019)  # 38 mm cubes
_CUBE_MASS = 0.05

# Color-role multiplicities stay fixed; each role takes a look-alike-free color per seed.
_CUBE_CLASS = ("blue", "blue", "blue", "blue", "amber", "amber", "red", "red")
_CLASS_ORDER = ("blue", "amber", "red")

# Per-seed colour->value legends (blue, amber, red). The first is the canonical
# (1, 3, 4) that pins seeds 0/1 to the task-defining targets (5, and the six = two
# threes case); the rest widen the space so every seed 0-19 is a distinct problem.
_LEGENDS: tuple[tuple[int, int, int], ...] = (
    (1, 3, 4),
    (1, 3, 5),
    (1, 2, 4),
    (2, 3, 5),
    (1, 4, 5),
    (2, 3, 4),
    (1, 2, 5),
    (2, 4, 5),
    (3, 4, 5),
    (1, 2, 3),
)

# Registry-scene answer area; scene variants draw whole-millimetre half-extents
# that still hold the reference slots. Supply poses lie wholly outside it.
_REGION_CENTER = (0.52, 0.19)
_REGION_HALF = (0.12, 0.075)
_REGION_HALF_X_MM = (100, 125)
_REGION_HALF_Y_MM = (62, 85)
_REGION_Y_RANGE = (0.14, 0.21)
_MARKER = "fb_answer"
_MARKER_BODY = f"s30d_mk_{_MARKER}"
_MARKER_GEOM = f"{_MARKER_BODY}_g"
_MARKER_COLOR = "green"
# Reference slots in the area's own frame (two rows of four).
_SLOT_OFFSETS = tuple((dx, dy) for dy in (0.035, -0.035) for dx in (-0.07, -0.023, 0.023, 0.07))

# Eight separated, reachable supply poses (two rows of four) below the region.
_SUPPLY_XY = tuple((x, y) for y in (-0.09, -0.23) for x in (0.42, 0.49, 0.56, 0.63))

CUBE_JOINTS = tuple(f"s30d_{STEM}_c{k}_joint" for k in range(_N_CUBES))
_CUBE_BODIES = tuple(f"s30d_{STEM}_c{k}" for k in range(_N_CUBES))

_REFERENCE_SETTLE_SECONDS = 0.5
_MAX_DRIFT_M = 0.003


def _denoms_for(legend: tuple[int, int, int]) -> list[int]:
    lut = {"blue": legend[0], "amber": legend[1], "red": legend[2]}
    return [lut[c] for c in _CUBE_CLASS]


def _min_count(denoms: list[int], target: int) -> int:
    """True minimum number of cubes whose denominations sum to ``target``.

    Exhaustive finite-inventory subset search over ``denoms``, scanning subset
    sizes in ascending order so the first reachable size is the minimum.
    """

    for r in range(1, _N_CUBES + 1):
        for combo in combinations(range(_N_CUBES), r):
            if sum(denoms[i] for i in combo) == target:
                return r
    raise ValueError(f"target {target} not reachable from {denoms}")


def _optimal_subset(denoms: list[int], target: int) -> list[int]:
    """Indices of one minimum-count subset summing to ``target`` (for the reference)."""

    r = _min_count(denoms, target)
    for combo in combinations(range(_N_CUBES), r):
        if sum(denoms[i] for i in combo) == target:
            return list(combo)
    raise ValueError(f"target {target} not reachable from {denoms}")


def _nontrivial_targets(denoms: list[int]) -> list[int]:
    """Reachable totals (below the full sum) whose minimum count is >= 2."""

    min_cnt: dict[int, int] = {}
    for r in range(1, _N_CUBES + 1):
        for combo in combinations(range(_N_CUBES), r):
            s = sum(denoms[i] for i in combo)
            min_cnt.setdefault(s, r)
    total = sum(denoms)
    return sorted(v for v, mc in min_cnt.items() if mc >= 2 and v < total)


def _problem_list() -> list[tuple[tuple[int, int, int], int]]:
    """Ordered distinct (legend, target) pairs; seeds 0/1 pinned to (1,3,4) x {5,6}."""

    out: list[tuple[tuple[int, int, int], int]] = [((1, 3, 4), 5), ((1, 3, 4), 6)]
    seen = set(out)
    targets_by_legend = {lg: _nontrivial_targets(_denoms_for(lg)) for lg in _LEGENDS}
    max_tiers = max(len(t) for t in targets_by_legend.values())
    for tier in range(max_tiers):
        for legend in _LEGENDS:
            targs = targets_by_legend[legend]
            if tier >= len(targs):
                continue
            pair = (legend, targs[tier])
            if pair in seen:
                continue
            seen.add(pair)
            out.append(pair)
    return out


_PROBLEMS: list[tuple[tuple[int, int, int], int]] = _problem_list()


def _scene(region_half: tuple[float, float] = _REGION_HALF) -> SceneDef:
    boxes = tuple(
        Box(_CUBE_BODIES[k], CUBE_JOINTS[k], _CUBE_HALF, _CUBE_CLASS[k], _CUBE_MASS, _SUPPLY_XY[k])
        for k in range(_N_CUBES)
    )
    markers = region_marker(_MARKER, _REGION_CENTER, region_half, _MARKER_COLOR)
    return SceneDef(STEM, f"yam_reasoning_pnp_d_{STEM}", boxes, markers)


SCENE: SceneDef = _scene()


def region_half_for(scene_seed: int) -> tuple[float, float]:
    """Answer-area half-extents compiled into scene variant ``scene_seed``."""

    return sample_marker_half(scene_seed, _REGION_HALF, x_mm=_REGION_HALF_X_MM, y_mm=_REGION_HALF_Y_MM, salt=5803)


def instance(
    seed: int, region_half: tuple[float, float] = _REGION_HALF, *, configuration: dict[str, Any] | None = None
) -> Instance:
    """Seeded prompt, goal and reference for an answer area of ``region_half``."""

    if configuration is None:
        region_center, region_yaw = sample_region_pose(
            seed, _REGION_CENTER, region_half, y_range=_REGION_Y_RANGE, salt=58
        )
        legend, target = _PROBLEMS[int(seed) % len(_PROBLEMS)]
    else:
        from ora.sim.abc.tasks.reasoning_pnp.group_d.fewer_blocks_configuration import validate_configuration

        configuration = validate_configuration(configuration)
        region_half = tuple(configuration["region_half"])
        region_center = tuple(configuration["region_center"])
        region_yaw = configuration["region_yaw"]
        legend, target = tuple(configuration["legend"]), configuration["target"]
    denoms = _denoms_for(legend)
    min_count = _min_count(denoms, target)
    chosen = _optimal_subset(denoms, target)

    # Reference: one optimal subset spread across the leading region slots; the
    # rest left in supply. A certifiable, released, valid-goal config.
    ref: dict[str, dict[str, list[float]]] = {}
    z = z_on_table(_CUBE_HALF[2])
    slots = region_slots(region_center, region_yaw, _SLOT_OFFSETS)
    for slot_i, k in enumerate(chosen):
        x, y = slots[slot_i]
        ref[CUBE_JOINTS[k]] = pose(x, y, z, yaw=region_yaw)
    for k in range(_N_CUBES):
        if k not in chosen:
            if configuration is None:
                ref[CUBE_JOINTS[k]] = pose(_SUPPLY_XY[k][0], _SUPPLY_XY[k][1], z)
            else:
                x, y, yaw = configuration["supply"][k]
                ref[CUBE_JOINTS[k]] = pose(x, y, z, yaw=yaw)

    legend_txt = ", ".join(f"{c}={v}" for c, v in zip(_CLASS_ORDER, legend))
    prompt = (
        f"Each cube's value is shown by its colour ({legend_txt}). Place cubes into the {_MARKER_COLOR} "
        f"answer area so their values add up to exactly {target}, using as few cubes as "
        "possible. Leave every other cube outside the area. Let go and keep them resting "
        "on the table."
    )
    goal = {
        "marker_layout": {_MARKER_BODY: list(region_center)},
        "marker_yaws": {_MARKER_BODY: region_yaw},
        "kind": "fewer_blocks",
        "placement_tolerance_m": 0.0,
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "denoms": list(denoms),
        "target": int(target),
        "min_count": int(min_count),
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
            dict(zip(_CLASS_ORDER, configuration["colors"], strict=True))
            if configuration is not None
            else sample_item_colors(seed, _CLASS_ORDER, exclude=(_MARKER_COLOR,), salt=5801, palette=WIDE_ITEM_PALETTE)
        ),
    )


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("placement_tolerance_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return CUBE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._denoms = np.asarray(goal["denoms"], dtype=np.int64)
        self._target = int(goal["target"])
        self._min_count = int(goal["min_count"])
        self._center = np.asarray(goal["region_center"], dtype=np.float64)
        self._half = np.asarray(goal["region_half"], dtype=np.float64)
        self._region_yaw = float(goal["region_yaw"])
        if not np.allclose(self._half, compiled_marker_half(self.model, _MARKER_GEOM)):
            raise ValueError(f"goal region_half {self._half.tolist()} does not match the compiled answer area")
        self._cube_half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._table_z = float(goal["table_top_z"])
        self._placement_tolerance = float(goal["placement_tolerance_m"])

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        sel_value = np.zeros(batch, np.int64)
        sel_count = np.zeros(batch, np.int64)
        for b in range(batch):
            xy = positions[b, :, :2]
            z = positions[b, :, 2]
            inside, outside = region_membership(
                xy, float(self._cube_half[0]), self._center, self._half, region_yaw=self._region_yaw, yaw=yaws[b]
            )
            table_ok = on_table(z, float(self._cube_half[2]), self._table_z)
            if self._placement_is_tier:
                # Euclidean distance to valid footprint containment in the
                # region frame; arbitrary positions within the area remain valid.
                cosine, sine = np.cos(self._region_yaw), np.sin(self._region_yaw)
                offset = xy - self._center
                local = np.column_stack(
                    (offset[:, 0] * cosine + offset[:, 1] * sine, -offset[:, 0] * sine + offset[:, 1] * cosine)
                )
                relative_yaw = yaws[b] - self._region_yaw
                extent = self._cube_half[0] * (np.abs(np.cos(relative_yaw)) + np.abs(np.sin(relative_yaw)))
                overhang = np.maximum(np.abs(local) + extent[:, None] - self._half, 0.0)
                inside = np.linalg.norm(overhang, axis=1) <= self._placement_tolerance
            released_on_table = table_ok & ~grasped[b]
            table_ok &= self._placement_nonpenetrating(positions[b], yaws[b], self._cube_half, quats=quats[b])
            ambiguous = (~inside) & (~outside)

            placed = table_ok & ~grasped[b]
            value = int(self._denoms[inside & placed].sum())
            count = int((inside & placed).sum())
            sel_value[b] = value
            sel_count[b] = count
            no_ambiguous = not bool(ambiguous.any())
            all_on_table = bool(table_ok.all())
            value_ok = value == self._target
            count_ok = count == self._min_count
            goal_now[b] = bool(value_ok and count_ok and no_ambiguous and all_on_table and released[b])
            value_close = 1.0 - min(abs(value - self._target) / self._target, 1.0)
            count_close = 1.0 - min(abs(count - self._min_count) / self._min_count, 1.0)
            shaping[b] = (
                (5 * value_close + 2 * count_close) / 7 * float(not bool((ambiguous & released_on_table).any()))
            )
        shaping = np.where(goal_now, 1.0, shaping)
        return (
            goal_now,
            shaping,
            {
                "selected_value": sel_value,
                "selected_count": sel_count,
                "target": np.full(batch, self._target, np.int64),
                "min_count": np.full(batch, self._min_count, np.int64),
            },
        )


def configuration_options() -> dict[str, Any]:
    """Return the task-owned choices and constraints for explicit scene controls."""
    from ora.sim.abc.tasks.reasoning_pnp.group_d.fewer_blocks_configuration import (
        configuration_options as options,
    )

    return options()


def scene_xml_for_configuration(configuration: dict[str, Any]) -> str:
    """Compile the exact selected native answer-area size after validation."""
    from ora.sim.abc.tasks.reasoning_pnp.group_d.fewer_blocks_configuration import validate_configuration

    config = validate_configuration(configuration)
    return build_scene_xml(_scene(tuple(config["region_half"])))


def reset_exclusion_regions(center, half, yaw):
    """Keep initial footprints outside the declared target and every reward tier.

    The declared scatter target is the axis-aligned bounding box of the rotated
    marker. Its corners can extend beyond the rotated coarse envelope, so both
    exclusions are required for random and explicit resets.
    """
    from ora.sim.abc.tasks.reasoning_pnp.protocol import Region

    return (
        Region(center_xy=tuple(center), half_xy=rotated_half(half, yaw)),
        Region(center_xy=tuple(center), half_xy=tuple(v + 0.030 for v in half), yaw=yaw),
    )


class Randomizer(RotatedRegionRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    def __init__(self, *, configuration: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.configuration = deepcopy(configuration)

    def clone(self) -> Randomizer:
        return type(self)(configuration=self.configuration)

    def destination_regions(self, inst: Instance):
        goal = inst.goal
        return reset_exclusion_regions(goal["region_center"], goal["region_half"], goal["region_yaw"])

    def randomize(self, model, data, seed=None, request=None):
        from ora.sim.abc.tasks.reasoning_pnp.group_d.fewer_blocks_configuration import explicit_randomization

        configuration = self.configuration
        if request is not None:
            if not isinstance(request, dict) or set(request) != {"configuration"}:
                raise ValueError("Fewer Blocks requests require exactly a configuration field")
            if configuration is not None and request["configuration"] != configuration:
                raise ValueError("request configuration conflicts with the randomizer configuration")
            configuration = request["configuration"]
            if configuration is None:
                raise ValueError("an explicit request must provide a configuration")
        if configuration is not None:
            return explicit_randomization(self, model, data, int(seed or 0), configuration)
        return super().randomize(model, data, seed=seed)

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Complete scene XML with scene variant ``seed``'s answer-area size."""

        return build_scene_xml(_scene(region_half_for(seed)))

    def make_instance(self, model: Any, seed: int) -> Instance:
        half = compiled_marker_half(model, _MARKER_GEOM)
        if self.configuration is not None and not np.allclose(
            half, self.configuration["region_half"], rtol=0, atol=1e-12
        ):
            raise ValueError("explicit region size differs from compiled scene")
        return instance(seed, half, configuration=self.configuration)


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "058",
    "source_spec_name": "Make the Value with Fewer Blocks",
    "max_chunks": 30,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Cubes inside the answer region within 30 mm Euclidean footprint-containment distance "
        "in the default relaxed profile sum by per-seed color-role denomination to exactly the per-seed target "
        "AND number exactly the computed minimum selected count (exhaustive subset search); every other "
        "cube wholly outside the region; no "
        "unselected straddling cube; every cube table-supported and nonpenetrating; released. Any tied optimal subset "
        "is accepted; matching the value with more than the minimum cubes does not pass."
    ),
    "reward_definition": (
        "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Only released, supported, nonpenetrating objects contribute placement work; no additive reset bonuses. "
        "Default reasoning_pnp_placement_v2 combines native 30/15/5 mm footprint-distance tier progress "
        "with 0.3 weight each (maximum 0.9); practical success uses the 30 mm tier. "
        "Invalid or held cubes contribute no placement credit; other valid cubes retain their credit. Legacy is "
        "explicit only."
    ),
    "simplifications": (
        "Fixed multiplicities of three denomination roles preserve finite-inventory optimality. "
        "Look-alike-free role colors, denomination legend, target, region position and orientation "
        "(along x or a tilted quarter turn), and supply placements vary per seed; scene variants change "
        "the region's size."
    ),
    "seed_params": (
        "Independent per-seed semantic parameters, visible color roles, continuous welded-marker "
        "translations, and full-area footprint-aware supply scatter; fixed topology."
    ),
    "randomization_protocol": {
        "topology": (
            "fixed bodies and joints; scene variants compile whole-millimetre answer-area half-extents "
            "(x 100-125 mm, y 62-85 mm); scene seed 0 is the registry scene"
        ),
        "colors": (
            "look-alike-free role colors drawn per seed from WIDE_ITEM_PALETTE (sample_item_colors), "
            "excluding the answer-area color"
        ),
        "region_pose": (
            "continuous translation; along x, or on about half the seeds a quarter turn tilted up to 20 degrees"
        ),
    },
}
