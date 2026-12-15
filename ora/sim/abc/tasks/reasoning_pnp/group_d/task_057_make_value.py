"""Select cubes whose disclosed color-coded denominations sum to the sampled target.

Legend, target, look-alike-free role colors, and the answer area's position and
orientation vary independently per seed; scene variants change the area's size.
"""

from __future__ import annotations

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

STEM = "make_value"
NAME = f"reasoning_pnp_d_{STEM}"

# --- geometry -------------------------------------------------------------
_CUBE_HALF = (0.019, 0.019, 0.019)  # 38 mm cubes
_CUBE_HALF_XY = max(_CUBE_HALF[0], _CUBE_HALF[1])
_CUBE_MASS = 0.05

# Color-role multiplicities stay fixed; each role takes a look-alike-free color per seed.
_CUBE_CLASS = ("blue", "blue", "blue", "amber", "amber", "amber", "red", "red")
_CLASS_ORDER = ("blue", "amber", "red")

# Per-seed role-value legends: ten ordered triples drawn from 1..5, indexed by
# ``seed % 10``. The target tier uses ``seed // 10`` and colors use their own stream.
_LEGENDS: tuple[tuple[int, int, int], ...] = (
    (1, 2, 5),
    (1, 2, 3),
    (1, 3, 4),
    (2, 3, 5),
    (1, 2, 4),
    (1, 3, 5),
    (2, 4, 5),
    (1, 4, 5),
    (2, 3, 4),
    (3, 4, 5),
)

# Registry-scene answer area; scene variants draw whole-millimetre half-extents
# that still hold the reference slots.
_REGION_CENTER = (0.52, 0.19)
_REGION_HALF = (0.12, 0.075)
_REGION_HALF_X_MM = (100, 125)
_REGION_HALF_Y_MM = (62, 85)
_REGION_Y_RANGE = (0.14, 0.21)
_MARKER = "mkval_answer"
_MARKER_BODY = f"s30d_mk_{_MARKER}"
_MARKER_GEOM = f"{_MARKER_BODY}_g"
_MARKER_COLOR = "green"
# Reference slots in the area's own frame (two rows of four).
_SLOT_OFFSETS = tuple((dx, dy) for dy in (0.035, -0.035) for dx in (-0.07, -0.023, 0.023, 0.07))

# Separated, reachable supply poses (below the region; two rows of four).
_SUPPLY_XY = tuple((x, y) for y in (-0.09, -0.23) for x in (0.42, 0.49, 0.56, 0.63))

CUBE_JOINTS = tuple(f"s30d_{STEM}_c{k}_joint" for k in range(8))
_CUBE_BODIES = tuple(f"s30d_{STEM}_c{k}" for k in range(8))

_REFERENCE_SETTLE_SECONDS = 0.5
_MAX_DRIFT_M = 0.003


def _scene(region_half: tuple[float, float] = _REGION_HALF) -> SceneDef:
    boxes = []
    for k in range(8):
        boxes.append(Box(_CUBE_BODIES[k], CUBE_JOINTS[k], _CUBE_HALF, _CUBE_CLASS[k], _CUBE_MASS, _SUPPLY_XY[k]))
    markers = region_marker(_MARKER, _REGION_CENTER, region_half, _MARKER_COLOR)
    return SceneDef(STEM, f"yam_reasoning_pnp_d_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def region_half_for(scene_seed: int) -> tuple[float, float]:
    """Answer-area half-extents compiled into scene variant ``scene_seed``."""

    return sample_marker_half(scene_seed, _REGION_HALF, x_mm=_REGION_HALF_X_MM, y_mm=_REGION_HALF_Y_MM, salt=5703)


def _legend_denoms(seed: int) -> tuple[dict[str, int], list[int]]:
    """Per-seed colour->value legend and the resulting per-cube denominations."""

    vb, va, vr = _LEGENDS[int(seed) % len(_LEGENDS)]
    legend = {"blue": vb, "amber": va, "red": vr}
    denoms = [legend[c] for c in _CUBE_CLASS]
    return legend, denoms


def _reachable_subsets(denoms: list[int]) -> dict[int, tuple[int, ...]]:
    """Map each achievable subset-sum to one witnessing subset of cube indices."""

    out: dict[int, tuple[int, ...]] = {}
    for r in range(1, 9):
        for combo in combinations(range(8), r):
            s = sum(denoms[i] for i in combo)
            out.setdefault(s, combo)
    return out


def _target_for(seed: int, denoms: list[int], reach: dict[int, tuple[int, ...]]) -> int:
    """A nontrivial achievable target tier indexed independently of the legend."""

    total = sum(denoms)
    pool = sorted(v for v in reach if min(denoms) < v < total)
    return pool[(int(seed) // len(_LEGENDS)) % len(pool)]


def instance(
    seed: int, region_half: tuple[float, float] = _REGION_HALF, *, options: dict[str, Any] | None = None
) -> Instance:
    """Seeded prompt, goal and reference for an answer area of ``region_half``."""

    if options is None:
        region_center, region_yaw = sample_region_pose(
            seed, _REGION_CENTER, region_half, y_range=_REGION_Y_RANGE, salt=57
        )
        legend, denoms = _legend_denoms(seed)
        reach = _reachable_subsets(denoms)
        target = _target_for(seed, denoms, reach)
        colors = sample_item_colors(seed, _CLASS_ORDER, exclude=(_MARKER_COLOR,), salt=5701, palette=WIDE_ITEM_PALETTE)
    else:
        from ora.sim.abc.tasks.reasoning_pnp.group_d.make_value_options import validate_options

        options = validate_options(options)
        region_half = tuple(v / 1000 for v in options["region_half_mm"])
        region_center = tuple(options["region_center"])
        region_yaw = float(np.deg2rad(options["region_yaw_deg"]))
        legend = dict(zip(_CLASS_ORDER, options["legend"], strict=True))
        denoms = [legend[c] for c in _CUBE_CLASS]
        reach = _reachable_subsets(denoms)
        target = options["target"]
        colors = dict(zip(_CLASS_ORDER, options["colors"], strict=True))
    chosen = list(reach[target])

    # Reference: chosen cubes spread inside the region, the rest left in supply.
    ref: dict[str, dict[str, list[float]]] = {}
    z = z_on_table(_CUBE_HALF[2])
    slots = region_slots(region_center, region_yaw, _SLOT_OFFSETS)
    for slot_i, k in enumerate(chosen):
        x, y = slots[slot_i]
        ref[CUBE_JOINTS[k]] = pose(x, y, z, yaw=region_yaw)
    for k in range(8):
        if k not in chosen:
            if options is None:
                ref[CUBE_JOINTS[k]] = pose(_SUPPLY_XY[k][0], _SUPPLY_XY[k][1], z)
            else:
                x, y, yaw_deg = options["supply"][k]
                ref[CUBE_JOINTS[k]] = pose(x, y, z, yaw=float(np.deg2rad(yaw_deg)))

    legend_txt = ", ".join(f"{c}={legend[c]}" for c in _CLASS_ORDER)
    prompt = (
        f"Each cube's value is shown by its colour ({legend_txt}). Place cubes into the "
        f"{_MARKER_COLOR} answer area so their values add up to exactly {target}. Leave every "
        f"other cube outside the area. Let go and keep them resting on the table."
    )
    goal = {
        "marker_layout": {_MARKER_BODY: list(region_center)},
        "marker_yaws": {_MARKER_BODY: region_yaw},
        "kind": "make_value",
        "placement_overhang_m": 0.0,
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "denoms": list(denoms),
        "target": int(target),
        "region_center": list(region_center),
        "region_half": list(region_half),
        "region_yaw": region_yaw,
        "cube_half": list(_CUBE_HALF),
        "table_top_z": TABLE_TOP_Z,
    }
    if options is not None:
        goal["resolved_options"] = options
    return finish_instance(
        Instance(NAME, int(seed), prompt, goal, ref),
        SCENE,
        regions=((region_center, rotated_half(region_half, region_yaw)),),
        marker_colors=(_MARKER_COLOR,),
        color_assignment=colors,
    )


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("placement_overhang_m",)

    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return CUBE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._denoms = np.asarray(goal["denoms"], dtype=np.int64)
        self._target = int(goal["target"])
        self._overhang = float(goal["placement_overhang_m"])
        self._center = np.asarray(goal["region_center"], dtype=np.float64)
        self._half = np.asarray(goal["region_half"], dtype=np.float64)
        self._region_yaw = float(goal["region_yaw"])
        if not np.allclose(self._half, compiled_marker_half(self.model, _MARKER_GEOM)):
            raise ValueError(f"goal region_half {self._half.tolist()} does not match the compiled answer area")
        self._cube_half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._table_z = float(goal["table_top_z"])

    def _containment_error(self, xy: np.ndarray, yaws: np.ndarray) -> np.ndarray:
        """Radial XY overhang of the full footprint past the actual area boundary."""
        cosine, sine = np.cos(self._region_yaw), np.sin(self._region_yaw)
        offset = xy - self._center
        local = np.stack(
            (offset[:, 0] * cosine + offset[:, 1] * sine, -offset[:, 0] * sine + offset[:, 1] * cosine), axis=-1
        )
        angle = yaws - self._region_yaw
        extent = self._cube_half[0] * (np.abs(np.cos(angle)) + np.abs(np.sin(angle)))
        limit = self._half - extent[:, None]
        return np.linalg.norm(np.maximum(np.abs(local) - limit, 0.0), axis=-1)

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        sel_value = np.zeros(batch, np.int64)
        for b in range(batch):
            xy = positions[b, :, :2]
            z = positions[b, :, 2]
            inside, outside = region_membership(
                xy, float(self._cube_half[0]), self._center, self._half, region_yaw=self._region_yaw, yaw=yaws[b]
            )
            selected = inside
            if self._placement_is_tier:
                errors = self._containment_error(xy, yaws[b])
                selected = errors <= self.placement_coarse_tolerance_m + 1e-12
                inside = selected & (errors <= self._overhang + 1e-12)
            ambiguous = (~selected) & (~outside)
            table_ok = on_table(z, float(self._cube_half[2]), self._table_z)
            no_ambiguous = not bool(ambiguous.any())
            eligible = self._placement_nonpenetrating(positions[b], yaws[b], self._cube_half, quats=quats[b])
            if self._placement_is_tier:
                w, x, y, qz = quats[b].T
                vertical_axes = np.stack((2 * (x * qz - w * y), 2 * (y * qz + w * x), 1 - 2 * (x * x + y * y)), axis=-1)
                table_ok &= z - np.abs(vertical_axes) @ self._cube_half - self._table_z >= -0.006
            all_on_table = bool(table_ok.all() and eligible.all())
            released_on_table = table_ok & ~grasped[b]
            placed = released_on_table & eligible
            value = int(self._denoms[inside & placed].sum())
            selected_value = int(self._denoms[selected & released_on_table].sum())
            sel_value[b] = selected_value
            value_ok = value == self._target and selected_value == self._target
            goal_now[b] = bool(value_ok and no_ambiguous and all_on_table and released[b])
            value_close = 1.0 - min(abs(value - self._target) / max(self._target, 1), 1.0)
            selection_close = 1.0 - min(abs(selected_value - self._target) / max(self._target, 1), 1.0)
            shaping[b] = min(value_close, selection_close) * float(not bool((ambiguous & released_on_table).any()))
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"selected_value": sel_value, "target": np.full(batch, self._target, np.int64)}


class Randomizer(RotatedRegionRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    def randomize(self, model, data, seed=None, request=None):
        if request is None:
            return super().randomize(model, data, seed=seed)
        from .explicit_reset import configuration_request
        from .make_value_options import apply_options

        return apply_options(self, model, data, configuration_request(request), seed=0 if seed is None else int(seed))

    def randomize_explicit(self, model: Any, data: Any, options: dict[str, Any]):
        """Apply the exact validated configuration without seed search or resampling."""
        from ora.sim.abc.tasks.reasoning_pnp.group_d.make_value_options import apply_options

        return apply_options(self, model, data, options)

    @staticmethod
    def scene_xml(seed: int = 0, *, configuration: dict[str, Any] | None = None) -> str:
        """Complete scene XML with scene variant ``seed``'s answer-area size."""
        if configuration is not None:
            from .make_value_options import scene_xml

            return scene_xml(configuration)
        return build_scene_xml(_scene(region_half_for(seed)))

    def make_instance(self, model: Any, seed: int) -> Instance:
        return instance(seed, compiled_marker_half(model, _MARKER_GEOM))


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "057",
    "source_spec_name": "Make the Target Value",
    "max_chunks": 24,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Cubes at the answer region with at most 30 mm radial full-footprint overhang past its actual edge "
        "in the region's own frame "
        "sum by per-seed color-role denomination to exactly the per-seed target; "
        "every other cube wholly outside the region; "
        "no unresolved boundary placement; nothing stacked or interpenetrating; "
        "all table-supported and released. Any exact-"
        "value subset is accepted."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times native remaining-work progress at each "
        "30/15/5 mm radial full-footprint overhang beyond the actual region edge. "
        "Coarse exact-value completion determines success; "
        "full precision scores 0.9. Only released, supported, nonpenetrating cubes contribute value; moving other "
        "cubes preserves their credit. "
        "Legacy retains strict containment and the boundary ambiguity band."
    ),
    "simplifications": (
        "Fixed multiplicities of three denomination roles preserve finite-inventory subset reasoning. "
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
