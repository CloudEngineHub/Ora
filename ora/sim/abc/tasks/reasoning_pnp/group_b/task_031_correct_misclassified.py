"""Task 031 — Correct Misclassified Blocks.

Six shape blocks begin inside three hue-named classification regions with one to four of them in a
wrong region (no region holds more than three). Each region receives full footprint-aware scatter of
its assigned blocks. The misplaced count, the misplacement pattern, the shape-to-region mapping,
region hues, decoy block hues (never a region hue) and the layout translation vary per seed; scene
variants compile other square, bar and triangle dimensions. Progress counts only corrected blocks,
so the untouched start scores 0.
"""

from __future__ import annotations

import itertools
from copy import deepcopy
from dataclasses import replace
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationSamplingError, RandomizationState
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp import protocol as P
from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C
from ora.sim.abc.tasks.reasoning_pnp.group_b.scene_build import MODELS_DIR, assemble_scene

SPEC_ID = "031"
SOURCE_NAME = "Correct Misclassified Blocks"
TASK_NAME = "reasoning_pnp_b_correct_misclassified"
SCENE_NAME = "reasoning_pnp_b_correct_misclassified"
SCENE_XML_NAME = "yam_reasoning_pnp_b_correct_misclassified.xml"
EVALUATOR_NAME = "reasoning_pnp_b_correct_misclassified"
REFERENCE_SETTLE_SECONDS = 2.0
MAX_CHUNKS = 24
HORIZON_SECONDS = 140.0
# A resting block sits within a millimetre of its table height; 4 mm rejects a
# block held or floating just above the table.
TABLE_Z_TOL_M = 0.004

_HZ = 0.0125
PIECES: tuple[C.BlockSpec, ...] = (
    C.BlockSpec("s31_sq_a", "s31_sq_a_joint", "box", (0.024, 0.024, _HZ), 0.07, "s31_m0", {"shape_class": "square"}),
    C.BlockSpec("s31_sq_b", "s31_sq_b_joint", "box", (0.024, 0.024, _HZ), 0.07, "s31_m1", {"shape_class": "square"}),
    C.BlockSpec("s31_bar_a", "s31_bar_a_joint", "box", (0.032, 0.016, _HZ), 0.07, "s31_m2", {"shape_class": "bar"}),
    C.BlockSpec("s31_bar_b", "s31_bar_b_joint", "box", (0.032, 0.016, _HZ), 0.07, "s31_m3", {"shape_class": "bar"}),
    C.BlockSpec(
        "s31_tri_a",
        "s31_tri_a_joint",
        "triangular_prism",
        (0.028, 0.028, _HZ),
        0.07,
        "s31_m4",
        {"shape_class": "triangle"},
    ),
    C.BlockSpec(
        "s31_tri_b",
        "s31_tri_b_joint",
        "triangular_prism",
        (0.028, 0.028, _HZ),
        0.07,
        "s31_m5",
        {"shape_class": "triangle"},
    ),
)
# Sized so up to three blocks at any yaw scatter fully contained (a
# 45-degree-rotated triangular footprint is ~0.04 m, wider than its AABB half).
_RHALF = (0.075, 0.08)
REGIONS: tuple[C.RegionSpec, ...] = (
    C.RegionSpec("s31_sq_region", (0.555, 0.29), _RHALF, "s31_reg0", "square"),
    C.RegionSpec("s31_bar_region", (0.555, 0.00), _RHALF, "s31_reg1", "bar"),
    C.RegionSpec("s31_tri_region", (0.555, -0.29), _RHALF, "s31_reg2", "triangle"),
)
SHAPE_TO_REGION = {"square": "s31_sq_region", "bar": "s31_bar_region", "triangle": "s31_tri_region"}
REGION_NAMES = tuple(SHAPE_TO_REGION.values())
_SHAPES = ("square", "bar", "triangle")
_SHAPE_PLURAL = {"square": "squares", "bar": "bars", "triangle": "triangles"}
_REGION_CENTER = {r.name: r.center_xy for r in REGIONS}
_DEFAULT_REGION_COLORS = {"s31_sq_region": "green", "s31_bar_region": "pink", "s31_tri_region": "cyan"}
_DEFAULT_PIECE_COLORS = ("red", "blue", "yellow", "black", "red", "blue")
MATERIALS: dict[str, tuple[float, float, float, float]] = {
    **{p.material: C.COLOR_RGBA[color] for p, color in zip(PIECES, _DEFAULT_PIECE_COLORS, strict=True)},
    **{r.material: C.COLOR_RGBA[_DEFAULT_REGION_COLORS[r.name]] for r in REGIONS},
}
_HOME_XY = C.supply_grid([p.joint for p in PIECES], x_lo=0.50, x_hi=0.60, y_lo=-0.30, y_hi=0.30)
MISPLACED_COUNTS = (1, 2, 3, 4)
# Scatter space caps how many blocks one region holds at reset.
_MAX_START_OCCUPANCY = 3
_MAX_START_LAYOUT_ATTEMPTS = 1000


def build_scene_xml(pieces: tuple[C.BlockSpec, ...] = PIECES) -> str:
    """Return the scene XML for ``pieces`` (the registry inventory by default)."""

    return assemble_scene(model_name=SCENE_NAME, pieces=pieces, home_xy=_HOME_XY, materials=MATERIALS, regions=REGIONS)


def variant_pieces(seed: int) -> tuple[C.BlockSpec, ...]:
    """Inventory of scene variant ``seed``: per-class dimensions in fractional millimetres."""

    return C.shape_class_variant(PIECES, seed, 3119)


def sample_shape_to_region(seed: int) -> dict[str, str]:
    return dict(zip(_SHAPES, C.balanced_permutation(REGION_NAMES, seed), strict=True))


def region_centers(seed: int) -> dict[str, list[float]]:
    return C.translated_centers(_REGION_CENTER, C.layout_offset(seed, dx=(-0.01, 0.01), dy=(-0.02, 0.02)))


def sample_colors(seed: int) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(region -> hue, piece material -> hue)``; no block shares a region hue."""

    hues = C.sample_hues(seed, 3111)
    region_colors = dict(zip(REGION_NAMES, hues[: len(REGIONS)], strict=True))
    decoys = hues[len(REGIONS) :]
    order = np.random.default_rng(np.random.SeedSequence([int(seed), 3113])).permutation(len(PIECES))
    return region_colors, {p.material: decoys[int(k) % len(decoys)] for p, k in zip(PIECES, order, strict=True)}


def build_goal(
    shape_to_region: dict[str, str] | None = None,
    centers: dict[str, list[float]] | None = None,
    region_colors: dict[str, str] | None = None,
    misplaced: tuple[str, ...] = (),
    pieces: tuple[C.BlockSpec, ...] = PIECES,
) -> dict[str, Any]:
    goal: dict[str, Any] = {
        "kind": "correct_misclassified",
        "region_tolerance_m": 0.0,
        "shape_to_region": dict(shape_to_region if shape_to_region is not None else SHAPE_TO_REGION),
        "region_colors": dict(region_colors if region_colors is not None else _DEFAULT_REGION_COLORS),
        "misplaced_joints": list(misplaced),
        "piece_half_extents": {p.joint: list(p.half_extents) for p in pieces},
        "stability_seconds": 0.0,
        "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
    }
    if centers is not None:
        goal["region_centers"] = {k: list(v) for k, v in centers.items()}
        goal["marker_bodies"] = C.marker_bodies_from_centers(centers)
    return goal


def build_prompt(shape_to_region: dict[str, str], region_colors: dict[str, str]) -> str:
    parts = [f"the {_SHAPE_PLURAL[shape]} in the {region_colors[shape_to_region[shape]]} region" for shape in _SHAPES]
    return (
        "Some blocks are in the wrong region. Move blocks so that every block ends up in its correct region: "
        f"{', '.join(parts[:-1])} and {parts[-1]}."
    )


PROMPT = build_prompt(sample_shape_to_region(0), sample_colors(0)[0])  # representative prompt for the static spec


def _start_patterns(count: int) -> list[tuple[str, ...]]:
    """Every start (one shape label per piece) with ``count`` misplaced and at most three per region."""

    home = tuple(p.attrs["shape_class"] for p in PIECES)
    return [
        start
        for start in itertools.product(_SHAPES, repeat=len(PIECES))
        if sum(a != h for a, h in zip(start, home)) == count
        and max(start.count(shape) for shape in _SHAPES) <= _MAX_START_OCCUPANCY
    ]


def misplaced_assignment(seed: int) -> list[str]:
    """Per-seed start labels: the misplaced count cycles 1-4, the pattern uses its own stream."""

    count = MISPLACED_COUNTS[int(seed) % len(MISPLACED_COUNTS)]
    valid = _start_patterns(count)
    if not valid:
        raise RandomizationSamplingError(f"no start with {count} misplaced blocks exists for task 031")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3117]))
    return list(valid[int(rng.integers(len(valid)))])


DIMENSION_OPTIONS_MM = C.SHAPE_DIMENSION_OPTIONS_MM


def explicit_pieces(dimensions: dict[str, float]) -> tuple[C.BlockSpec, ...]:
    """Build the exact class half-extents selected for a compiled scene."""
    if set(dimensions) != set(DIMENSION_OPTIONS_MM):
        raise ValueError("dimensions_mm requires square, bar_length, bar_width and triangle")
    for key, options in DIMENSION_OPTIONS_MM.items():
        if (
            isinstance(dimensions[key], bool)
            or not isinstance(dimensions[key], (int, float))
            or dimensions[key] not in options
        ):
            raise ValueError(f"{key}: choose one of {options} millimetres")
    if dimensions["bar_length"] < 1.8 * dimensions["bar_width"]:
        raise ValueError("bar_length must be at least 1.8 times bar_width")
    half = {
        "square": (dimensions["square"], dimensions["square"]),
        "bar": (dimensions["bar_length"], dimensions["bar_width"]),
        "triangle": (dimensions["triangle"], dimensions["triangle"]),
    }
    return tuple(
        replace(p, half_extents=(*[round(v / 1000, 4) for v in half[p.attrs["shape_class"]]], p.half_extents[2]))
        for p in PIECES
    )


def _bounded_number(value: Any, lo: float, hi: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not np.isfinite(value)
        or not lo <= value <= hi
    ):
        raise ValueError(f"{name} must be a finite number in [{lo}, {hi}]")
    return float(value)


def validate_explicit_config(config: dict[str, Any]) -> None:
    """Validate every explicit field without clamping, substituting or sampling."""
    keys = {
        "num_misplaced",
        "shape_to_region",
        "region_colors",
        "piece_colors",
        "start_labels",
        "offset_mm",
        "dimensions_mm",
        "poses",
    }
    if not isinstance(config, dict) or set(config) != keys:
        raise ValueError(f"explicit configuration requires exactly {sorted(keys)}")
    explicit_pieces(config["dimensions_mm"])
    mapping = config["shape_to_region"]
    if set(mapping) != set(_SHAPES) or set(mapping.values()) != set(REGION_NAMES):
        raise ValueError("shape_to_region must assign each shape to a different region")
    colors = config["region_colors"]
    if (
        set(colors) != set(REGION_NAMES)
        or len(set(colors.values())) != 3
        or not set(colors.values()) <= set(C.DISTINCT_HUES)
    ):
        raise ValueError("region_colors must contain three distinct native hues")
    joints = {p.joint for p in PIECES}
    decoys = config["piece_colors"]
    if set(decoys) != joints or not set(decoys.values()) <= set(C.DISTINCT_HUES) - set(colors.values()):
        raise ValueError("every block color must be a native hue not used by any region")
    C.require_compatible_hues((*colors.values(), *decoys.values()))
    labels = config["start_labels"]
    if not isinstance(labels, list) or len(labels) != len(PIECES) or not set(labels) <= set(_SHAPES):
        raise ValueError("start_labels requires a shape-region label for each of the six blocks")
    count = sum(label != p.attrs["shape_class"] for label, p in zip(labels, PIECES, strict=True))
    if (
        type(config["num_misplaced"]) is not int
        or config["num_misplaced"] not in MISPLACED_COUNTS
        or count != config["num_misplaced"]
    ):
        raise ValueError(f"num_misplaced must be 1–4 and equal the {count} selected mistakes")
    if max(labels.count(shape) for shape in _SHAPES) > _MAX_START_OCCUPANCY:
        raise ValueError("no starting region may contain more than three blocks")
    if not isinstance(config["offset_mm"], list) or len(config["offset_mm"]) != 2:
        raise ValueError("offset_mm must contain X and Y translation")
    for value, limit, axis in zip(config["offset_mm"], (10, 20), ("X", "Y"), strict=True):
        _bounded_number(value, -limit, limit, f"layout {axis} mm")
    if set(config["poses"]) != joints:
        raise ValueError("poses must contain every block joint")
    for joint, pose in config["poses"].items():
        if set(pose) != {"x_mm", "y_mm", "yaw_deg"}:
            raise ValueError(f"{joint}: pose requires x_mm, y_mm and yaw_deg")
        for key, limit in (("x_mm", 72), ("y_mm", 77), ("yaw_deg", 180)):
            _bounded_number(pose[key], -limit, limit, f"{joint} {key}")


def config_from_state(state: RandomizationState) -> dict[str, Any]:
    """Export the exact selected values of a native reset for deterministic replay."""
    goal = state.metadata["goal"]
    sizes = goal["piece_half_extents"]

    def mm(index: int, axis: int) -> float:
        return round(sizes[PIECES[index].joint][axis] * 1000, 1)

    centers = goal["region_centers"]
    labels, poses = [], {}
    for p in PIECES:
        pose = state.object_states[p.joint]
        region = min(REGION_NAMES, key=lambda r: np.linalg.norm(np.asarray(pose["pos"][:2]) - centers[r]))
        labels.append(next(shape for shape, target in goal["shape_to_region"].items() if target == region))
        xy = (np.asarray(pose["pos"][:2]) - centers[region]) * 1000
        quat = pose["quat"]
        poses[p.joint] = {
            "x_mm": float(xy[0]),
            "y_mm": float(xy[1]),
            "yaw_deg": float(np.degrees(2 * np.arctan2(quat[3], quat[0]))),
        }
    # Colors are recorded from the model by the randomizer below.
    config = {
        "num_misplaced": state.metadata["num_misplaced"],
        "shape_to_region": deepcopy(goal["shape_to_region"]),
        "region_colors": deepcopy(goal["region_colors"]),
        "piece_colors": deepcopy(goal["piece_colors"]),
        "start_labels": labels,
        "offset_mm": ((np.asarray(centers[REGION_NAMES[0]]) - _REGION_CENTER[REGION_NAMES[0]]) * 1000).tolist(),
        "dimensions_mm": {"square": mm(0, 0), "bar_length": mm(2, 0), "bar_width": mm(2, 1), "triangle": mm(4, 0)},
        "poses": poses,
    }
    validate_explicit_config(config)
    return config


def apply_explicit_config(
    randomizer: Any, model: Any, data: Any, config: dict[str, Any], seed: int
) -> RandomizationState:
    """Validate and apply one authoritative explicit instance through native geometry."""
    validate_explicit_config(config)
    pieces = C.compiled_solids(model, PIECES)
    expected = explicit_pieces(config["dimensions_mm"])
    if any(
        not np.allclose(a.half_extents, b.half_extents, atol=1e-7, rtol=0)
        for a, b in zip(pieces, expected, strict=True)
    ):
        raise ValueError("selected dimensions do not match compiled scene; compile explicit_pieces first")
    mapping = config["shape_to_region"]
    centers = C.translated_centers(_REGION_CENTER, np.asarray(config["offset_mm"]) / 1000)
    labels = config["start_labels"]
    misplaced = tuple(p.joint for p, label in zip(pieces, labels, strict=True) if p.attrs["shape_class"] != label)
    goal = build_goal(mapping, centers, config["region_colors"], misplaced, pieces)
    goal["max_drift_m"] = 0.004
    goal["piece_colors"] = deepcopy(config["piece_colors"])
    goal["explicit_config"] = deepcopy(config)
    objects = {}
    for p, label in zip(pieces, labels, strict=True):
        selected = config["poses"][p.joint]
        xy = np.asarray(centers[mapping[label]]) + np.asarray([selected["x_mm"], selected["y_mm"]]) / 1000
        objects[p.joint] = C.reference_pose(p, xy)
        objects[p.joint]["quat"] = C.yaw_quat(np.radians(selected["yaw_deg"]))
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    C.apply_object_poses(model, probe, objects)
    mujoco.mj_forward(model, probe)
    footprints = P.object_footprints(model, probe, [p.joint for p in pieces])
    moving = {int(model.body_rootid[model.body(p.name).id]) for p in pieces}
    obstacles = [
        P._geom_footprint(model, probe, int(g))
        for g in P._collision_geoms(model)
        if int(model.body_rootid[model.geom_bodyid[g]]) not in moving
    ]
    placed = []
    for p, label in zip(pieces, labels, strict=True):
        center = np.asarray(centers[mapping[label]])
        for fp in footprints[p.joint]:
            if not np.all(
                (fp.vertices >= center - _RHALF + 0.003 - 1e-10) & (fp.vertices <= center + _RHALF - 0.003 + 1e-10)
            ):
                raise ValueError(
                    f"{p.joint}: rotated collision footprint must fit its starting region with 3 mm margin"
                )
            if any(P._footprints_collide(fp, other, 0.01 - 1e-10) for other in (*obstacles, *placed)):
                raise ValueError(
                    f"{p.joint}: native collision footprints require 10 mm clearance from blocks and fixtures"
                )
            placed.append(fp)
    for label in _SHAPES:
        xy = np.asarray(
            [objects[p.joint]["pos"][:2] for p, assigned in zip(pieces, labels, strict=True) if assigned == label]
        )
        if len(xy) > 1 and np.any(np.ptp(xy, axis=0) < np.asarray([0.025, 0.06]) - 1e-10):
            raise ValueError(f"{label} starting region: block centers require 25 mm X and 60 mm Y spread")
    reference = build_reference(seed, goal, pieces)
    C.recolor_blocks(
        model,
        {
            **{p.material: config["piece_colors"][p.joint] for p in pieces},
            **{r.material: config["region_colors"][r.name] for r in REGIONS},
        },
    )
    C.apply_marker_bodies(model, goal["marker_bodies"])
    C.apply_object_poses(model, data, objects)
    prompt = build_prompt(mapping, config["region_colors"])
    C.record_sampled_attributes(goal, model=model, pieces=pieces, seed=seed, prompt=prompt)
    goal["sampled_attributes"]["num_misplaced"] = len(misplaced)
    state = RandomizationState(
        seed=seed,
        object_states=objects,
        metadata={
            "prompt": prompt,
            "task_name": TASK_NAME,
            "seed": seed,
            "goal": goal,
            "num_misplaced": len(misplaced),
            "reference_poses": reference,
            "sampling": C.sampling_record([p.joint for p in pieces], C.TABLE_BOUNDS, (), min_span_xy=(0.025, 0.06)),
        },
    )
    return randomizer.finalize_state(model, state)


class CorrectMisclassifiedEvaluator(C.GroupBEvaluator):
    placement_tolerance_keys = ("region_tolerance_m",)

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

    def target_region_distance(self, pos_xy: np.ndarray, quat: np.ndarray, block_idx: int, region_name: str) -> float:
        """Minimum XY translation to contain the full footprint with native clearance."""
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

    def _in_target_region(self, pos_xy: np.ndarray, quat: np.ndarray, block_idx: int, region_name: str) -> bool:
        if not self._placement_is_tier:
            return self.in_region(pos_xy, quat, block_idx, region_name)
        return (
            self.target_region_distance(pos_xy, quat, block_idx, region_name)
            <= self._active_goal()["region_tolerance_m"]
        )

    def score_world(self, positions, yaws, released, on_table, world, *, quats):
        goal = self._active_goal()
        shape_to_region = goal["shape_to_region"]
        misplaced = set(goal["misplaced_joints"])
        clear = self.nonoverlapping_pieces(positions, quats)
        correct, wrong = 0, False
        fixed = kept = 0
        for i, piece in enumerate(self._pieces):
            target = shape_to_region[piece.attrs["shape_class"]]
            placed = self._in_target_region(positions[i, :2], quats[i], i, target) and on_table[i] and clear[i]
            correct += placed
            if piece.joint in misplaced:
                fixed += placed
            else:
                kept += placed
            for region_name in REGION_NAMES:
                if region_name != target and self.in_region(positions[i, :2], quats[i], i, region_name):
                    wrong = True
        n = len(self._pieces)
        nonoverlap = bool(clear.all())
        goal_ok = correct == n and not wrong and released and nonoverlap and bool(np.all(on_table))
        # Untouched blocks earn nothing: progress counts corrected blocks, scaled by
        # the share of initially correct blocks still in place.
        if misplaced:
            progress = (fixed / len(misplaced)) * (kept / (n - len(misplaced)))
        else:
            progress = correct / n
        return (
            goal_ok,
            progress,
            {"num_correct_region": int(correct), "num_corrected": int(fixed), "any_wrong_region": bool(wrong)},
        )


def build_reference(seed: int, goal: dict[str, Any], pieces: tuple[C.BlockSpec, ...] = PIECES) -> dict:
    assignment = {p.joint: goal["shape_to_region"][p.attrs["shape_class"]] for p in pieces}
    return C.region_reference(pieces, assignment, REGIONS, goal["region_centers"])


class CorrectMisclassifiedRandomizer(C.ScatterRandomizer):
    """Sample the required misclassified inventory throughout each occupied region."""

    pieces_spec = PIECES

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Complete scene XML for scene variant ``seed`` (compiled piece dimensions)."""

        return build_scene_xml(variant_pieces(seed))

    def randomize(self, model, data, seed=None, request=None) -> RandomizationState:
        s = int(seed) if seed is not None else 0
        if isinstance(request, dict) and "correct_misclassified" in request:
            return apply_explicit_config(self, model, data, request["correct_misclassified"], s)
        pieces = C.compiled_solids(model, PIECES)
        region_colors, piece_colors = sample_colors(s)
        C.recolor_blocks(model, {**piece_colors, **{r.material: region_colors[r.name] for r in REGIONS}})
        assigned = misplaced_assignment(s)
        mapping = sample_shape_to_region(s)
        centers = region_centers(s)
        misplaced = tuple(p.joint for p, label in zip(pieces, assigned, strict=True) if label != p.attrs["shape_class"])
        goal = build_goal(mapping, centers, region_colors, misplaced, pieces)
        goal["max_drift_m"] = 0.004
        goal["piece_colors"] = {p.joint: piece_colors[p.material] for p in pieces}
        C.apply_marker_bodies(model, goal["marker_bodies"])
        assignment = {p.joint: mapping[label] for p, label in zip(pieces, assigned, strict=True)}
        # Park every block beside the table at its resting height (the scatter keeps
        # each block's height), then scatter region by region: each region's blocks
        # avoid the blocks already placed in earlier regions.
        C.apply_object_poses(
            model,
            data,
            {p.joint: C.reference_pose(p, (2.0 + 0.2 * k, 2.0)) for k, p in enumerate(pieces)},
        )
        object_states = {}
        for index, region in enumerate(REGIONS):
            cx, cy = centers[region.name]
            hx, hy = region.half_xy
            joints = [p.joint for p in pieces if assignment[p.joint] == region.name]
            object_states.update(
                C.scatter_objects(
                    model,
                    data,
                    seed=s * len(REGIONS) + index,
                    joints=joints,
                    bounds=(cx - hx + 0.003, cx + hx - 0.003, cy - hy + 0.003, cy + hy - 0.003),
                    clearance_m=0.01,
                    min_span_xy=(0.025, 0.06),
                    max_layout_attempts=_MAX_START_LAYOUT_ATTEMPTS,
                )
            )
        prompt = build_prompt(mapping, region_colors)
        num_misplaced = len(misplaced)
        C.record_sampled_attributes(goal, model=model, pieces=pieces, seed=s, prompt=prompt)
        goal["sampled_attributes"]["num_misplaced"] = num_misplaced
        state = RandomizationState(
            seed=s,
            object_states=object_states,
            metadata={
                "prompt": prompt,
                "task_name": TASK_NAME,
                "seed": s,
                "goal": goal,
                "num_misplaced": num_misplaced,
                "reference_poses": build_reference(s, goal, pieces),
                "sampling": C.sampling_record([p.joint for p in PIECES], C.TABLE_BOUNDS, (), min_span_xy=(0.025, 0.06)),
            },
        )
        return self.finalize_state(model, state)


def group_task() -> C.GroupTask:
    sim_spec = SimTaskSpec(
        name=TASK_NAME,
        env_task=SCENE_NAME,
        prompt=PROMPT,
        max_chunks=MAX_CHUNKS,
        description="Fix 1-4 misclassified blocks so all six sit in their hue-named shape region.",
        evaluator_name=EVALUATOR_NAME,
        aliases=("sim_reasoning_pnp_b_correct_misclassified", "correct misclassified blocks"),
    )
    scene_spec = SceneTaskSpec(name=SCENE_NAME, scene_xml=MODELS_DIR / SCENE_XML_NAME)
    return C.GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=CorrectMisclassifiedEvaluator,
        randomizer=CorrectMisclassifiedRandomizer(),
        asset_packages=("i2rt_yam",),
        manifest=MANIFEST,
    )


_FIXED_AXES = (
    "Occupied regions and one to four initial mistakes are essential to correcting a pre-existing "
    "classification. These structured starts replace a common empty supply.",
    "Shape identities are fixed; region hues and decoy block hues vary without overlap; scene "
    "variants compile other square, bar and triangle dimensions.",
)

MANIFEST: dict[str, Any] = {
    "task_id": TASK_NAME,
    "source_spec_id": SPEC_ID,
    "source_spec_name": SOURCE_NAME,
    "prompt": "per-seed shape->region assignment, regions named by hue (see build_prompt); representative: " + PROMPT,
    "prompt_generator": "randomizer metadata['prompt'] via build_prompt(sample_shape_to_region, sample_colors)",
    "entrypoint": TASK_NAME,
    "scene_xml": SCENE_XML_NAME,
    "evaluator_name": EVALUATOR_NAME,
    "min_distinct_instances": 20,
    "randomization_protocol": {
        "topology": "fixed",
        "seeds": list(range(20)),
        "marker_translation": "continuous XY, independently seeded",
        "size": "fixed per compiled scene; scene_xml(seed) compiles fractional-millimetre dimension variants",
        "reference": "per-instance, table-supported",
        "clearance_m": 0.01,
        "fixed_axes": list(_FIXED_AXES),
    },
    "seed_params": {
        "layout": "footprint-aware scatter inside each occupied region; the occupied start is required by the task",
        "scene_vars": (
            "Six blocks begin inside translated classification regions with one to four misclassified "
            "(at most three per region). Misplaced count, pattern, target assignment, region hues, decoy "
            "hues and layout vary; the instance provides the correctly classified reference."
        ),
        "eval_seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    },
    "assets": ["i2rt_yam", "inline box/triangular_prism primitives"],
    "success_definition": (
        "All 6 blocks within 30 mm of full-footprint containment in their shape region (3 mm margin), "
        "none in a wrong region, released, resting within 4 mm of table height, non-overlapping."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of native progress at 30/15/5 mm. "
        "Each tier counts corrected mistakes times the fraction of initially correct blocks retained, "
        "normalized against that tier’s reset progress. Reset scores 0; full precision scores 0.9. "
        "Legacy strict containment remains explicitly selectable."
    ),
    "units": {"length": "m", "reward": "unitless [0,1]"},
    "horizon": {"max_chunks": MAX_CHUNKS, "seconds": HORIZON_SECONDS},
    "simplifications": list(_FIXED_AXES),
    "integration_notes": "GROUP_TASKS entry 'reasoning_pnp_b_correct_misclassified'; custom placement randomizer.",
}
