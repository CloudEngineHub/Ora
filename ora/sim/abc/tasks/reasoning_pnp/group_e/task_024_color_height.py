"""Combine Color and Height Patterns.

A seven-item text sequence combines a color cycle of length two or three (from
ten colors) with a one/two-cube height cycle of length two or three. One item,
at a sampled position, is missing. The robot infers that item from both cycles
and builds its supported stack inside a square answer patch whose position and
rotation vary. Eight loose cubes supply two of each of four active colors,
including every color in the selected cycle.
The missing item's height alternates with the seed and its color steps through
all ten colors; the cycles, the blank position, patch pose and pickup scatter
are drawn independently. Scoring matches the complete footprint to the visible
square in its own frame at the default 30/15/5 mm footprint-miss tiers and
requires visible spares to stay supported in the workspace. Explicit options
retain the same native prompt, geometry, reference certification and evaluator.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations, rests_on, rests_on_surface
from ora.sim.abc.tasks.reasoning_pnp.group_e.common import (
    COLORS,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    ScatterRandomizer,
    SceneDef,
    compiled_half,
    fully_inside_rect,
    fully_outside_rect,
    marker_poses,
    pose,
    region_marker,
    supported_in_workspace,
    to_frame,
    yaw_quat,
)
from ora.sim.abc.tasks.reasoning_pnp.protocol import Region

STEM = "color_height"
NAME = f"reasoning_pnp_e_{STEM}"

_CUBE_HALF = (0.0175, 0.0175, 0.0175)  # 35 mm cubes in the registry scene
_CUBE_FULL_H = 2 * _CUBE_HALF[2]
# Compiled scene variants: cube edge in whole millimetres. Every size keeps a turned
# cube plus the boundary band inside the 80 mm answer patch.
CUBE_EDGES_MM = tuple(range(30, 41))
_CUBE_MASS = 0.05

_CX, _CY = 0.60, 0.00
_PATCH_Y = _CY + 0.18
_PATCH_RADIUS = 0.04

_REGISTRY_PALETTE = ("red", "green", "blue", "amber")
_PALETTE = (*_REGISTRY_PALETTE, "purple", "cyan", "orange", "pink", "lime", "navy")
_N_ITEMS = 7
_COLOR_PERIODS = (2, 3)
# Height cycles that use both heights, by period.
HEIGHT_CYCLES: dict[int, tuple[tuple[int, ...], ...]] = {
    2: ((1, 2), (2, 1)),
    3: ((1, 1, 2), (1, 2, 1), (2, 1, 1), (1, 2, 2), (2, 1, 2), (2, 2, 1)),
}
# Four material pairs retain the registry colors until reset selects a cycle.
_CUBE_COLORS = tuple(color for color in _REGISTRY_PALETTE for _ in range(2))
CUBE_JOINTS = tuple(f"s30e_{STEM}_c{k}_joint" for k in range(len(_CUBE_COLORS)))
_CUBE_BODIES = tuple(f"s30e_{STEM}_c{k}" for k in range(len(_CUBE_COLORS)))
_SUPPLY_XY = tuple((x, y) for y in (-0.25, -0.10) for x in (0.485, 0.535, 0.585, 0.635))

_SUPPORT_GAP = 0.010
_SUPPORT_PEN = 0.006
_SUPPORT_XY_MARGIN = 0.006
_REFERENCE_SETTLE_SECONDS = 3.0
_MAX_DRIFT_M = 0.003


def _combo(seed: int):
    """Sample the seed's cycles, blank position, and patch pose.

    The missing item's height alternates with ``seed % 2`` and its color steps with
    ``seed // 2``; every other choice comes from an independent per-seed stream.
    """

    answer_height = (2, 1)[int(seed) % 2]
    answer_color = _PALETTE[(int(seed) // 2) % len(_PALETTE)]
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 574]))
    blank = int(rng.integers(_N_ITEMS))
    color_period = int(rng.choice(_COLOR_PERIODS))
    others = [c for c in _PALETTE if c != answer_color]
    others = [others[i] for i in rng.permutation(len(others))[: color_period - 1]]
    color_cycle = others[:]
    color_cycle.insert(blank % color_period, answer_color)
    height_period = int(rng.choice(tuple(HEIGHT_CYCLES)))
    fitting = [cyc for cyc in HEIGHT_CYCLES[height_period] if cyc[blank % height_period] == answer_height]
    height_cycle = fitting[int(rng.integers(len(fitting)))]
    patch = np.random.default_rng(np.random.SeedSequence([int(seed), 573])).uniform([0.52, 0.13], [0.58, 0.19])
    patch_yaw = float(rng.uniform(0.0, np.pi / 2))
    return tuple(color_cycle), tuple(height_cycle), blank, patch, patch_yaw


def visible_items(seed: int) -> list[tuple[str, int] | None]:
    """The seven items as the prompt lists them, ``None`` at the blank."""

    color_cycle, height_cycle, blank, _, _ = _combo(seed)
    return [
        None if i == blank else (color_cycle[i % len(color_cycle)], height_cycle[i % len(height_cycle)])
        for i in range(_N_ITEMS)
    ]


def _scene(cube_half: tuple[float, float, float] = _CUBE_HALF) -> SceneDef:
    boxes = tuple(
        Box(_CUBE_BODIES[k], CUBE_JOINTS[k], cube_half, _CUBE_COLORS[k], _CUBE_MASS, _SUPPLY_XY[k])
        for k in range(len(CUBE_JOINTS))
    )
    markers = region_marker("answer", (_CX, _PATCH_Y), (_PATCH_RADIUS, _PATCH_RADIUS), "slate")
    return SceneDef(STEM, f"yam_reasoning_pnp_e_{STEM}", boxes, markers)


SCENE: SceneDef = _scene()


def color_height_scene(seed: int) -> SceneDef:
    """The scene variant for scene seed ``seed``: all eight cubes share one sampled edge."""

    half = CUBE_EDGES_MM[int(seed) % len(CUBE_EDGES_MM)] / 2000.0
    return _scene((half, half, half))


def _active_cube_colors(color_cycle: tuple[str, ...]) -> tuple[str, ...]:
    """Supply every cycle color using four pairs, retaining available registry colors."""
    palette = list(_REGISTRY_PALETTE)
    for color in color_cycle:
        if color not in palette:
            replace = next(k for k, current in enumerate(palette) if current not in color_cycle)
            palette[replace] = color
    return tuple(color for color in palette for _ in range(2))


def _answer_cube_indices(answer_color: str, height: int, cube_colors: tuple[str, ...] | list[str]) -> list[int]:
    return [k for k in range(len(CUBE_JOINTS)) if cube_colors[k] == answer_color][:height]


def instance(
    seed: int, cube_half: tuple[float, float, float] = _CUBE_HALF, *, options: dict[str, Any] | None = None
) -> Instance:
    """Build the episode for ``seed`` on a scene whose cubes have half-extents ``cube_half``."""

    cube_half = tuple(float(v) for v in cube_half)
    color_cycle, height_cycle, blank, patch, patch_yaw = _combo(seed)
    if options is not None:
        allowed = {"color_cycle", "height_cycle", "blank_index", "patch_center", "patch_yaw"}
        if set(options) - allowed:
            raise ValueError(f"unknown color-height options: {sorted(set(options) - allowed)}")
        color_cycle = tuple(options.get("color_cycle", color_cycle))
        height_cycle = tuple(options.get("height_cycle", height_cycle))
        blank = options.get("blank_index", blank)
        patch = np.asarray(options.get("patch_center", patch), dtype=float)
        patch_yaw = float(options.get("patch_yaw", patch_yaw))
        if (
            len(color_cycle) not in _COLOR_PERIODS
            or len(set(color_cycle)) != len(color_cycle)
            or not set(color_cycle) <= set(_PALETTE)
        ):
            raise ValueError(f"color_cycle must contain two or three distinct colors from {_PALETTE}")
        if height_cycle not in HEIGHT_CYCLES.get(len(height_cycle), ()):
            raise ValueError("height_cycle must be a length-two or length-three cycle containing both 1 and 2")
        if not isinstance(blank, int) or isinstance(blank, bool) or not 0 <= blank < _N_ITEMS:
            raise ValueError("blank_index must be an integer from 0 through 6")
        if (
            patch.shape != (2,)
            or not np.all(np.isfinite(patch))
            or np.any(patch < [0.52, 0.13])
            or np.any(patch > [0.58, 0.19])
        ):
            raise ValueError("patch_center must have X in [0.52, 0.58] and Y in [0.13, 0.19] metres")
        if not np.isfinite(patch_yaw) or not 0 <= patch_yaw <= np.pi / 2:
            raise ValueError("patch_yaw must be in [0, pi/2] radians")
    answer_color = color_cycle[blank % len(color_cycle)]
    answer_height = height_cycle[blank % len(height_cycle)]
    cube_colors = _active_cube_colors(color_cycle)

    ref: dict[str, dict[str, list[float]]] = {}
    for level, k in enumerate(_answer_cube_indices(answer_color, answer_height, cube_colors)):
        z = TABLE_TOP_Z + 2 * cube_half[2] * (level + 0.5)
        ref[CUBE_JOINTS[k]] = pose(patch[0], patch[1], z)

    for k, joint in enumerate(CUBE_JOINTS):
        if joint not in ref:
            ref[joint] = pose(*_SUPPLY_XY[k], TABLE_TOP_Z + cube_half[2])

    seq_txt = ", ".join(
        "?" if i == blank else f"{color_cycle[i % len(color_cycle)]} x{height_cycle[i % len(height_cycle)]}"
        for i in range(_N_ITEMS)
    )
    prompt = (
        "A sequence of seven items repeats a colour cycle and, independently, a height cycle. "
        f"The items are: {seq_txt}. Item {blank + 1} is missing. Infer its colour and height from the two "
        "cycles, then build a stack of that colour and that many cubes in the marked answer patch using the "
        "supply cubes. Stack only in the patch, release, and keep it stable."
    )
    goal = {
        "kind": "color_height",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "color_cycle": list(color_cycle),
        "height_cycle": list(height_cycle),
        "blank_index": blank,
        "patch_center": [float(patch[0]), float(patch[1])],
        "patch_yaw": patch_yaw,
        "patch_radius_m": _PATCH_RADIUS,
        "place_tol_m": 0.0,
        "patch_half": [_PATCH_RADIUS, _PATCH_RADIUS],
        "marker_bodies": marker_poses({"answer": patch}),
        "answer_color": answer_color,
        "answer_height": answer_height,
        "cube_colors": list(cube_colors),
        "cube_half": list(cube_half),
        "table_top_z": TABLE_TOP_Z,
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("place_tol_m",)

    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return CUBE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._patch = np.asarray(goal["patch_center"], dtype=np.float64)
        self._patch_half = np.asarray(goal["patch_half"], dtype=np.float64)
        self._place_tol = float(goal["place_tol_m"])
        self._patch_yaw = float(goal["patch_yaw"])
        self._answer_color = str(goal["answer_color"])
        self._height = int(goal["answer_height"])
        self._colors = list(goal["cube_colors"])
        self._half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._table_z = float(goal["table_top_z"])

    def _stack_supported(self, pos: np.ndarray, yaws: np.ndarray, order: list[int]) -> bool:
        if not bool(
            rests_on_surface(
                pos[order[0]], self._half, self._table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN
            )
        ):
            return False
        for level in range(1, len(order)):
            up, lo = order[level], order[level - 1]
            if not bool(
                rests_on(
                    pos[up],
                    self._half,
                    pos[lo],
                    self._half,
                    yaws[lo],
                    z_gap_max_m=_SUPPORT_GAP,
                    z_pen_max_m=_SUPPORT_PEN,
                    xy_margin_m=_SUPPORT_XY_MARGIN,
                )
            ):
                return False
        return True

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_in_patch = np.zeros(batch, np.int64)
        for b in range(batch):
            pos = positions[b]
            # Score footprints in the patch's own frame.
            local = to_frame(pos[:, :2], self._patch, self._patch_yaw)
            rel_yaw = yaws[b] - self._patch_yaw
            extent = float(self._half[0]) * (np.abs(np.cos(rel_yaw)) + np.abs(np.sin(rel_yaw)))
            inside = fully_inside_rect(local, extent, np.zeros(2), self._patch_half)
            if self._placement_is_tier:
                # Distance to the set of centers whose full footprint fits the rotated patch.
                excess = np.maximum(np.abs(local) + extent[:, None] - self._patch_half, 0.0)
                inside = np.linalg.norm(excess, axis=1) <= self._place_tol
            eligible = self._placement_nonpenetrating(pos, yaws[b], self._half, quats=quats[b])
            outside = fully_outside_rect(local, extent, np.zeros(2), self._patch_half)
            idxs = np.flatnonzero(inside).tolist()
            on_table = supported_in_workspace(pos, float(self._half[2]), self._table_z, yaws[b])
            spare_ok = bool(np.all(on_table[~inside]))
            boundary_ok = bool(np.all(inside | outside) and np.all(eligible))
            n_in = len(idxs)
            n_in_patch[b] = n_in
            count_ok = n_in == self._height
            colors_ok = n_in >= 1 and all(self._colors[k] == self._answer_color for k in idxs)
            order = sorted(idxs, key=lambda k: float(pos[k, 2]))
            supported = self._stack_supported(pos, yaws[b], order) if n_in >= 1 else False
            goal_now[b] = bool(count_ok and colors_ok and supported and spare_ok and boundary_ok and released[b])
            released_order = [k for k in order if not grasped[b, k]]
            credited = 0
            for level, member in enumerate(released_order):
                if (
                    not eligible[member]
                    or self._colors[member] != self._answer_color
                    or not self._stack_supported(pos, yaws[b], released_order[: level + 1])
                ):
                    break
                credited += 1
            invalid_spares = sum(
                not bool(outside[k] and eligible[k] and on_table[k])
                for k in range(len(pos))
                if not inside[k] and not grasped[b, k]
            )
            excess = max(len(released_order) - self._height, 0)
            shaping[b] = max(min(credited, self._height) - excess - invalid_spares, 0) / self._height
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"num_in_patch": n_in_patch}


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)
    SAMPLED_ATTRIBUTES = (
        "color_cycle",
        "height_cycle",
        "blank_index",
        "patch_center",
        "patch_yaw",
        "answer_color",
        "answer_height",
    )
    LOOSE_JOINTS = CUBE_JOINTS

    def __init__(self, *, options: dict[str, Any] | None = None, pickup: dict[str, list[float]] | None = None):
        super().__init__()
        self.options = deepcopy(options)
        self.pickup = deepcopy(pickup)

    def clone(self):
        return type(self)(options=self.options, pickup=self.pickup)

    def randomize(self, model, data, seed=None, request=None):
        if self.pickup is None:
            return super().randomize(model, data, seed=seed, request=request)
        from ora.sim.abc.tasks.reasoning_pnp.protocol import (
            _collision_geoms,
            _footprints_collide,
            _geom_footprint,
            object_footprints,
            polygons_overlap,
        )

        # Validate exact user placements against the same native scatter geometry.
        seed = int(seed) if seed is not None else 0
        inst = self.make_instance(model, seed)
        if set(self.pickup) != set(CUBE_JOINTS):
            raise ValueError("pickup must specify [x, y, yaw] for every cube joint")
        original = data.qpos.copy()
        original_body_pos = model.body_pos.copy()
        original_body_quat = model.body_quat.copy()
        original_mat_rgba = model.mat_rgba.copy()
        try:
            self.apply_scene(model, data, inst)
            states = {}
            for joint in CUBE_JOINTS:
                value = np.asarray(self.pickup[joint], dtype=float)
                if value.shape != (3,) or not np.all(np.isfinite(value)) or not -np.pi <= value[2] <= np.pi:
                    raise ValueError(f"{joint}: expected finite [x, y, yaw], yaw in [-pi, pi]")
                a = int(model.joint(joint).qposadr[0])
                pos = [*value[:2], TABLE_TOP_Z + inst.goal["cube_half"][2]]
                quat = yaw_quat(value[2])
                data.qpos[a : a + 7] = [*pos, *quat]
                states[joint] = {"pos": pos, "quat": quat}
            mujoco.mj_forward(model, data)
            footprints = object_footprints(model, data, CUBE_JOINTS)
            roots = {model.body_rootid[model.jnt_bodyid[model.joint(j).id]] for j in CUBE_JOINTS}
            obstacles = [
                _geom_footprint(model, data, int(g))
                for g in _collision_geoms(model)
                if model.body_rootid[model.geom_bodyid[g]] not in roots
            ]
            xmin, xmax, ymin, ymax = self.supply_bounds(inst)
            placed = []
            for joint, fps in footprints.items():
                for fp in fps:
                    if not np.all((fp.vertices >= [xmin, ymin]) & (fp.vertices <= [xmax, ymax])):
                        raise ValueError(f"{joint}: full footprint must stay inside supply bounds")
                    if any(
                        polygons_overlap(fp.vertices, r.vertices(), clearance_m=self.scatter_clearance_m)
                        for r in self.regions(inst)
                    ):
                        raise ValueError(f"{joint}: pickup footprint overlaps the answer patch or its 5 mm clearance")
                    if any(_footprints_collide(fp, other, self.scatter_clearance_m) for other in (*obstacles, *placed)):
                        raise ValueError(
                            f"{joint}: pickup footprint collides with another object/fixture or its 5 mm clearance"
                        )
                    placed.append(fp)
            xy = np.asarray([states[j]["pos"][:2] for j in CUBE_JOINTS])
            if np.any(np.ptp(xy, axis=0) < self.scatter_min_span):
                raise ValueError("pickup centers must span at least 0.10 m on both X and Y")
            self.finalize_instance(inst, states)
            self._ensure_certified(model, inst)
            metadata = inst.to_metadata()
            metadata["explicit_pickup"] = deepcopy(self.pickup)
            result = self.finalize_state(model, RandomizationState(seed=seed, object_states=states, metadata=metadata))
        except Exception:
            data.qpos[:] = original
            model.body_pos[:] = original_body_pos
            model.body_quat[:] = original_body_quat
            model.mat_rgba[:] = original_mat_rgba
            mujoco.mj_forward(model, data)
            raise
        data.qvel[:] = 0
        return result

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's cube size."""

        from ora.sim.abc.tasks.reasoning_pnp.group_e.scene_builder import build_scene_xml

        return build_scene_xml(color_height_scene(seed))

    def make_instance(self, model, seed):
        """Read the compiled cube size back from the model, never from the seed."""

        halves = {compiled_half(model, f"{body}_col") for body in _CUBE_BODIES}
        if len(halves) != 1:
            raise ValueError(f"color_height cubes must share one size, got {sorted(halves)}")
        return instance(seed, next(iter(halves)), options=self.options)

    def regions(self, inst):
        g = inst.goal
        return (Region(tuple(g["patch_center"]), tuple(g["patch_half"]), g["patch_yaw"]),)

    def apply_scene(self, model, data, inst):
        super().apply_scene(model, data, inst)
        model.body_quat[model.body("s30e_marker_answer").id] = yaw_quat(inst.goal["patch_yaw"])
        for body, color in zip(_CUBE_BODIES, inst.goal["cube_colors"], strict=True):
            material = model.geom_matid[model.geom(f"{body}_vis").id]
            model.mat_rgba[material] = COLORS[color]


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "024",
    "source_spec_name": "Combine Color and Height Patterns",
    "max_chunks": 12,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "fixed_axes": (
        "Eight cubes provide two of each of four active colors from a ten-color pool, including every "
        "cycle color so either answer height is buildable. Color and height cycles (length 2 or 3), "
        "the missing item's position, and the square "
        "answer patch's position and rotation vary."
    ),
    "success_definition": (
        "The answer patch holds exactly the inferred count (1 or 2) of cubes, all the inferred colour, "
        "forming a genuine supported stack (lower on table, upper resting on it), with no extra cube in "
        "the patch, released. Default coarse completion permits up to 30 mm footprint miss from the "
        "rotated valid region; 15 and 5 mm tiers reward precision."
    ),
    "reward_definition": (
        "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Released correct-color supported prefixes earn credit while another cube is held. A held support "
        "invalidates its dependent cubes; excess cubes and invalid released spares reduce progress. "
        "Final success requires all cubes released; no additive reset bonuses. "
        "Default reasoning_pnp_placement_v2 combines native progress at 30/15/5 mm from the valid "
        "rotated footprint region with weights 0.3 each (maximum 0.9); coarse completion is success. "
        "Legacy uses exact footprint containment."
    ),
    "simplifications": (
        "Eight cubes provide two of each of four active colors from a ten-color pool. "
        "Two- or three-color cycles, one/two-cube "
        "height cycles of length two or three, the missing item's position, and a continuous square-patch "
        "pose vary independently. Placement tiers measure complete-footprint miss in the patch frame; spares remain "
        "supported in the workspace."
    ),
    "seed_params": (
        "Answer height (seed % 2), answer color (seed // 2 % 10), independent cycles and blank position, "
        "continuous patch position and rotation, and full-area scatter."
    ),
}
