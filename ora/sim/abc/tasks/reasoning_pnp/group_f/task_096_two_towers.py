"""Build Two Towers from Split Supplies.

Six cubes, each a fixed distinct colour, must be stacked into TWO separate
three-layer towers — one on the left pad, one on the right — so that each tower's
bottom-to-top colour sequence matches the per-seed target. The six cubes are
scattered across the workspace.

Seed diversity: ``instance(seed)`` samples a permutation of the six fixed colours
into the two ordered three-colour sequences (6! = 720 orderings) and the position
and rotation of each pad independently. Cube colour is fixed body identity; only
which slot each colour must occupy varies, so topology (six free cubes) is
constant and the scene stays GPU-batchable.

Scene variants: ``Randomizer.scene_xml(seed)`` compiles the six cubes with mixed
edge lengths (two each of three sizes from ten 34–42 mm candidates, shuffled over the colours). The
randomizer reads the compiled cube sizes back from the model, so reference heights
and scoring always use the rendered geometry.

Scoring is pure qpos + geometry. Each base cube earns full placement credit when
its projected footprint fits inside its rotated pad, decreasing linearly to zero
at 30 mm maximum perpendicular overhang. Supported upper cubes inherit the base
placement quality. Each pad must hold exactly three cubes forming a contiguous,
actually-supported stack (bottom on
the table, each higher cube resting on the one below), and the stack's
bottom-to-top colours must equal the pad's target sequence. Both towers correct
and released satisfy success; held or floating cubes never score.
"""

from __future__ import annotations

import random
from collections import Counter
from copy import copy, deepcopy
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp import protocol
from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations, rests_on, rests_on_surface
from ora.sim.abc.tasks.reasoning_pnp.group_f.common import (
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    Region,
    SceneDef,
    TaskRandomizer,
    pose,
    region_marker,
)
from ora.sim.abc.tasks.reasoning_pnp.group_f.scene_builder import build_scene_xml
from ora.sim.abc.tasks.reasoning_pnp.placement_reward import footprint_credit, footprint_overhang

STEM = "two_towers"
NAME = f"reasoning_pnp_f_{STEM}"

_CUBE_HALF = (0.019, 0.019, 0.019)  # 38 mm cubes in the registry scene
_CUBE_MASS = 0.05
# Three adjacent candidates supply two cubes each; the first seed preserves
# the original 34/38/42 mm mixture. Colour remains fixed body identity.
_VARIANT_EDGES_MM = (34, 38, 42, 35, 36, 37, 38.4, 39, 40, 41)

# Six fixed, distinct cube colours (body identity), aligned to CUBE_JOINTS.
_CUBE_COLORS = ("red", "green", "blue", "amber", "purple", "slate")
CUBE_JOINTS = tuple(f"s30f_{STEM}_c{k}_joint" for k in range(6))
_CUBE_BODIES = tuple(f"s30f_{STEM}_c{k}" for k in range(6))
_COLOR_TO_JOINT = {c: CUBE_JOINTS[k] for k, c in enumerate(_CUBE_COLORS)}

# Registry pad poses; reset reposes and rotates both pads independently.
_LEFT_PAD = (0.55, 0.18)
_RIGHT_PAD = (0.55, -0.18)
# Pad sampling ranges. Elevated tower tops stay at x <= 0.55, inside the
# measured raised-grasp envelope; lateral ranges keep the pads apart.
_PAD_X = (0.50, 0.55)
_PAD_ABS_Y = (0.10, 0.22)
_PAD_HALF = (0.032, 0.032)
# Nominal template poses; reset scatters the full pool outside the sampled pads.
_SUPPLY_XY = (
    (0.48, -0.16),
    (0.60, -0.16),
    (0.72, -0.16),
    (0.48, -0.30),
    (0.60, -0.30),
    (0.72, -0.30),
)

_XY_TOL = 0.012  # radial centre tolerance for pad assignment
_SUPPORT_GAP = 0.010
_SUPPORT_PEN = 0.006
_SUPPORT_XY_MARGIN = 0.006
_REFERENCE_SETTLE_SECONDS = 2.0
_MAX_DRIFT_M = 0.003


def configuration_schema() -> dict[str, Any]:
    """Return JSON-safe exact controls, units, and native feasibility constraints."""
    return {
        "required_fields": ["target_left", "target_right", "left_pad", "right_pad", "cube_edges_mm", "supply"],
        "target_sequences": {"colors": list(_CUBE_COLORS), "length_per_tower": 3, "use_each_color_once": True},
        "cube_edges_mm": {
            "keys": list(_CUBE_COLORS),
            "candidates": list(_VARIANT_EDGES_MM),
            "distinct_sizes": 3,
            "cubes_per_size": 2,
            "uniform_registry_baseline_mm": 38,
        },
        "pad_pose": {
            "fields": ["x_m", "y_m", "yaw_rad"],
            "x_m": list(_PAD_X),
            "left_y_m": list(_PAD_ABS_Y),
            "right_y_m": [-_PAD_ABS_Y[1], -_PAD_ABS_Y[0]],
            "yaw_rad": [0.0, float(np.pi / 2)],
        },
        "supply": {
            "keys": list(_CUBE_COLORS),
            "pose_fields": ["x_m", "y_m", "yaw_rad"],
            "footprint_bounds_m": {
                "x": list(Randomizer.SUPPLY_BOUNDS[:2]),
                "y": list(Randomizer.SUPPLY_BOUNDS[2:]),
            },
            "yaw_rad": [-float(np.pi), float(np.pi)],
            "clearance_m": Randomizer.scatter_clearance_m,
            "min_center_span_xy_m": list(Randomizer.scatter_min_span),
        },
    }


def _number(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def validate_configuration(configuration: dict[str, Any]) -> dict[str, Any]:
    """Validate and copy complete exact choices without sampling or repairing them."""
    required = set(configuration_schema()["required_fields"])
    if not isinstance(configuration, dict) or set(configuration) != required:
        raise ValueError(f"configuration must contain exactly {sorted(required)}")
    result = {}
    targets = []
    for side in ("left", "right"):
        values = configuration[f"target_{side}"]
        if not isinstance(values, (list, tuple)) or len(values) != 3 or any(c not in _CUBE_COLORS for c in values):
            raise ValueError(f"target_{side} must contain three native color identities")
        result[f"target_{side}"] = list(values)
        targets.extend(values)
    if Counter(targets) != Counter(_CUBE_COLORS):
        raise ValueError("the two target sequences must use each of the six colors exactly once")
    sizes = configuration["cube_edges_mm"]
    if not isinstance(sizes, dict) or set(sizes) != set(_CUBE_COLORS):
        raise ValueError("cube_edges_mm must specify all six color identities")
    sizes = {color: _number(sizes[color], f"cube_edges_mm.{color}") for color in _CUBE_COLORS}
    if any(value not in _VARIANT_EDGES_MM for value in sizes.values()):
        raise ValueError(f"cube edges must come from {_VARIANT_EDGES_MM} mm")
    counts = Counter(sizes.values())
    if counts != Counter({38.0: 6}) and (len(counts) != 3 or set(counts.values()) != {2}):
        raise ValueError("sizes must be two cubes each of three sizes, or the uniform 38 mm registry baseline")
    result["cube_edges_mm"] = sizes
    poses = {side + "_pad": configuration[side + "_pad"] for side in ("left", "right")}
    supply = configuration["supply"]
    if not isinstance(supply, dict) or set(supply) != set(_CUBE_COLORS):
        raise ValueError("supply must specify all six color identities")
    poses.update({f"supply.{color}": supply[color] for color in _CUBE_COLORS})
    result["supply"] = {}
    xmin, xmax, ymin, ymax = Randomizer.SUPPLY_BOUNDS
    for name, values in poses.items():
        if not isinstance(values, dict) or set(values) != {"x_m", "y_m", "yaw_rad"}:
            raise ValueError(f"{name} must contain exactly x_m, y_m, yaw_rad")
        values = {key: _number(values[key], f"{name}.{key}") for key in ("x_m", "y_m", "yaw_rad")}
        x, y, yaw = (values[key] for key in ("x_m", "y_m", "yaw_rad"))
        if name.startswith("supply."):
            if not (xmin <= x <= xmax and ymin <= y <= ymax and -np.pi <= yaw <= np.pi):
                raise ValueError(f"{name} center or yaw is outside native supply bounds")
            result["supply"][name.removeprefix("supply.")] = values
        else:
            signed_y = y if name == "left_pad" else -y
            if not (_PAD_X[0] <= x <= _PAD_X[1] and _PAD_ABS_Y[0] <= signed_y <= _PAD_ABS_Y[1]):
                raise ValueError(f"{name} center is outside its native construction bounds")
            if not 0 <= yaw <= np.pi / 2:
                raise ValueError(f"{name} yaw must lie in [0, pi/2]")
            result[name] = values
    return result


def _configuration_halves(configuration: dict[str, Any]) -> tuple[tuple[float, float, float], ...]:
    return tuple((configuration["cube_edges_mm"][color] / 2000,) * 3 for color in _CUBE_COLORS)


def _variant_halves(seed: int) -> tuple[tuple[float, float, float], ...]:
    edges = [_VARIANT_EDGES_MM[(int(seed) + k // 2) % len(_VARIANT_EDGES_MM)] for k in range(6)]
    random.Random(96_700 + int(seed)).shuffle(edges)
    return tuple((e / 2000.0, e / 2000.0, e / 2000.0) for e in edges)


def _scene(seed: int | None = None, *, configuration: dict[str, Any] | None = None) -> SceneDef:
    """Return the registry scene, or the mixed-size variant for ``seed``."""

    halves = (_CUBE_HALF,) * 6 if seed is None else _variant_halves(seed)
    if configuration is not None:
        halves = _configuration_halves(validate_configuration(configuration))
    boxes = tuple(
        Box(_CUBE_BODIES[k], CUBE_JOINTS[k], halves[k], _CUBE_COLORS[k], _CUBE_MASS, _SUPPLY_XY[k]) for k in range(6)
    )
    markers = region_marker("pad_left", _LEFT_PAD, _PAD_HALF, "white")
    markers += region_marker("pad_right", _RIGHT_PAD, _PAD_HALF, "white")
    return SceneDef(STEM, f"yam_reasoning_pnp_f_{STEM}", boxes, markers)


SCENE: SceneDef = _scene()


def _sample(seed: int) -> dict[str, Any]:
    """Sample the two colour sequences and the two pad poses for this seed."""

    rng = random.Random(20_000 + int(seed))
    perm = list(_CUBE_COLORS)
    rng.shuffle(perm)
    pad_rng = random.Random(96_000 + int(seed))
    pads = {}
    for side, sign in (("left", 1.0), ("right", -1.0)):
        x = pad_rng.uniform(*_PAD_X)
        y = sign * pad_rng.uniform(*_PAD_ABS_Y)
        yaw = pad_rng.uniform(0.0, np.pi / 2)
        pads[side] = ([x, y], yaw)
    return {
        "target_left": perm[0:3],
        "target_right": perm[3:6],
        "left_pad": pads["left"][0],
        "right_pad": pads["right"][0],
        "left_pad_yaw": pads["left"][1],
        "right_pad_yaw": pads["right"][1],
    }


def instance(
    seed: int,
    cube_halves: tuple[tuple[float, float, float], ...] | None = None,
    *,
    configuration: dict[str, Any] | None = None,
) -> Instance:
    """Build the episode for ``seed`` with the compiled cube half-extents.

    Args:
        seed: Episode seed.
        cube_halves: Half-extents of the six cubes in ``CUBE_JOINTS`` order, as
            compiled. Defaults to the registry scene's uniform 38 mm cubes.
        configuration: Complete exact controls from ``configuration_schema``.

    Returns:
        The seeded instance.
    """

    halves = [list(h) for h in (cube_halves if cube_halves is not None else (_CUBE_HALF,) * 6)]
    if configuration is None:
        s = _sample(seed)
    else:
        config = validate_configuration(configuration)
        selected_halves = _configuration_halves(config)
        if cube_halves is not None and not np.allclose(cube_halves, selected_halves, rtol=0, atol=1e-12):
            raise ValueError(
                "selected cube sizes differ from the compiled scene; compile the exact configuration first"
            )
        halves = [list(h) for h in selected_halves]
        s = {f"target_{side}": config[f"target_{side}"] for side in ("left", "right")}
        for side in ("left", "right"):
            pad = config[f"{side}_pad"]
            s[f"{side}_pad"] = [pad["x_m"], pad["y_m"]]
            s[f"{side}_pad_yaw"] = pad["yaw_rad"]
    ref: dict[str, dict[str, list[float]]] = {}
    for side in ("left", "right"):
        pad, yaw = s[f"{side}_pad"], s[f"{side}_pad_yaw"]
        z_bottom = TABLE_TOP_Z
        for color in s[f"target_{side}"]:
            joint = _COLOR_TO_JOINT[color]
            hz = halves[CUBE_JOINTS.index(joint)][2]
            ref[joint] = pose(pad[0], pad[1], z_bottom + hz, yaw=yaw)
            z_bottom += 2 * hz

    left_txt = ", ".join(s["target_left"])
    right_txt = ", ".join(s["target_right"])
    prompt = (
        "Build two separate three-cube towers from the six coloured cubes. On the left white pad stack "
        f"bottom-to-top: {left_txt}. On the right white pad stack bottom-to-top: {right_txt}. "
        "Release and keep both towers standing."
    )
    goal = {
        "kind": "two_towers",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "left_pad": s["left_pad"],
        "right_pad": s["right_pad"],
        "left_pad_yaw": s["left_pad_yaw"],
        "right_pad_yaw": s["right_pad_yaw"],
        "pad_half": list(_PAD_HALF),
        "marker_bodies": {
            f"s30f_marker_pad_{side}": [*s[f"{side}_pad"], TABLE_TOP_Z + 0.001] for side in ("left", "right")
        },
        "target_left": list(s["target_left"]),
        "target_right": list(s["target_right"]),
        "cube_colors": list(_CUBE_COLORS),
        "cube_halves": halves,
        "xy_tol_m": _XY_TOL,
        "table_top_z": TABLE_TOP_Z,
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


def compiled_cube_halves(model) -> tuple[tuple[float, float, float], ...]:
    """Read the six cubes' collision half-extents from a compiled model."""

    return tuple(tuple(float(v) for v in model.geom_size[model.geom(f"{body}_col").id]) for body in _CUBE_BODIES)


def configuration_from_state(model: mujoco.MjModel, state: RandomizationState) -> dict[str, Any]:
    """Return exact JSON-replayable controls for a native sampled or explicit reset."""
    if "configuration" in state.metadata:
        result = validate_configuration(state.metadata["configuration"])
    else:
        goal = state.metadata["goal"]
        result = {f"target_{side}": list(goal[f"target_{side}"]) for side in ("left", "right")}
        for side in ("left", "right"):
            result[f"{side}_pad"] = dict(
                zip(("x_m", "y_m", "yaw_rad"), [*goal[f"{side}_pad"], goal[f"{side}_pad_yaw"]], strict=True)
            )
        result["cube_edges_mm"] = {
            color: round(half[0] * 2000, 9)
            for color, half in zip(_CUBE_COLORS, compiled_cube_halves(model), strict=True)
        }
        result["supply"] = {}
        for color, joint in zip(_CUBE_COLORS, CUBE_JOINTS, strict=True):
            value = state.object_states[joint]
            w, x, y, z = value["quat"]
            if abs(x) > 1e-12 or abs(y) > 1e-12:
                raise ValueError("native supply configuration requires planar reset quaternions")
            result["supply"][color] = {
                "x_m": value["pos"][0],
                "y_m": value["pos"][1],
                "yaw_rad": float(2 * np.arctan2(z, w)),
            }
        result = validate_configuration(result)
    if not np.allclose(compiled_cube_halves(model), _configuration_halves(result), rtol=0, atol=1e-12):
        raise ValueError("recorded configuration sizes differ from the compiled scene")
    return result


class Evaluator(ReasoningStateEvaluator):
    footprint_placement_reward = True
    placement_tolerance_keys = ("xy_tol_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return CUBE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._pads = np.asarray([goal["left_pad"], goal["right_pad"]], dtype=np.float64)
        self._pad_yaws = np.asarray([goal["left_pad_yaw"], goal["right_pad_yaw"]], dtype=np.float64)
        self._pad_halves = np.asarray(
            [self.model.geom(f"s30f_mk_pad_{side}").size[:2] for side in ("left", "right")], dtype=np.float64
        )
        if not np.allclose(self._pad_halves, goal["pad_half"], rtol=0.0, atol=1e-9):
            raise ValueError("two_towers goal pad size differs from the compiled pads")
        self._targets = [list(goal["target_left"]), list(goal["target_right"])]
        self._colors = list(goal["cube_colors"])
        self._halves = np.asarray(goal["cube_halves"], dtype=np.float64)
        compiled = np.asarray(compiled_cube_halves(self.model), dtype=np.float64)
        if not np.allclose(self._halves, compiled, rtol=0.0, atol=1e-9):
            raise ValueError(f"two_towers goal cube sizes {self._halves.tolist()} differ from the compiled scene")
        self._xy_tol = float(goal["xy_tol_m"])
        self._table_z = float(goal["table_top_z"])

    def _pad_of(self, xy: np.ndarray) -> int | None:
        """Index of the pad whose centre is within the radial tolerance, else ``None``."""

        for p in range(2):
            if np.linalg.norm(xy - self._pads[p]) <= self._xy_tol:
                return p
        return None

    def _tower_supported(self, pos: np.ndarray, yaws: np.ndarray, order: list[int]) -> bool:
        if not bool(
            rests_on_surface(
                pos[order[0]], self._halves[order[0]], self._table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN
            )
        ):
            return False
        for level in range(1, len(order)):
            up, lo = order[level], order[level - 1]
            if not bool(
                rests_on(
                    pos[up],
                    self._halves[up],
                    pos[lo],
                    self._halves[lo],
                    yaws[lo],
                    z_gap_max_m=_SUPPORT_GAP,
                    z_pen_max_m=_SUPPORT_PEN,
                    xy_margin_m=_SUPPORT_XY_MARGIN,
                )
            ):
                return False
        return True

    def _score_footprints(self, positions, quats, yaws, grasped):
        batch = len(positions)
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        towers_correct = np.zeros(batch, np.int64)
        base_overhang = np.zeros((batch, 2))
        placement_quality = np.zeros((batch, positions.shape[1]))
        target_orders = [[self._colors.index(color) for color in target] for target in self._targets]
        for b in range(batch):
            planar_yaws = cube_planar_orientations(quats[b])[0]
            eligible = (
                self._placement_nonpenetrating(positions[b], planar_yaws, self._halves, quats=quats[b]) & ~grasped[b]
            )
            for pad, order in enumerate(target_orders):
                base = order[0]
                overhang = float(
                    footprint_overhang(
                        positions[b, base],
                        quats[b, base],
                        self._halves[base],
                        self._pads[pad],
                        self._pad_halves[pad],
                        self._pad_yaws[pad],
                    )
                )
                base_overhang[b, pad] = overhang
                quality = float(footprint_credit(overhang))
                credited = 0
                for level, member in enumerate(order):
                    if not eligible[member] or not self._tower_supported(positions[b], planar_yaws, order[: level + 1]):
                        break
                    placement_quality[b, member] = quality
                    credited += 1
                if credited == len(order) and overhang <= 1e-9:
                    towers_correct[b] += 1
            shaping[b] = placement_quality[b].sum() / sum(len(order) for order in target_orders)
            goal_now[b] = bool(towers_correct[b] == 2 and not grasped[b].any())
        return (
            goal_now,
            shaping,
            {
                "towers_correct": towers_correct,
                "base_overhang_m": base_overhang,
                "placement_quality": placement_quality,
            },
        )

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        if self._uses_footprint_reward:
            return self._score_footprints(positions, quats, yaws, grasped)
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_correct = np.zeros(batch, np.int64)
        for b in range(batch):
            eligible = self._placement_nonpenetrating(positions[b], yaws[b], self._halves, quats=quats[b])
            eligible &= ~grasped[b]
            pad_cubes: list[list[int]] = [[], []]
            unassigned = 0
            for k in range(positions.shape[1]):
                p = self._pad_of(positions[b, k, :2])
                if p is None or grasped[b, k]:
                    unassigned += 1
                else:
                    pad_cubes[p].append(k)
            correct = 0
            credited = 0
            for p in range(2):
                target = self._targets[p]
                cubes = pad_cubes[p]
                order = sorted(cubes, key=lambda k: float(positions[b, k, 2]))
                for level, member in enumerate(order[: len(target)]):
                    if (
                        not eligible[member]
                        or self._colors[member] != target[level]
                        or not self._tower_supported(positions[b], yaws[b], order[: level + 1])
                    ):
                        break
                    credited += 1
                credited -= max(len(cubes) - len(target), 0)
                if len(cubes) != len(target):
                    continue
                order = sorted(cubes, key=lambda k: float(positions[b, k, 2]))
                tower_ok = bool(eligible[order].all()) and self._tower_supported(positions[b], yaws[b], order)
                colors_ok = all(self._colors[k] == target[level] for level, k in enumerate(order))
                if tower_ok and colors_ok:
                    correct += 1
            n_correct[b] = correct
            all_ok = unassigned == 0 and correct == 2
            goal_now[b] = bool(all_ok and released[b])
            shaping[b] = max(credited, 0) / sum(len(target) for target in self._targets)
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"towers_correct": n_correct}


class Randomizer(TaskRandomizer):
    SAMPLED_GOAL_KEYS = (
        "left_pad",
        "right_pad",
        "left_pad_yaw",
        "right_pad_yaw",
        "target_left",
        "target_right",
        "cube_colors",
        "cube_halves",
        "xy_tol_m",
    )
    STEM = STEM
    GENERATOR = staticmethod(instance)
    LOOSE_JOINTS = CUBE_JOINTS

    @staticmethod
    def scene_xml(seed: int, *, configuration: dict[str, Any] | None = None) -> str:
        """Compile the seeded size mixture or the exact per-color size assignment."""

        return build_scene_xml(_scene(seed, configuration=configuration))

    def prepare_reset(
        self, *, request: Any = None, randomize: bool = True, seed: int | None = None, keep_arm_state: bool = False
    ) -> None:
        """Preflight explicit resets using the configured or retained robot pose."""
        if request is None:
            return
        if not isinstance(request, dict) or set(request) != {"configuration"}:
            raise ValueError("Two Towers request must contain exactly configuration")
        if not randomize:
            raise ValueError("an explicit Two Towers configuration requires randomize=True")
        config = validate_configuration(request["configuration"])
        if self._env_ref is None:
            raise ValueError("prepare_reset requires a bound native environment")
        candidate = copy(self._env_ref.model)
        staged = mujoco.MjData(candidate)
        if keep_arm_state:
            for name, values in self._env_ref._get_reset_robot_qpos().items():
                staged.qpos[self._env_ref._robot_qpos_slices[name]] = values
        else:
            self._env_ref._write_policy_qpos(staged.qpos, self._env_ref.get_init_q().astype(np.float32, copy=True))
        self.clone().randomize_explicit(candidate, staged, config, seed=seed)

    def randomize(self, model, data, seed=None, request=None) -> RandomizationState:
        if request is not None:
            if not isinstance(request, dict) or set(request) != {"configuration"}:
                raise ValueError("Two Towers request must contain exactly configuration")
            return self.randomize_explicit(model, data, request["configuration"], seed=seed)
        state = super().randomize(model, data, seed=seed)
        state.metadata["configuration"] = configuration_from_state(model, state)
        return state

    def randomize_explicit(
        self, model: mujoco.MjModel, data: mujoco.MjData, configuration: dict[str, Any], *, seed: int | None = None
    ) -> RandomizationState:
        """Validate exact reset choices on a scratch scene, then commit them atomically."""
        config = validate_configuration(configuration)
        seed = int(seed) if seed is not None else 0
        inst = instance(seed, compiled_cube_halves(model), configuration=config)
        candidate = copy(model)
        staged = mujoco.MjData(candidate)
        mujoco.mj_copyData(staged, candidate, data)
        self.apply_scene(candidate, staged, inst)
        states = {
            joint: pose(
                config["supply"][color]["x_m"],
                config["supply"][color]["y_m"],
                TABLE_TOP_Z + half[2],
                yaw=config["supply"][color]["yaw_rad"],
            )
            for color, joint, half in zip(_CUBE_COLORS, CUBE_JOINTS, compiled_cube_halves(candidate), strict=True)
        }
        self._apply_states(candidate, staged, states)
        mujoco.mj_forward(candidate, staged)
        self._validate_explicit_supply(candidate, staged, inst)
        self._ensure_certified(candidate, inst)
        metadata = inst.to_metadata()
        metadata["configuration"] = deepcopy(config)
        metadata["sampling"] = {
            "mode": "explicit",
            "joints": list(CUBE_JOINTS),
            "bounds": list(self.SUPPLY_BOUNDS),
            "clearance_m": self.scatter_clearance_m,
            "min_span_xy": list(self.scatter_min_span),
            "empty_regions": [
                {"center_xy": list(region.center_xy), "half_xy": list(region.half_xy), "yaw": region.yaw}
                for region in self.destination_regions(inst)
            ],
        }
        state = self.finalize_state(candidate, RandomizationState(seed=seed, object_states=states, metadata=metadata))
        self.apply_scene(model, data, inst)
        self._apply_states(model, data, states)
        mujoco.mj_forward(model, data)
        return state

    def _validate_explicit_supply(self, model: mujoco.MjModel, data: mujoco.MjData, inst: Instance) -> None:
        footprints = protocol.object_footprints(model, data, CUBE_JOINTS)
        roots = {protocol._joint_root(model, joint)[0] for joint in CUBE_JOINTS}
        geom_roots = model.body_rootid[model.geom_bodyid]
        obstacles = [
            protocol._geom_footprint(model, data, int(geom))
            for geom in protocol._collision_geoms(model)
            if int(geom_roots[geom]) not in roots
        ]
        regions = [region.vertices() for region in self.destination_regions(inst)]
        xmin, xmax, ymin, ymax = self.SUPPLY_BOUNDS
        placed = []
        for joint in CUBE_JOINTS:
            for footprint in footprints[joint]:
                vertices = footprint.vertices
                if np.any(
                    (vertices[:, 0] < xmin - 1e-12)
                    | (vertices[:, 0] > xmax + 1e-12)
                    | (vertices[:, 1] < ymin - 1e-12)
                    | (vertices[:, 1] > ymax + 1e-12)
                ):
                    raise ValueError(f"{joint}: full rotated supply footprint leaves native bounds")
                if any(
                    protocol.polygons_overlap(vertices, region, clearance_m=self.scatter_clearance_m)
                    for region in regions
                ):
                    raise ValueError(f"{joint}: supply must clear both rotated pads by 8 mm")
                if any(
                    protocol._footprints_collide(footprint, other, self.scatter_clearance_m)
                    for other in (*obstacles, *placed)
                ):
                    raise ValueError(f"{joint}: supply must clear other cubes and fixtures by 8 mm")
            placed.extend(footprints[joint])
        centers = [
            data.qpos[int(model.joint(joint).qposadr[0]) : int(model.joint(joint).qposadr[0]) + 2]
            for joint in CUBE_JOINTS
        ]
        if np.any(np.ptp(centers, axis=0) < self.scatter_min_span):
            raise ValueError("supply centers must span at least 100 mm along both X and Y")

    def make_instance(self, model, seed: int) -> Instance:
        return instance(seed, compiled_cube_halves(model))

    def destination_regions(self, inst: Instance) -> tuple[Region, ...]:
        return tuple(
            Region(tuple(inst.goal[f"{side}_pad"]), tuple(inst.goal["pad_half"]), float(inst.goal[f"{side}_pad_yaw"]))
            for side in ("left", "right")
        )

    def apply_scene(self, model, data, inst: Instance) -> None:
        super().apply_scene(model, data, inst)
        for side in ("left", "right"):
            yaw = float(inst.goal[f"{side}_pad_yaw"])
            model.body_quat[model.body(f"s30f_marker_pad_{side}").id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "096",
    "source_spec_name": "Build Two Towers from Split Supplies",
    "max_chunks": 30,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Both the left and right pads hold a contiguous, supported three-cube tower whose bottom-to-top "
        "colours equal the per-seed target sequence (cube colour = fixed body identity); each base cube's "
        "complete footprint lies inside its rotated pad, and each elevated cube actually rests on the one "
        "below. All six cubes must form the two required released stacks."
    ),
    "reward_definition": (
        "Continuous footprint placement: each base earns q=max(0, 1-e/0.030), where e is its maximum "
        "perpendicular overhang beyond the rotated pad in metres. Each valid released supported layer "
        "inherits its base's q. A held or invalid cube removes its own and dependent credit; the other "
        "tower retains progress. Reset earns zero; complete contained towers score 0.9."
    ),
    "simplifications": (
        "Six distinct cubes form two three-layer towers. Target color orders and the two white "
        "pads' positions and rotations vary independently; base placement uses the actual rotated footprint boundary. "
        "Scene variants mix three of ten cube sizes from 34 to 42 mm. No cross-arm handoff schedule is imposed."
    ),
    "seed_params": "target color sequences; each pad's position and yaw; loose supply XY/yaw.",
    "randomization_protocol": {
        "seeds": list(range(20)),
        "topology": "fixed",
        "object_count": "fixed",
        "supply_bounds": list(Randomizer.SUPPLY_BOUNDS),
        "clearance_m": Randomizer.scatter_clearance_m,
        "min_span_xy": list(Randomizer.scatter_min_span),
        "placement": "full-area footprint rejection outside both rotated pads, applied to data.qpos",
        "varying_axes": ["target color sequences", "pad positions", "pad yaw", "loose supply XY/yaw"],
        "scene_variants": "Randomizer.scene_xml(seed): mixed cube edges from ten 34–42 mm sizes.",
        "explicit_configuration": (
            "configuration_schema() declares complete targets, pad poses, per-color size assignments and supply poses. "
            "Pass configuration to scene_xml, then request={'configuration': configuration} to randomize. "
            "configuration_from_state(model, state) records exact JSON-replayable controls. Direct exact resets "
            "and default native environment resets validate before changing live model/data."
        ),
        "fixed_axes": {
            "construction_depth": (
                "Pad centres stay at x in [0.50, 0.55] so elevated tower cubes remain inside the measured "
                "raised-grasp workspace."
            ),
            "count": "The reasoning puzzle uses a fixed physical inventory; optional roles never remove bodies.",
            "scale": "The registry scene uses 38 mm cubes; compiled scene variants carry the size axis.",
            "object_colors": (
                "Six fixed color identities support permutation-based bottom-to-top instructions; "
                "color-to-target assignment varies."
            ),
        },
    },
}
