"""Infer the starting count from a per-seed story of one to three additions and removals, then place
that many cubes in the sampled answer region.
"""

from __future__ import annotations

from copy import copy, deepcopy
from itertools import combinations
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations
from ora.sim.abc.tasks.reasoning_pnp.group_d.common import (
    BOUNDARY_BAND,
    SUPPLY_BOUNDS,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    ScatterRandomizer,
    SceneDef,
    finish_instance,
    fully_inside_rect,
    fully_outside_rect,
    item_color_sets,
    on_table,
    pose,
    region_marker,
    sample_center,
    sample_item_colors,
    z_on_table,
)

STEM = "work_backward"
NAME = f"reasoning_pnp_d_{STEM}"

# --- geometry -------------------------------------------------------------
_N_CUBES = 10
_CUBE_HALF = (0.019, 0.019, 0.019)  # 38 mm cubes
_CUBE_MASS = 0.05
_CUBE_COLOR = "blue"

# Answer region has fixed size and capacity ten, with a sampled translation.
_REGION_CENTER = (0.52, 0.17)
_REGION_HALF = (0.12, 0.105)

# Ten slots inside the region (5 columns x 2 rows), used to lay out the reference.
_REGION_SLOTS = tuple(
    (_REGION_CENTER[0] + dx, _REGION_CENTER[1] + dy)
    for dy in (0.04, -0.04)
    for dx in (-0.095, -0.0475, 0.0, 0.0475, 0.095)
)

# Ten separated canonical supply poses, also used for spare reference objects.
# Reset replaces every supply pose with full-area scatter.
_SUPPLY_XY = tuple((x, y) for y in (-0.07, -0.21) for x in (0.43, 0.4775, 0.525, 0.5725, 0.62))

CUBE_JOINTS = tuple(f"s30d_{STEM}_c{k}_joint" for k in range(_N_CUBES))
_CUBE_BODIES = tuple(f"s30d_{STEM}_c{k}" for k in range(_N_CUBES))

_REFERENCE_SETTLE_SECONDS = 0.5
_MAX_DRIFT_M = 0.003

# Sampling ranges (spec #051): hidden start in 2..7; a story of one to three
# steps, each adding 1..3 or removing 1..4 cubes, never removing more cubes than
# the pile holds and never leaving the pile unchanged overall.
_START_RANGE = (2, 7)
_ADD_RANGE = (1, 3)
_REMOVE_RANGE = (1, 4)
_STEP_COUNTS = (1, 2, 3)
# The answer area sits on either side of the table centre line.
_REGION_Y_RANGE = (0.14, 0.21)

_WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
)


def _word(n: int) -> str:
    """Lower-case English word for a small non-negative integer."""

    return _WORDS[int(n)]


def _scene() -> SceneDef:
    boxes = tuple(
        Box(_CUBE_BODIES[k], CUBE_JOINTS[k], _CUBE_HALF, _CUBE_COLOR, _CUBE_MASS, _SUPPLY_XY[k])
        for k in range(_N_CUBES)
    )
    markers = region_marker("wb_answer", _REGION_CENTER, _REGION_HALF, "green")
    return SceneDef(STEM, f"yam_reasoning_pnp_d_{STEM}", boxes, markers)


SCENE: SceneDef = _scene()


def _sample_params(seed: int) -> tuple[int, tuple[int, ...]]:
    """Return the hidden starting count and the signed story steps for ``seed``.

    The starting count cycles with ``seed % 6`` and the number of steps with
    ``(seed // 6) % 3``; step signs and sizes come from a seeded generator.
    """
    seed = int(seed)
    start = _START_RANGE[0] + seed % (_START_RANGE[1] - _START_RANGE[0] + 1)
    n_steps = _STEP_COUNTS[(seed // 6) % len(_STEP_COUNTS)]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 510]))
    while True:
        count, steps = start, []
        for _ in range(n_steps):
            if count >= _REMOVE_RANGE[0] and rng.random() < 0.5:
                step = -int(rng.integers(_REMOVE_RANGE[0], min(_REMOVE_RANGE[1], count) + 1))
            else:
                step = int(rng.integers(_ADD_RANGE[0], _ADD_RANGE[1] + 1))
            steps.append(step)
            count += step
        if sum(steps) != 0:
            return start, tuple(steps)


def _story(steps: tuple[int, ...]) -> str:
    """Describe the signed steps in order, e.g. ``added two, then removed three``."""

    return ", then ".join(f"added {_word(d)}" if d > 0 else f"removed {_word(-d)}" for d in steps)


def _region_center(seed: int) -> tuple[float, float]:
    """Answer-area centre: seed 0 keeps the nominal pose; other seeds pick a side and translate."""

    x, y = sample_center(seed, _REGION_CENTER, _REGION_HALF, y_range=_REGION_Y_RANGE, salt=51)
    if seed != 0 and np.random.default_rng(np.random.SeedSequence([int(seed), 511])).integers(2):
        y = -y
    return float(x), float(y)


def instance(seed: int, *, configuration: dict[str, Any] | None = None) -> Instance:
    """Build the native story and reference from a seed or exact validated selections."""
    config = validate_configuration(configuration) if configuration is not None else None
    region_center = tuple(config["region_center"]) if config is not None else _region_center(seed)
    start, ops = (config["start"], tuple(config["ops"])) if config is not None else _sample_params(seed)
    final = start + sum(ops)
    # Spare cubes rest on the opposite side of the table centre line.
    side = 1.0 if region_center[1] > 0 else -1.0

    # Reference: `start` cubes spread across the leading region slots; the rest
    # left in their supply poses. A certifiable, released, valid-goal config.
    ref: dict[str, dict[str, list[float]]] = {}
    z = z_on_table(_CUBE_HALF[2])
    for k in range(start):
        x = region_center[0] + (k % 5 - 2) * 0.0475
        y = region_center[1] + (0.04 if k < 5 else -0.04)
        ref[CUBE_JOINTS[k]] = pose(x, y, z)
    for k in range(start, _N_CUBES):
        ref[CUBE_JOINTS[k]] = pose(_SUPPLY_XY[k][0], side * _SUPPLY_XY[k][1], z)

    noun = "cube" if final == 1 else "cubes"
    prompt = (
        f"Someone took a hidden pile of cubes, {_story(ops)}, and ended up with {_word(final)} {noun}. "
        "Work out how many cubes were in the pile to begin with, and place exactly that "
        "many cubes into the green answer area. Leave every other cube in the supply "
        "area. Let go and keep them resting on the table."
    )
    goal = {
        "marker_layout": {"s30d_mk_wb_answer": list(region_center)},
        "kind": "work_backward",
        "placement_tolerance_m": 0.0,
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "ops": [int(d) for d in ops],
        "final": int(final),
        "region_center": list(region_center),
        "region_half": list(_REGION_HALF),
        "cube_half": list(_CUBE_HALF),
        "table_top_z": TABLE_TOP_Z,
    }
    return finish_instance(
        Instance(NAME, int(seed), prompt, goal, ref),
        SCENE,
        regions=((region_center, _REGION_HALF),),
        marker_colors=("green",),
        color_assignment=(
            {"blue": config["color"]}
            if config is not None
            else sample_item_colors(seed, ("blue",), exclude=("green",), salt=551)
        ),
    )


class Evaluator(ReasoningStateEvaluator):
    max_drift_m = _MAX_DRIFT_M
    placement_tolerance_keys = ("placement_tolerance_m",)

    def object_joints(self) -> tuple[str, ...]:
        return CUBE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._placement_tolerance = float(goal["placement_tolerance_m"])
        self._ops = [int(d) for d in goal["ops"]]
        self._final = int(goal["final"])
        self._center = np.asarray(goal["region_center"], dtype=np.float64)
        self._half = np.asarray(goal["region_half"], dtype=np.float64)
        self._cube_half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._table_z = float(goal["table_top_z"])

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        inferred_start = np.zeros(batch, np.int64)
        final_val = np.zeros(batch, np.int64)
        placement_distance = np.zeros((batch, len(CUBE_JOINTS)))
        physical_valid = np.zeros(batch, bool)
        for b in range(batch):
            xy = positions[b, :, :2]
            z = positions[b, :, 2]
            inside = fully_inside_rect(xy, float(self._cube_half[0]), self._center, self._half, yaw=yaws[b])
            # Euclidean distance to the original yaw-aware, 5 mm inset
            # containment set. Tiers relax placement only; the inferred count
            # and replayed story remain exact.
            extent = float(self._cube_half[0]) * (np.abs(np.cos(yaws[b])) + np.abs(np.sin(yaws[b])))
            excess = np.maximum(np.abs(xy - self._center) - (self._half - extent[:, None] - BOUNDARY_BAND), 0.0)
            placement_distance[b] = np.linalg.norm(excess, axis=-1)
            if self._placement_is_tier:
                inside = placement_distance[b] <= self._placement_tolerance
            outside = fully_outside_rect(xy, float(self._cube_half[0]), self._center, self._half, yaw=yaws[b])
            ambiguous = (~inside) & (~outside)
            table_ok = on_table(z, float(self._cube_half[2]), self._table_z)

            eligible = self._placement_nonpenetrating(positions[b], yaws[b], self._cube_half, quats=quats[b])
            released_on_table = table_ok & ~grasped[b]
            placed = released_on_table & eligible
            inferred = int((inside & placed).sum())
            inferred_start[b] = inferred
            counts = [inferred]
            c = inferred
            for d in self._ops:
                c += d
                counts.append(c)
            final_val[b] = counts[-1]
            intermediates_ok = all(v >= 0 for v in counts)
            final_ok = intermediates_ok and (counts[-1] == self._final)

            no_ambiguous = not bool(ambiguous.any())
            all_on_table = bool(table_ok.all())
            physical_valid[b] = bool(eligible.all())
            goal_now[b] = bool(final_ok and no_ambiguous and all_on_table and physical_valid[b] and released[b])
            final_close = 1.0 - min(abs(int(counts[-1]) - self._final) / max(self._final, 1), 1.0)
            shaping[b] = final_close * float(not bool((ambiguous & released_on_table).any()))
        shaping = np.where(goal_now, 1.0, shaping)
        return (
            goal_now,
            shaping,
            {
                "placement_distance_m": placement_distance,
                "physical_valid": physical_valid,
                "inferred_start": inferred_start,
                "replayed_final": final_val,
                "required_final": np.full(batch, self._final, np.int64),
            },
        )


def configuration_options() -> dict[str, Any]:
    """Return realized native choices and continuous bounds for exact controls."""
    return {
        "start": list(range(_START_RANGE[0], _START_RANGE[1] + 1)),
        "step_counts": list(_STEP_COUNTS),
        "ops": list(range(-_REMOVE_RANGE[1], 0)) + list(range(1, _ADD_RANGE[1] + 1)),
        "colors": [group[0] for group in item_color_sets(1, exclude=("green",))],
        "region_x": [SUPPLY_BOUNDS[0] + _REGION_HALF[0], SUPPLY_BOUNDS[1] - _REGION_HALF[0]],
        "region_abs_y": list(_REGION_Y_RANGE),
        "region_sides": [-1, 1],
        "supply_count": len(CUBE_JOINTS),
        "supply_bounds": list(SUPPLY_BOUNDS),
        "supply_yaw": [-float(np.pi), float(np.pi)],
        "clearance_m": 0.005,
        "min_span_m": [0.10, 0.10],
    }


def validate_configuration(configuration: dict[str, Any]) -> dict[str, Any]:
    """Validate exact story, color and poses without changing or sampling values."""
    from ora.sim.abc.tasks.reasoning_pnp.protocol import Region, polygons_overlap

    keys = {"start", "ops", "color", "region_center", "supply"}
    if not isinstance(configuration, dict) or set(configuration) != keys:
        raise ValueError(f"configuration keys must be exactly {sorted(keys)}")
    config = deepcopy(configuration)
    options = configuration_options()
    if type(config["start"]) is not int or config["start"] not in options["start"]:
        raise ValueError("start must be an integer from 2 through 7")
    ops = config["ops"]
    if not isinstance(ops, list) or len(ops) not in options["step_counts"]:
        raise ValueError("ops must contain one, two or three signed operations")
    count = config["start"]
    for step in ops:
        if type(step) is not int or step not in options["ops"]:
            raise ValueError("each operation must be an integer in -4..-1 or 1..3")
        count += step
        if count < 0:
            raise ValueError("story removal exceeds the current pile")
    if sum(ops) == 0:
        raise ValueError("the story must change the pile overall")
    if config["color"] not in options["colors"]:
        raise ValueError("color is not in the native item palette")
    center = np.asarray(config["region_center"], dtype=np.float64)
    rounding = 16 * np.finfo(float).eps
    if (
        center.shape != (2,)
        or not np.isfinite(center).all()
        or not options["region_x"][0] - rounding <= center[0] <= options["region_x"][1] + rounding
        or not _REGION_Y_RANGE[0] - rounding <= abs(center[1]) <= _REGION_Y_RANGE[1] + rounding
    ):
        raise ValueError("region_center requires x in [0.52,0.53] and abs(y) in [0.14,0.21] metres")
    supply = np.asarray(config["supply"], dtype=np.float64)
    if supply.shape != (len(CUBE_JOINTS), 3) or not np.isfinite(supply).all() or np.any(abs(supply[:, 2]) > np.pi):
        raise ValueError("supply requires ten finite [x,y,yaw] triples, yaw in [-pi,pi]")
    if np.any(np.ptp(supply[:, :2], axis=0) < 0.10 - rounding):
        raise ValueError("supply centers must span at least 100 mm in X and Y")
    footprints = [Region(center_xy=(x, y), half_xy=_CUBE_HALF[:2], yaw=yaw).vertices() for x, y, yaw in supply]
    destination = Region(center_xy=tuple(center), half_xy=_REGION_HALF).vertices()
    xmin, xmax, ymin, ymax = SUPPLY_BOUNDS
    for footprint in footprints:
        if not np.all(
            (footprint[:, 0] >= xmin - rounding)
            & (footprint[:, 0] <= xmax + rounding)
            & (footprint[:, 1] >= ymin - rounding)
            & (footprint[:, 1] <= ymax + rounding)
        ):
            raise ValueError("supply rotated footprint leaves the native workspace")
        if polygons_overlap(footprint, destination, clearance_m=0.005):
            raise ValueError("supply must clear the answer region by 5 mm")
    if any(polygons_overlap(a, b, clearance_m=0.005) for a, b in combinations(footprints, 2)):
        raise ValueError("supply footprints overlap or violate 5 mm clearance")
    return config


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    def __init__(self, *, configuration: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.configuration = validate_configuration(configuration) if configuration is not None else None

    def clone(self) -> "Randomizer":
        return type(self)(configuration=self.configuration)

    def randomize(self, model, data, seed=None, request=None):
        from ora.sim.abc.tasks.reasoning_pnp.protocol import (
            _collision_geoms,
            _footprints_collide,
            _geom_footprint,
            object_footprints,
        )

        config = self.configuration
        if request is not None:
            if not isinstance(request, dict) or set(request) != {"configuration"} or request["configuration"] is None:
                raise ValueError("Work Backward requests require exactly a non-null configuration")
            if config is not None and config != request["configuration"]:
                raise ValueError("request conflicts with the randomizer configuration")
            config = request["configuration"]
        if config is None:
            return super().randomize(model, data, seed=seed)
        config = validate_configuration(config)
        episode_seed = int(seed) if seed is not None else 0
        inst = instance(episode_seed, configuration=config)
        # A rejected explicit layout must leave the caller's model and data intact.
        trial_model = copy(model)
        trial = mujoco.MjData(trial_model)
        trial.qpos[:] = data.qpos
        trial.ctrl[:] = data.ctrl
        self.apply_scene(trial_model, trial, inst)
        states = {}
        for joint, (x, y, yaw) in zip(CUBE_JOINTS, config["supply"], strict=True):
            state = pose(x, y, z_on_table(_CUBE_HALF[2]), yaw=yaw)
            adr = int(model.joint(joint).qposadr[0])
            trial.qpos[adr : adr + 7] = [*state["pos"], *state["quat"]]
            states[joint] = state
        mujoco.mj_forward(trial_model, trial)
        roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(j).id]]) for j in CUBE_JOINTS}
        obstacles = [
            _geom_footprint(trial_model, trial, int(g))
            for g in _collision_geoms(trial_model)
            if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
        ]
        for shapes in object_footprints(trial_model, trial, CUBE_JOINTS).values():
            if any(_footprints_collide(fp, obstacle, 0.005) for fp in shapes for obstacle in obstacles):
                raise ValueError("supply footprint intersects a native fixture or its 5 mm clearance")
        self._ensure_certified(trial_model, inst)
        metadata = inst.to_metadata()
        metadata["explicit_configuration"] = config
        metadata["sampling"] = {"mode": "explicit", "bounds": list(SUPPLY_BOUNDS), "clearance_m": 0.005}
        self.apply_scene(model, data, inst)
        data.qpos[:] = trial.qpos
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        return self.finalize_state(
            model, RandomizationState(seed=episode_seed, object_states=states, metadata=metadata)
        )


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "051",
    "source_spec_name": "Work Backward to the Starting Count",
    "max_chunks": 24,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "The inferred starting count — cubes within 30 mm of the yaw-aware, 5 mm inset answer-region "
        "containment set and table-supported — replays the stated operations to a nonnegative "
        "sequence ending exactly at the stated final count; no cube outside both accepted membership sets; "
        "every cube table-supported and nonpenetrating; "
        "released. Operations are fixed per seed, so only the true starting count passes."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of independently reset-normalized native "
        "progress at 30/15/5 mm distance to the original containment set; success uses the 30 mm tier. "
        "Count and replay use only released, supported, nonpenetrating cubes; moving another cube preserves their "
        "credit. "
        "Full precision scores 0.9. Explicit legacy retains the original containment predicate."
    ),
    "simplifications": (
        "All cubes are interchangeable; their shared color changes across seeds. Inventory stays fixed so "
        "its size does not encode the required answer. The story has one to three add/remove steps in any "
        "order; the answer area translates and switches between the two sides of the table."
    ),
    "seed_params": (
        "Independent per-seed semantic parameters, visible color roles, continuous welded-marker "
        "translations, and full-area footprint-aware supply scatter; fixed topology."
    ),
    "randomization_protocol": {
        "colors": "look-alike-free item colors drawn per seed (sample_item_colors)",
    },
}
