"""Task 034 — Arrange by Position Clues.

Four cubes go one per spot in a marked row so that per-seed adjacency and order clues hold.
Positions are counted from the arrow in the direction it points, and an order clue says which
cube comes before the other, so no clue depends on the viewer's left or right. The generating
permutation is only a solvability witness; every ordering satisfying the clues is accepted.
A reset samples the clues, four distinct cube hues, the row heading (arrow toward either side,
tilted up to 10 degrees) and the row translation.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import combinations
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp import protocol as P
from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C
from ora.sim.abc.tasks.reasoning_pnp.group_b.scene_build import MODELS_DIR, assemble_scene

SPEC_ID = "034"
SOURCE_NAME = "Arrange by Position Clues"
TASK_NAME = "reasoning_pnp_b_arrange_by_position_clues"
SCENE_NAME = "reasoning_pnp_b_arrange_by_position_clues"
SCENE_XML_NAME = "yam_reasoning_pnp_b_arrange_by_position_clues.xml"
EVALUATOR_NAME = "reasoning_pnp_b_arrange_by_position_clues"
REFERENCE_SETTLE_SECONDS = 0.5
MAX_CHUNKS = 24
HORIZON_SECONDS = 140.0
SLOT_TOL_M = 0.020
MAX_ROW_TILT_RAD = float(np.deg2rad(10.0))
ROW_DX = (-0.025, 0.02)
ROW_DY = (-0.05, 0.05)

_HZ = 0.0175  # 35 mm cube
# Logical cube identities. Body and material names keep these labels; the visible hue of each is
# sampled per reset and recorded in the goal's ``color_labels``.
COLORS = ("red", "blue", "yellow", "green")
PIECES: tuple[C.BlockSpec, ...] = tuple(
    C.BlockSpec(f"s34_{c}", f"s34_{c}_joint", "box", (_HZ, _HZ, _HZ), 0.07, f"s34_{c}m", {"color": c}) for c in COLORS
)
ROW_SLOTS: tuple[C.RowSlotSpec, ...] = tuple(C.RowSlotSpec(f"s34_slot{k}", (0.585, -0.21 + 0.14 * k)) for k in range(4))
MATERIALS: dict[str, tuple[float, float, float, float]] = {
    **{f"s34_{c}m": C.COLOR_RGBA[c] for c in COLORS},
    "s30b_slot": (0.70, 0.70, 0.74, 1.0),
}
_HOME_XY = C.supply_grid([p.joint for p in PIECES], x_lo=0.47, x_hi=0.58, y_lo=-0.25, y_hi=0.25)


def build_scene_xml() -> str:
    return assemble_scene(
        model_name=SCENE_NAME, pieces=PIECES, home_xy=_HOME_XY, materials=MATERIALS, row_slots=ROW_SLOTS
    )


def generate_clues(seed: int) -> tuple[list[str], list[dict[str, Any]]]:
    """Return ``(perm, clues)`` — a solvable permutation and 3-5 consistent clues over ``COLORS``."""

    # Index a fixed enumeration of the 4! color permutations so each seed draws a
    # distinct target order (seeds 0-23 distinct); the derived adjacency/before
    # clues then give distinct clue sets.
    perm = list(C.balanced_permutation(COLORS, seed))
    pos = {c: i for i, c in enumerate(perm)}
    rng = np.random.default_rng(int(seed))
    clues: list[dict[str, Any]] = []

    adj_pairs = [(perm[i], perm[i + 1]) for i in range(len(perm) - 1)]
    rng.shuffle(adj_pairs)
    for a, b in adj_pairs[: int(rng.integers(1, 3))]:
        clues.append({"type": "adjacent", "a": a, "b": b})

    order_pairs = [(a, b) for a in COLORS for b in COLORS if pos[a] < pos[b]]
    rng.shuffle(order_pairs)
    for a, b in order_pairs[: int(rng.integers(2, 4))]:
        clues.append({"type": "before", "a": a, "b": b})
    return perm, clues


def sample_color_labels(seed: int) -> dict[str, str]:
    """Visible hue of each logical cube, four distinct hues with no look-alike pair."""

    return dict(zip(COLORS, C.sample_hues(seed, 3413)[: len(COLORS)], strict=True))


def sample_flipped(seed: int) -> bool:
    """Whether the row and arrow point toward -y, from its own stream."""

    return bool(np.random.default_rng(np.random.SeedSequence([int(seed), 3407])).integers(2))


def labelled_clues(clues: list[dict[str, Any]], labels: dict[str, str]) -> list[dict[str, Any]]:
    """Rewrite clue colors from logical identities to visible hues."""

    return [{**c, "a": labels[c["a"]], "b": labels[c["b"]]} for c in clues]


def _clue_text(clues: list[dict[str, Any]]) -> str:
    parts = []
    for c in clues:
        if c["type"] == "adjacent":
            parts.append(f"{c['a']} is next to {c['b']}")
        else:
            parts.append(f"{c['a']} comes before {c['b']}")
    return "; ".join(parts)


def build_prompt(clues: list[dict[str, Any]], colors: list[str]) -> str:
    return (
        f"Place the {', '.join(colors[:-1])}, and {colors[-1]} cubes one per marked spot in the row. "
        "Count the spots starting at the arrow and following its direction; one cube comes before another "
        f"when it is closer to the arrow. Arrange them so that: {_clue_text(clues)}."
    )


PROMPT = build_prompt(generate_clues(0)[1], list(COLORS))  # representative prompt for the static spec


def build_instance(seed: int) -> dict[str, Any]:
    _, clues = generate_clues(seed)
    labels = sample_color_labels(seed)
    shown = labelled_clues(clues, labels)
    goal = C.oriented_row_goal(
        {
            "kind": "arrange_by_position_clues",
            "clues": shown,
            "color_labels": labels,
            "stability_seconds": 0.0,
            "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
            "slot_tol_m": SLOT_TOL_M,
        },
        ROW_SLOTS,
        seed,
        flipped=sample_flipped(seed),
        max_tilt_rad=MAX_ROW_TILT_RAD,
        dx=ROW_DX,
        dy=ROW_DY,
    )
    return {
        "prompt": build_prompt(shown, [labels[c] for c in COLORS]),
        "task_name": TASK_NAME,
        "seed": int(seed),
        "goal": goal,
        "_recolor": {f"s34_{c}m": labels[c] for c in COLORS},
    }


def clues_satisfied(slot_index_by_color: dict[str, int], clues: list[dict[str, Any]]) -> int:
    """Count how many clues hold for a color->slot-index assignment."""

    ok = 0
    for c in clues:
        a, b = slot_index_by_color[c["a"]], slot_index_by_color[c["b"]]
        if c["type"] == "adjacent" and abs(a - b) == 1:
            ok += 1
        elif c["type"] == "before" and a < b:
            ok += 1
    return ok


class ArrangeByPositionCluesEvaluator(C.GroupBEvaluator):
    placement_tolerance_keys = ("slot_tol_m",)

    def __init__(self, **kwargs):
        kwargs.setdefault("slot_tol_m", SLOT_TOL_M)
        super().__init__(**kwargs)

    def pieces(self) -> tuple[C.BlockSpec, ...]:
        return PIECES

    def row_slot_specs(self) -> tuple[C.RowSlotSpec, ...]:
        return ROW_SLOTS

    def default_goal(self) -> dict[str, Any]:
        return {
            "kind": "arrange_by_position_clues",
            "clues": generate_clues(0)[1],
            "color_labels": {c: c for c in COLORS},
            "stability_seconds": 0.0,
            "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
            "slot_tol_m": SLOT_TOL_M,
        }

    def score_world(self, positions, yaws, released, on_table, world, *, quats):
        goal = self._active_goal()
        clues = goal["clues"]
        tol = float(goal.get("slot_tol_m", self.slot_tol_m))
        idx = list(range(len(self._pieces)))
        assign, bijection = self.slot_assignment(positions, idx, tol)
        on_all = bool(np.all(on_table))
        metrics = {"clues_satisfied": 0, "num_clues": len(clues), "bijection": bool(bijection)}
        if not bijection or not on_all:
            occupied = list(assign.values())
            slotted = sum(
                1 for i, slot in assign.items() if slot is not None and on_table[i] and occupied.count(slot) == 1
            )
            return False, 0.5 * slotted / len(self._pieces), metrics
        labels = goal["color_labels"]
        slot_index_by_color = {labels[self._pieces[i].attrs["color"]]: self.slot_order_index(assign[i]) for i in idx}
        n_ok = clues_satisfied(slot_index_by_color, clues)
        goal_ok = n_ok == len(clues) and released
        progress = 0.5 + 0.5 * (n_ok / max(len(clues), 1))
        metrics["clues_satisfied"] = int(n_ok)
        return goal_ok, progress, metrics


def build_reference(seed: int, goal: dict[str, Any]) -> dict:
    order, _ = generate_clues(seed)
    by_color = {p.attrs["color"]: p for p in PIECES}
    return C.oriented_slot_reference(
        [by_color[color] for color in order], ROW_SLOTS, goal["slot_centers"], goal["row_yaw"]
    )


def explicit_configuration_from_state(state: RandomizationState) -> dict[str, Any]:
    """Export a native sampled instance as fully resolved, editable reset options."""
    if "explicit_configuration" in state.metadata:
        return deepcopy(state.metadata["explicit_configuration"])
    goal = state.metadata["goal"]
    order, raw_clues = generate_clues(state.seed)
    neighbors = list(zip(order[:-1], order[1:], strict=True))
    forward = list(combinations(order, 2))
    centers = np.asarray(list(goal["slot_centers"].values()))
    yaw = C.wrap_angle(goal["row_yaw"] - (np.pi if goal["row_flipped"] else 0))
    return {
        "colors": [goal["color_labels"][c] for c in COLORS],
        "order": order,
        "adjacency": [neighbors.index((c["a"], c["b"])) for c in raw_clues if c["type"] == "adjacent"],
        "before": [forward.index((c["a"], c["b"])) for c in raw_clues if c["type"] == "before"],
        "flipped": goal["row_flipped"],
        "tilt_deg": float(np.rad2deg(yaw)),
        "dx_m": float(centers[:, 0].mean() - 0.585),
        "dy_m": float(centers[:, 1].mean()),
        "pickup": {
            p.attrs["color"]: {
                "x_m": state.object_states[p.joint]["pos"][0],
                "y_m": state.object_states[p.joint]["pos"][1],
                "yaw_deg": float(np.rad2deg(C.yaw_from_quat(np.asarray(state.object_states[p.joint]["quat"])))),
            }
            for p in PIECES
        },
    }


def build_explicit_instance(configuration: dict[str, Any]) -> dict[str, Any]:
    """Resolve exact reset choices; reject invalid choices without resampling."""
    cfg = deepcopy(configuration)
    expected = {"colors", "order", "adjacency", "before", "flipped", "tilt_deg", "dx_m", "dy_m", "pickup"}
    if set(cfg) != expected:
        raise ValueError(f"configuration requires exactly {sorted(expected)}")
    if len(cfg["colors"]) != 4 or len(set(cfg["colors"])) != 4 or not set(cfg["colors"]) <= set(C.DISTINCT_HUES):
        raise ValueError("colors must be four distinct hues from DISTINCT_HUES")
    C.require_compatible_hues(cfg["colors"])
    if len(cfg["order"]) != 4 or set(cfg["order"]) != set(COLORS):
        raise ValueError("order must be a permutation of the four logical cube identities")
    for key, minimum, maximum, options in (("adjacency", 1, 2, 3), ("before", 2, 3, 6)):
        values = cfg[key]
        if not minimum <= len(values) <= maximum or len(set(values)) != len(values):
            raise ValueError(f"{key} requires {minimum} to {maximum} distinct ordered pair indices")
        if any(type(v) is not int or not 0 <= v < options for v in values):
            raise ValueError(f"{key} pair indices must be integers in [0, {options - 1}]")
    if type(cfg["flipped"]) is not bool:
        raise ValueError("flipped must be boolean")

    def bounded(value, low, high, name):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{name} must be finite numeric")
        if not low <= value <= high:
            raise ValueError(f"{name} must be in [{low}, {high}]")

    for key, low, high in (("tilt_deg", -10, 10), ("dx_m", *ROW_DX), ("dy_m", *ROW_DY)):
        bounded(cfg[key], low, high, key)
    if set(cfg["pickup"]) != set(COLORS):
        raise ValueError("pickup must specify all four logical cubes")
    for color, pose in cfg["pickup"].items():
        if set(pose) != {"x_m", "y_m", "yaw_deg"}:
            raise ValueError(f"pickup {color} requires x_m, y_m, yaw_deg")
        for key, low, high in (("x_m", 0.46, 0.65), ("y_m", -0.45, 0.45), ("yaw_deg", -180, 180)):
            bounded(pose[key], low, high, f"{color}.{key}")
    labels = dict(zip(COLORS, cfg["colors"], strict=True))
    order = cfg["order"]
    neighbors = list(zip(order[:-1], order[1:], strict=True))
    forward = list(combinations(order, 2))
    clues = [
        {"type": kind, "a": labels[pairs[i][0]], "b": labels[pairs[i][1]]}
        for key, kind, pairs in (("adjacency", "adjacent", neighbors), ("before", "before", forward))
        for i in cfg[key]
    ]
    yaw = C.wrap_angle(np.deg2rad(cfg["tilt_deg"]) + (np.pi if cfg["flipped"] else 0))
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    nominal = np.array([slot.center_xy for slot in ROW_SLOTS])
    world = (nominal - nominal.mean(axis=0)) @ rotation.T + nominal.mean(axis=0) + [cfg["dx_m"], cfg["dy_m"]]
    centers = {slot.name: xy.tolist() for slot, xy in zip(ROW_SLOTS, world, strict=True)}
    goal = {
        "kind": "arrange_by_position_clues",
        "clues": clues,
        "color_labels": labels,
        "stability_seconds": 0.0,
        "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
        "slot_tol_m": SLOT_TOL_M,
        "slot_centers": centers,
        "marker_bodies": C.marker_bodies_from_centers(centers),
        "marker_quats": {C.marker_body_name(slot.name): C.yaw_quat(yaw) for slot in ROW_SLOTS},
        "row_yaw": float(yaw),
        "row_flipped": cfg["flipped"],
        "max_drift_m": 0.004,
    }
    by_color = {p.attrs["color"]: p for p in PIECES}
    return {
        "prompt": build_prompt(clues, cfg["colors"]),
        "task_name": TASK_NAME,
        "goal": goal,
        "explicit_configuration": cfg,
        "reference_poses": C.oriented_slot_reference([by_color[color] for color in order], ROW_SLOTS, centers, yaw),
    }


def apply_explicit_configuration(model, data, configuration, *, seed=0) -> RandomizationState:
    """Apply exact options using native geometry, collision constraints and replay."""
    metadata = build_explicit_instance(configuration)
    cfg, goal = metadata["explicit_configuration"], metadata["goal"]
    objects = {
        p.joint: {
            "pos": [
                cfg["pickup"][p.attrs["color"]]["x_m"],
                cfg["pickup"][p.attrs["color"]]["y_m"],
                C.TABLE_TOP_Z + p.half_extents[2],
            ],
            "quat": C.yaw_quat(np.deg2rad(cfg["pickup"][p.attrs["color"]]["yaw_deg"])),
        }
        for p in PIECES
    }
    trial = mujoco.MjData(model)
    trial.qpos[:] = data.qpos
    C.apply_object_poses(model, trial, objects)
    mujoco.mj_forward(model, trial)
    footprints = P.object_footprints(model, trial, [p.joint for p in PIECES])
    owned = {fp.geom_id for group in footprints.values() for fp in group}
    obstacles = [P._geom_footprint(model, trial, int(g)) for g in P._collision_geoms(model) if g not in owned]
    regions = [P.Region(tuple(xy), (0.055, 0.055), goal["row_yaw"]).vertices() for xy in goal["slot_centers"].values()]
    placed = []
    for joint, group in footprints.items():
        for fp in group:
            xy = fp.vertices
            xmin, xmax, ymin, ymax = C.TABLE_BOUNDS
            if not np.all((xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)):
                raise ValueError(f"{joint}: whole pickup footprint must lie inside table bounds")
            if any(P.polygons_overlap(xy, region, clearance_m=0.01) for region in regions):
                raise ValueError(f"{joint}: pickup violates 10 mm clearance from destination exclusion regions")
            if any(P._footprints_collide(fp, other, 0.01) for other in (*obstacles, *placed)):
                raise ValueError(f"{joint}: pickup violates 10 mm collision clearance")
        placed.extend(group)
    if np.any(np.ptp([pose["pos"][:2] for pose in objects.values()], axis=0) < 0.10):
        raise ValueError("pickup layout must span at least 100 mm in both X and Y")
    C.recolor_blocks(model, {f"s34_{c}m": goal["color_labels"][c] for c in COLORS})
    C.apply_marker_bodies(model, goal["marker_bodies"])
    C.apply_marker_quats(model, goal["marker_quats"])
    C.apply_object_poses(model, data, objects)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    metadata["seed"] = int(seed)
    C.record_sampled_attributes(goal, model=model, pieces=PIECES, seed=int(seed), prompt=metadata["prompt"])
    return P.ReasoningSceneRandomizer().finalize_state(
        model, RandomizationState(seed=int(seed), object_states=objects, metadata=metadata)
    )


class ArrangeByPositionCluesRandomizer(C.ScatterRandomizer):
    pieces_spec = PIECES
    destination_regions = ()
    destination_slots = ROW_SLOTS
    source_region = None
    instance_builder = staticmethod(build_instance)
    reference_builder = staticmethod(build_reference)

    def randomize(self, model, data, seed=None, request=None):
        if request is None:
            return super().randomize(model, data, seed=seed)
        return apply_explicit_configuration(model, data, request, seed=0 if seed is None else seed)


def group_task() -> C.GroupTask:
    sim_spec = SimTaskSpec(
        name=TASK_NAME,
        env_task=SCENE_NAME,
        prompt=PROMPT,
        max_chunks=MAX_CHUNKS,
        description="Arrange four colored cubes in a row to satisfy adjacency/before clues.",
        evaluator_name=EVALUATOR_NAME,
        aliases=("sim_reasoning_pnp_b_arrange_by_position_clues", "arrange by position clues"),
    )
    scene_spec = SceneTaskSpec(name=SCENE_NAME, scene_xml=MODELS_DIR / SCENE_XML_NAME)
    return C.GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=ArrangeByPositionCluesEvaluator,
        randomizer=ArrangeByPositionCluesRandomizer(),
        asset_packages=("i2rt_yam",),
        manifest=MANIFEST,
    )


MANIFEST: dict[str, Any] = {
    "task_id": TASK_NAME,
    "source_spec_id": SPEC_ID,
    "source_spec_name": SOURCE_NAME,
    "prompt": "per-seed clue text (see generator build_prompt); representative: " + PROMPT,
    "entrypoint": TASK_NAME,
    "scene_xml": SCENE_XML_NAME,
    "evaluator_name": EVALUATOR_NAME,
    "min_distinct_instances": 20,
    "randomization_protocol": {
        "topology": "fixed",
        "seeds": list(range(20)),
        "marker_translation": "continuous XY, independently seeded",
        "marker_rotation": "row heading flips per seed and tilts up to 10 degrees; slot bodies rotate with it",
        "size": "fixed",
        "reference": "per-instance, table-supported",
        "clearance_m": 0.01,
        "fixed_axes": [
            (
                "Four cubes are the logical variables; each reset gives them four distinct hues, and c"
                "lues name the cubes by those hues."
            ),
            "The legacy profile retains a 20 mm slot tolerance; placement tiers use 30, 15 and 5 mm.",
        ],
    },
    "seed_params": {
        "layout": "full region-aware supply scatter; task-essential occupied starts documented below",
        "scene_vars": (
            "Four cubes with sampled hues are scattered freely and a translated, rotated row is co"
            "nstrained by per-seed adjacency/before clues. The balanced generating permutation is "
            "only a solvability witness; every ordering satisfying the clues is accepted. Count sl"
            "ots from the arrow in its pointing direction."
        ),
        "eval_seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    },
    "assets": ["i2rt_yam", "inline box primitives"],
    "success_definition": (
        "Bijective one-cube-per-slot placement, all 4 cubes present, every clue "
        "(adjacency / before on slot indices counted from the arrow) satisfied, resting, released."
    ),
    "reward_version": "reasoning_pnp_placement_v2",
    "placement_tiers_m": (0.030, 0.015, 0.005),
    "reward_definition": (
        "Placement v2: 0.3 times the sum of remaining task progress at 30, 15 and 5 mm radial XY tolerance; "
        "maximum 0.9. Each tier preserves unique slot occupancy, all permitted clue solutions and release. "
        "The legacy profile retains its original remaining-work score in [0,1]."
    ),
    "units": {"length": "m", "reward": "unitless [0,0.9]"},
    "horizon": {"max_chunks": MAX_CHUNKS, "seconds": HORIZON_SECONDS},
    "prompt_generator": "build_instance(seed) -> metadata['prompt'] via generate_clues(seed)",
    "simplifications": [
        (
            "The four named colors red/blue/yellow/green identify the four logical variables. Thes"
            "e identities remain fixed; their positions and semantic ordering roles vary."
        ),
        "The legacy profile retains a 20 mm slot tolerance; placement tiers use 30, 15 and 5 mm.",
    ],
    "integration_notes": "GROUP_TASKS entry 'reasoning_pnp_b_arrange_by_position_clues'; prompt is per-seed.",
}
