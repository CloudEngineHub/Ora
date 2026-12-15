"""Task 035 — Arrange with Spacing Clues.

Five cubes are scattered freely. Balanced per-seed permutations generate endpoint and exact-between
clues over a marked row; any satisfying ordering is accepted. Positions are counted from the arrow
in its pointing direction. A reset samples the clues, five distinct cube hues, the row heading
(arrow toward either side, tilted up to 10 degrees) and the row translation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C
from ora.sim.abc.tasks.reasoning_pnp.group_b.scene_build import MODELS_DIR, assemble_scene

SPEC_ID = "035"
SOURCE_NAME = "Arrange with Spacing Clues"
TASK_NAME = "reasoning_pnp_b_arrange_with_spacing_clues"
SCENE_NAME = "reasoning_pnp_b_arrange_with_spacing_clues"
SCENE_XML_NAME = "yam_reasoning_pnp_b_arrange_with_spacing_clues.xml"
EVALUATOR_NAME = "reasoning_pnp_b_arrange_with_spacing_clues"
REFERENCE_SETTLE_SECONDS = 0.5
MAX_CHUNKS = 25
HORIZON_SECONDS = 180.0
SLOT_TOL_M = 0.020
MAX_ROW_TILT_RAD = float(np.deg2rad(10.0))
ROW_DX = (-0.025, 0.025)
ROW_DY = (-0.05, 0.05)

_HZ = 0.019  # 38 mm cube
# Logical cube identities. Body and material names keep these labels; the visible hue of each is
# sampled per reset and recorded in the goal's ``color_labels``.
COLORS = ("red", "blue", "yellow", "green", "purple")
PIECES: tuple[C.BlockSpec, ...] = tuple(
    C.BlockSpec(f"s35_{c}", f"s35_{c}_joint", "box", (_HZ, _HZ, _HZ), 0.07, f"s35_{c}m", {"color": c}) for c in COLORS
)
ROW_SLOTS: tuple[C.RowSlotSpec, ...] = tuple(
    C.RowSlotSpec(f"s35_slot{k}", (0.585, -0.19 + 0.095 * k)) for k in range(5)
)
# Staging markers (not scored); flat discs off to the side.
_STAGING = (
    C.RowSlotSpec("s35_stage0", (0.50, 0.33), "s35_stage"),
    C.RowSlotSpec("s35_stage1", (0.50, -0.33), "s35_stage"),
)
MATERIALS: dict[str, tuple[float, float, float, float]] = {
    **{f"s35_{c}m": C.COLOR_RGBA[c] for c in COLORS},
    "s30b_slot": (0.70, 0.70, 0.74, 1.0),
    "s35_stage": (0.82, 0.80, 0.70, 1.0),
}
_HOME_XY = C.supply_grid([p.joint for p in PIECES], x_lo=0.47, x_hi=0.58, y_lo=-0.25, y_hi=0.25)


def build_scene_xml() -> str:
    return assemble_scene(
        model_name=SCENE_NAME,
        pieces=PIECES,
        home_xy=_HOME_XY,
        materials=MATERIALS,
        row_slots=(*ROW_SLOTS, *_STAGING),
    )


def generate_clues(seed: int) -> tuple[list[str], list[dict[str, Any]]]:

    # Index a fixed enumeration of the 5! color permutations so each seed draws a
    # distinct target order; random sampling collided (19/20). A per-seed endpoint
    # anchor plus the exact-two-between pair and 1-2 derived between clues then give
    # distinct clue sets for seeds 0-19.
    perm = list(C.balanced_permutation(COLORS, seed))
    pos = {c: i for i, c in enumerate(perm)}
    rng = np.random.default_rng(int(seed))
    clues: list[dict[str, Any]] = []

    end_slot = (0, 4)[int(seed) % 2]
    clues.append({"type": "endpoint", "a": perm[end_slot], "index": end_slot})

    # Exactly-two-between pair (slot distance 3).
    i, j = ((0, 3), (1, 4))[int(seed // 2) % 2]
    clues.append({"type": "between", "a": perm[i], "b": perm[j], "count": 2})

    pairs = [(a, b) for a in COLORS for b in COLORS if pos[a] < pos[b]]
    rng.shuffle(pairs)
    for a, b in pairs[: int(rng.integers(1, 3))]:
        clues.append({"type": "between", "a": a, "b": b, "count": abs(pos[a] - pos[b]) - 1})
    return perm, clues


def sample_color_labels(seed: int) -> dict[str, str]:
    """Visible hue of each logical cube, five distinct hues with no look-alike pair."""

    return dict(zip(COLORS, C.sample_hues(seed, 3511)[: len(COLORS)], strict=True))


def sample_flipped(seed: int) -> bool:
    """Whether the row and arrow point toward -y, from its own stream."""

    return bool(np.random.default_rng(np.random.SeedSequence([int(seed), 3507])).integers(2))


def labelled_clues(clues: list[dict[str, Any]], labels: dict[str, str]) -> list[dict[str, Any]]:
    """Rewrite clue colors from logical identities to visible hues."""

    return [{**c, **{key: labels[c[key]] for key in ("a", "b") if key in c}} for c in clues]


def _clue_text(clues: list[dict[str, Any]]) -> str:
    parts = []
    for c in clues:
        if c["type"] == "endpoint":
            parts.append(f"{c['a']} is at position {c['index'] + 1}")
        else:
            parts.append(f"exactly {c['count']} between {c['a']} and {c['b']}")
    return "; ".join(parts)


def build_prompt(clues: list[dict[str, Any]], colors: list[str]) -> str:
    return (
        f"Place the {', '.join(colors[:-1])}, and {colors[-1]} cubes one per position in the marked row "
        "(count positions 1 to 5 starting at the arrow and following its direction) so that: "
        f"{_clue_text(clues)}. You may use the staging spots."
    )


PROMPT = build_prompt(generate_clues(0)[1], list(COLORS))


def build_instance(seed: int) -> dict[str, Any]:
    _, clues = generate_clues(seed)
    labels = sample_color_labels(seed)
    shown = labelled_clues(clues, labels)
    goal = C.oriented_row_goal(
        {
            "kind": "arrange_with_spacing_clues",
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
        "_recolor": {f"s35_{c}m": labels[c] for c in COLORS},
    }


def clues_satisfied(slot_index_by_color: dict[str, int], clues: list[dict[str, Any]]) -> int:
    ok = 0
    for c in clues:
        if c["type"] == "endpoint":
            if slot_index_by_color[c["a"]] == c["index"]:
                ok += 1
        else:
            if abs(slot_index_by_color[c["a"]] - slot_index_by_color[c["b"]]) - 1 == c["count"]:
                ok += 1
    return ok


class ArrangeWithSpacingCluesEvaluator(C.GroupBEvaluator):
    placement_tolerance_keys = ("slot_tol_m",)

    def __init__(self, **kwargs):
        kwargs.setdefault("slot_tol_m", SLOT_TOL_M)
        super().__init__(**kwargs)

    def pieces(self) -> tuple[C.BlockSpec, ...]:
        return PIECES

    def row_slot_specs(self) -> tuple[C.RowSlotSpec, ...]:
        # Only the five numbered positions are scored; staging is excluded.
        return ROW_SLOTS

    def default_goal(self) -> dict[str, Any]:
        return {
            "kind": "arrange_with_spacing_clues",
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


class ArrangeWithSpacingCluesRandomizer(C.ScatterRandomizer):
    def prepare_reset(
        self, *, request: Any = None, randomize: bool = True, seed: int | None = None, keep_arm_state: bool = False
    ) -> None:
        """Validate an exact configuration before the native episode is initialized."""
        if request is None:
            return
        if not randomize:
            raise ValueError("explicit Spacing Clues configurations require randomize=True")
        from ora.sim.abc.tasks.reasoning_pnp.group_b.spacing_clues_configuration import preflight_configuration

        preflight_configuration(self, request, keep_arm_state=keep_arm_state)

    def randomize(self, model, data, seed=None, request=None):
        if request is not None:
            from ora.sim.abc.tasks.reasoning_pnp.group_b.spacing_clues_configuration import generate_explicit

            return generate_explicit(model, data, request)
        return super().randomize(model, data, seed=seed)

    pieces_spec = PIECES
    destination_regions = ()
    destination_slots = ROW_SLOTS
    source_region = None
    instance_builder = staticmethod(build_instance)
    reference_builder = staticmethod(build_reference)


def group_task() -> C.GroupTask:
    sim_spec = SimTaskSpec(
        name=TASK_NAME,
        env_task=SCENE_NAME,
        prompt=PROMPT,
        max_chunks=MAX_CHUNKS,
        description="Arrange five colored cubes to satisfy endpoint and exact-between spacing clues.",
        evaluator_name=EVALUATOR_NAME,
        aliases=("sim_reasoning_pnp_b_arrange_with_spacing_clues", "arrange with spacing clues"),
    )
    scene_spec = SceneTaskSpec(name=SCENE_NAME, scene_xml=MODELS_DIR / SCENE_XML_NAME)
    return C.GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=ArrangeWithSpacingCluesEvaluator,
        randomizer=ArrangeWithSpacingCluesRandomizer(),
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
                "Five cubes are the logical variables; each reset gives them five distinct hues, and c"
                "lues name the cubes by those hues."
            ),
            "Two neutral staging discs are optional and unscored.",
            "The legacy profile retains a 20 mm slot tolerance; placement tiers use 30, 15 and 5 mm.",
        ],
    },
    "seed_params": {
        "layout": "full region-aware supply scatter; task-essential occupied starts documented below",
        "scene_vars": (
            "Five cubes with sampled hues are scattered freely. Balanced per-seed permutations gen"
            "erate endpoint and exact-between clues over a translated, rotated row. Any satisfying"
            " ordering is accepted. Count slots from the arrow in its pointing direction."
        ),
        "eval_seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    },
    "assets": ["i2rt_yam", "inline box primitives"],
    "success_definition": (
        "Bijective one-cube-per-position placement, every endpoint/exact-between clue "
        "satisfied on slot indices, resting, released."
    ),
    "reward_version": "reasoning_pnp_placement_v2",
    "placement_tiers_m": (0.030, 0.015, 0.005),
    "reward_definition": (
        "Placement v2: 0.3 times the sum of reset-normalized task progress at 30, 15 and 5 mm. "
        "Each tier retains unique slots, every valid clue solution, support and release. "
        "Precise completion scores 0.9."
    ),
    "legacy_reward_definition": (
        "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Physical and release conditions gate task work; no additive reset bonuses. "
        "Full valid solution scores 1."
    ),
    "units": {"length": "m", "reward": "unitless [0,0.9]"},
    "horizon": {"max_chunks": MAX_CHUNKS, "seconds": HORIZON_SECONDS},
    "prompt_generator": "build_instance(seed) -> metadata['prompt'] via generate_clues(seed)",
    "simplifications": [
        (
            "The five named colors identify logical variables. Identities remain fixed while posit"
            "ions and semantic ordering roles vary."
        ),
        "Two neutral staging discs are optional and unscored.",
        "The legacy profile retains a 20 mm slot tolerance; placement tiers use 30, 15 and 5 mm.",
    ],
    "integration_notes": "GROUP_TASKS entry 'reasoning_pnp_b_arrange_with_spacing_clues'; prompt is per-seed.",
}
