"""reasoning_pnp_c — counting / grouping / length ABC reasoning tasks (builder C).

Exposes ``GROUP_TASKS`` for
``ora.sim.abc.tasks.reasoning_pnp.registry.register_reasoning_pnp``. Importing this
package has no heavy or GPU side effects: it only constructs dataclasses, specs,
and randomizer instances (``mujoco`` is imported but no model is compiled).

Source-spec mapping: 042 Pick the Requested Quantity, 043 Complete a
Ten-Frame, 044 Make Pairs, 045 Find the Difference in Counts, 046 Complete a
Multicolor Order, 047 Split into Equal Groups, 048 Balance Two Totals, 049 Build a
Multiplication Array, 050 Divide with a Remainder, 055 Build a Target Length.
"""

from __future__ import annotations

from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp._common import GroupTask
from ora.sim.abc.tasks.reasoning_pnp.group_c.common import scene_path
from ora.sim.abc.tasks.reasoning_pnp.group_c.evaluator import BarLengthEvaluator, CubeRegionEvaluator
from ora.sim.abc.tasks.reasoning_pnp.group_c.layouts import ALL_LAYOUTS, Layout
from ora.sim.abc.tasks.reasoning_pnp.group_c.manifest import build_manifest
from ora.sim.abc.tasks.reasoning_pnp.group_c.randomizer import (
    ArrayRandomizer,
    BalanceRandomizer,
    BarLengthRandomizer,
    ColumnsRandomizer,
    DivideRandomizer,
    GroupCRandomizer,
    OrderRandomizer,
    PairsRandomizer,
    QuantityRandomizer,
    SplitRandomizer,
)

_EVALUATOR_CLS = {
    "reasoning_pnp_c_cube_region": CubeRegionEvaluator,
    "reasoning_pnp_c_bar_length": BarLengthEvaluator,
}

# Static goal-only fallback prompts (the delivered per-episode prompt is written by
# the randomizer into metadata["prompt"]; these only seed the spec catalogue).
_STATIC_PROMPT = {
    "reasoning_pnp_c_pick_requested_quantity": "move the requested number of cubes into the result region",
    "reasoning_pnp_c_complete_ten_frame": "complete the ten-frame by filling every empty cell",
    "reasoning_pnp_c_make_pairs": "form as many complete pairs of cubes as possible",
    "reasoning_pnp_c_difference_in_counts": (
        "match red and blue cubes into columns and move the surplus to the result region"
    ),
    "reasoning_pnp_c_multicolor_order": "complete the multicolor order in the delivery area",
    "reasoning_pnp_c_split_equal_groups": "split the cubes evenly between the two group areas",
    "reasoning_pnp_c_balance_two_totals": "divide the cubes so both areas hold the same total value",
    "reasoning_pnp_c_multiplication_array": "build the requested rows-by-columns array of cubes",
    "reasoning_pnp_c_divide_with_remainder": "make equal groups of the requested size and place the remainder",
    "reasoning_pnp_c_build_target_length": "lay bars end to end to build the target length",
}

# Task-specific randomizers for native reset options and compiled scene variants.
_RANDOMIZER_CLS: dict[str, type[GroupCRandomizer]] = {
    "array": ArrayRandomizer,
    "balance": BalanceRandomizer,
    "bar_length": BarLengthRandomizer,
    "columns": ColumnsRandomizer,
    "divide": DivideRandomizer,
    "order": OrderRandomizer,
    "pairs": PairsRandomizer,
    "quantity": QuantityRandomizer,
    "split": SplitRandomizer,
}

_MAX_CHUNKS = {
    "quantity": 40,
    "ten_frame": 60,
    "pairs": 48,
    "columns": 60,
    "order": 48,
    "split": 60,
    "balance": 60,
    "array": 60,
    "divide": 60,
    "bar_length": 48,
}


def _build_group_task(layout: Layout) -> GroupTask:
    scene_name = f"reasoning_pnp_c_{layout.stem}"
    sim_spec = SimTaskSpec(
        name=layout.task_name,
        env_task=scene_name,
        prompt=_STATIC_PROMPT[layout.task_name],
        description=layout.source_spec_name,
        evaluator_name=layout.evaluator_name,
        max_chunks=_MAX_CHUNKS[layout.stem],
        aliases=layout.aliases,
    )
    scene_spec = SceneTaskSpec(name=scene_name, scene_xml=scene_path(layout.stem))
    randomizer = _RANDOMIZER_CLS.get(layout.stem, GroupCRandomizer)(layout)
    return GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=_EVALUATOR_CLS[layout.evaluator_name],
        randomizer=randomizer,
        asset_packages=(),
        manifest=build_manifest(layout, scene_name, randomizer=randomizer),
    )


GROUP_TASKS: list[GroupTask] = [_build_group_task(layout) for layout in ALL_LAYOUTS]

__all__ = ["GROUP_TASKS"]
