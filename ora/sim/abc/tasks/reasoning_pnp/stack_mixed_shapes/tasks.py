"""Assemble the ``stack_mixed_shapes`` group task as a ``GroupTask``.

This is the single non-``reasoning_pnp_``-prefixed reasoning task: one connected,
table-rooted tower of a base cuboid, two cubes, and a triangular roof prism, with
the roof uppermost. It plugs into the same runtime-registration path as the
reasoning_pnp groups (``ora.sim.abc.tasks.reasoning_pnp.registry.register_reasoning_pnp``) so the engine catalogs
are patched in memory and no pre-existing (upstream) source is edited.

Importing this module is side-effect free (no model loads).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp._common import GroupTask
from ora.sim.abc.tasks.reasoning_pnp.placement_reward import PROFILE_VERSION
from ora.sim.abc.tasks.reasoning_pnp.stack_mixed_shapes import generator as sms
from ora.sim.abc.tasks.reasoning_pnp.stack_mixed_shapes.evaluator import StackMixedShapesEvaluator
from ora.sim.abc.tasks.reasoning_pnp.stack_mixed_shapes.randomizer import (
    FOOTPRINT_CLEARANCE_M,
    MIN_SPAN_XY,
    SUPPLY_BOUNDS,
    StackMixedShapesRandomizer,
)

_NAME = sms.TASK_NAME
_ASSETS = ("i2rt_yam",)
_SCENE_XML = Path(__file__).resolve().parents[1] / "models" / "yam_stack_mixed_shapes_scene.xml"


def _build() -> GroupTask:
    sim_spec = SimTaskSpec(
        name=_NAME,
        env_task=_NAME,
        prompt=sms.PROMPT,
        description=(
            "Stack a base cuboid, two cubes, and a triangular roof prism into one "
            "table-rooted tower with the sloped roof uppermost and flat supports below."
        ),
        evaluator_name=_NAME,
        aliases=(
            "sim_stack_mixed_shapes",
            "stack mixed shapes",
            "stack the mixed shapes",
            "stack mixed shape tower",
        ),
    )
    scene_spec = SceneTaskSpec(name=_NAME, scene_xml=_SCENE_XML)
    manifest = {
        "task_id": _NAME,
        "source_spec_id": "002",
        "source_spec_name": "Stack Mixed Shapes",
        "prompt": sms.PROMPT,
        "prompt_generator": f"{sms.__name__}.PROMPT (fixed; randomizer metadata['prompt'] is authoritative)",
        "entrypoint": _NAME,
        "scene_xml": _SCENE_XML.name,
        "evaluator_name": _NAME,
        "evaluator_cls": f"{StackMixedShapesEvaluator.__module__}.{StackMixedShapesEvaluator.__name__}",
        "randomizer_cls": f"{StackMixedShapesRandomizer.__module__}.{StackMixedShapesRandomizer.__name__}",
        "seed_params": "seed -> physical scatter of the fixed four-piece pool (inventory/goal/witness fixed).",
        "explicit_configuration": {
            "request_key": "pickup_poses",
            "pieces": [piece.joint for piece in sms.PIECES],
            "fields": ["x_m", "y_m", "yaw_rad"],
            "bounds": {
                "x_m": list(SUPPLY_BOUNDS[:2]),
                "y_m": list(SUPPLY_BOUNDS[2:]),
                "yaw_rad": [-3.141592653589793, 3.141592653589793],
            },
            "constraints": "Whole footprints inside bounds; 75 mm clearance; 100/200 mm X/Y spread.",
            "behavior": "Every piece is required. Invalid choices raise ValueError without resampling.",
        },
        "assets": list(_ASSETS),
        "success_definition": (
            "Every piece in a single table-rooted support graph, the triangular roof uppermost, both "
            "grippers released; success is immediate."
        ),
        "reward_definition": (
            "Default reasoning_pnp_placement_v2: 0.3 times the sum of native assembly progress at "
            "30/15/5 mm support-footprint slack, capped by the physical 6 mm support limit. "
            "Each native tier gives 1/3 per added released flat block and 1 for the complete tower. "
            "Reset is 0, exact completion is 0.9, success follows the coarse tier. No target centre "
            "is imposed; vertical support, roof order and release guards remain unchanged."
        ),
        "progress_reward_version": PROFILE_VERSION,
        "units": "reward in [0,1]; lengths in metres.",
        "min_distinct_instances": 1,  # inventory/goal/witness are fixed; the seed drives only physical scatter.
        "randomization_protocol": {
            "seeds": list(range(20)),
            "footprint_bounds": list(SUPPLY_BOUNDS),
            "clearance_m": FOOTPRINT_CLEARANCE_M,
            "min_span_xy": list(MIN_SPAN_XY),
            "varying_axes": ["pickup_xy", "pickup_yaw"],
            "fixed_axes": {
                "inventory_and_goal": (
                    "The task requires all four shapes in one tower with the roof on top; "
                    "there is one symbolic goal and no target region."
                ),
                "size": "Pinned dimensions define the mixed-shape assembly and preserve topology.",
                "color": "Each fixed shape has a stable identifying color; selection depends on geometry.",
            },
        },
        "horizon": {
            "max_chunks": 30,
            "stability_seconds": 0.0,
            "reference_settle_seconds": sms.REFERENCE_SETTLE_SECONDS,
            "dwell_steps_at_eval_cadence": 0,
        },
        "simplifications": (
            "Fixed four-piece pool (base cuboid, two cubes, triangular roof prism) of pinned dimensions; the "
            "seed scatters only pickup poses (fixed topology, GPU-batchable). Any physically stable compliant "
            "tower is accepted — the evaluator reasons from geometry, not from the reference witness."
        ),
        "integration_notes": (
            "GroupTask in ora.sim.abc.tasks.reasoning_pnp.stack_mixed_shapes.GROUP_TASKS;"
            " coordinator registers via "
            "ora.sim.abc.tasks.reasoning_pnp.registry.register_reasoning_pnp(). env_task "
            "== scene == task name 'stack_mixed_shapes' "
            "(the one sanctioned non-reasoning_pnp_ reasoning task); randomizer keyed by scene name."
        ),
    }
    return GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=StackMixedShapesEvaluator,
        randomizer=StackMixedShapesRandomizer(),
        asset_packages=_ASSETS,
        manifest=manifest,
    )


GROUP_TASKS: list[GroupTask] = [_build()]

MANIFESTS: list[dict[str, Any]] = [gt.manifest for gt in GROUP_TASKS]

__all__ = ["GROUP_TASKS", "MANIFESTS"]
