"""Assemble the ``reasoning_pnp_f`` group tasks (GROUP_TASKS) + their manifests.

Each per-task module (``task_<spec_id>_<name>.py``, auto-discovered) contributes a
``SCENE``, ``instance`` generator, ``Evaluator``, ``Randomizer``, and an ``ENTRY``
dict. This module turns each into a ``GroupTask`` with a canonical ``SimTaskSpec``
(name == env_task == scene name) + ``SceneTaskSpec`` + task manifest.
Importing it is side-effect free (no model loads).
"""

from __future__ import annotations

from typing import Any

from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp.group_f._discover import task_modules
from ora.sim.abc.tasks.reasoning_pnp.group_f.common import GroupTask, scene_path

_ASSETS = ("i2rt_yam",)


_REQUIRED_ENTRY_KEYS = (
    "name",
    "stem",
    "source_spec_id",
    "source_spec_name",
    "max_chunks",
    "stability_seconds",
    "reference_settle_seconds",
    "success_definition",
    "reward_definition",
    "simplifications",
    "seed_params",
    "randomization_protocol",
)


def _build(mod: Any) -> GroupTask:
    entry = mod.ENTRY
    missing = [k for k in _REQUIRED_ENTRY_KEYS if k not in entry]
    if missing:
        raise ValueError(f"{mod.__name__}.ENTRY missing keys: {missing}")
    name = entry["name"]
    stem = entry["stem"]
    if name != f"reasoning_pnp_f_{stem}":
        raise ValueError(f"{mod.__name__}: name {name!r} must equal 'reasoning_pnp_f_{stem}'")

    prompt = mod.instance(0).prompt
    xml = scene_path(stem)
    evaluator_cls = mod.Evaluator
    randomizer_cls = mod.Randomizer

    sim_spec = SimTaskSpec(
        name=name,
        env_task=name,
        prompt=prompt,
        max_chunks=entry["max_chunks"],
        description=entry["source_spec_name"],
        evaluator_name=name,
        aliases=(f"sim_{name}",),
    )
    scene_spec = SceneTaskSpec(name=name, scene_xml=xml)
    manifest = {
        "task_id": name,
        "source_spec_id": entry["source_spec_id"],
        "source_spec_name": entry["source_spec_name"],
        "prompt": prompt,
        "prompt_generator": f"{mod.__name__}.instance (randomizer metadata['prompt'] is authoritative)",
        "entrypoint": name,
        "scene_xml": xml.name,
        "evaluator_name": name,
        "evaluator_cls": f"{evaluator_cls.__module__}.{evaluator_cls.__name__}",
        "randomizer_cls": f"{randomizer_cls.__module__}.{randomizer_cls.__name__}",
        "seed_params": entry["seed_params"],
        "randomization_protocol": {
            **entry["randomization_protocol"],
            "evaluator_coupling": {"metrics_expose": list(randomizer_cls.sampled_goal_keys())},
        },
        "assets": list(_ASSETS),
        "success_definition": entry["success_definition"],
        "reward_definition": entry["reward_definition"],
        "units": "reward in [0,1] (task-specific, not pooled); lengths in metres.",
        # Minimum distinct instances expected across seeds 0–19.
        "min_distinct_instances": entry.get("min_distinct_instances", 20),
        "horizon": {
            "max_chunks": entry["max_chunks"],
            "stability_seconds": 0.0,
            "reference_settle_seconds": entry["reference_settle_seconds"],
            "dwell_steps_at_eval_cadence": 0,
        },
        "simplifications": entry["simplifications"],
        "integration_notes": (
            "GroupTask in ora.sim.abc.tasks.reasoning_pnp.group_f.GROUP_TASKS; coordinator "
            "registers via ora.sim.abc.tasks.reasoning_pnp.registry.register_reasoning_pnp(). "
            "env_task == scene == task name; randomizer keyed by scene name."
        ),
    }
    return GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=evaluator_cls,
        randomizer=randomizer_cls(),
        asset_packages=_ASSETS,
        manifest=manifest,
    )


GROUP_TASKS: list[GroupTask] = [_build(mod) for mod in task_modules()]

MANIFESTS: list[dict[str, Any]] = [gt.manifest for gt in GROUP_TASKS]

__all__ = ["GROUP_TASKS", "MANIFESTS"]
