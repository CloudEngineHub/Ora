"""Assemble the ``reasoning_pnp_d`` group tasks (GROUP_TASKS) + their manifests.

Each per-task module (``task_<spec_id>_<name>.py``, auto-discovered) contributes a
``SCENE``, ``instance`` generator, ``Evaluator``, ``Randomizer``, and an ``ENTRY``
dict of manifest fields. This module turns each into a ``GroupTask`` with a
canonical ``SimTaskSpec`` (name == env_task == scene name) + ``SceneTaskSpec`` +
task manifest. Importing it is side-effect free (no model loads).
"""

from __future__ import annotations

from typing import Any

from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp.group_d._discover import task_modules
from ora.sim.abc.tasks.reasoning_pnp.group_d.common import SUPPLY_BOUNDS, GroupTask, scene_path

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
)


def _build(mod: Any) -> GroupTask:
    entry = mod.ENTRY
    missing = [k for k in _REQUIRED_ENTRY_KEYS if k not in entry]
    if missing:
        raise ValueError(f"{mod.__name__}.ENTRY missing keys: {missing}")
    name = entry["name"]
    stem = entry["stem"]
    if name != f"reasoning_pnp_d_{stem}":
        raise ValueError(f"{mod.__name__}: name {name!r} must equal 'reasoning_pnp_d_{stem}'")

    example = mod.instance(0)
    prompt = example.prompt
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
        "randomization_protocol": {
            "seeds": list(range(20)),
            "topology": "fixed bodies, joints, and sizes",
            "object_pool": len(mod.SCENE.boxes),
            "count_mode": "fixed; all objects active",
            "footprint_envelope": list(SUPPLY_BOUNDS),
            "envelope_source": "sampled downward grasp endpoints",
            "scatter": "full-area footprint rejection after sampled destination regions",
            "clearance_m": 0.005,
            "min_span_xy": [0.10, 0.10],
            "colors": "per-seed role-preserving bijection",
            "palette": example.goal["color_palette"],
            "excluded_colors": example.goal["marker_colors"],
            "region_pose": "continuous translation; table-axis orientation fixed",
            "fixed_axes_justification": entry["simplifications"],
            # A task whose randomization departs from the group defaults above
            # (topology, colors, region_pose, ...) states its own wording here.
            **entry.get("randomization_protocol", {}),
        },
        "integration_notes": (
            "GroupTask in ora.sim.abc.tasks.reasoning_pnp.group_d.GROUP_TASKS; coordinator "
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
