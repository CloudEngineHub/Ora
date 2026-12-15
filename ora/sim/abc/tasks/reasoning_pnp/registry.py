"""Register mandatory reasoning task groups into the pinned engine's catalogues.

Groups A–F, the control group, and ``stack_mixed_shapes`` expose ``GROUP_TASKS``
records using the shared ``reasoning_pnp._common.GroupTask`` contract. This module
owns the bridge into ``abc_sim``'s private spec, scene, evaluator, and randomizer
tables and the ora asset map.

Registration is idempotent, collision-checked, and verifies the declared catalogue.
``ora.sim.abc.tasks.registry.resolve_task_spec`` calls it lazily for reasoning
task names; tools may also call it explicitly before enumerating the catalogue.
Importing this module does not register tasks.
"""

from __future__ import annotations

import importlib
from typing import Any

from abc_sim import task_registry as _tr
from abc_sim import task_specs as _ts
from abc_sim.randomization import registry as _rz
from abc_sim.task_eval import registry as _ev
from abc_sim.task_runtime import registry as _rt

from ora.sim.abc.tasks.reasoning_pnp import SANCTIONED_NONPREFIXED
from ora.sim.abc.tasks.reasoning_pnp.suites import CATALOGUE

V1_GROUP_MODULES = (
    "ora.sim.abc.tasks.reasoning_pnp.group_a",
    "ora.sim.abc.tasks.reasoning_pnp.group_b",
    "ora.sim.abc.tasks.reasoning_pnp.group_c",
    "ora.sim.abc.tasks.reasoning_pnp.group_d",
    "ora.sim.abc.tasks.reasoning_pnp.group_e",
    "ora.sim.abc.tasks.reasoning_pnp.group_f",
    "ora.sim.abc.tasks.reasoning_pnp.group_ctrl",
    "ora.sim.abc.tasks.reasoning_pnp.stack_mixed_shapes",
)

GROUP_MODULES = (
    *V1_GROUP_MODULES,
    "ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe",
    "ora.sim.abc.tasks.reasoning_pnp.puzzles",
    "ora.sim.abc.tasks.reasoning_pnp.four_in_row",
    "ora.sim.abc.tasks.reasoning_pnp.connect_three",
    "ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe_amazon",
)

_REGISTERED: set[str] = set()


def _field(gt: Any, name: str) -> Any:
    if hasattr(gt, name):
        return getattr(gt, name)
    if isinstance(gt, dict):
        return gt[name]
    raise AttributeError(f"GroupTask missing field {name!r}")


def collect_group_tasks(modules: tuple[str, ...] = GROUP_MODULES) -> list[Any]:
    """Import every group and return their combined GROUP_TASKS.

    Every module in ``modules`` is mandatory (all ship in-repo); an import failure
    or an empty group propagates loudly rather than silently thinning the frozen
    task set (which would otherwise pass CI green against a shrunken suite).
    """
    tasks: list[Any] = []
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        group = getattr(mod, "GROUP_TASKS", None)
        if not group:
            raise ValueError(f"group module {mod_name!r} exposes no non-empty GROUP_TASKS")
        tasks.extend(group)
    return tasks


def register_reasoning_pnp(modules: tuple[str, ...] = GROUP_MODULES, *, strict: bool = True) -> list[str]:
    """Register all available group tasks into the engine catalogs; return task names.

    Validate the complete batch before publishing any table updates. ``strict``
    rejects task, alias, and scene collisions; conflicting evaluators always fail.
    Already-registered reasoning task names retain their existing entries.
    """
    from ora.sim.abc import assets as _assets

    tasks = collect_group_tasks(modules)
    requested = [_field(gt, "sim_task_spec").name for gt in tasks]
    if len(requested) != len(set(requested)):
        raise ValueError("duplicate task names across groups")
    if modules == GROUP_MODULES:
        assert set(requested) == CATALOGUE, (
            f"reasoning_pnp catalogue differs from CATALOGUE: missing={CATALOGUE - set(requested)}"
            f", extra={set(requested) - CATALOGUE}"
        )
    existing_specs = {s.name for s in _ts._TASK_SPECS}
    existing_scenes = {s.name for s in _tr._SCENE_TASKS}

    new_specs: list[Any] = []
    new_scenes: dict[str, Any] = {}
    lookup = dict(_ts._LOOKUP)
    scene_lookup = dict(_tr._SCENE_TASK_LOOKUP)
    scene_xmls = dict(_tr.SCENE_XMLS)
    evaluators = dict(_ev._TASK_EVALUATORS)
    runtimes = dict(_rt._TASK_RUNTIMES)
    randomizers = dict(_rz.TASK_RANDOMIZERS)
    scene_packages = dict(_assets.SCENE_PACKAGES)
    registered = set(_REGISTERED)
    for gt in tasks:
        spec = _field(gt, "sim_task_spec")
        scene = _field(gt, "scene_task_spec")
        evaluator_cls = _field(gt, "evaluator_cls")
        randomizer = _field(gt, "randomizer")
        assets = tuple(_field(gt, "asset_packages"))

        if spec.name in _REGISTERED:
            continue
        if not (spec.name.startswith("reasoning_pnp_") or spec.name in SANCTIONED_NONPREFIXED):
            raise ValueError(f"group task {spec.name!r} must use the reasoning_pnp_ prefix")
        if spec.env_task != scene.name:
            raise ValueError(f"task {spec.name!r} references {spec.env_task!r}, but declares scene {scene.name!r}")
        if strict and spec.name in existing_specs:
            raise ValueError(f"task name collides with an existing task: {spec.name!r}")
        if strict and scene.name in existing_scenes:
            raise ValueError(f"scene name collides with an existing scene: {scene.name!r}")
        if scene.name in new_scenes and new_scenes[scene.name] != scene:
            raise ValueError(f"conflicting scene definitions across groups: {scene.name!r}")
        for alias in {spec.name, spec.prompt, *spec.aliases}:
            key = _ts._normalize_key(alias)
            if strict and key in lookup and lookup[key].name != spec.name:
                raise ValueError(f"task alias collision: {alias!r}")
            lookup[key] = spec

        if scene.name not in existing_scenes:
            new_scenes[scene.name] = scene
            scene_lookup[scene.name] = scene
            scene_xmls[scene.name] = scene.scene_xml
        key = spec.evaluator_name
        if key in evaluators and evaluators[key] is not evaluator_cls:
            raise ValueError(f"evaluator_name collision: {key!r}")
        evaluators[key] = evaluator_cls
        runtime_cls = getattr(gt, "runtime_cls", None)
        if runtime_cls is not None:
            if scene.name in runtimes and runtimes[scene.name] is not runtime_cls:
                raise ValueError(f"runtime collision: {scene.name!r}")
            runtimes[scene.name] = runtime_cls
        rnd = randomizer() if callable(randomizer) and not hasattr(randomizer, "randomize") else randomizer
        randomizers[scene.name] = rnd
        scene_packages.setdefault(scene.name, assets)
        new_specs.append(spec)
        registered.add(spec.name)

    task_specs = (*_ts._TASK_SPECS, *new_specs)
    scene_tasks = (*_tr._SCENE_TASKS, *new_scenes.values())
    # Check the catalogues themselves, including entries skipped as registered.
    # A stale bookkeeping entry must never make an incomplete catalogue pass.
    if modules == GROUP_MODULES:
        assert registered == CATALOGUE, "registered reasoning_pnp task names must match CATALOGUE"
        assert {s.name for s in task_specs if s.name in CATALOGUE} == CATALOGUE, (
            "reasoning_pnp task specs are incomplete"
        )
        for gt in tasks:
            spec = _field(gt, "sim_task_spec")
            scene = _field(gt, "scene_task_spec")
            assert lookup[_ts._normalize_key(spec.name)] == spec, f"task lookup mismatch: {spec.name!r}"
            assert scene in scene_tasks, f"scene catalogue missing {scene.name!r}"
            assert scene_lookup[scene.name] == scene, f"scene lookup mismatch: {scene.name!r}"
            assert scene_xmls[scene.name] == scene.scene_xml, f"scene XML mismatch: {scene.name!r}"
            assert evaluators[spec.evaluator_name] is _field(gt, "evaluator_cls"), (
                f"evaluator mismatch: {spec.evaluator_name!r}"
            )
            runtime_cls = getattr(gt, "runtime_cls", None)
            if runtime_cls is not None:
                assert runtimes[scene.name] is runtime_cls, f"runtime mismatch: {scene.name!r}"
            assert scene.name in randomizers, f"randomizer missing: {scene.name!r}"
            assert scene_packages[scene.name] == tuple(_field(gt, "asset_packages")), (
                f"asset packages mismatch: {scene.name!r}"
            )

    # All imports, factories, and checks have completed; publish the staged tables.
    _ts._TASK_SPECS = task_specs
    _tr._SCENE_TASKS = scene_tasks
    _ts._LOOKUP.update(lookup)
    _tr._SCENE_TASK_LOOKUP.update(scene_lookup)
    _tr.SCENE_XMLS.update(scene_xmls)
    _ev._TASK_EVALUATORS.update(evaluators)
    _rt._TASK_RUNTIMES.update(runtimes)
    _rz.TASK_RANDOMIZERS.update(randomizers)
    _assets.SCENE_PACKAGES.update(scene_packages)
    _REGISTERED.update(registered)

    # Return the requested groups' task names that are now registered (newly this
    # call or already, since registration is idempotent) — not just the fresh ones,
    # so a repeat call reports the same set rather than an empty list.
    return [name for name in requested if name in _REGISTERED]


def registered_task_names() -> list[str]:
    return sorted(_REGISTERED)


__all__ = [
    "register_reasoning_pnp",
    "collect_group_tasks",
    "registered_task_names",
    "GROUP_MODULES",
    "V1_GROUP_MODULES",
]
