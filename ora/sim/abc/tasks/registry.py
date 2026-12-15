"""Task catalogue of the abc_sim simulator."""

from __future__ import annotations

import abc_sim
from abc_sim.task_specs import SimTaskSpec


def resolve_task_spec(name: str | SimTaskSpec) -> SimTaskSpec:
    """Resolve a native ABC or reasoning task by name, alias, prompt, or single-task scene."""
    from ora.sim.abc.tasks.reasoning_pnp import SANCTIONED_NONPREFIXED

    if isinstance(name, SimTaskSpec):
        return name
    if name.startswith("reasoning_pnp_") or name in SANCTIONED_NONPREFIXED:
        from ora.sim.abc.tasks.reasoning_pnp.registry import register_reasoning_pnp

        register_reasoning_pnp()
    spec = abc_sim.maybe_get_task_spec(name)
    if spec is not None:
        return spec
    in_scene = [spec for spec in abc_sim.list_task_specs() if spec.env_task == name]
    if len(in_scene) == 1:
        return in_scene[0]
    available = ", ".join(spec.name for spec in abc_sim.list_task_specs())
    detail = f"scene {name!r} hosts {len(in_scene)} tasks, name one" if in_scene else "choose one of"
    raise KeyError(f"Unsupported ABC task {name!r}; {detail}: {available}")
