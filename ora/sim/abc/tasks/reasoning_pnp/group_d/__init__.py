"""``reasoning_pnp_d`` — arithmetic/optimization reasoning tasks (#051-061 \\ #055).

Exposes ``GROUP_TASKS`` for
``ora.sim.abc.tasks.reasoning_pnp.registry.register_reasoning_pnp``. Importing this
package is side-effect free (no model loads); each task is auto-discovered from its
``task_*.py`` module.

``GROUP_TASKS``/``MANIFESTS`` are resolved lazily (via module ``__getattr__``) so
that importing one ``task_*.py`` submodule directly — e.g. in that task's own unit
test — does NOT eagerly discover every sibling module. This keeps independently
built task modules decoupled (a half-written sibling can't break another's import).
"""

from __future__ import annotations

from ora.sim.abc.tasks.reasoning_pnp.group_d.common import GroupTask

__all__ = ["GroupTask", "GROUP_TASKS", "MANIFESTS"]


def __getattr__(name: str):
    if name in ("GROUP_TASKS", "MANIFESTS"):
        from ora.sim.abc.tasks.reasoning_pnp.group_d import tasks

        return getattr(tasks, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
