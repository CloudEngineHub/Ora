"""reasoning_pnp_a construction/spatial task group (#003-006, 009, 013, 017-020).

Exposes ``GROUP_TASKS`` for
``ora.sim.abc.tasks.reasoning_pnp.registry.register_reasoning_pnp``. Importing this
package has no heavy/GPU side effects (no model loads, no rendering).
"""

from __future__ import annotations

from ora.sim.abc.tasks.reasoning_pnp._common import GroupTask

__all__ = ["GroupTask", "GROUP_TASKS", "MANIFESTS"]


def __getattr__(name: str):
    if name in ("GROUP_TASKS", "MANIFESTS"):
        from ora.sim.abc.tasks.reasoning_pnp.group_a import tasks

        return getattr(tasks, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
