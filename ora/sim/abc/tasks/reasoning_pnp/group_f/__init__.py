"""``reasoning_pnp_f`` — spatial/pattern reasoning tasks (#077,079,080,081,095-100).

Exposes ``GROUP_TASKS`` for
``ora.sim.abc.tasks.reasoning_pnp.registry.register_reasoning_pnp``. Importing this
package is side-effect free; each task is auto-discovered from its ``task_*.py``
module. ``GROUP_TASKS``/``MANIFESTS`` resolve lazily (module ``__getattr__``) so
importing one ``task_*.py`` submodule directly (e.g. in its unit test) does NOT
eagerly discover every sibling module.
"""

from __future__ import annotations

from ora.sim.abc.tasks.reasoning_pnp.group_f.common import GroupTask

__all__ = ["GroupTask", "GROUP_TASKS", "MANIFESTS"]


def __getattr__(name: str):
    if name in ("GROUP_TASKS", "MANIFESTS"):
        from ora.sim.abc.tasks.reasoning_pnp.group_f import tasks

        return getattr(tasks, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
