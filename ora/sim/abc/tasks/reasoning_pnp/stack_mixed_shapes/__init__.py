"""``stack_mixed_shapes`` — reasoning task for a single mixed-shape tower.

Exposes ``GROUP_TASKS`` for
``ora.sim.abc.tasks.reasoning_pnp.registry.register_reasoning_pnp``. Importing this
package is side-effect free; ``GROUP_TASKS``/``MANIFESTS`` resolve lazily (module
``__getattr__``) so importing the generator/evaluator/randomizer submodules
directly (e.g. in a unit test) does not eagerly assemble the GroupTask.
"""

from __future__ import annotations

__all__ = ["GROUP_TASKS", "MANIFESTS"]


def __getattr__(name: str):
    if name in ("GROUP_TASKS", "MANIFESTS"):
        from ora.sim.abc.tasks.reasoning_pnp.stack_mixed_shapes import tasks

        return getattr(tasks, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
