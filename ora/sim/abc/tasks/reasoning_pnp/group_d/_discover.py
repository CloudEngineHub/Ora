"""Auto-discover the per-task modules of the ``reasoning_pnp_d`` group.

Each task lives in its own ``task_<spec_id>_<name>.py`` module exposing the
task-module contract (``SCENE``, ``instance``, ``Evaluator``, ``Randomizer``,
``ENTRY``). Discovery globs the package for ``task_*.py`` so a new task is added by
dropping one file in — no shared registry edit, no merge collision between
independently built tasks.

Contract each ``task_*.py`` must satisfy:

* ``SCENE: SceneDef`` — the buildable scene (object pool + marker decals).
* ``instance(seed: int) -> Instance`` — seeded prompt + goal + reference poses.
* ``Evaluator`` — a ``ReasoningStateEvaluator`` subclass (pure-qpos scorer).
* ``Randomizer`` — a zero-arg-constructible ``SceneRandomizer``.
* ``ENTRY: dict`` — manifest fields (name, stem, source_spec_id, source_spec_name,
  max_chunks, stability_seconds, success_definition, reward_definition,
  simplifications, seed_params). ``name`` must equal ``reasoning_pnp_d_<stem>``.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path
from types import ModuleType

_PKG = __package__ or "ora.sim.abc.tasks.reasoning_pnp.group_d"
_PKG_DIR = Path(__file__).resolve().parent


def task_module_names() -> list[str]:
    """Sorted bare module names of every ``task_*.py`` in the package."""

    return sorted(m.name for m in pkgutil.iter_modules([str(_PKG_DIR)]) if m.name.startswith("task_"))


def task_modules() -> list[ModuleType]:
    """Import and return every discovered task module, in sorted spec-id order."""

    return [importlib.import_module(f"{_PKG}.{name}") for name in task_module_names()]
