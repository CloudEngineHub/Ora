"""Builder group **B** — ten sorting/ordering ABC tasks (#027-#036).

The task registry imports ``GROUP_TASKS`` to register native scenes, evaluators
and randomizers.

Tasks (source spec id -> name):

* 027 Sort by Shape            -> ``reasoning_pnp_b_sort_by_shape``
* 028 Change the Sorting Rule  -> ``reasoning_pnp_b_change_sorting_rule``
* 029 Sort into Four Sets      -> ``reasoning_pnp_b_sort_into_four_sets``
* 030 Select by Exclusion      -> ``reasoning_pnp_b_select_by_exclusion``
* 031 Correct Misclassified    -> ``reasoning_pnp_b_correct_misclassified``
* 032 Order Prisms by Height   -> ``reasoning_pnp_b_order_prisms_by_height``
* 033 Insert into a Sorted Row -> ``reasoning_pnp_b_insert_into_sorted_row``
* 034 Arrange by Position Clues-> ``reasoning_pnp_b_arrange_by_position_clues``
* 035 Arrange w/ Spacing Clues -> ``reasoning_pnp_b_arrange_with_spacing_clues``
* 036 Sort by Color, Then Length -> ``reasoning_pnp_b_sort_by_color_then_length``
"""

from __future__ import annotations

from ora.sim.abc.tasks.reasoning_pnp._common import GroupTask

__all__ = ["GROUP_TASKS", "GroupTask"]


def __getattr__(name: str):
    if name == "GROUP_TASKS":
        from ora.sim.abc.tasks.reasoning_pnp.group_b.tasks import TASK_MODULES

        return [module.group_task() for module in TASK_MODULES]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
