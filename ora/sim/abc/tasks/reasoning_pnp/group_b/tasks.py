"""Ordered registry of the group-B task modules.

Each module exposes the same surface (``SCENE_XML_NAME``, ``build_scene_xml``,
``group_task``, ``MANIFEST``, ...). The scene generator iterates ``TASK_MODULES``
to materialize every scene XML, and the package ``__init__`` builds
``GROUP_TASKS`` from ``group_task()``.
"""

from __future__ import annotations

from ora.sim.abc.tasks.reasoning_pnp.group_b import (
    task_027_sort_by_shape,
    task_028_change_sorting_rule,
    task_029_sort_into_four_sets,
    task_030_select_by_exclusion,
    task_031_correct_misclassified,
    task_032_order_prisms_by_height,
    task_033_insert_into_sorted_row,
    task_034_arrange_by_position_clues,
    task_035_arrange_with_spacing_clues,
    task_036_sort_by_color_then_length,
)

TASK_MODULES = (
    task_027_sort_by_shape,
    task_028_change_sorting_rule,
    task_029_sort_into_four_sets,
    task_030_select_by_exclusion,
    task_031_correct_misclassified,
    task_032_order_prisms_by_height,
    task_033_insert_into_sorted_row,
    task_034_arrange_by_position_clues,
    task_035_arrange_with_spacing_clues,
    task_036_sort_by_color_then_length,
)

__all__ = ["TASK_MODULES"]
