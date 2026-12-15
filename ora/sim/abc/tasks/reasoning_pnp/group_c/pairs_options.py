"""Deterministic user-selected configurations for the native Make Pairs reset."""

import math
from copy import deepcopy
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_c.common import COUNTING_COLORS, CUBE_HALF_M


def _validate_choices(options: dict[str, Any]) -> None:
    from ora.sim.abc.tasks.reasoning_pnp.group_c.layouts import PairsLayout

    n = options["active_count"]
    if type(n) is not int or n not in PairsLayout._N_VALUES:
        raise ValueError("active_count must be an integer from 4 through 9")
    if options["color"] not in COUNTING_COLORS:
        raise ValueError(f"color must be one of {COUNTING_COLORS}")
    slot = options["remainder_slot"]
    if type(slot) is not int or slot not in range(6):
        raise ValueError("remainder_slot must be an integer from 0 through 5")
    dy = options["cluster_offset_m"]
    if isinstance(dy, bool) or not isinstance(dy, (int, float)) or not math.isfinite(dy) or not -0.06 <= dy <= 0.06:
        raise ValueError("cluster_offset_m must be finite and within [-0.06, 0.06] metres")


def validate_pairs_options(options: dict[str, Any]) -> dict[str, Any]:
    """Validate exact selections against the native sampler's configuration domain.

    No coordinates or categories are clamped or resampled. Gray distractors have
    fixed zero yaw; active cube indices are the prefix selected by active_count.
    The exclusion margin and 65 mm spacing match the native sampler.
    """
    from ora.sim.abc.tasks.reasoning_pnp.group_c.layouts import (
        REGION_CLEARANCE_M,
        SUPPLY_MIN_SEP_M,
        SUPPLY_RECT,
        PairsLayout,
    )

    fields = {"active_count", "color", "cluster_offset_m", "remainder_slot", "supply_xy_m", "yaw_rad"}
    if not isinstance(options, dict) or set(options) != fields:
        raise ValueError(f"pairs_options must contain exactly {sorted(fields)}")
    _validate_choices(options)
    n = options["active_count"]
    dy = options["cluster_offset_m"]
    if not isinstance(options["supply_xy_m"], list) or any(
        not isinstance(row, list) or any(type(value) not in (int, float) for value in row)
        for row in options["supply_xy_m"]
    ):
        raise ValueError("supply_xy_m must contain nine numeric [x, y] positions")
    if not isinstance(options["yaw_rad"], list) or any(type(value) not in (int, float) for value in options["yaw_rad"]):
        raise ValueError("yaw_rad must contain nine numeric angles")
    xy = np.asarray(options["supply_xy_m"], dtype=np.float64)
    yaw = np.asarray(options["yaw_rad"], dtype=np.float64)
    if xy.shape != (9, 2) or not np.isfinite(xy).all():
        raise ValueError("supply_xy_m must contain nine finite [x, y] positions")
    if yaw.shape != (9,) or not np.isfinite(yaw).all() or np.any(np.abs(yaw) > math.pi):
        raise ValueError("yaw_rad must contain nine finite angles within [-pi, pi]")
    if np.any(yaw[n:] != 0):
        raise ValueError("Gray distractor cubes have fixed yaw 0; only active cube yaws vary")
    x0, x1, y0, y1 = SUPPLY_RECT
    if np.any(xy < [x0, y0]) or np.any(xy > [x1, y1]):
        raise ValueError("Cube centers require x within [0.46, 0.65] and y within [-0.45, 0.45] metres")
    margin = math.sqrt(2) * CUBE_HALF_M + REGION_CLEARANCE_M
    for i, (x, y) in enumerate(xy):
        for rect in (*PairsLayout.PAIR_RECTS, PairsLayout.REMAINDER_RECT):
            if rect[0] - margin <= x <= rect[1] + margin and rect[2] + dy - margin <= y <= rect[3] + dy + margin:
                raise ValueError(f"Cube {i} supply position overlaps a destination's native exclusion margin")
        for j in range(i):
            if np.linalg.norm(xy[i] - xy[j]) < SUPPLY_MIN_SEP_M:
                raise ValueError(f"Cube centers {j} and {i} must be at least 65 mm apart")
    if np.any(np.ptp(xy, axis=0) < [0.06, 0.12]):
        raise ValueError("Supply scatter must span at least 60 mm in x and 120 mm in y")
    result = deepcopy(options)
    result.update(cluster_offset_m=float(dy), supply_xy_m=xy.tolist(), yaw_rad=yaw.tolist())
    return result


def sample_pairs_options(seed: int, choices: dict[str, Any]) -> dict[str, Any]:
    """Explicitly randomize supply positions/yaws while retaining all chosen task options."""
    from ora.sim.abc.tasks.reasoning_pnp.group_c.layouts import (
        SUPPLY_MIN_SEP_M,
        SUPPLY_RECT,
        PairsLayout,
        _scatter,
        _shift_rect,
    )

    if not isinstance(choices, dict) or set(choices) != {"active_count", "color", "cluster_offset_m", "remainder_slot"}:
        raise ValueError("Supply sampling requires active_count, color, cluster_offset_m and remainder_slot")
    _validate_choices(choices)
    rng = np.random.default_rng(seed)
    exclusions = [
        _shift_rect(r, 0.0, choices["cluster_offset_m"]) for r in (*PairsLayout.PAIR_RECTS, PairsLayout.REMAINDER_RECT)
    ]
    xy = _scatter(rng, SUPPLY_RECT, 9, min_sep=SUPPLY_MIN_SEP_M, exclusions=exclusions)
    n = choices["active_count"]
    result = {
        **choices,
        "supply_xy_m": [list(p) for p in xy],
        "yaw_rad": rng.uniform(-math.pi, math.pi, n).tolist() + [0.0] * (9 - n),
    }
    return validate_pairs_options(result)
