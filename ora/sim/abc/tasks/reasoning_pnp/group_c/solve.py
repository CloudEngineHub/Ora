"""Reference solvers for ``reasoning_pnp_c`` — a solvability witness, not the answer.

For a generated ``Instance`` each
solver returns one goal-satisfying set of free-joint placements (positions + yaw).
These certify that the sampled target is physically achievable with the declared
pool and drive the positive-case evaluator tests; they are never shown to a policy.

Unsolved objects keep their generated poses, so supply cubes stay in the supply,
and distractor / prefilled objects stay put — exactly what the evaluator's conservation
and undisturbed checks require.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._common import TABLE_TOP_Z
from ora.sim.abc.tasks.reasoning_pnp.group_c.common import CUBE_HALF_M
from ora.sim.abc.tasks.reasoning_pnp.group_c.layouts import Instance, _scatter

_CUBE_Z = TABLE_TOP_Z + CUBE_HALF_M
_CELL_INSET = 0.028  # cube half + clearance margin for full-footprint containment


def _rect_grid(
    rect: tuple[float, float, float, float], n: int, *, inset: float = _CELL_INSET
) -> list[tuple[float, float]]:
    x_lo, x_hi, y_lo, y_hi = rect
    x0, x1 = x_lo + inset, x_hi - inset
    y0, y1 = y_lo + inset, y_hi - inset
    if n <= 0:
        return []
    width = max(x1 - x0, 1e-6)
    height = max(y1 - y0, 1e-6)
    cols = max(1, int(round(math.sqrt(n * width / height))))
    rows = int(math.ceil(n / cols))
    xs = np.linspace(x0, x1, cols) if cols > 1 else np.array([(x0 + x1) / 2.0])
    ys = np.linspace(y0, y1, rows) if rows > 1 else np.array([(y0 + y1) / 2.0])
    pts: list[tuple[float, float]] = []
    for r in range(rows):
        for c in range(cols):
            if len(pts) >= n:
                break
            pts.append((float(xs[c]), float(ys[r])))
    return pts


def reference_placements(goal: dict[str, Any], instance: Instance) -> dict[str, tuple[float, float, float, float]]:
    """Return a goal-satisfying ``{joint: (x, y, z, yaw)}`` starting from the scatter."""

    placements = {j: tuple(p) for j, p in instance.placements.items()}
    kind = goal["kind"]
    solver = _SOLVERS[kind]
    solver(goal, placements)
    return placements


def _put(placements, joint, xy, z=_CUBE_Z, yaw=0.0):
    placements[joint] = (float(xy[0]), float(xy[1]), float(z), float(yaw))


def _s_quantity(goal, placements):
    active = list(goal["active_joints"])
    q = int(goal["target"])
    pts = _rect_grid(tuple(goal["result_rect"]), q)
    for j, xy in zip(active[:q], pts):
        _put(placements, j, xy)


def _s_split(goal, placements):
    active = list(goal["active_joints"])
    half = int(goal["target"])
    a = _rect_grid(tuple(goal["area_a"]), half)
    b = _rect_grid(tuple(goal["area_b"]), half)
    for j, xy in zip(active[:half], a):
        _put(placements, j, xy)
    for j, xy in zip(active[half : 2 * half], b):
        _put(placements, j, xy)


def _s_balance(goal, placements):
    active = list(goal["active_joints"])
    values = goal["values"]
    half = int(goal["target_half"])
    # backtracking subset that sums to half
    vals = [int(values[j]) for j in active]
    subset = _find_subset(vals, half)
    a_idx = set(subset)
    a_pts = _rect_grid(tuple(goal["area_a"]), len(subset))
    b_pts = _rect_grid(tuple(goal["area_b"]), len(active) - len(subset))
    ai = bi = 0
    for k, j in enumerate(active):
        if k in a_idx:
            _put(placements, j, a_pts[ai])
            ai += 1
        else:
            _put(placements, j, b_pts[bi])
            bi += 1


def _s_ten_frame(goal, placements):
    cells = [tuple(c) for c in goal["cells"]]
    prefilled = goal["prefilled_start"]
    occupied = {(round(v[0], 4), round(v[1], 4)) for v in prefilled.values()}
    empty = [c for c in cells if (round(c[0], 4), round(c[1], 4)) not in occupied]
    active = list(goal["active_joints"])  # All 12 pool cubes, including prefilled cubes
    prefilled_joints = set(goal["prefilled_joints"])
    fillers = [j for j in active if j not in prefilled_joints]
    for j, cell in zip(fillers, empty):
        _put(placements, j, cell)


def _s_array(goal, placements):
    cells = [tuple(c) for c in goal["cells"]]
    target = list(goal["target_cells"])
    active = list(goal["active_joints"])
    for j, ci in zip(active[: len(target)], target):
        _put(placements, j, cells[ci])


def _s_columns(goal, placements):
    red_marks = [tuple(m) for m in goal["red_marks"]]
    blue_marks = [tuple(m) for m in goal["blue_marks"]]
    color_by = goal["colors_by_joint"]
    active = list(goal["active_joints"])
    reds = [j for j in active if color_by.get(j) == "red"]
    blues = [j for j in active if color_by.get(j) == "blue"]
    m = min(len(reds), len(blues))
    for i in range(m):
        _put(placements, reds[i], red_marks[i])
        _put(placements, blues[i], blue_marks[i])
    surplus = reds[m:] if len(reds) > len(blues) else blues[m:]
    pts = _rect_grid(tuple(goal["result_rect"]), len(surplus))
    for j, xy in zip(surplus, pts):
        _put(placements, j, xy)


def _s_pairs(goal, placements):
    pair_marks = [[tuple(mk) for mk in pm] for pm in goal["pair_marks"]]
    active = list(goal["active_joints"])
    n_pairs = int(goal["n_pairs"])
    it = iter(active)
    for pi in range(n_pairs):
        for mk in pair_marks[pi]:
            _put(placements, next(it), mk)
    if int(goal["n_remainder"]) == 1:
        rect = tuple(goal["remainder_rect"])
        cx, cy = (rect[0] + rect[1]) / 2.0, (rect[2] + rect[3]) / 2.0
        _put(placements, next(it), (cx, cy))


def _s_divide(goal, placements):
    group_rects = [tuple(r) for r in goal["group_rects"]]
    active = list(goal["active_joints"])
    g = int(goal["group_size"])
    n_groups = int(goal["n_groups"])
    n_rem = int(goal["n_remainder"])
    it = iter(active)
    for gi in range(n_groups):
        pts = _rect_grid(group_rects[gi], g)
        for xy in pts:
            _put(placements, next(it), xy)
    if n_rem:
        pts = _rect_grid(tuple(goal["remainder_rect"]), n_rem)
        for xy in pts:
            _put(placements, next(it), xy)


def _s_order(goal, placements):
    delivery = tuple(goal["delivery_rect"])
    order = {str(k): int(v) for k, v in goal["order"].items()}
    color_by = goal["colors_by_joint"]
    prefilled = set(goal["prefilled_joints"])
    active = list(goal["active_joints"])
    supply = [j for j in active if j not in prefilled]
    # count prefilled per colour
    pre_count = {c: 0 for c in order}
    for j in prefilled:
        pre_count[color_by[j]] += 1
    # Place deficits around the actual sampled prefilled footprints.
    need = {c: order[c] - pre_count[c] for c in order}
    total_need = sum(max(v, 0) for v in need.values())
    x0, x1, y0, y1 = delivery
    free_pts = _scatter(
        np.random.default_rng(991),
        (x0 + _CELL_INSET, x1 - _CELL_INSET, y0 + _CELL_INSET, y1 - _CELL_INSET),
        total_need,
        min_sep=0.060,
        placed=[tuple(placements[j][:2]) for j in prefilled],
        min_span_xy=(0.0, 0.0),
    )
    pi = 0
    for c in order:
        picked = [j for j in supply if color_by.get(j) == c][: max(need[c], 0)]
        for j in picked:
            _put(placements, j, free_pts[pi])
            pi += 1


def _s_bar_length(goal, placements):
    target_mm = int(goal["target_mm"])
    lengths = {k: int(v) for k, v in goal["bar_lengths_mm"].items()}
    subset = _find_bar_subset(lengths, target_mm)
    y = float(goal["lane_start_y"])
    x = float(goal["lane_x"])
    half_h = float(goal["bar_half_h"])
    for joint in subset:
        half_len = lengths[joint] / 2000.0
        placements[joint] = (x, y + half_len, TABLE_TOP_Z + half_h, math.pi / 2)
        y += 2 * half_len


# ---- small combinatorial helpers ------------------------------------------


def _find_subset(values: list[int], target: int) -> list[int]:
    """Return indices of a subset of ``values`` summing to ``target`` (DP backtrack)."""

    n = len(values)
    reachable = [set() for _ in range(n + 1)]
    reachable[0].add(0)
    for i in range(n):
        for s in reachable[i]:
            reachable[i + 1].add(s)
            reachable[i + 1].add(s + values[i])
    if target not in reachable[n]:
        raise ValueError(f"no subset of {values} sums to {target}")
    idx: list[int] = []
    s = target
    for i in range(n, 0, -1):
        if s - values[i - 1] in reachable[i - 1] and values[i - 1] <= s:
            idx.append(i - 1)
            s -= values[i - 1]
    return sorted(idx)


def _find_bar_subset(lengths: dict[str, int], target_mm: int) -> list[str]:
    from itertools import combinations

    joints = list(lengths)
    for r in (2, 3):
        for combo in combinations(joints, r):
            if sum(lengths[j] for j in combo) == target_mm:
                return list(combo)
    raise ValueError(f"no 2-3 bar subset sums to {target_mm}")


_SOLVERS = {
    "quantity": _s_quantity,
    "split": _s_split,
    "balance": _s_balance,
    "ten_frame": _s_ten_frame,
    "array": _s_array,
    "columns": _s_columns,
    "pairs": _s_pairs,
    "divide": _s_divide,
    "order": _s_order,
    "bar_length": _s_bar_length,
}


__all__ = ["reference_placements", "_CUBE_Z"]
