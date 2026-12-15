"""Exact, validated Same Area configurations for native episode generation."""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_d.common import item_color_sets


def schema() -> dict[str, Any]:
    """Return every categorical choice and the numeric coordinate envelopes."""
    from . import task_053_same_area as task

    return {
        "shapes": {name: list(cells) for name, cells in task._SHAPES.items()},
        "shape_pairs": list(task._SHAPE_PAIRS),
        "colors": [colors[0] for colors in item_color_sets(1, exclude=("green", "amber"))],
        "bounds": list(task.SUPPLY_BOUNDS),
        "shape_y_window": list(task._Y_WINDOW),
        "pitch": task._PITCH,
        "half": list(task._BLOCK_HALF),
        "minimum_shape_gap": task._MIN_SHAPE_GAP,
        "shape_gap_measurement": "world-Y gap between the closest 38 mm cell edges of the lower and upper shapes",
        "baseline_shape_layout": {
            "source_shape": task._BASELINE_SHAPE_PAIR[0],
            "target_shape": task._BASELINE_SHAPE_PAIR[1],
            "source_sites": [list(site) for site in task._GRID_SITES],
            "target_sites": [list(site) for site in task._ROW_SITES],
            "lower_shape": "target",
            "edge_gap_m": min(y for _, y in task._GRID_SITES) - max(y for _, y in task._ROW_SITES) - task._CELL,
        },
        "clearance": task.Randomizer.scatter_clearance_m,
        "minimum_supply_span": list(task.Randomizer.scatter_min_span),
        "yaw_range": [-float(np.pi), float(np.pi)],
    }


def layout(options: dict[str, Any]) -> tuple[list, list]:
    """Validate exact options and construct the selected six-cell site arrays."""
    from . import task_053_same_area as task

    keys = {"source_shape", "target_shape", "lower_shape", "color", "supply"}
    keys |= {f"{role}_{field}" for role in ("source", "target") for field in ("flip_x", "flip_y", "x", "y")}
    if not isinstance(options, dict) or set(options) != keys:
        raise ValueError(f"Configuration must contain exactly {sorted(keys)}")
    if (options["source_shape"], options["target_shape"]) not in task._SHAPE_PAIRS:
        raise ValueError("Source and target must be a supported distinct shape pair that fits the Y window")
    if options["color"] not in schema()["colors"]:
        raise ValueError("Block color must be a native item color distinguishable from green and amber")
    if options["lower_shape"] not in ("source", "target"):
        raise ValueError("lower_shape must be source or target")
    arrays = []
    for role in ("source", "target"):
        cells = task._SHAPES[options[f"{role}_shape"]]
        nx, ny = task._extent(cells)
        for axis in ("x", "y"):
            if type(options[f"{role}_flip_{axis}"]) is not bool:
                raise ValueError(f"{role}_flip_{axis} must be a boolean")
        xy = np.asarray([options[f"{role}_{axis}"] for axis in ("x", "y")], dtype=float)
        if not np.isfinite(xy).all():
            raise ValueError("Shape coordinates must be finite")
        mirrored = [
            (nx - 1 - i if options[f"{role}_flip_x"] else i, ny - 1 - j if options[f"{role}_flip_y"] else j)
            for i, j in cells
        ]
        sites = xy + task._PITCH * np.asarray(sorted(mirrored, key=lambda c: (c[1], c[0])))
        lower, upper = sites.min(axis=0) - task._BLOCK_HALF[:2], sites.max(axis=0) + task._BLOCK_HALF[:2]
        if np.any(lower < [task.SUPPLY_BOUNDS[0] - 1e-12, task._Y_WINDOW[0] - 1e-12]) or np.any(
            upper > [task.SUPPLY_BOUNDS[1] + 1e-12, task._Y_WINDOW[1] + 1e-12]
        ):
            raise ValueError(f"{role} whole shape must fit X {task.SUPPLY_BOUNDS[:2]} and Y {task._Y_WINDOW}")
        arrays.append(sites)
    low, high = arrays if options["lower_shape"] == "source" else arrays[::-1]
    edge_gap = high[:, 1].min() - low[:, 1].max() - task._CELL
    baseline = (
        (options["source_shape"], options["target_shape"]) == task._BASELINE_SHAPE_PAIR
        and options["lower_shape"] == "target"
        and np.allclose(arrays[0], task._GRID_SITES, atol=1e-12, rtol=0)
        and np.allclose(arrays[1], task._ROW_SITES, atol=1e-12, rtol=0)
    )
    if edge_gap < task._MIN_SHAPE_GAP - 1e-12 and not baseline:
        raise ValueError(
            "Selected lower/upper shapes require at least 0.08 m between their cell edges along world Y; "
            "only the exact canonical baseline site layout retains its 0.062 m gap"
        )
    if (
        not isinstance(options["supply"], (list, tuple))
        or len(options["supply"]) != 6
        or any(not isinstance(p, dict) or set(p) != {"x", "y", "yaw"} for p in options["supply"])
    ):
        raise ValueError("Supply requires six complete x/y/yaw mappings")
    supply = np.asarray([[p[axis] for axis in ("x", "y", "yaw")] for p in options["supply"]], dtype=float)
    if supply.shape != (6, 3) or not np.isfinite(supply).all() or np.any(np.abs(supply[:, 2]) > np.pi):
        raise ValueError("Supply requires six finite x/y/yaw triples; yaw must be in [-pi, pi]")
    return arrays[0].tolist(), arrays[1].tolist()


def from_state(state: RandomizationState) -> dict[str, Any]:
    """Export a randomized native episode to exact controls without a seed search."""
    from . import task_053_same_area as task

    goal = state.metadata["goal"]
    result = {"source_shape": goal["source_shape"], "target_shape": goal["target_shape"]}
    for role, field in (("source", "grid_sites"), ("target", "row_sites")):
        sites = np.asarray(goal[field])
        origin = sites.min(axis=0)
        result.update({f"{role}_x": float(origin[0]), f"{role}_y": float(origin[1])})
        cells = task._SHAPES[result[f"{role}_shape"]]
        nx, ny = task._extent(cells)
        actual = {tuple(c) for c in np.rint((sites - origin) / task._PITCH).astype(int)}
        for fx, fy in product((False, True), repeat=2):
            if {(nx - 1 - x if fx else x, ny - 1 - y if fy else y) for x, y in cells} == actual:
                result.update({f"{role}_flip_x": fx, f"{role}_flip_y": fy})
                break
    result["lower_shape"] = "source" if result["source_y"] < result["target_y"] else "target"
    result["color"] = goal["object_colors"][task.BLOCK_JOINTS[0]]
    result["supply"] = [
        {"x": p["pos"][0], "y": p["pos"][1], "yaw": float(2 * np.arctan2(p["quat"][3], p["quat"][0]))}
        for p in (state.object_states[j] for j in task.BLOCK_JOINTS)
    ]
    return result


def randomize_exact(randomizer, model, data, seed: int, options: dict[str, Any]) -> RandomizationState:
    """Generate an exact episode after native footprint and reference validation."""
    from ora.sim.abc.tasks.reasoning_pnp.group_d.explicit_reset import apply_explicit_instance

    from . import task_053_same_area as task

    inst = task.instance(seed, options=options)
    states = {
        joint: task.pose(p["x"], p["y"], task.z_on_table(task._BLOCK_HALF[2]), yaw=p["yaw"])
        for joint, p in zip(task.BLOCK_JOINTS, options["supply"], strict=True)
    }
    return apply_explicit_instance(randomizer, model, data, inst, states, metadata={"resolved_options": options})
