"""Deterministic explicit configurations for native team allocation episodes."""

from copy import deepcopy
from itertools import combinations

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_d.common import (
    SUPPLY_BOUNDS,
    WIDE_ITEM_PALETTE,
    item_color_sets,
    pose,
)


def validate_configuration(configuration: dict) -> dict:
    """Validate every explicit dimension without sampling or changing its value."""
    keys = {
        "colors",
        "order_a",
        "order_b",
        "team_a_marker_color",
        "upper_marker_color",
        "marker_centers",
        "marker_halves",
        "supply",
    }
    if set(configuration) != keys:
        raise ValueError(f"configuration keys must be exactly {sorted(keys)}")
    config = deepcopy(configuration)
    colors = config["colors"]
    valid = item_color_sets(3, exclude=("green", "purple"), palette=WIDE_ITEM_PALETTE)
    if len(colors) != 3 or not any(set(colors) == set(option) for option in valid):
        raise ValueError("colors must be three distinct, look-alike-free stock colors excluding marker colors")
    for team, capacity in (("order_a", 3), ("order_b", 4)):
        order = config[team]
        if len(order) != 3 or any(type(n) is not int or n < 0 for n in order) or not 1 <= sum(order) <= capacity:
            raise ValueError(f"{team} must have three nonnegative integer counts, total 1–{capacity}")
    total = np.asarray(config["order_a"]) + config["order_b"]
    if np.any(total > [3, 2, 3]) or sum(total) > 7:
        raise ValueError("orders exceed stock (3,2,3) or leave no surplus")
    for key in ("team_a_marker_color", "upper_marker_color"):
        if config[key] not in ("green", "purple"):
            raise ValueError(f"{key} must be green or purple")
    for key in ("marker_halves", "marker_centers"):
        if set(config[key]) != {"green", "purple"}:
            raise ValueError(f"{key} must specify green and purple")
    for color in ("green", "purple"):
        half = np.asarray(config["marker_halves"][color], dtype=float)
        center = np.asarray(config["marker_centers"][color], dtype=float)
        if (
            half.shape != (2,)
            or not np.isfinite(half).all()
            or np.any(half < [0.085, 0.060])
            or np.any(half > [0.120, 0.080])
            or not np.allclose(half * 1000, np.round(half * 1000), rtol=0, atol=1e-9)
        ):
            raise ValueError("marker half-sizes require integer millimetres: X 85–120, Y 60–80")
        lo, hi = (0.17, 0.23) if color == config["upper_marker_color"] else (-0.06, -0.015)
        if (
            center.shape != (2,)
            or not np.isfinite(center).all()
            or not lo <= center[1] <= hi
            or not (0.40 + half[0] <= center[0] <= 0.65 - half[0])
        ):
            raise ValueError(
                f"{color} centre outside native region bounds: X [{0.40 + half[0]}, {0.65 - half[0]}], Y [{lo}, {hi}]"
            )
    supply = np.asarray(config["supply"], dtype=float)
    if supply.shape != (8, 3) or not np.isfinite(supply).all() or np.any(abs(supply[:, 2]) > np.pi):
        raise ValueError("supply must be eight finite [x metres, y metres, yaw radians] triples; yaw in [-pi,pi]")
    if np.any(np.ptp(supply[:, :2], axis=0) < 0.10):
        raise ValueError("supply must span at least 100 mm on each axis")
    return config


def scene_xml(configuration: dict) -> str:
    """Compile-time scene description for the exact requested marker sizes."""
    from ora.sim.abc.tasks.reasoning_pnp.group_d import task_060_allocate_teams as task

    config = validate_configuration(configuration)
    return task.build_scene_xml(
        task._scene(tuple(config["marker_halves"]["green"]), tuple(config["marker_halves"]["purple"]))
    )


def randomize_explicit(model: mujoco.MjModel, data: mujoco.MjData, configuration: dict) -> RandomizationState:
    """Apply and certify a fully specified native episode, rejecting invalid geometry."""
    from ora.sim.abc.tasks.reasoning_pnp.group_d import task_060_allocate_teams as task
    from ora.sim.abc.tasks.reasoning_pnp.protocol import (
        _collision_geoms,
        _footprints_collide,
        _geom_footprint,
        _joint_root,
        polygons_overlap,
    )

    config = validate_configuration(configuration)
    inst = task.instance(0, configuration=config)
    if any(
        not np.allclose(task._compiled_halves(model)[color], config["marker_halves"][color])
        for color in ("green", "purple")
    ):
        raise ValueError("compiled marker sizes do not match explicit configuration")
    randomizer = task.Randomizer()
    randomizer.apply_scene(model, data, inst)
    states = {}
    roots = set()
    for joint, (x, y, yaw) in zip(task.CUBE_JOINTS, config["supply"], strict=True):
        root, adr = _joint_root(model, joint)
        roots.add(root)
        states[joint] = pose(x, y, task.z_on_table(task._CUBE_HALF[2]), yaw=yaw)
        data.qpos[adr : adr + 7] = [*states[joint]["pos"], *states[joint]["quat"]]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    geoms = _collision_geoms(model)
    geom_roots = model.body_rootid[model.geom_bodyid]
    footprints = [_geom_footprint(model, data, int(g)) for g in geoms if int(geom_roots[g]) in roots]
    obstacles = [_geom_footprint(model, data, int(g)) for g in geoms if int(geom_roots[g]) not in roots]
    xmin, xmax, ymin, ymax = SUPPLY_BOUNDS
    regions = [region.vertices() for region in randomizer.destination_regions(inst)]
    # Account for floating-point corner transforms at exact user-selected bounds.
    rounding = 16 * np.finfo(np.float64).eps
    for fp in footprints:
        if not np.all(
            (fp.vertices[:, 0] >= xmin - rounding)
            & (fp.vertices[:, 0] <= xmax + rounding)
            & (fp.vertices[:, 1] >= ymin - rounding)
            & (fp.vertices[:, 1] <= ymax + rounding)
        ):
            raise ValueError("supply footprint outside X=[.40,.65], Y=[-.42,.42] m")
        if any(polygons_overlap(fp.vertices, region, clearance_m=0.005) for region in regions):
            raise ValueError("supply footprint intersects a destination or its 5 mm clearance")
        if any(_footprints_collide(fp, obstacle, 0.005) for obstacle in obstacles):
            raise ValueError("supply footprint intersects a fixed fixture or its 5 mm clearance")
    if any(_footprints_collide(a, b, 0.005) for a, b in combinations(footprints, 2)):
        raise ValueError("supply footprints overlap or violate 5 mm clearance")
    # Surplus must remain where the explicit reset placed it in the certified solution.
    to_a, to_b = task._fulfilment_indices(
        dict(zip(task._ORDER_COLORS, config["order_a"], strict=True)),
        dict(zip(task._ORDER_COLORS, config["order_b"], strict=True)),
    )
    for index, joint in enumerate(task.CUBE_JOINTS):
        if index not in to_a + to_b:
            inst.reference_poses[joint] = deepcopy(states[joint])
    randomizer._ensure_certified(model, inst)
    metadata = inst.to_metadata()
    metadata["explicit_configuration"] = config
    return randomizer.finalize_state(model, RandomizationState(seed=0, object_states=states, metadata=metadata))
