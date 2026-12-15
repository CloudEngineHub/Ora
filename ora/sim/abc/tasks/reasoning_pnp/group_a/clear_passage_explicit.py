"""Authoritative, reproducible Clear Passage configuration and native reset."""

from __future__ import annotations

from copy import deepcopy
from itertools import combinations
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
from ora.sim.abc.tasks.reasoning_pnp.group_a.randomizers import ClearPassageRandomizer
from ora.sim.abc.tasks.reasoning_pnp.group_a.scene_builder import build_scene_xml
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    _joint_root,
    object_footprints,
    polygons_overlap,
)

ROLE_NAMES = ("support_30", "support_40", "support_50", "beam_120", "beam_160", "beam_200")
CONFIG_KEYS = {
    "support_heights_mm",
    "beam_length_mm",
    "opening_width_mm",
    "pad_half_width_mm",
    "pad_half_length_mm",
    "pad_x_m",
    "pad_y_m",
    "pad_yaw_deg",
    "role_colors",
    "pad_color",
    "supplies",
}


def _number(value: Any, name: str, low: float, high: float, *, integer: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if not low <= value <= high or (integer and int(value) != value):
        raise ValueError(f"{name} must be {'an integer' if integer else 'a number'} in [{low}, {high}]")
    return float(value)


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate exact selections without sampling, clamping, or substitution."""
    if not isinstance(config, dict) or set(config) != CONFIG_KEYS:
        raise ValueError(f"configuration requires exactly these fields: {sorted(CONFIG_KEYS)}")
    c = deepcopy(config)
    heights = c["support_heights_mm"]
    if not isinstance(heights, list) or not heights or any(h not in (30, 40, 50) for h in heights):
        raise ValueError("support_heights_mm must be a nonempty subset of [30, 40, 50]")
    if len(set(heights)) != len(heights) or heights != sorted(heights):
        raise ValueError(
            "support_heights_mm must be sorted and unique; each selected height supplies one block per pillar"
        )
    beam = c["beam_length_mm"]
    if beam not in (120, 160, 200):
        raise ValueError("beam_length_mm must be 120, 160, or 200")
    kind = (120, 160, 200).index(beam)
    allowed = [round(w * 1000) for w in layout.PASS_OPENING_WIDTHS[kind]]
    if c["opening_width_mm"] not in allowed:
        raise ValueError(f"{beam} mm beam requires opening_width_mm in {allowed}")
    half = (
        _number(c["pad_half_width_mm"], "pad_half_width_mm", 38, 74, integer=True) / 1000,
        _number(c["pad_half_length_mm"], "pad_half_length_mm", 77, 130, integer=True) / 1000,
    )
    if not layout._passage_fits(half, kind, c["opening_width_mm"] / 1000):
        raise ValueError("compiled pad must extend at least 17 mm beyond each end of the selected passage")
    xmin, xmax, ymin, ymax = layout.WORKSPACE_BOUNDS
    center = np.array(
        [
            _number(c["pad_x_m"], "pad_x_m", xmin, xmax),
            _number(c["pad_y_m"], "pad_y_m", ymin, ymax),
        ]
    )
    yaw = np.deg2rad(_number(c["pad_yaw_deg"], "pad_yaw_deg", -180, 180))
    extent = np.array([[abs(np.cos(yaw)), abs(np.sin(yaw))], [abs(np.sin(yaw)), abs(np.cos(yaw))]]) @ half
    if np.any(center - extent < [xmin, ymin]) or np.any(center + extent > [xmax, ymax]):
        raise ValueError("the entire rotated pad must fit inside x=[0.44,0.6675], y=[-0.40,0.40] metres")
    colors = c["role_colors"]
    if not isinstance(colors, dict) or set(colors) != set(ROLE_NAMES):
        raise ValueError(f"role_colors must assign every role: {ROLE_NAMES}")
    if len(set(colors.values())) != len(ROLE_NAMES) or any(
        color not in layout.PASS_PALETTE for color in colors.values()
    ):
        raise ValueError("the six role colors must be distinct members of the passage palette")
    active_colors = {colors[f"support_{h}"] for h in heights} | {colors[f"beam_{beam}"]}
    if c["pad_color"] not in layout.PASS_PALETTE or c["pad_color"] in active_colors:
        raise ValueError("pad_color must be a palette color not assigned to any required piece")
    supplies = c["supplies"]
    if not isinstance(supplies, dict) or set(supplies) != set(layout.PASS_JOINTS):
        raise ValueError("supplies must specify all nine native piece joints")
    for joint, pose in supplies.items():
        if not isinstance(pose, dict) or set(pose) != {"x_m", "y_m", "yaw_deg"}:
            raise ValueError(f"{joint} requires exactly x_m, y_m, yaw_deg")
        _number(pose["x_m"], joint + ".x_m", xmin, xmax)
        _number(pose["y_m"], joint + ".y_m", ymin, ymax)
        _number(pose["yaw_deg"], joint + ".yaw_deg", -180, 180)
    return c


def instance_from_config(config: dict[str, Any]) -> layout.Instance:
    """Build the native goal and prompt for a fully selected configuration."""
    c = validate_config(config)
    instance = layout.clear_passage_from_parameters(
        0,
        (c["pad_half_width_mm"] / 1000, c["pad_half_length_mm"] / 1000),
        [(30, 40, 50).index(h) for h in c["support_heights_mm"]],
        (120, 160, 200).index(c["beam_length_mm"]),
        c["opening_width_mm"] / 1000,
        (c["pad_x_m"], c["pad_y_m"]),
        np.deg2rad(c["pad_yaw_deg"]),
        [c["role_colors"][name] for name in ROLE_NAMES],
        c["pad_color"],
    )
    instance.goal["explicit_config"] = c
    return instance


def scene_xml_from_config(config: dict[str, Any]) -> str:
    """Compile selected pad geometry through the native scene builder."""
    c = validate_config(config)
    return build_scene_xml(
        layout.clear_passage_scene(pad_half=(c["pad_half_width_mm"] / 1000, c["pad_half_length_mm"] / 1000))
    )


def apply_config(model: mujoco.MjModel, data: mujoco.MjData, config: dict[str, Any]) -> RandomizationState:
    """Apply and certify exact selected supplies using native footprint constraints."""
    inst = instance_from_config(config)
    c = inst.goal["explicit_config"]
    if not np.allclose(model.geom("pass_patch_mark").size[:2], inst.goal["patch_half"], atol=1e-12, rtol=0):
        raise ValueError("compiled pad geometry does not match the selected configuration")
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    randomizer = ClearPassageRandomizer()
    randomizer.apply_scene(model, data, inst)
    states = {}
    for joint, half in zip(layout.PASS_JOINTS, layout.PASS_HALVES, strict=True):
        p = c["supplies"][joint]
        yaw = np.deg2rad(p["yaw_deg"])
        pose = {
            "pos": [p["x_m"], p["y_m"], layout.TABLE_TOP_Z + half[2]],
            "quat": [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))],
        }
        adr = int(model.joint(joint).qposadr[0])
        data.qpos[adr : adr + 7] = pose["pos"] + pose["quat"]
        states[joint] = pose
    mujoco.mj_forward(model, data)
    footprints = object_footprints(model, data, layout.PASS_JOINTS)
    pad = randomizer.destination_regions(inst)[0].vertices()
    xmin, xmax, ymin, ymax = layout.WORKSPACE_BOUNDS
    roots = {_joint_root(model, j)[0] for j in layout.PASS_JOINTS}
    obstacles = [
        _geom_footprint(model, data, int(g))
        for g in _collision_geoms(model)
        if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
    ]
    for joint, fps in footprints.items():
        for fp in fps:
            if np.any(fp.vertices < [xmin, ymin]) or np.any(fp.vertices > [xmax, ymax]):
                raise ValueError(f"{joint}: whole footprint must fit inside the native workspace")
            if polygons_overlap(fp.vertices, pad, clearance_m=randomizer.scatter_clearance_m):
                raise ValueError(f"{joint}: supply footprint must clear the pad by 5 mm")
            if any(_footprints_collide(fp, other, randomizer.scatter_clearance_m) for other in obstacles):
                raise ValueError(f"{joint}: supply must clear robot/fixture geometry by 5 mm")
    for first, second in combinations(layout.PASS_JOINTS, 2):
        if any(
            _footprints_collide(a, b, randomizer.scatter_clearance_m)
            for a in footprints[first]
            for b in footprints[second]
        ):
            raise ValueError(f"{first} and {second}: supply footprints must clear each other by 5 mm")
    xy = np.array([pose["pos"][:2] for pose in states.values()])
    if np.any(np.ptp(xy, axis=0) < randomizer.scatter_min_span):
        raise ValueError("supplies must span at least 100 mm along both X and Y")
    randomizer.finalize_instance(inst, states)
    randomizer._ensure_certified(model, inst)
    return randomizer.finalize_state(
        model, RandomizationState(seed=0, object_states=states, metadata=inst.to_metadata())
    )


def config_from_state(state: RandomizationState) -> dict[str, Any]:
    """Export all selected native task and reset-pose values for exact replay."""
    goal = state.metadata["goal"]
    if "explicit_config" in goal:
        return validate_config(goal["explicit_config"])
    config = {
        "support_heights_mm": goal["pillar_block_heights_mm"],
        "beam_length_mm": goal["beam_length_mm"],
        "opening_width_mm": round(goal["target_width_m"] * 1000),
        "pad_half_width_mm": round(goal["patch_half"][0] * 1000),
        "pad_half_length_mm": round(goal["patch_half"][1] * 1000),
        "pad_x_m": goal["patch_center"][0],
        "pad_y_m": goal["patch_center"][1],
        "pad_yaw_deg": float(np.rad2deg(goal["patch_yaw"])),
        "role_colors": dict(zip(ROLE_NAMES, goal["colors"], strict=True)),
        "pad_color": goal["pad_color"],
        "supplies": {
            j: {
                "x_m": p["pos"][0],
                "y_m": p["pos"][1],
                "yaw_deg": float(np.rad2deg(2 * np.arctan2(p["quat"][3], p["quat"][0]))),
            }
            for j, p in state.object_states.items()
        },
    }
    return validate_config(config)
