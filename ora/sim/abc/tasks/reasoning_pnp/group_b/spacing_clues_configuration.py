"""Deterministic explicit configurations for the spacing-clue native task."""

from __future__ import annotations

from copy import copy, deepcopy
from itertools import combinations
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp import protocol as P
from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C
from ora.sim.abc.tasks.reasoning_pnp.group_b import task_035_arrange_with_spacing_clues as T

FIELDS = {
    "color_labels",
    "reference_order",
    "endpoint_index",
    "mandatory_pair",
    "additional_pairs",
    "row_flipped",
    "row_tilt_degrees",
    "row_offset_m",
    "object_poses",
}
PAIRS = tuple(combinations(T.COLORS, 2))


def _vector(value: Any, size: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain {size} finite numbers")
    return result


def validate_configuration(configuration: dict[str, Any]) -> dict[str, Any]:
    """Validate the complete explicit configuration without changing a scene."""
    c = deepcopy(configuration)
    if not isinstance(c, dict) or set(c) != FIELDS:
        raise ValueError(f"configuration must contain exactly {sorted(FIELDS)}")
    labels = c["color_labels"]
    if not isinstance(labels, dict) or set(labels) != set(T.COLORS):
        raise ValueError("color_labels must name all five logical cubes")
    if len(set(labels.values())) != 5 or not set(labels.values()) <= set(C.DISTINCT_HUES):
        raise ValueError("five distinct visible hues are required from the native candidate palette")
    C.require_compatible_hues(labels.values())
    order = c["reference_order"]
    if not isinstance(order, list) or len(order) != 5 or set(order) != set(T.COLORS):
        raise ValueError("reference_order must be a permutation of all five logical cubes")
    if type(c["endpoint_index"]) is not int or c["endpoint_index"] not in (0, 4):
        raise ValueError("endpoint_index must be 0 or 4 (positions 1 or 5)")
    if type(c["mandatory_pair"]) is not int or c["mandatory_pair"] not in (0, 1):
        raise ValueError("mandatory_pair must be 0 for positions 1/4 or 1 for positions 2/5")
    extra = c["additional_pairs"]
    if not isinstance(extra, list) or len(extra) not in (1, 2):
        raise ValueError("select one or two additional pairs")
    if any(tuple(pair) not in PAIRS for pair in extra) or len({tuple(pair) for pair in extra}) != len(extra):
        raise ValueError("additional_pairs must be distinct canonical logical pairs")
    if type(c["row_flipped"]) is not bool:
        raise ValueError("row_flipped must be a boolean")
    tilt = _vector([c["row_tilt_degrees"]], 1, "row_tilt_degrees")[0]
    if not -10 <= tilt <= 10:
        raise ValueError("row tilt must be between -10 and 10 degrees")
    offset = _vector(c["row_offset_m"], 2, "row_offset_m")
    if not (-0.025 <= offset[0] <= 0.025 and -0.05 <= offset[1] <= 0.05):
        raise ValueError("row offset must be X within ±0.025 m and Y within ±0.05 m")
    poses = c["object_poses"]
    if not isinstance(poses, dict) or set(poses) != set(T.COLORS):
        raise ValueError("object_poses must name every logical cube")
    for name, pose in poses.items():
        if not isinstance(pose, dict) or set(pose) != {"xy_m", "yaw_degrees"}:
            raise ValueError(f"{name}: pose must contain xy_m and yaw_degrees")
        xy = _vector(pose["xy_m"], 2, f"{name}.xy_m")
        yaw = _vector([pose["yaw_degrees"]], 1, f"{name}.yaw_degrees")[0]
        if not (C.TABLE_BOUNDS[0] <= xy[0] <= C.TABLE_BOUNDS[1] and C.TABLE_BOUNDS[2] <= xy[1] <= C.TABLE_BOUNDS[3]):
            raise ValueError(f"{name}: cube centre outside native table sampling bounds")
        if not -180 <= yaw <= 180:
            raise ValueError(f"{name}: yaw must be between -180 and 180 degrees")
    return c


def configuration_from_state(state: RandomizationState) -> dict[str, Any]:
    """Export all implemented reset choices from a native seeded episode."""
    if "configuration" in state.metadata:
        return deepcopy(state.metadata["configuration"])
    g = state.metadata["goal"]
    inverse = {v: k for k, v in g["color_labels"].items()}
    pairs = []
    for clue in g["clues"][2:]:
        pair = {inverse[clue["a"]], inverse[clue["b"]]}
        pairs.append(list(next(p for p in PAIRS if set(p) == pair)))
    centers = np.asarray(list(g["slot_centers"].values()))
    poses = {}
    for piece in T.PIECES:
        pose = state.object_states[piece.joint]
        poses[piece.attrs["color"]] = {
            "xy_m": pose["pos"][:2],
            "yaw_degrees": float(np.rad2deg(2 * np.arctan2(pose["quat"][3], pose["quat"][0]))),
        }
    return {
        "color_labels": deepcopy(g["color_labels"]),
        "reference_order": T.generate_clues(state.seed)[0],
        "endpoint_index": g["clues"][0]["index"],
        "mandatory_pair": (int(state.seed) // 2) % 2,
        "additional_pairs": pairs,
        "row_flipped": g["row_flipped"],
        "row_tilt_degrees": float(np.rad2deg(C.wrap_angle(g["row_yaw"] - (np.pi if g["row_flipped"] else 0)))),
        "row_offset_m": (centers.mean(axis=0) - [0.585, 0]).tolist(),
        "object_poses": poses,
    }


def _validate_layout(model: Any, data: Any, goal: dict[str, Any]) -> None:
    joints = [p.joint for p in T.PIECES]
    footprints = P.object_footprints(model, data, joints)
    roots = {P._joint_root(model, joint)[0] for joint in joints}
    obstacles = [
        P._geom_footprint(model, data, int(g))
        for g in P._collision_geoms(model)
        if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
    ]
    regions = [P.Region(tuple(xy), (0.055, 0.055), goal["row_yaw"]).vertices() for xy in goal["slot_centers"].values()]
    placed = []
    for joint, shapes in footprints.items():
        for fp in shapes:
            v = fp.vertices
            if not np.all((v[:, 0] >= 0.46) & (v[:, 0] <= 0.65) & (v[:, 1] >= -0.45) & (v[:, 1] <= 0.45)):
                raise ValueError(f"{joint}: whole cube footprint must remain inside native table bounds")
            if any(P.polygons_overlap(v, r, clearance_m=0.01) for r in regions):
                raise ValueError(
                    f"{joint}: reset footprint overlaps a destination exclusion region or its 10 mm clearance"
                )
            if any(P._footprints_collide(fp, other, 0.01) for other in (*obstacles, *placed)):
                raise ValueError(f"{joint}: reset needs 10 mm clearance from other cubes and fixtures")
        placed.extend(shapes)
    xy = np.asarray([data.qpos[C.free_joint_adr(model, j) : C.free_joint_adr(model, j) + 2] for j in joints])
    if np.any(np.ptp(xy, axis=0) < 0.1):
        raise ValueError("reset cube centres must span at least 100 mm in both X and Y")


def preflight_configuration(randomizer: Any, configuration: dict[str, Any], *, keep_arm_state: bool = False) -> None:
    """Validate a bound reset against its prospective complete robot pose."""
    env = randomizer._env_ref
    if env is None:
        raise RuntimeError("Spacing Clues reset preflight requires a bound native environment")
    candidate = copy(env.model)
    staged = mujoco.MjData(candidate)
    if keep_arm_state:
        for name, values in env._get_reset_robot_qpos().items():
            staged.qpos[env._robot_qpos_slices[name]] = values
    else:
        env._write_policy_qpos(staged.qpos, env.get_init_q().astype(np.float32, copy=True))
    _stage_explicit(candidate, staged, configuration)


def generate_explicit(model: Any, data: Any, configuration: dict[str, Any]) -> RandomizationState:
    """Validate an exact reset on private state before changing the live scene.

    Explicit controls decouple choices otherwise coupled by the seed. Additional
    clue counts still derive from the chosen reference order. No choices resample.
    """
    candidate_model = copy(model)
    candidate_data = mujoco.MjData(candidate_model)
    mujoco.mj_copyData(candidate_data, candidate_model, data)
    state = _stage_explicit(candidate_model, candidate_data, configuration)
    for field in state.metadata["model_state"]:
        getattr(model, field)[:] = getattr(candidate_model, field)
    mujoco.mj_copyData(data, model, candidate_data)
    return state


def _stage_explicit(model: Any, data: Any, configuration: dict[str, Any]) -> RandomizationState:
    """Build and validate an explicit episode using the candidate model and data."""
    c = validate_configuration(configuration)
    labels, order = c["color_labels"], c["reference_order"]
    pos = {name: i for i, name in enumerate(order)}
    i, j = ((0, 3), (1, 4))[c["mandatory_pair"]]
    clues = [
        {"type": "endpoint", "a": order[c["endpoint_index"]], "index": c["endpoint_index"]},
        {"type": "between", "a": order[i], "b": order[j], "count": 2},
    ]
    for a, b in c["additional_pairs"]:
        if pos[a] > pos[b]:
            a, b = b, a
        clues.append({"type": "between", "a": a, "b": b, "count": abs(pos[a] - pos[b]) - 1})
    meta = T.build_instance(0)
    g = meta["goal"]
    g.update(clues=T.labelled_clues(clues, labels), color_labels=labels, row_flipped=c["row_flipped"])
    yaw = float(C.wrap_angle(np.deg2rad(c["row_tilt_degrees"]) + (np.pi if c["row_flipped"] else 0)))
    nominal = np.asarray([s.center_xy for s in T.ROW_SLOTS])
    pivot = nominal.mean(axis=0)
    rotation = np.asarray([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    centers = (nominal - pivot) @ rotation.T + pivot + np.asarray(c["row_offset_m"])
    g["slot_centers"] = {s.name: xy.tolist() for s, xy in zip(T.ROW_SLOTS, centers, strict=True)}
    g["row_yaw"] = yaw
    g["marker_bodies"] = C.marker_bodies_from_centers(g["slot_centers"])
    g["marker_quats"] = {C.marker_body_name(s.name): C.yaw_quat(yaw) for s in T.ROW_SLOTS}
    g["max_drift_m"] = 0.004
    meta.pop("_recolor")
    meta["prompt"] = T.build_prompt(g["clues"], [labels[k] for k in T.COLORS])
    meta["configuration"] = c
    meta["generation_mode"] = "explicit"
    C.recolor_blocks(model, {f"s35_{k}m": labels[k] for k in T.COLORS})
    C.apply_marker_bodies(model, g["marker_bodies"])
    C.apply_marker_quats(model, g["marker_quats"])
    objects = {
        p.joint: {
            "pos": [*c["object_poses"][p.attrs["color"]]["xy_m"], C.TABLE_TOP_Z + 0.019],
            "quat": C.yaw_quat(np.deg2rad(c["object_poses"][p.attrs["color"]]["yaw_degrees"])),
        }
        for p in T.PIECES
    }
    C.apply_object_poses(model, data, objects)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    _validate_layout(model, data, g)
    by_color = {p.attrs["color"]: p for p in T.PIECES}
    meta["reference_poses"] = C.oriented_slot_reference(
        [by_color[k] for k in order], T.ROW_SLOTS, g["slot_centers"], yaw
    )
    C.record_sampled_attributes(g, model=model, pieces=T.PIECES, seed=0, prompt=meta["prompt"])
    return P.ReasoningSceneRandomizer().finalize_state(
        model, RandomizationState(seed=0, object_states=objects, metadata=meta)
    )
