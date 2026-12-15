"""Identify the Only Matching Block.

Six boxes of different shapes and distinct colours scatter outside a green answer
pad. A flat square clue swatch, welded beside the pad, shows one colour; exactly
one box has that colour. The prompt never names it: the robot must match the
swatch to the boxes and move only that box onto the pad. The other five must stay
upright on the table within 20 mm of their applied reset positions.

Seed diversity: six distinct colours selected from ten candidates, which box is the target, the pad's position
and rotation, and the side of the pad the swatch sits on vary per seed. Object
colours exclude green. Marker poses and object/swatch materials are written into
the compiled scene at reset, within fixed topology.

Scene variants: ``Randomizer.scene_xml(seed)`` compiles six new box shapes (whole
millimetre half-extents). The randomizer reads the compiled shapes back from the
model, so the reference and scoring always use the rendered geometry.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_f.castle_route import PIECE_PALETTE
from ora.sim.abc.tasks.reasoning_pnp.group_f.common import (
    COLORS,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    Region,
    SceneDef,
    TaskRandomizer,
    fully_inside_rect,
    on_table,
    pose,
    region_marker,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_f.scene_builder import build_scene_xml
from ora.sim.abc.tasks.reasoning_pnp.placement_reward import footprint_credit, footprint_overhang

STEM = "identify_matching"
NAME = f"reasoning_pnp_f_{STEM}"

_N = 6
_HALVES = (
    (0.020, 0.020, 0.020),
    (0.018, 0.018, 0.028),
    (0.030, 0.018, 0.016),
    (0.026, 0.018, 0.018),
    (0.026, 0.026, 0.013),
    (0.016, 0.016, 0.016),
)
# Scene-variant half-extent ranges in whole millimetres. The narrow side stays
# graspable and the largest footprint half-diagonal (40 mm) fits the rotated pad.
_VARIANT_HX_MM = (16, 30)
_VARIANT_HY_MM = (16, 26)
_VARIANT_HZ_MM = (13, 28)
_MASS = 0.05
_PALETTE = (
    "red",
    "cyan",
    "blue",
    "amber",
    "purple",
    "slate",
    *(c for c in PIECE_PALETTE if c not in {"red", "cyan", "blue", "amber", "purple", "green"}),
)

_ANSWER_XY = (0.55, 0.00)
_ANSWER_HALF = (0.05, 0.05)
_ANSWER_X = (0.515, 0.585)
_ANSWER_Y = (-0.10, 0.10)
_REFERENCE_SUPPLY = tuple((x, y) for y in (-0.24, 0.24) for x in (0.49, 0.55, 0.61))

# Flat clue swatch beside the pad; its centre sits 100 mm to one side of the pad
# centre, clear of the pad at any rotation.
_CLUE_BODY = f"s30f_{STEM}_clue"
_CLUE_HALF = (0.018, 0.018, 0.001)
_CLUE_OFFSET_Y = 0.10

MOVABLE_JOINTS = tuple(f"s30f_{STEM}_b{k}_joint" for k in range(_N))
_MOVABLE_BODIES = tuple(f"s30f_{STEM}_b{k}" for k in range(_N))
_ANSWER_BODY = f"s30f_marker_{STEM}_answer"

_START_TOL = 0.02
_UPRIGHT_COS = float(np.cos(np.deg2rad(15.0)))
_REFERENCE_SETTLE_SECONDS = 1.0
_MAX_DRIFT_M = 0.003


def quat_to_mat(quats: np.ndarray) -> np.ndarray:
    """Rotation matrices ``(N, 3, 3)`` of unit ``(w, x, y, z)`` quaternions ``(N, 4)``."""

    q = np.asarray(quats, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
        ],
        axis=-2,
    )


def _variant_halves(seed: int) -> tuple[tuple[float, float, float], ...]:
    rng = random.Random(98_900 + int(seed))
    halves = set()
    while len(halves) < _N:
        halves.add(tuple(rng.randint(*r) / 1000.0 for r in (_VARIANT_HX_MM, _VARIANT_HY_MM, _VARIANT_HZ_MM)))
    ordered = sorted(halves)
    rng.shuffle(ordered)
    return tuple(ordered)


def _scene(seed: int | None = None) -> SceneDef:
    """Return the registry scene, or the variant with the seed's six box shapes."""

    halves = _HALVES if seed is None else _variant_halves(seed)
    boxes = [Box(_MOVABLE_BODIES[k], MOVABLE_JOINTS[k], halves[k], "", _MASS, _REFERENCE_SUPPLY[k]) for k in range(_N)]
    boxes.append(Box(_CLUE_BODY, None, _CLUE_HALF, "", _MASS, (_ANSWER_XY[0], _ANSWER_XY[1] + _CLUE_OFFSET_Y)))
    markers = region_marker(f"{STEM}_answer", _ANSWER_XY, _ANSWER_HALF, "green")
    return SceneDef(STEM, f"yam_reasoning_pnp_f_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def _sample(seed: int) -> dict[str, Any]:
    rng = random.Random(98_000 + int(seed))
    colors = rng.sample(_PALETTE, _N)
    target = rng.randrange(_N)
    pad_rng = random.Random(98_500 + int(seed))
    answer = [pad_rng.uniform(*_ANSWER_X), pad_rng.uniform(*_ANSWER_Y)]
    yaw = pad_rng.uniform(0.0, np.pi / 2)
    clue_side = random.Random(98_700 + int(seed)).choice((1.0, -1.0))
    return {"colors": colors, "target": target, "answer": answer, "answer_yaw": yaw, "clue_side": clue_side}


def instance(
    seed: int, halves: tuple[tuple[float, float, float], ...] = _HALVES, *, configuration: dict[str, Any] | None = None
) -> Instance:
    """Build the episode for ``seed`` with the compiled box half-extents.

    Args:
        seed: Episode seed.
        halves: Compiled half-extents of the six boxes, in ``MOVABLE_JOINTS`` order.
        configuration: Complete explicit configuration, validated before use.

    Returns:
        The seeded instance.
    """

    halves = [[float(v) for v in h] for h in halves]
    s = _sample(seed)
    if configuration is not None:
        from ora.sim.abc.tasks.reasoning_pnp.group_f.identify_matching_config import validate_configuration

        configuration = validate_configuration(configuration)
        if not np.allclose(halves, np.asarray(configuration["halves_mm"]) / 1000, rtol=0, atol=1e-9):
            raise ValueError("Explicit dimensions must match the compiled scene half-extents")
        s = {**configuration, "answer": configuration["answer_xy"]}
    colors = s["colors"]
    target = s["target"]
    starts = _REFERENCE_SUPPLY if configuration is None else configuration["supply_xy"]
    answer = s["answer"]
    yaw = s["answer_yaw"]
    clue_xy = [answer[0], answer[1] + s["clue_side"] * _CLUE_OFFSET_Y]

    ref: dict[str, dict[str, list[float]]] = {}
    for k in range(_N):
        z = z_on_table(halves[k][2])
        if k == target:
            ref[MOVABLE_JOINTS[k]] = pose(answer[0], answer[1], z, yaw=yaw)
        else:
            ref[MOVABLE_JOINTS[k]] = pose(starts[k][0], starts[k][1], z)

    prompt = (
        "Exactly one block has the same colour as the flat square clue swatch "
        f"{'left' if s['clue_side'] > 0 else 'right'} of the green answer pad. "
        "Move that block onto the green pad. Leave the other five blocks upright exactly where they are. "
        "Let go so it rests on the pad."
    )
    goal = {
        "kind": "identify_matching",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "colors": list(colors),
        "target": int(target),
        "clue_color": colors[target],
        "clue_xy": clue_xy,
        "pads": [list(p) for p in starts],  # per-seed start positions
        "answer_xy": list(answer),
        "answer_yaw": float(yaw),
        "marker_bodies": {_ANSWER_BODY: [*answer, TABLE_TOP_Z + 0.001]},
        "answer_half": list(_ANSWER_HALF),
        "halves": halves,
        "start_tol_m": _START_TOL,
        "place_tol_m": 0.030,
        "table_top_z": TABLE_TOP_Z,
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


def compiled_halves(model) -> tuple[tuple[float, float, float], ...]:
    """Read the six boxes' collision half-extents from a compiled model."""

    return tuple(tuple(float(v) for v in model.geom_size[model.geom(f"{body}_col").id]) for body in _MOVABLE_BODIES)


class Evaluator(ReasoningStateEvaluator):
    footprint_placement_reward = True
    placement_tolerance_keys = ("place_tol_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return MOVABLE_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._target = int(goal["target"])
        self._pads = np.asarray(goal["pads"], dtype=np.float64)
        self._answer_xy = np.asarray(goal["answer_xy"], dtype=np.float64)
        self._answer_yaw = float(goal["answer_yaw"])
        self._answer_half = np.asarray(self.model.geom(f"s30f_mk_{STEM}_answer").size[:2], dtype=np.float64)
        if not np.allclose(self._answer_half, goal["answer_half"], rtol=0.0, atol=1e-9):
            raise ValueError("identify_matching goal answer size differs from the compiled pad")
        self._halves = np.asarray(goal["halves"], dtype=np.float64)
        compiled = np.asarray(compiled_halves(self.model), dtype=np.float64)
        if not np.allclose(self._halves, compiled, rtol=0.0, atol=1e-9):
            raise ValueError(f"identify_matching goal shapes {self._halves.tolist()} differ from the compiled scene")
        self._start_tol = float(goal["start_tol_m"])
        self._table_z = float(goal["table_top_z"])
        self._place_tol = float(goal["place_tol_m"])

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        n = positions.shape[1]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        target_in = np.zeros(batch, bool)
        target_quality = np.zeros(batch)
        target_overhang = np.zeros(batch)
        n_stayed = np.zeros(batch, np.int64)
        target_error = np.linalg.norm(positions[:, self._target, :2] - self._answer_xy, axis=1)
        c, s = np.cos(self._answer_yaw), np.sin(self._answer_yaw)
        pad_rot = np.asarray([[c, -s], [s, c]])
        for b in range(batch):
            rot = quat_to_mat(quats[b])
            tp = positions[b, self._target]
            # Footprint of the target in the pad frame, for any resting face.
            local_rot = pad_rot.T @ rot[self._target, :2, :]
            extent = np.abs(local_rot) @ self._halves[self._target]
            local_xy = pad_rot.T @ (tp[:2] - self._answer_xy)
            in_rect = bool(fully_inside_rect(local_xy, extent, (0.0, 0.0), self._answer_half))
            half_z = float(np.abs(rot[self._target, 2, :]) @ self._halves[self._target])
            on_tbl = bool(on_table(tp[2], half_z, self._table_z))
            projected_halves = self._halves
            if self._placement_is_tier or self._uses_footprint_reward:
                # Express each box's full orientation in its yaw frame so side
                # faces retain their actual projected footprint and height.
                cy, sy = np.cos(yaws[b]), np.sin(yaws[b])
                yaw_rot = np.zeros((n, 3, 3))
                yaw_rot[:, 0, 0] = yaw_rot[:, 1, 1] = cy
                yaw_rot[:, 1, 0] = sy
                yaw_rot[:, 0, 1] = -sy
                yaw_rot[:, 2, 2] = 1.0
                projected_halves = np.einsum("nij,nj->ni", np.abs(np.swapaxes(yaw_rot, 1, 2) @ rot), self._halves)
                if self._placement_is_tier:
                    in_rect = target_error[b] <= self._place_tol
            eligible = self._placement_nonpenetrating(positions[b], yaws[b], projected_halves, quats=quats[b])
            if self._uses_footprint_reward:
                overhang = float(
                    footprint_overhang(
                        tp,
                        quats[b, self._target],
                        self._halves[self._target],
                        self._answer_xy,
                        self._answer_half,
                        self._answer_yaw,
                    )
                )
                target_overhang[b] = overhang
                in_rect = overhang <= 1e-9
                if on_tbl and eligible[self._target] and not grasped[b, self._target]:
                    target_quality[b] = float(footprint_credit(overhang))
            target_in[b] = in_rect and on_tbl and eligible[self._target] and not grasped[b, self._target]
            if not self._uses_footprint_reward:
                target_quality[b] = float(target_in[b])
            stayed = 0
            for k in range(n):
                if k == self._target:
                    continue
                near = float(np.linalg.norm(positions[b, k, :2] - self._pads[k])) <= self._start_tol
                upright = float(rot[k, 2, 2]) >= _UPRIGHT_COS
                resting = bool(on_table(positions[b, k, 2], float(self._halves[k, 2]), self._table_z))
                if near and upright and resting and eligible[k] and not grasped[b, k]:
                    stayed += 1
            n_stayed[b] = stayed
            others_ok = stayed == n - 1
            goal_now[b] = bool(target_in[b] and others_ok and released[b])
            shaping[b] = target_quality[b] * (1 + stayed) / n
        shaping = np.where(goal_now, 1.0, shaping)
        return (
            goal_now,
            shaping,
            {
                "target_on_pad": target_in,
                "num_stayed": n_stayed,
                "target_center_error_m": target_error,
                "target_overhang_m": target_overhang,
                "target_placement_quality": target_quality,
            },
        )


class Randomizer(TaskRandomizer):
    SAMPLED_GOAL_KEYS = (
        "colors",
        "target",
        "clue_color",
        "clue_xy",
        "pads",
        "answer_xy",
        "answer_yaw",
        "answer_half",
        "halves",
        "start_tol_m",
        "place_tol_m",
    )
    STEM = STEM
    GENERATOR = staticmethod(instance)
    LOOSE_JOINTS = MOVABLE_JOINTS
    scatter_yaw_range = (0.0, 0.0)

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's six box shapes."""

        return build_scene_xml(_scene(seed))

    def make_instance(self, model, seed: int) -> Instance:
        return instance(seed, compiled_halves(model))

    def destination_regions(self, inst: Instance) -> tuple[Region, ...]:
        return (
            Region(tuple(inst.goal["answer_xy"]), tuple(inst.goal["answer_half"]), float(inst.goal["answer_yaw"])),
            Region(tuple(inst.goal["clue_xy"]), _CLUE_HALF[:2]),
        )

    def apply_scene(self, model, data, inst: Instance) -> None:
        super().apply_scene(model, data, inst)
        yaw = float(inst.goal["answer_yaw"])
        model.body_quat[model.body(_ANSWER_BODY).id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        model.body_pos[model.body(_CLUE_BODY).id] = [*inst.goal["clue_xy"], z_on_table(_CLUE_HALF[2])]
        model.mat_rgba[model.material(f"{_CLUE_BODY}_mat").id] = COLORS[inst.goal["clue_color"]]
        for k, body in enumerate(_MOVABLE_BODIES):
            model.mat_rgba[model.material(f"{body}_mat").id] = COLORS[inst.goal["colors"][k]]

    def preserved_joints(self, inst: Instance) -> tuple[str, ...]:
        return tuple(j for k, j in enumerate(MOVABLE_JOINTS) if k != inst.goal["target"])

    def finalize_instance(self, inst: Instance, states: dict) -> None:
        super().finalize_instance(inst, states)
        inst.goal["pads"] = [list(states[j]["pos"][:2]) for j in MOVABLE_JOINTS]


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "098",
    "source_spec_name": "Identify the Only Matching Block",
    "max_chunks": 3,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "The only block whose colour matches the welded clue swatch has its full footprint inside the rotated pad, "
        "resting on the table on any face, released, while the other five stay upright on the table within "
        "20 mm of their per-seed start positions."
    ),
    "reward_definition": (
        "Continuous footprint placement: q=max(0, 1-e/0.030), where e is maximum perpendicular footprint "
        "overhang beyond the rotated pad in metres. A contained target receives full placement credit. "
        "The released, supported, nonpenetrating target earns q times one of six shares, and each untouched "
        "released distractor adds the same share. Maximum reward is 0.9; completion requires exact target "
        "containment and all five distractors preserved."
    ),
    "simplifications": (
        "Six box shapes with distinct colors; a flat welded swatch shows the target color, which the "
        "prompt does not name. Object colors exclude the green answer pad. Pad position and yaw, swatch "
        "side and color query vary independently; supplies scatter outside the pad and swatch. "
        "Non-target references and scoring use applied reset positions, with 20 mm disturbance tolerance."
    ),
    "seed_params": "six selected colors; target identity; answer pad XY/yaw; swatch side; loose supply XY.",
    "randomization_protocol": {
        "seeds": list(range(20)),
        "topology": "fixed",
        "object_count": "fixed",
        "supply_bounds": list(Randomizer.SUPPLY_BOUNDS),
        "clearance_m": Randomizer.scatter_clearance_m,
        "min_span_xy": list(Randomizer.scatter_min_span),
        "placement": "full-area footprint rejection outside the rotated pad and the swatch, applied to data.qpos",
        "varying_axes": [
            "object color permutation",
            "target identity",
            "answer pad XY",
            "answer pad yaw",
            "clue swatch side",
            "loose supply XY",
        ],
        "scene_variants": "Randomizer.scene_xml(seed): six whole-millimetre box shapes, read back from the model.",
        "fixed_axes": {
            "count": "The reasoning puzzle uses a fixed physical inventory; optional roles never remove bodies.",
            "scale": "The registry scene keeps six reference shapes; compiled scene variants carry the shape axis.",
            "reset_yaw": (
                "Axis-aligned reset boxes make shape descriptors directly comparable; target placement "
                "still uses footprint containment in the pad frame."
            ),
        },
    },
}
