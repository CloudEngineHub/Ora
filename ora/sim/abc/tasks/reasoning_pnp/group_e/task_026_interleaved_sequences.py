"""Complete Interleaved Sequences.

A welded prefix of six, seven or eight cubes interleaves two color patterns:
one through the odd positions, one through the even positions. Each pattern
alternates two colors or repeats one (never both repeat one), with disjoint
colors drawn from ten. Unused prefix bodies stay hidden below the table. Four
loose cubes, painted per seed, hold the two continuation colors and two spares
of other colors. The prompt states the interleaved structure but not the
patterns; the visible prefix alone determines both answers. The ordered prefix
and answer sites translate together while loose supply scatters outside the
answer region. Both answers and unused cubes must rest on the table within the
workspace; spares remain wholly outside the answer region.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations
from ora.sim.abc.tasks.reasoning_pnp.group_e.common import (
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    ScatterRandomizer,
    SceneDef,
    apply_body_positions,
    apply_colors,
    fully_outside_rect,
    marker_poses,
    offset,
    pose,
    region_marker,
    supported_in_workspace,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_e.interleaved_options import PALETTE as _PALETTE
from ora.sim.abc.tasks.reasoning_pnp.protocol import Region

STEM = "interleaved_sequences"
NAME = f"reasoning_pnp_e_{STEM}"

_CUBE_HALF = (0.0175, 0.0175, 0.0175)  # 35 mm cubes
_CUBE_MASS = 0.035

_N_SUPPLY = 4
_N_PREFIX = 8
_PREFIX_LENGTHS = (8, 7, 6)
# (odd-position period, even-position period): 2 alternates two colours, 1 repeats one.
_PERIOD_FAMILIES = ((2, 2), (2, 1), (1, 2))


def _seq_color(position_1indexed: int, odd: tuple[str, ...], even: tuple[str, ...]) -> str:
    """Interleaved colour for a 1-indexed position."""

    if position_1indexed % 2 == 1:
        return odd[((position_1indexed - 1) // 2) % len(odd)]
    return even[((position_1indexed - 2) // 2) % len(even)]


def continuations(prefix: list[str], position_1indexed: int) -> set[str]:
    """Every next colour for one interleaved pattern at a 1-indexed position.

    The pattern is the prefix's cubes of the same parity. A period counts when the
    shown pattern repeats it at least once.

    Args:
        prefix: Visible prefix colours, left to right.
        position_1indexed: The position to continue.

    Returns:
        The distinct predictions, one per consistent period.
    """

    sub = prefix[(position_1indexed - 1) % 2 :: 2]
    index = (position_1indexed - 1) // 2
    out = set()
    for period in range(1, len(sub)):
        if all(sub[i] == sub[i - period] for i in range(period, len(sub))):
            out.add(sub[index % period])
    return out


_PREFIX_PITCH = 0.05
_PREFIX_XY = tuple((0.61, (3.5 - i) * _PREFIX_PITCH) for i in range(_N_PREFIX))

# Two gripper-safe answer sites (the next two positions) on the tabletop.
_ANSWER_SITES = ((0.52, 0.02), (0.52, -0.06))
_ANSWER_REGION_CENTER = (0.52, -0.02)
_ANSWER_REGION_HALF = (0.035, 0.09)

_SUPPLY_XY = ((0.50, 0.24), (0.59, 0.24), (0.64, -0.25), (0.50, -0.25))

SUPPLY_JOINTS = tuple(f"s30e_{STEM}_c{k}_joint" for k in range(_N_SUPPLY))
_SUPPLY_BODIES = tuple(f"s30e_{STEM}_c{k}" for k in range(_N_SUPPLY))
_PREFIX_BODIES = tuple(f"s30e_{STEM}_p{k}" for k in range(_N_PREFIX))

_PLACE_TOL = 0.03  # < half the site pitch; nearest-site occupancy tolerance
_REFERENCE_SETTLE_SECONDS = 2.0
_MAX_DRIFT_M = 0.003


def _scene() -> SceneDef:
    boxes = []
    # Prefix and supply cubes are recoloured per seed -> dedicated per-body materials (color="").
    for k in range(_N_PREFIX):
        boxes.append(Box(_PREFIX_BODIES[k], None, _CUBE_HALF, "", _CUBE_MASS, _PREFIX_XY[k]))
    for k in range(_N_SUPPLY):
        boxes.append(Box(_SUPPLY_BODIES[k], SUPPLY_JOINTS[k], _CUBE_HALF, "", _CUBE_MASS, _SUPPLY_XY[k]))
    hx = _CUBE_HALF[0] + 0.004
    markers = "".join(region_marker(f"ans{i}", xy, (hx, hx), "slate") for i, xy in enumerate(_ANSWER_SITES))
    return SceneDef(STEM, f"yam_reasoning_pnp_e_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def _sample(seed: int) -> tuple[int, tuple[str, ...], tuple[str, ...], list[str]]:
    """Return prefix length, odd and even patterns, and the two spare colours.

    Prefix length comes from ``seed % 3`` and the period family from ``seed // 3 % 3``;
    colours come from an independent per-seed stream.
    """

    length = _PREFIX_LENGTHS[int(seed) % len(_PREFIX_LENGTHS)]
    odd_period, even_period = _PERIOD_FAMILIES[(int(seed) // len(_PREFIX_LENGTHS)) % len(_PERIOD_FAMILIES)]
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 626]))
    colors = [_PALETTE[i] for i in rng.permutation(len(_PALETTE))]
    odd = tuple(colors[:odd_period])
    even = tuple(colors[odd_period : odd_period + even_period])
    answers = {_seq_color(length + 1, odd, even), _seq_color(length + 2, odd, even)}
    others = [c for c in _PALETTE if c not in answers]
    spares = [others[i] for i in rng.permutation(len(others))[: _N_SUPPLY - 2]]
    return length, odd, even, spares


def instance(seed: int, *, options: dict[str, Any] | None = None) -> Instance:
    if options is None:
        length, odd, even, spares = _sample(seed)
        shift = offset(seed)
    else:
        from ora.sim.abc.tasks.reasoning_pnp.group_e.interleaved_options import validate_options

        options = validate_options(options)
        length = options["prefix_length"]
        odd, even, spares = options["odd_pattern"], options["even_pattern"], options["spare_colors"]
        shift = np.asarray(options["layout_offset"])
    answer_sites = np.asarray(_ANSWER_SITES) + shift
    prefix_sites = np.asarray(_PREFIX_XY) + shift
    sequence = [_seq_color(p, odd, even) for p in range(1, _N_PREFIX + 1)]
    prefix_colors = sequence[:length]
    answer_colors = [_seq_color(length + 1, odd, even), _seq_color(length + 2, odd, even)]
    cube_colors = sorted([*answer_colors, *spares])
    scene_colors = {_PREFIX_BODIES[k]: sequence[k] for k in range(_N_PREFIX)}
    scene_colors.update(dict(zip(_SUPPLY_BODIES, cube_colors)))

    z = z_on_table(_CUBE_HALF[2])
    ref: dict[str, dict[str, list[float]]] = {}
    for s, want in enumerate(answer_colors):
        ref[SUPPLY_JOINTS[cube_colors.index(want)]] = pose(*answer_sites[s], z)
    for k in range(_N_SUPPLY):
        if SUPPLY_JOINTS[k] not in ref:
            ref[SUPPLY_JOINTS[k]] = pose(_SUPPLY_XY[k][0], _SUPPLY_XY[k][1], z)

    prompt = (
        "Reading left to right, the row of cubes interleaves two repeating colour patterns: one runs through "
        "the first, third, fifth and every other cube, the other through the cubes in between. Continue both "
        "patterns into the two empty marked sites: the left site takes the cube that would come right after "
        "the end of the row, and the right site the one after that. Keep the spare cubes outside the answer "
        "region, and let go so each cube rests on the table."
    )
    goal = {
        "kind": "interleaved_sequences",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "prefix_length": length,
        "odd_pattern": list(odd),
        "even_pattern": list(even),
        "answer_sites": answer_sites.tolist(),
        "marker_bodies": marker_poses({f"ans{k}": p for k, p in enumerate(answer_sites)}),
        "prefix_positions": {_PREFIX_BODIES[k]: [*prefix_sites[k], z] for k in range(length)},
        # Unused prefix bodies are parked below the table surface, out of view.
        "hidden_positions": {_PREFIX_BODIES[k]: [0.40 + k * 0.02, 0.50, 0.40] for k in range(length, _N_PREFIX)},
        "required_colors": answer_colors,
        "cube_colors": cube_colors,
        "prefix_colors": prefix_colors,
        "scene_colors": scene_colors,
        "region_center": (np.asarray(_ANSWER_REGION_CENTER) + shift).tolist(),
        "region_half": list(_ANSWER_REGION_HALF),
        "cube_half": list(_CUBE_HALF),
        "place_tol_m": _PLACE_TOL,
        "table_top_z": TABLE_TOP_Z,
    }
    if options is not None:
        goal["explicit_options"] = options
        for k, color in enumerate(cube_colors):
            if color not in answer_colors:
                x, y, yaw = options["supply"][k]
                ref[SUPPLY_JOINTS[k]] = {"pos": [x, y, z], "quat": [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]}
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("place_tol_m",)
    placement_coarse_tolerance_m = 0.030
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return SUPPLY_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._sites = np.asarray(goal["answer_sites"], dtype=np.float64)
        self._required = list(goal["required_colors"])
        self._colors = list(goal["cube_colors"])
        self._region_center = np.asarray(goal["region_center"], dtype=np.float64)
        self._region_half = np.asarray(goal["region_half"], dtype=np.float64)
        self._cube_half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._tol = float(goal["place_tol_m"])
        self._table_z = float(goal["table_top_z"])
        self._fixed_boxes = None
        if self._placement_is_tier:
            prefix_pos = np.asarray(list(goal["prefix_positions"].values()), dtype=np.float64)
            self._fixed_boxes = (prefix_pos, np.zeros(len(prefix_pos)), self._cube_half)

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_correct = np.zeros(batch, np.int64)
        n_sites = self._sites.shape[0]
        half_xy = float(self._cube_half[0])
        half_z = float(self._cube_half[2])
        for b in range(batch):
            xy = positions[b, :, :2]
            eligible = self._placement_nonpenetrating(
                positions[b], yaws[b], self._cube_half, fixed_boxes=self._fixed_boxes, quats=quats[b]
            )
            table_ok = supported_in_workspace(positions[b], half_z, self._table_z, yaws[b])
            extents = half_xy * (np.abs(np.cos(yaws[b])) + np.abs(np.sin(yaws[b])))

            site_occupant = [[] for _ in range(n_sites)]
            for k in range(xy.shape[0]):
                d = np.linalg.norm(self._sites - xy[k], axis=1)
                j = int(np.argmin(d))
                if d[j] <= self._tol and bool(table_ok[k]) and not grasped[b, k]:
                    site_occupant[j].append(k)

            correct = 0
            ok = True
            for s in range(n_sites):
                occ = site_occupant[s]
                if len(occ) == 1 and eligible[occ[0]] and self._colors[occ[0]] == self._required[s]:
                    correct += 1
                else:
                    ok = False
            n_correct[b] = correct

            # Every cube not occupying a site must lie fully outside the answer region.
            occupying = {occ[0] for occ in site_occupant if len(occ) == 1}
            outside_ok = True
            for k in range(xy.shape[0]):
                if k in occupying:
                    continue
                outside = bool(fully_outside_rect(xy[k], extents[k], self._region_center, self._region_half))
                outside_ok &= outside

            all_ok = ok and (correct == n_sites) and outside_ok and bool(np.all(table_ok)) and bool(eligible.all())
            goal_now[b] = bool(all_ok and released[b])
            shaping[b] = correct / n_sites
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"sites_correct": n_correct}


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)
    SAMPLED_ATTRIBUTES = (
        "prefix_length",
        "odd_pattern",
        "even_pattern",
        "answer_sites",
        "required_colors",
        "prefix_colors",
    )
    LOOSE_JOINTS = SUPPLY_JOINTS

    def randomize(self, model, data, seed=None, request=None):
        """Accept a complete explicit selection through the native reset request.

        Omitted requests retain the original seeded distribution. Explicit choices
        are authoritative and rejected atomically if the native geometry is invalid.
        """
        if request is None:
            return super().randomize(model, data, seed=seed)
        if not isinstance(request, dict) or set(request) != {"interleaved_sequences"}:
            raise ValueError("Expected reset request {'interleaved_sequences': complete_options}")
        from ora.sim.abc.tasks.reasoning_pnp.group_e.interleaved_options import apply_supply

        inst = instance(int(seed or 0), options=request["interleaved_sequences"])
        arrays = {name: getattr(model, name).copy() for name in ("body_pos", "body_quat", "mat_rgba")}
        qpos, qvel = data.qpos.copy(), data.qvel.copy()
        try:
            self.apply_scene(model, data, inst)
            states = apply_supply(
                model,
                data,
                SUPPLY_JOINTS,
                inst.goal["explicit_options"]["supply"],
                bounds=self.supply_bounds(inst),
                regions=self.regions(inst),
                clearance_m=self.scatter_clearance_m,
                min_span_xy=self.scatter_min_span,
            )
            self.finalize_instance(inst, states)
            self._ensure_certified(model, inst)
            metadata = inst.to_metadata()
            metadata["explicit_options"] = deepcopy(inst.goal["explicit_options"])
            return self.finalize_state(
                model, RandomizationState(seed=int(seed or 0), object_states=states, metadata=metadata)
            )
        except Exception:
            for name, values in arrays.items():
                getattr(model, name)[:] = values
            data.qpos[:], data.qvel[:] = qpos, qvel
            mujoco.mj_forward(model, data)
            raise

    def regions(self, inst):
        g = inst.goal
        return (Region(tuple(g["region_center"]), tuple(g["region_half"])),)

    def apply_scene(self, model, data, inst):
        super().apply_scene(model, data, inst)
        apply_colors(model, inst.goal["scene_colors"])
        apply_body_positions(model, inst.goal["prefix_positions"])
        apply_body_positions(model, inst.goal["hidden_positions"])


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "026",
    "source_spec_name": "Complete Interleaved Sequences",
    "max_chunks": 12,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "fixed_axes": (
        "Up to eight ordered prefix cubes and two answer sites define odd/even continuation, with four "
        "fixed-size candidates. Prefix length, pattern periods and colors, spare colors, and whole-layout "
        "position vary."
    ),
    "success_definition": (
        "The left answer site holds a released, on-table cube continuing the row at position L+1 and the "
        "right site a cube continuing position L+2 of the interleaved patterns, every spare cube lies fully "
        "outside the answer region."
    ),
    "reward_definition": (
        "Placement profile: 0.3 times the sum of remaining-work progress at 30, 15 and 5 mm. "
        "The 30 mm tier preserves the answer-site allowance. Correct colors, unique occupancy, "
        "supported cubes and per-cube release apply independently at every tier. Held spares retain correct "
        "answer credit. Spare storage and release remain requirements for final success. "
        "Reset earns no credit; a precise valid solution earns 0.9. "
        "The legacy profile retains its original normalized progress and success result."
    ),
    "simplifications": (
        "The welded prefix remains ordered because it supplies the visual clue; unused prefix bodies are "
        "hidden below the table. The prefix and answer sites translate together; the prompt states the "
        "interleaved structure but not the patterns. Four loose supply cubes scatter outside the answer "
        "region, and spare cubes remain supported."
    ),
    "seed_params": (
        "Prefix length (seed % 3), period family (seed // 3 % 3), independent pattern and spare colors, "
        "continuous clue/answer translation, and full-area scatter."
    ),
}
