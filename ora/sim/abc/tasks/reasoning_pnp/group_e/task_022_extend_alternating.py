"""Extend a Repeating Sequence.

A welded four-cube prefix shows a repeating color pattern drawn from five
pattern families (ABAB, AABB, ABC, ABB, ABAC) and up to three sampled colors.
Four loose cubes complete its four marked answer sites. The prompt only asks to
continue the pattern; the scene alone fixes the answer, because exactly one
periodic continuation of the prefix (period at most four) can be built from
the four supply cubes. The ordered strip runs along table y and translates
continuously as a whole; loose supply scatters through the declared footprint
envelope. Success requires every answer site occupied correctly, supported and
released, with no leftover supply cube.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import permutations
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations
from ora.sim.abc.tasks.reasoning_pnp.group_a.layout import _schedule
from ora.sim.abc.tasks.reasoning_pnp.group_e.common import (
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    ScatterRandomizer,
    SceneDef,
    apply_body_positions,
    apply_colors,
    marker_poses,
    offset,
    on_table,
    pose,
    region_marker,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    Region,
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    object_footprints,
    polygons_overlap,
)

STEM = "extend_alternating"
NAME = f"reasoning_pnp_e_{STEM}"

_CUBE_HALF = (0.015, 0.015, 0.015)  # 30 mm cubes
_CUBE_MASS = 0.03

_CX, _CY = 0.60, 0.00
_PITCH = 0.06
_SLOTS = tuple((_CX, _CY + (3.5 - i) * _PITCH) for i in range(8))
_PREFIX_SLOTS = _SLOTS[:4]
_ANSWER_SLOTS = _SLOTS[4:]

_PALETTE = ("red", "blue", "green", "amber", "purple", "cyan", "orange", "pink", "lime", "navy")
_SUPPLY_XY = ((0.50, -0.20), (0.50, 0.02), (0.64, -0.20), (0.64, 0.02))

ANSWER_JOINTS = tuple(f"s30e_{STEM}_a{k}_joint" for k in range(4))
_ANSWER_BODIES = tuple(f"s30e_{STEM}_a{k}" for k in range(4))
_PREFIX_BODIES = tuple(f"s30e_{STEM}_p{k}" for k in range(4))

_PLACE_TOL = 0.02
_REFERENCE_SETTLE_SECONDS = 2.0
_MAX_DRIFT_M = 0.003


def _scene() -> SceneDef:
    # Colourless bodies (per-body material) so the randomizer can recolour per seed.
    boxes = []
    for k in range(4):
        boxes.append(Box(_PREFIX_BODIES[k], None, _CUBE_HALF, "", _CUBE_MASS, _PREFIX_SLOTS[k]))
    for k in range(4):
        boxes.append(Box(_ANSWER_BODIES[k], ANSWER_JOINTS[k], _CUBE_HALF, "", _CUBE_MASS, _SUPPLY_XY[k]))
    markers = "".join(
        region_marker(f"ans{i}", slot, (_CUBE_HALF[0] + 0.004, _CUBE_HALF[1] + 0.004), "slate")
        for i, slot in enumerate(_ANSWER_SLOTS)
    )
    return SceneDef(STEM, f"yam_reasoning_pnp_e_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


# Pattern families as one period of color indices. Each period is either fully
# shown twice by the prefix (ABAB, AABB read as period 2 or 4 give the same
# continuation) or, for period 3, disambiguated by the supply cubes: the
# period-4 copy of the prefix needs a different color multiset.
PATTERN_FAMILIES: dict[str, tuple[int, ...]] = {
    "ABAB": (0, 1),
    "AABB": (0, 0, 1, 1),
    "ABC": (0, 1, 2),
    "ABB": (0, 1, 1),
    "ABAC": (0, 1, 0, 2),
}
_FAMILY_NAMES = tuple(PATTERN_FAMILIES)
_COLOR_TRIPLES = tuple(permutations(_PALETTE, 3))


def _sample_pattern(seed: int) -> tuple[str, tuple[str, ...]]:
    """Return the seed's family and its eight-position color sequence."""

    family = _FAMILY_NAMES[int(seed) % len(_FAMILY_NAMES)]
    family_offset = 11 * _FAMILY_NAMES.index(family)
    colors = _schedule(int(seed) // len(_FAMILY_NAMES) + family_offset, list(_COLOR_TRIPLES))
    period = PATTERN_FAMILIES[family]
    return family, tuple(colors[period[i % len(period)]] for i in range(len(_SLOTS)))


def periodic_continuations(prefix: list[str], n_answer: int) -> set[tuple[str, ...]]:
    """Every continuation of ``prefix`` under a period no longer than the prefix.

    Args:
        prefix: Visible colors, left to right.
        n_answer: Number of positions to continue.

    Returns:
        The distinct continuations, one per consistent period.
    """

    out = set()
    for period in range(1, len(prefix) + 1):
        if all(prefix[i] == prefix[i - period] for i in range(period, len(prefix))):
            out.add(tuple(prefix[(len(prefix) + i) % period] for i in range(n_answer)))
    return out


def instance(seed: int, *, options: dict[str, Any] | None = None) -> Instance:
    """Generate a native pattern, optionally selecting exact scene parameters.

    Options contain family, ordered role colors, strip offset in metres, and
    four supply [x, y, yaw] poses in metres/radians. Omitted fields retain the
    deterministic seed behavior. Supply geometry is validated by Randomizer.
    """
    options = {} if options is None else options
    unknown = set(options) - {"family", "colors", "offset", "supply"}
    if unknown:
        raise ValueError(f"unknown explicit options: {sorted(unknown)}")
    sampled_family, sampled_sequence = _sample_pattern(seed)
    family = options.get("family", sampled_family)
    if family not in PATTERN_FAMILIES:
        raise ValueError(f"family must be one of {tuple(PATTERN_FAMILIES)}")
    period = PATTERN_FAMILIES[family]
    roles = max(period) + 1
    sampled_colors = list(dict.fromkeys(sampled_sequence))
    sampled_colors += [c for c in _PALETTE if c not in sampled_colors]
    colors = list(options.get("colors", sampled_colors[:roles]))
    if len(colors) != roles or len(set(colors)) != roles or any(c not in _PALETTE for c in colors):
        raise ValueError(f"{family} requires {roles} distinct colors from {_PALETTE}")
    sequence = tuple(colors[period[i % len(period)]] for i in range(len(_SLOTS)))
    shift = np.asarray(options.get("offset", offset(seed)), dtype=np.float64)
    if shift.shape != (2,) or not np.isfinite(shift).all() or np.any(np.abs(shift) > [0.010, 0.018]):
        raise ValueError("strip offset must be finite: x in [-0.010,0.010], y in [-0.018,0.018] metres")
    answer_sites = np.asarray(_ANSWER_SLOTS) + shift
    prefix_sites = np.asarray(_PREFIX_SLOTS) + shift
    prefix_colors = list(sequence[: len(_PREFIX_SLOTS)])
    answer_colors = list(sequence[len(_PREFIX_SLOTS) :])  # required colour per answer slot
    cube_colors = sorted(answer_colors)  # the supply holds exactly the answer multiset

    z = z_on_table(_CUBE_HALF[2])
    free_slots = list(range(len(answer_colors)))
    ref = {}
    for k, color in enumerate(cube_colors):
        slot = next(s for s in free_slots if answer_colors[s] == color)
        free_slots.remove(slot)
        ref[ANSWER_JOINTS[k]] = pose(*answer_sites[slot], z)

    prompt = (
        "Reading left to right, the row of cubes follows a repeating colour pattern. Continue the pattern "
        "into the four empty marked positions to its right, using every supply cube. Leave the existing "
        "row untouched, and let go so each cube rests on the table."
    )
    goal = {
        "kind": "extend_alternating",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "pattern_family": family,
        "explicit_options": {"family": family, "colors": colors, "offset": shift.tolist()},
        "answer_sites": answer_sites.tolist(),
        "marker_bodies": marker_poses({f"ans{k}": site for k, site in enumerate(answer_sites)}),
        "prefix_positions": {body: [*prefix_sites[k], z] for k, body in enumerate(_PREFIX_BODIES)},
        "required_colors": answer_colors,
        "cube_colors": cube_colors,
        "prefix_colors": prefix_colors,
        "cube_half": list(_CUBE_HALF),
        "place_tol_m": _PLACE_TOL,
        "table_top_z": TABLE_TOP_Z,
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("place_tol_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return ANSWER_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._sites = np.asarray(goal["answer_sites"], dtype=np.float64)
        self._required = list(goal["required_colors"])
        self._colors = list(goal["cube_colors"])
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
        for b in range(batch):
            xy = positions[b, :, :2]
            eligible = self._placement_nonpenetrating(
                positions[b], yaws[b], self._cube_half, fixed_boxes=self._fixed_boxes, quats=quats[b]
            )
            eligible &= ~grasped[b]
            z = positions[b, :, 2]
            table_ok = on_table(z, float(self._cube_half[2]), self._table_z)
            site_occupant = [[] for _ in range(n_sites)]
            unassigned = 0
            for k in range(xy.shape[0]):
                if grasped[b, k]:
                    unassigned += 1
                    continue
                d = np.linalg.norm(self._sites - xy[k], axis=1)
                j = int(np.argmin(d))
                if d[j] <= self._tol:
                    site_occupant[j].append(k)
                else:
                    unassigned += 1
            correct = 0
            ok = True
            for s in range(n_sites):
                occ = site_occupant[s]
                if len(occ) != 1:
                    ok = False
                    continue
                k = occ[0]
                if self._colors[k] == self._required[s] and bool(table_ok[k]) and eligible[k]:
                    correct += 1
                else:
                    ok = False
            n_correct[b] = correct
            all_ok = ok and unassigned == 0 and correct == n_sites
            goal_now[b] = bool(all_ok and released[b])
            shaping[b] = correct / n_sites
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"sites_correct": n_correct}


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)
    SAMPLED_ATTRIBUTES = ("pattern_family", "answer_sites", "required_colors", "prefix_colors")
    LOOSE_JOINTS = ANSWER_JOINTS

    def __init__(self, *, options: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.options = deepcopy(options)

    def clone(self):
        return type(self)(options=self.options)

    def make_instance(self, model, seed):
        return instance(seed, options=self.options)

    def randomize(self, model, data, seed=None, request=None):
        if self.options is None or "supply" not in self.options:
            return super().randomize(model, data, seed=seed, request=request)
        seed = 0 if seed is None else int(seed)
        inst = self.make_instance(model, seed)
        supply = np.asarray(self.options["supply"], dtype=np.float64)
        if supply.shape != (4, 3) or not np.isfinite(supply).all():
            raise ValueError("supply must contain four finite [x, y, yaw] rows")
        if np.any(np.abs(supply[:, 2]) > np.pi):
            raise ValueError("supply yaw must be in [-pi,pi] radians")
        if np.any(np.ptp(supply[:, :2], axis=0) < self.scatter_min_span):
            raise ValueError("supply centers must span at least 0.10 metres along both X and Y")
        self.apply_scene(model, data, inst)
        states = {}
        for joint, (x, y, yaw) in zip(ANSWER_JOINTS, supply, strict=True):
            adr = int(model.joint(joint).qposadr[0])
            value = pose(x, y, z_on_table(_CUBE_HALF[2]))
            value["quat"] = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
            data.qpos[adr : adr + 7] = [*value["pos"], *value["quat"]]
            states[joint] = value
        mujoco.mj_forward(model, data)
        footprints = object_footprints(model, data, ANSWER_JOINTS)
        roots = {int(model.body_rootid[model.joint(j).bodyid[0]]) for j in ANSWER_JOINTS}
        obstacles = tuple(
            _geom_footprint(model, data, int(g))
            for g in _collision_geoms(model)
            if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
        )
        xmin, xmax, ymin, ymax = self.supply_bounds(inst)
        placed = []
        for joint, pieces in footprints.items():
            for fp in pieces:
                v = fp.vertices
                if not np.all((v[:, 0] >= xmin) & (v[:, 0] <= xmax) & (v[:, 1] >= ymin) & (v[:, 1] <= ymax)):
                    raise ValueError(f"{joint}: rotated footprint must fit inside {self.supply_bounds(inst)}")
                if any(
                    polygons_overlap(v, r.vertices(), clearance_m=self.scatter_clearance_m) for r in self.regions(inst)
                ):
                    raise ValueError(f"{joint}: supply must clear answer regions by 5 mm")
                if any(_footprints_collide(fp, other, self.scatter_clearance_m) for other in (*obstacles, *placed)):
                    raise ValueError(f"{joint}: supply must clear other cubes, prefix and robot by 5 mm")
            placed.extend(pieces)
        self._ensure_certified(model, inst)
        inst.goal["explicit_options"]["supply"] = supply.tolist()
        metadata = inst.to_metadata()
        metadata["sampling"] = {
            "mode": "explicit",
            "bounds": list(self.supply_bounds(inst)),
            "clearance_m": self.scatter_clearance_m,
            "min_span_xy": list(self.scatter_min_span),
        }
        return self.finalize_state(model, RandomizationState(seed=seed, object_states=states, metadata=metadata))

    def regions(self, inst):
        return tuple(Region(tuple(site), (0.025, 0.025)) for site in inst.goal["answer_sites"])

    def apply_scene(self, model, data, inst):
        super().apply_scene(model, data, inst)
        apply_body_positions(model, inst.goal["prefix_positions"])
        apply_colors(model, dict(zip(_PREFIX_BODIES, inst.goal["prefix_colors"])))
        apply_colors(model, dict(zip(_ANSWER_BODIES, inst.goal["cube_colors"])))


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "022",
    "source_spec_name": "Extend an Alternating Sequence",
    "max_chunks": 20,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "fixed_axes": (
        "Four ordered prefix cubes and four answer slots define the pattern continuation; relative pitch "
        "and cube size stay fixed. Pattern family, pattern colors and whole-strip position vary."
    ),
    "success_definition": (
        "Each of the four answer sites holds exactly one released, on-table cube whose per-seed colour "
        "continues the prefix's repeating pattern; every supply cube used, none unassigned/straddling, welded "
        "prefix untouched."
    ),
    "reward_definition": (
        "Placement precision: 0.3 times the sum of remaining-work progress at 30, 15, and 5 mm radial XY "
        "tolerances. Correct color, unique occupancy, support and release apply to each credited cube; "
        "holding another cube retains completed sites. Final success requires all cubes released. "
        "Reset earns zero; a complete precise solution scores 0.9. Legacy profile retains its original score."
    ),
    "simplifications": (
        "A welded ordered prefix and four marked answer sites translate together. Five pattern families use "
        "two or three of ten colors; the prompt does not state the pattern. Four fixed-size loose cubes, "
        "exactly the answer colors, scatter outside the answer sites."
    ),
    "seed_params": (
        "Pattern family (seed % 5), its colors, continuous strip translation, and full-area answer-cube scatter."
    ),
}
