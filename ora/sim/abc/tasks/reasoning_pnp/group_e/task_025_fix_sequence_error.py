"""Fix a Sequence Error.

A six-cube row repeats a pattern of two or three different colors except for
one cube, which shows another color of the same pattern. The prompt does not
name the pattern: the robot finds the one cube whose change makes the row
periodic with distinct colors per repeat, discards it, and places the matching
replacement into the gap, leaving the five correct originals unmoved. Pattern
length, pattern colors, error position and the wrong color vary; the structured
row and discard patch translate together; three loose replacements scatter
outside those regions. Success requires the corrected row, the wrong cube inside
the discard patch, and all unused replacements supported outside the row and
discard.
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
    apply_colors,
    fully_inside_rect,
    fully_outside_rect,
    marker_poses,
    offset,
    pose,
    region_marker,
    supported_in_workspace,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.protocol import Region

STEM = "fix_sequence_error"
NAME = f"reasoning_pnp_e_{STEM}"

_CUBE_HALF = (0.0175, 0.0175, 0.0175)  # 35 mm cubes
_CUBE_MASS = 0.035

# Per-seed cycle selects and orders two or three colors of this palette; the planted
# wrong color is another color of the same cycle.
_CYCLE_PALETTE = ("red", "green", "blue", "amber", "purple", "cyan", "orange", "pink", "lime", "navy")
_PERIODS = (3, 2)
_N_ROW = 6
_N_REPL = 3

# Row sites (cubes start here), gripper-safe pitch.
_ROW_Y = 0.06
_ROW_PITCH = 0.07
_ROW_SITES = tuple((0.61, _ROW_Y + ((_N_ROW - 1) / 2.0 - i) * _ROW_PITCH) for i in range(_N_ROW))

# Three replacement cubes in a separated supply zone: every cycle colour, plus one
# non-cycle colour when the cycle has two colours.
_REPL_SUPPLY_XY = ((0.51, 0.25), (0.51, 0.11), (0.51, -0.05))

# Open discard patch for the removed cube.
_DISCARD_CENTER = (0.53, -0.23)
_DISCARD_HALF = (0.045, 0.045)

# Row region (unused candidates must stay out of it).
_ROW_REGION_CENTER = (0.61, _ROW_Y)
_ROW_REGION_HALF = (0.035, 0.21)

# object_joints order: six row cubes, then the three replacements.
ROW_JOINTS = tuple(f"s30e_{STEM}_r{k}_joint" for k in range(_N_ROW))
REPL_JOINTS = tuple(f"s30e_{STEM}_s{k}_joint" for k in range(_N_REPL))
ALL_JOINTS = ROW_JOINTS + REPL_JOINTS
_ROW_BODIES = tuple(f"s30e_{STEM}_r{k}" for k in range(_N_ROW))
_REPL_BODIES = tuple(f"s30e_{STEM}_s{k}" for k in range(_N_REPL))
_ALL_BODIES = _ROW_BODIES + _REPL_BODIES

_PLACE_TOL = 0.02  # <= PITCH/2 nearest-site occupancy tolerance
_UNMOVED_TOL = 0.004  # five correct originals must stay within this of their site
_REFERENCE_SETTLE_SECONDS = 2.0
_MAX_DRIFT_M = 0.003


def _scene() -> SceneDef:
    boxes = []
    # color="" -> dedicated per-body material, recoloured per seed by the randomizer.
    for k in range(_N_ROW):
        boxes.append(Box(_ROW_BODIES[k], ROW_JOINTS[k], _CUBE_HALF, "", _CUBE_MASS, _ROW_SITES[k]))
    for k in range(_N_REPL):
        boxes.append(Box(_REPL_BODIES[k], REPL_JOINTS[k], _CUBE_HALF, "", _CUBE_MASS, _REPL_SUPPLY_XY[k]))
    markers = region_marker("discard", _DISCARD_CENTER, _DISCARD_HALF, "slate")
    hx = _CUBE_HALF[0] + 0.004
    for s, xy in enumerate(_ROW_SITES):
        markers += region_marker(f"site{s}", xy, (hx, hx), "slate")
    return SceneDef(STEM, f"yam_reasoning_pnp_e_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def _sample(seed: int) -> tuple[list[str], int, str, list[str]]:
    """Return the seed's cycle, wrong index, wrong colour, and replacement colours.

    Period comes from ``seed % 2`` and the error position from ``seed // 2 % 6``;
    the cycle walks a fixed shuffle per period, and the wrong colour and the extra
    replacement come from an independent per-seed stream.
    """

    period = _PERIODS[int(seed) % len(_PERIODS)]
    step = int(seed) // len(_PERIODS)
    cycle = list(_schedule(step + 7 * period, list(permutations(_CYCLE_PALETTE, period))))
    wrong_index = step % _N_ROW
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 625]))
    wrong_colors = [color for color in cycle if color != cycle[wrong_index % period]]
    wrong_color = wrong_colors[int(rng.integers(len(wrong_colors)))]
    extra = [color for color in _CYCLE_PALETTE if color not in cycle]
    repl_colors = cycle + [extra[int(rng.integers(len(extra)))] for _ in range(_N_REPL - period)]
    return cycle, wrong_index, wrong_color, repl_colors


def candidate_repairs(row_colors: list[str], supply_colors: list[str]) -> set[tuple[int, str]]:
    """Every single-cube repair that leaves a row repeating distinct colours.

    Args:
        row_colors: The row's colours, left to right.
        supply_colors: Colours available as replacements.

    Returns:
        ``(index, colour)`` pairs whose substitution makes the row periodic with a
        period of 2 or 3 and no colour repeated within one period.
    """

    out = set()
    for index in range(len(row_colors)):
        for color in set(supply_colors) - {row_colors[index]}:
            fixed = list(row_colors)
            fixed[index] = color
            for period in (2, 3):
                periodic = all(fixed[i] == fixed[i - period] for i in range(period, len(fixed)))
                if periodic and len(set(fixed[:period])) == period:
                    out.add((index, color))
    return out


def validate_configuration(configuration: dict[str, Any]) -> dict[str, Any]:
    """Validate exact semantic choices and loose poses for an explicit reset.

    The cycle contains two or three distinct palette colors. The error uses
    another cycle color, and a two-color cycle has one non-cycle extra supply
    color. Offset is world XY in metres; replacements are three ordered
    ``[x, y, yaw_radians]`` triples. Native geometry validation additionally
    requires full footprints inside supply bounds, 5 mm clearance from other
    objects and destination regions, and at least 100 mm XY spread.
    """
    keys = {"cycle", "wrong_index", "wrong_color", "extra_color", "offset", "replacements"}
    if not isinstance(configuration, dict) or set(configuration) != keys:
        raise ValueError(f"configuration must contain exactly {sorted(keys)}")
    config = deepcopy(configuration)
    cycle = config["cycle"]
    if (
        not isinstance(cycle, list)
        or len(cycle) not in (2, 3)
        or any(color not in _CYCLE_PALETTE for color in cycle)
        or len(set(cycle)) != len(cycle)
    ):
        raise ValueError("cycle must contain two or three distinct palette colors")
    wrong = config["wrong_index"]
    if type(wrong) is not int or not 0 <= wrong < _N_ROW:
        raise ValueError("wrong_index must be an integer from 0 to 5")
    if config["wrong_color"] not in cycle or config["wrong_color"] == cycle[wrong % len(cycle)]:
        raise ValueError("wrong_color must be another cycle color at the selected error position")
    extra = config["extra_color"]
    if len(cycle) == 2 and (extra not in _CYCLE_PALETTE or extra in cycle):
        raise ValueError("a two-color cycle requires an extra_color outside the cycle")
    if len(cycle) == 3 and extra is not None:
        raise ValueError("extra_color must be null for a three-color cycle")
    for key, shape, low, high in (
        ("offset", (2,), [-0.010, -0.018], [0.010, 0.018]),
        ("replacements", (3, 3), [0.46, -0.32, -np.pi], [0.665, 0.32, np.pi]),
    ):
        values = np.asarray(config[key], dtype=np.float64)
        if values.shape != shape or not np.isfinite(values).all() or np.any(values < low) or np.any(values > high):
            raise ValueError(f"{key} must have shape {shape} and finite values between {low} and {high}")
        config[key] = values.tolist()
    required = [cycle[i % len(cycle)] for i in range(_N_ROW)]
    row = required.copy()
    row[wrong] = config["wrong_color"]
    if candidate_repairs(row, list(_CYCLE_PALETTE)) != {(wrong, required[wrong])}:
        raise ValueError("selected sequence must admit exactly one single-cube repair")
    return config


def instance(seed: int, *, configuration: dict[str, Any] | None = None) -> Instance:
    if configuration is None:
        cycle, wrong_index, wrong_color, repl_colors = _sample(seed)
        shift = offset(seed)
    else:
        configuration = validate_configuration(configuration)
        cycle = configuration["cycle"]
        wrong_index = configuration["wrong_index"]
        wrong_color = configuration["wrong_color"]
        repl_colors = cycle + ([configuration["extra_color"]] if len(cycle) == 2 else [])
        shift = np.asarray(configuration["offset"])
    row_sites = np.asarray(_ROW_SITES) + shift
    discard = np.asarray(_DISCARD_CENTER) + shift

    required = [cycle[i % len(cycle)] for i in range(_N_ROW)]
    row_colors = [wrong_color if i == wrong_index else required[i] for i in range(_N_ROW)]
    needed_repl = repl_colors.index(required[wrong_index])  # replacement that fills the vacancy
    all_colors = row_colors + repl_colors
    scene_colors = {body: all_colors[k] for k, body in enumerate(_ALL_BODIES)}

    z = z_on_table(_CUBE_HALF[2])
    ref: dict[str, dict[str, list[float]]] = {}
    for k in range(_N_ROW):
        if k == wrong_index:
            continue
        ref[ROW_JOINTS[k]] = pose(*row_sites[k], z)
    ref[ROW_JOINTS[wrong_index]] = pose(*discard, z)
    for k in range(_N_REPL):
        if k == needed_repl:
            ref[REPL_JOINTS[k]] = pose(*row_sites[wrong_index], z)
        else:
            ref[REPL_JOINTS[k]] = pose(_REPL_SUPPLY_XY[k][0], _REPL_SUPPLY_XY[k][1], z)

    prompt = (
        "Reading left to right, the six-cube row should repeat a short colour pattern with no colour twice "
        "in one repeat, but exactly one cube is the wrong colour. Lift the wrong cube into the discard patch "
        "and place the correct-colour replacement from supply into the gap. Leave every other row cube "
        "exactly where it is, keep unused replacements out of the row, and let go so the cubes rest."
    )
    goal = {
        "kind": "fix_sequence_error",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "cycle": cycle,
        "row_sites": row_sites.tolist(),
        "marker_bodies": marker_poses({"discard": discard, **{f"site{k}": p for k, p in enumerate(row_sites)}}),
        "structured_poses": {ROW_JOINTS[k]: pose(*row_sites[k], z) for k in range(_N_ROW)},
        "required_colors": required,
        "cube_colors": all_colors,
        "scene_colors": scene_colors,
        "wrong_index": wrong_index,
        "wrong_color": wrong_color,
        "discard_center": discard.tolist(),
        "discard_half": list(_DISCARD_HALF),
        "row_region_center": (np.asarray(_ROW_REGION_CENTER) + shift).tolist(),
        "row_region_half": list(_ROW_REGION_HALF),
        "n_row": _N_ROW,
        "cube_half": list(_CUBE_HALF),
        "place_tol_m": _PLACE_TOL,
        "unmoved_tol_m": _UNMOVED_TOL,
        "table_top_z": TABLE_TOP_Z,
    }
    if configuration is not None:
        goal["configuration"] = configuration
        for k, (x, y, yaw) in enumerate(configuration["replacements"]):
            if k != needed_repl:
                ref[REPL_JOINTS[k]] = pose(x, y, z)
                ref[REPL_JOINTS[k]]["quat"] = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("place_tol_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return ALL_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._sites = np.asarray(goal["row_sites"], dtype=np.float64)
        self._required = list(goal["required_colors"])
        self._colors = list(goal["cube_colors"])
        self._wrong = int(goal["wrong_index"])
        self._discard_center = np.asarray(goal["discard_center"], dtype=np.float64)
        self._discard_half = np.asarray(goal["discard_half"], dtype=np.float64)
        self._row_center = np.asarray(goal["row_region_center"], dtype=np.float64)
        self._row_half = np.asarray(goal["row_region_half"], dtype=np.float64)
        self._n_row = int(goal["n_row"])
        self._cube_half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._tol = float(goal["place_tol_m"])
        self._unmoved_tol = float(goal["unmoved_tol_m"])
        self._table_z = float(goal["table_top_z"])

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        yaws = np.stack([cube_planar_orientations(quat)[0] for quat in quats])
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_sites_ok = np.zeros(batch, np.int64)
        n_sites = self._sites.shape[0]
        half_xy = float(self._cube_half[0])
        half_z = float(self._cube_half[2])
        for b in range(batch):
            xy = positions[b, :, :2]
            eligible = self._placement_nonpenetrating(positions[b], yaws[b], self._cube_half, quats=quats[b])
            table_ok = supported_in_workspace(positions[b], half_z, self._table_z, yaws[b])
            extents = half_xy * (np.abs(np.cos(yaws[b])) + np.abs(np.sin(yaws[b])))

            # Occupancy: each site's on-table occupants within tol.
            site_occupant = [[] for _ in range(n_sites)]
            for k in range(xy.shape[0]):
                d = np.linalg.norm(self._sites - xy[k], axis=1)
                j = int(np.argmin(d))
                if d[j] <= self._tol and bool(table_ok[k]) and not grasped[b, k]:
                    site_occupant[j].append(k)

            sites_ok = 0
            colors_ok = True
            for s in range(n_sites):
                occ = site_occupant[s]
                original_preserved = s == self._wrong or (
                    occ == [s] and float(np.linalg.norm(xy[s] - self._sites[s])) <= self._unmoved_tol
                )
                if (
                    len(occ) == 1
                    and eligible[occ[0]]
                    and self._colors[occ[0]] == self._required[s]
                    and original_preserved
                ):
                    sites_ok += 1
                else:
                    colors_ok = False
            n_sites_ok[b] = sites_ok

            # The originally-wrong cube must rest in the discard patch.
            wrong_xy = xy[self._wrong]
            wrong_in_discard = bool(
                fully_inside_rect(wrong_xy, extents[self._wrong], self._discard_center, self._discard_half)
                and bool(table_ok[self._wrong])
                and eligible[self._wrong]
                and not grasped[b, self._wrong]
            )

            # The five originally-correct row cubes must be within tol of their own site.
            n_unmoved = sum(
                float(np.linalg.norm(xy[k] - self._sites[k])) <= self._unmoved_tol
                for k in range(self._n_row)
                if k != self._wrong
            )
            unmoved_ok = n_unmoved == self._n_row - 1

            # Unused cubes (not occupying any site, excluding the discarded wrong one)
            # must stay out of the row region and out of the discard patch.
            occupying = {occ[0] for occ in site_occupant if len(occ) == 1}
            clutter_ok = True
            for k in range(xy.shape[0]):
                if k in occupying or k == self._wrong:
                    continue
                in_row = not bool(fully_outside_rect(xy[k], extents[k], self._row_center, self._row_half))
                in_discard = not bool(fully_outside_rect(xy[k], extents[k], self._discard_center, self._discard_half))
                if in_row or in_discard:
                    clutter_ok = False

            all_ok = (
                (sites_ok == n_sites)
                and colors_ok
                and wrong_in_discard
                and unmoved_ok
                and clutter_ok
                and bool(np.all(table_ok))
                and bool(eligible.all())
            )
            goal_now[b] = bool(all_ok and released[b])
            shaping[b] = (sites_ok + int(wrong_in_discard)) / (n_sites + 1)
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"row_sites_correct": n_sites_ok}


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)
    SAMPLED_ATTRIBUTES = ("cycle", "row_sites", "required_colors", "wrong_index", "wrong_color", "discard_center")
    LOOSE_JOINTS = REPL_JOINTS

    def randomize(self, model, data, seed=None, request=None) -> RandomizationState:
        """Accept an authoritative ``configuration`` through native reset options."""
        if request is None:
            return super().randomize(model, data, seed=seed, request=request)
        if not isinstance(request, dict) or set(request) != {"configuration"}:
            raise ValueError("explicit reset accepts only the configuration request field")
        if not isinstance(request["configuration"], dict):
            raise ValueError("configuration must be a non-null mapping")
        from ora.sim.abc.tasks.reasoning_pnp.protocol import (
            _collision_geoms,
            _footprints_collide,
            _geom_footprint,
            object_footprints,
            polygons_overlap,
        )

        inst = instance(int(seed) if seed is not None else 0, configuration=request["configuration"])
        self.apply_scene(model, data, inst)
        config = inst.goal["configuration"]
        states = {}
        for joint, (x, y, yaw) in zip(REPL_JOINTS, config["replacements"], strict=True):
            adr = int(model.joint(joint).qposadr[0])
            value = pose(x, y, z_on_table(_CUBE_HALF[2]))
            value["quat"] = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
            states[joint] = value
            data.qpos[adr : adr + 7] = [*value["pos"], *value["quat"]]
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        footprints = object_footprints(model, data, REPL_JOINTS)
        loose_geom_ids = {fp.geom_id for values in footprints.values() for fp in values}
        obstacles = [
            _geom_footprint(model, data, int(g)) for g in _collision_geoms(model) if int(g) not in loose_geom_ids
        ]
        xmin, xmax, ymin, ymax = self.supply_bounds(inst)
        placed = []
        for joint, values in footprints.items():
            for fp in values:
                xy = fp.vertices
                if np.any(xy < [xmin, ymin]) or np.any(xy > [xmax, ymax]):
                    raise ValueError(f"{joint}: complete rotated footprint must fit supply bounds")
                if any(
                    polygons_overlap(fp.vertices, region.vertices(), clearance_m=self.scatter_clearance_m)
                    for region in self.regions(inst)
                ):
                    raise ValueError(f"{joint}: requires 5 mm clearance from row and discard regions")
                if any(_footprints_collide(fp, other, self.scatter_clearance_m) for other in obstacles + placed):
                    raise ValueError(f"{joint}: requires 5 mm clearance from other objects and fixtures")
            placed.extend(values)
        xy = np.asarray(config["replacements"])[:, :2]
        if np.any(np.ptp(xy, axis=0) < self.scatter_min_span):
            raise ValueError("replacement centers must span at least 100 mm on both X and Y")
        self.finalize_instance(inst, states)
        self._ensure_certified(model, inst)
        metadata = inst.to_metadata()
        metadata["sampling"] = {"mode": "explicit", "configuration": deepcopy(config)}
        return self.finalize_state(model, RandomizationState(seed=inst.seed, object_states=states, metadata=metadata))

    def regions(self, inst):
        g = inst.goal
        return (
            Region(tuple(g["row_region_center"]), tuple(g["row_region_half"])),
            Region(tuple(g["discard_center"]), tuple(g["discard_half"])),
        )

    def apply_scene(self, model, data, inst):
        super().apply_scene(model, data, inst)
        apply_colors(model, inst.goal["scene_colors"])


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "025",
    "source_spec_name": "Fix a Sequence Error",
    "max_chunks": 4,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "fixed_axes": (
        "Six structured row cubes define the repair constraint and three loose candidates supply the cycle "
        "colors; relative row pitch stays fixed. Cycle length and colors, error position, wrong color, and "
        "whole-layout position vary."
    ),
    "success_definition": (
        "Every one of the six row sites holds exactly one on-table cube whose fixed colour matches the "
        "sampled two- or three-colour cycle, the originally-wrong cube rests in the discard patch, the five correct "
        "originals are each within 4 mm of their site, unused replacements stay out of the row and discard, "
        "all released."
    ),
    "reward_definition": (
        "Placement v2: sum 0.3 times remaining-work progress at 30, 15, and 5 mm radial "
        "site tolerances (maximum 0.9). Each tier preserves the original 4 mm unmoved-original "
        "constraint, discard membership, spare handling and support. Release applies to each credited cube; "
        "holding another cube retains independent placements, and final success requires all cubes released. "
        "Reset work receives no credit; legacy scoring remains available explicitly."
    ),
    "simplifications": (
        "A six-cube structured row and discard patch translate together. Two- or three-color cycles from ten "
        "colors, corrupted positions, and wrong colors (always another cycle color) vary without repeated "
        "semantic instances across the first 20 seeds; the prompt does not name the cycle. Three loose "
        "replacements scatter outside the row and discard; unused replacements remain supported."
    ),
    "seed_params": (
        "Cycle length (seed % 2), error position (seed // 2 % 6), scheduled cycle colors, independent wrong and "
        "extra colors, continuous row/discard translation, and full-area replacement scatter."
    ),
}
