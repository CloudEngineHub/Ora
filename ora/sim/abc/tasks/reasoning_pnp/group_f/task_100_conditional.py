"""Follow a Conditional Instruction.

Two beam markers lie on the table, one on the right and one on the left of the
native top view, and the beam starts on one of them. The prompt states a sampled
rule: if the beam lies on the named marker, build a doorway (two two-cube
uprights with the beam as a lintel); if it lies on the other marker, build two
two-cube towers and leave the beam in place. Which marker the rule names and
which marker holds the beam are drawn independently, so the branch can only be
read from the rule and the beam's visible position. Both branches build on the
same two white cells, drawn from one shared spacing list, so the cells never
reveal the branch. All five objects remain present and scored.

Reset variation: the rule's marker side, the beam's marker, the cell spacing
(1 mm steps), the build-row translation and yaw (stacks and lintel are scored
against the cells and the beam's own frame), and the cube and beam colours.

Scene variants: ``Randomizer.scene_xml(seed)`` compiles the cube size and the beam
length in whole millimetres; ``make_instance`` reads them back from the model.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import product
from typing import Any

import mujoco
import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._predicates import rests_on, rests_on_surface
from ora.sim.abc.tasks.reasoning_pnp.group_a.layout import _schedule
from ora.sim.abc.tasks.reasoning_pnp.group_f import castle_route as castle
from ora.sim.abc.tasks.reasoning_pnp.group_f.common import (
    COLORS,
    MARKER_Z,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    Region,
    SceneDef,
    TaskRandomizer,
    pose,
    region_marker,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_f.scene_builder import build_scene_xml

STEM = "conditional"
NAME = f"reasoning_pnp_f_{STEM}"

_CUBE_HALF = (0.02, 0.02, 0.02)  # 40 mm cubes (registry scene)
_CUBE_FULL_H = 2 * _CUBE_HALF[2]
_BEAM_HALF = (0.07, 0.02, 0.015)  # 140 x 40 x 30 mm beam (registry scene)
_CUBE_MASS = 0.05
_BEAM_MASS = 0.12

# Compiled scene-variant options (full sizes, whole millimetres).
CUBE_SIZES = tuple(round(mm / 1000, 3) for mm in range(31, 41))
BEAM_LENGTHS = (0.140, 0.142, 0.144, 0.146, 0.148, 0.150, 0.152, 0.154, 0.156, 0.160)
PIECE_PALETTE = tuple(
    dict.fromkeys((*castle.PIECE_PALETTE, *(name for name in COLORS if name not in {"white", "slate"})))
)
DEFAULT_GEOMETRY = {"cube_half": _CUBE_HALF, "beam_half": _BEAM_HALF}

_CX, _CY = 0.55, 0.00

CUBE_JOINTS = tuple(f"s30f_{STEM}_c{k}_joint" for k in range(4))
_CUBE_BODIES = tuple(f"s30f_{STEM}_c{k}" for k in range(4))
BEAM_JOINT = f"s30f_{STEM}_beam_joint"
_BEAM_BODY = f"s30f_{STEM}_beam"
_CELL_MARKERS = ("s30f_marker_build_left", "s30f_marker_build_right")
_CELL_HALF = (0.023, 0.023)

# Nominal template poses; reset scatters cubes outside the sampled destination.
_SUPPLY_XY = ((0.48, -0.16), (0.58, -0.30), (0.70, -0.16), (0.60, -0.30))
# Beam markers in the native top view (+world Y is image left).
BEAM_MARKER_XY = {"right": (0.55, -0.27), "left": (0.55, 0.27)}
_BEAM_MARKER_BODIES = {"right": "s30f_marker_inplay", "left": "s30f_marker_parked"}
_BEAM_INPLAY = BEAM_MARKER_XY["right"]
_BEAM_PARKED = BEAM_MARKER_XY["left"]

_SPACINGS = tuple(round(mm / 1000, 3) for mm in range(80, 111))  # shared upright / tower centre spacings
_MIN_DOORWAY = 0.030  # clear doorway between uprights
_ROW_YAW_MAX = 0.4
_PARKED_TOL = 0.05  # beam counts as left in place within this of its reset marker
_XY_TOL = 0.012  # cube centre within this of its cell
_SUPPORT_GAP = 0.010
_SUPPORT_PEN = 0.006
_SUPPORT_XY_MARGIN = 0.006
_REFERENCE_SETTLE_SECONDS = 2.0
_MAX_DRIFT_M = 0.003


def spacings(geometry: dict) -> list[float]:
    """Cell spacings that leave a doorway and that the compiled beam spans as a lintel."""

    cube, beam = geometry["cube_half"], geometry["beam_half"]
    return [s for s in _SPACINGS if s - 2 * cube[0] >= _MIN_DOORWAY - 1e-9 and s / 2 <= beam[0] - cube[0] + 1e-9]


def scene_geometries() -> list[dict]:
    """Every compiled cube-size / beam-length pair with at least two spacings."""

    out = []
    for size, length in product(CUBE_SIZES, BEAM_LENGTHS):
        geometry = {
            "cube_half": (round(size / 2, 4),) * 3,
            "beam_half": (round(length / 2, 4), _BEAM_HALF[1], _BEAM_HALF[2]),
        }
        if len(spacings(geometry)) >= 2:
            out.append(geometry)
    return out


def scene_geometry(seed: int | None = None) -> dict:
    """The compiled geometry for scene seed ``seed`` (``None``: the registry scene)."""

    return DEFAULT_GEOMETRY if seed is None else _schedule(seed, scene_geometries())


def _scene(geometry: dict = DEFAULT_GEOMETRY) -> SceneDef:
    cube, beam = geometry["cube_half"], geometry["beam_half"]
    boxes = [Box(_CUBE_BODIES[k], CUBE_JOINTS[k], cube, "", _CUBE_MASS, _SUPPLY_XY[k]) for k in range(4)]
    boxes.append(Box(_BEAM_BODY, BEAM_JOINT, beam, "", _BEAM_MASS, _BEAM_PARKED))
    marker_half = (beam[0] + 0.01, beam[1] + 0.01)
    markers = region_marker("inplay", _BEAM_INPLAY, marker_half, "white")
    markers += region_marker("parked", _BEAM_PARKED, marker_half, "slate")
    markers += region_marker("build_left", (_CX, _CY - 0.08), _CELL_HALF, "white")
    markers += region_marker("build_right", (_CX, _CY + 0.08), _CELL_HALF, "white")
    return SceneDef(STEM, f"yam_reasoning_pnp_f_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def instance(seed: int, geometry: dict = DEFAULT_GEOMETRY, *, options: dict | None = None) -> Instance:
    options = {} if options is None else deepcopy(options)
    if not isinstance(options, dict):
        raise ValueError("options must be a mapping")
    allowed = {"rule_side", "beam_side", "spacing", "center_x", "center_y", "row_delta", "cube_color", "beam_color"}
    if set(options) - allowed:
        raise ValueError(f"unknown conditional options: {sorted(set(options) - allowed)}")
    cube, beam = geometry["cube_half"], geometry["beam_half"]
    rule_side = ("right", "left")[int(seed) % 2]
    beam_side = ("right", "left")[(int(seed) // 2) % 2]
    rule_side = options.get("rule_side", rule_side)
    beam_side = options.get("beam_side", beam_side)
    if rule_side not in BEAM_MARKER_XY or beam_side not in BEAM_MARKER_XY:
        raise ValueError("rule_side and beam_side must be right or left")
    doorway = beam_side == rule_side
    spacing = _schedule(int(seed) // 4, spacings(geometry))
    spacing = options.get("spacing", spacing)
    if spacing not in spacings(geometry):
        raise ValueError(f"spacing must be one of {spacings(geometry)} for this geometry")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 100]))
    cube_color, beam_color = (str(c) for c in rng.choice(PIECE_PALETTE, size=2, replace=False))
    cube_color = options.get("cube_color", cube_color)
    beam_color = options.get("beam_color", beam_color)
    if cube_color not in PIECE_PALETTE or beam_color not in PIECE_PALETTE or cube_color == beam_color:
        raise ValueError("cube and beam colors must be distinct members of PIECE_PALETTE")
    half = (spacing / 2 + cube[0] + 0.01, cube[1] + 0.02)
    center, yaw = castle.sample_row_pose(half, rng, yaw_max=_ROW_YAW_MAX)
    center = np.asarray([options.get("center_x", center[0]), options.get("center_y", center[1])], dtype=float)
    delta = float(options.get("row_delta", yaw - np.pi / 2))
    if not np.isfinite([*center, delta]).all() or abs(delta) > _ROW_YAW_MAX:
        raise ValueError("row coordinates must be finite and row_delta within [-0.4, 0.4] radians")
    extent = np.asarray(castle._row_extents(half, delta))
    xmin, xmax, ymin, ymax = castle._ROW_BOUNDS
    midpoint = np.asarray([(xmin + xmax) / 2, (ymin + ymax) / 2])
    room = np.asarray([(xmax - xmin) / 2, (ymax - ymin) / 2])
    limit = np.minimum(room - extent, castle._ROW_CENTER_OFFSET)
    if np.any(limit < 0) or np.any(np.abs(center - midpoint) > limit + 1e-12):
        raise ValueError(f"build center violates rotated footprint bounds; allowed offsets are {limit.tolist()}")
    yaw = np.pi / 2 + delta
    axis = np.asarray([np.cos(yaw), np.sin(yaw)])
    left_site = [float(v) for v in center - spacing / 2 * axis]
    right_site = [float(v) for v in center + spacing / 2 * axis]

    level_1 = TABLE_TOP_Z + cube[2]
    level_2 = TABLE_TOP_Z + 3 * cube[2]
    upright_top = TABLE_TOP_Z + 4 * cube[2]
    beam_reset = BEAM_MARKER_XY[beam_side]
    ref = {
        CUBE_JOINTS[0]: pose(*left_site, level_1, yaw=yaw),
        CUBE_JOINTS[1]: pose(*left_site, level_2, yaw=yaw),
        CUBE_JOINTS[2]: pose(*right_site, level_1, yaw=yaw),
        CUBE_JOINTS[3]: pose(*right_site, level_2, yaw=yaw),
    }
    if doorway:
        ref[BEAM_JOINT] = pose(*center, upright_top + beam[2], yaw=yaw)
    else:
        ref[BEAM_JOINT] = pose(*beam_reset, z_on_table(beam[2]))

    other_side = "left" if rule_side == "right" else "right"
    prompt = (
        f"Read where the {beam_color} beam lies, then build on the two white square cells with the four "
        f"{cube_color} cubes. If the beam is on the {rule_side} beam marker, build a doorway: two two-cube "
        "uprights with the beam laid flat across both as a lintel. If the beam is on the "
        f"{other_side} beam marker, build two two-cube towers and leave the beam where it is. Release "
        "everything and keep it standing."
    )
    goal = {
        "kind": "conditional",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "max_drift_m": _MAX_DRIFT_M,
        "condition": "doorway" if doorway else "towers",
        "rule_side": rule_side,
        "beam_side": beam_side,
        "left_site": left_site,
        "right_site": right_site,
        "row_yaw": float(yaw),
        "row_delta": delta,
        "spacing_m": float(spacing),
        "region_center": [float(v) for v in center],
        "region_half": [float(v) for v in half],
        "marker_bodies": {
            name: [*site, MARKER_Z] for name, site in zip(_CELL_MARKERS, (left_site, right_site), strict=True)
        },
        "cube_half": list(cube),
        "cube_full_h": 2 * cube[2],
        "beam_half": list(beam),
        "cube_size_mm": int(round(2000 * cube[0])),
        "beam_size_mm": [int(round(2000 * v)) for v in beam],
        "upright_top_z": upright_top,
        "parked_xy": list(beam_reset),
        "parked_tol_m": _PARKED_TOL,
        "beam_reset_xy": list(beam_reset),
        "cube_color": cube_color,
        "beam_color": beam_color,
        "material_colors": {
            **{f"{body}_mat": cube_color for body in _CUBE_BODIES},
            f"{_BEAM_BODY}_mat": beam_color,
        },
        "xy_tol_m": _XY_TOL,
        "table_top_z": TABLE_TOP_Z,
    }
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("xy_tol_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return CUBE_JOINTS + (BEAM_JOINT,)

    def _configure(self, goal: dict[str, Any]) -> None:
        self._condition = str(goal["condition"])
        self._sites = np.asarray([goal["left_site"], goal["right_site"]], dtype=np.float64)
        self._cube_half = np.asarray(goal["cube_half"], dtype=np.float64)
        self._beam_half = np.asarray(goal["beam_half"], dtype=np.float64)
        self._upright_top_z = float(goal["upright_top_z"])
        self._parked_xy = np.asarray(goal["parked_xy"], dtype=np.float64)
        self._parked_tol = float(goal["parked_tol_m"])
        self._xy_tol = float(goal["xy_tol_m"])
        self._table_z = float(goal["table_top_z"])
        self._support_penetration = np.full((5, 5), _SUPPORT_PEN)
        self._support_penetration[4, :4] = self._support_penetration[:4, 4] = _SUPPORT_GAP + _SUPPORT_PEN

    def _two_stacks(self, pos, yaws) -> tuple[bool, list[list[int]]]:
        """Assign the four cubes to the two sites; each must be a supported 2-stack."""

        site_cubes: list[list[int]] = [[], []]
        unassigned = 0
        for k in range(4):
            d = np.linalg.norm(self._sites - pos[k, :2], axis=1)
            j = int(np.argmin(d))
            if d[j] <= self._xy_tol:
                site_cubes[j].append(k)
            else:
                unassigned += 1
        if unassigned:
            return False, site_cubes
        ok = True
        for cubes in site_cubes:
            if len(cubes) != 2:
                ok = False
                continue
            lo, up = sorted(cubes, key=lambda k: float(pos[k, 2]))
            base_ok = bool(
                rests_on_surface(
                    pos[lo], self._cube_half, self._table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN
                )
            )
            stack_ok = bool(
                rests_on(
                    pos[up],
                    self._cube_half,
                    pos[lo],
                    self._cube_half,
                    yaws[lo],
                    z_gap_max_m=_SUPPORT_GAP,
                    z_pen_max_m=_SUPPORT_PEN,
                    xy_margin_m=_SUPPORT_XY_MARGIN,
                )
            )
            if not (base_ok and stack_ok):
                ok = False
        return ok, site_cubes

    def _beam_on_uprights(self, beam, pos, site_cubes, yaw) -> bool:
        beam_bottom = beam[2] - self._beam_half[2]
        if abs(beam_bottom - self._upright_top_z) > (_SUPPORT_GAP + _SUPPORT_PEN):
            return False
        for cubes in site_cubes:
            up = max(cubes, key=lambda k: float(pos[k, 2]))
            delta = pos[up, :2] - beam[:2]
            c, s = np.cos(yaw), np.sin(yaw)
            local = delta @ np.asarray([[c, -s], [s, c]])
            x_ok = abs(local[0]) <= (self._beam_half[0] - self._cube_half[0]) + _SUPPORT_XY_MARGIN
            y_ok = abs(local[1]) <= (self._beam_half[1] + self._cube_half[1])
            if not (x_ok and y_ok):
                return False
        return True

    def _beam_parked(self, beam) -> bool:
        xy_ok = float(np.linalg.norm(beam[:2] - self._parked_xy)) <= self._parked_tol
        table_ok = bool(
            rests_on_surface(beam, self._beam_half, self._table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN)
        )
        return xy_ok and table_ok

    @staticmethod
    def _support_orientations(quats):
        """Check supporting faces and recover planar axes for symmetric cube rotations.

        A cube may rest on any of its six equivalent faces. The beam must rest
        on a broad face. Use the existing construction flatness tolerance and
        an actual horizontal cube axis, including when Euler yaw is singular.
        """
        w, x, y, z = np.asarray(quats).T
        rotation = np.stack(
            (
                1 - 2 * (y * y + z * z),
                2 * (x * y - w * z),
                2 * (x * z + w * y),
                2 * (x * y + w * z),
                1 - 2 * (x * x + z * z),
                2 * (y * z - w * x),
                2 * (x * z - w * y),
                2 * (y * z + w * x),
                1 - 2 * (x * x + y * y),
            ),
            axis=-1,
        ).reshape(-1, 3, 3)
        vertical = np.abs(rotation[:, 2, :])
        flat = np.concatenate((vertical[:4].max(axis=1), vertical[4:, 2])) >= np.cos(castle._FLAT_TOL_RAD)
        horizontal_axes = np.concatenate((vertical[:4].argmin(axis=1), [0]))
        indexes = np.arange(5)
        support_yaws = np.arctan2(rotation[indexes, 1, horizontal_axes], rotation[indexes, 0, horizontal_axes])
        return flat, support_yaws

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        branch_ok = np.zeros(batch, bool)
        pieces_flat = np.zeros(batch, bool)
        for b in range(batch):
            pos = positions[b]
            beam = pos[4]
            flat, support_yaws = self._support_orientations(quats[b])
            pieces_flat[b] = bool(flat.all())
            stacks_ok, site_cubes = self._two_stacks(pos[:4], support_yaws)
            eligible = self._placement_nonpenetrating(
                pos,
                support_yaws,
                np.vstack((np.broadcast_to(self._cube_half, (4, 3)), self._beam_half)),
                z_pen_max_m=self._support_penetration,
                quats=quats[b],
            )
            available = eligible & flat & ~grasped[b]
            stack_progress = 0
            for cubes in site_cubes:
                ordered = sorted((k for k in cubes if available[k]), key=lambda k: float(pos[k, 2]))
                if not ordered:
                    continue
                lower = ordered[0]
                if not rests_on_surface(
                    pos[lower],
                    self._cube_half,
                    self._table_z,
                    z_gap_max_m=_SUPPORT_GAP,
                    z_pen_max_m=_SUPPORT_PEN,
                ):
                    continue
                stack_progress += 1
                if len(ordered) >= 2:
                    upper = ordered[1]
                    stack_progress += int(
                        rests_on(
                            pos[upper],
                            self._cube_half,
                            pos[lower],
                            self._cube_half,
                            support_yaws[lower],
                            z_gap_max_m=_SUPPORT_GAP,
                            z_pen_max_m=_SUPPORT_PEN,
                            xy_margin_m=_SUPPORT_XY_MARGIN,
                        )
                    )
            stacks_ok = stacks_ok and bool(available[:4].all())
            if self._condition == "doorway":
                piece_ok = stacks_ok and self._beam_on_uprights(beam, pos[:4], site_cubes, support_yaws[4])
            else:
                piece_ok = stacks_ok and self._beam_parked(beam)
            piece_ok = piece_ok and bool(available[4])
            branch_ok[b] = bool(piece_ok)
            goal_now[b] = bool(piece_ok and released[b])
            shaping[b] = 0.75 * stack_progress / 4 + 0.25 * float(piece_ok)
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"branch_ok": branch_ok, "pieces_flat": pieces_flat}


class Randomizer(TaskRandomizer):
    SAMPLED_GOAL_KEYS = (
        "condition",
        "rule_side",
        "beam_side",
        "left_site",
        "right_site",
        "row_yaw",
        "cube_half",
        "beam_half",
        "cube_size_mm",
        "beam_size_mm",
        "cube_color",
        "beam_color",
        "upright_top_z",
        "parked_xy",
        "parked_tol_m",
        "xy_tol_m",
    )
    STEM = STEM
    GENERATOR = staticmethod(instance)
    LOOSE_JOINTS = CUBE_JOINTS

    def __init__(self, configuration: dict | None = None) -> None:
        super().__init__()
        if configuration is not None and not isinstance(configuration, dict):
            raise ValueError("configuration must be a mapping")
        self.configuration = deepcopy({} if configuration is None else configuration)
        allowed = {"cube_size", "beam_length", "options", "loose_poses"}
        if set(self.configuration) - allowed:
            raise ValueError("unknown conditional configuration fields")
        self._validate_geometry_options(self.configuration)
        if "options" in self.configuration and not isinstance(self.configuration["options"], dict):
            raise ValueError("options must be a mapping")
        if "loose_poses" in self.configuration and not isinstance(self.configuration["loose_poses"], dict):
            raise ValueError("loose_poses must be a mapping")

    def clone(self):
        return type(self)(self.configuration)

    @staticmethod
    def _validate_geometry_options(configuration: dict) -> dict:
        if not isinstance(configuration, dict):
            raise ValueError("configuration must be a mapping")
        size = configuration.get("cube_size", 0.040)
        length = configuration.get("beam_length", 0.140)
        if size not in CUBE_SIZES or length not in BEAM_LENGTHS:
            raise ValueError("cube_size or beam_length is outside the supported discrete pool")
        return {"cube_half": (size / 2,) * 3, "beam_half": (length / 2, *_BEAM_HALF[1:])}

    @staticmethod
    def configured_scene_xml(configuration: dict) -> str:
        """Compile exactly the requested supported cube size and beam length."""
        randomizer = Randomizer(configuration)
        geometry = randomizer._validate_geometry_options(configuration)
        # Validate semantic selections before allocating a compiled model.
        instance(0, geometry, options=randomizer.configuration.get("options"))
        return build_scene_xml(_scene(geometry))

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's cube size and beam length."""
        return build_scene_xml(_scene(scene_geometry(seed)))

    def make_instance(self, model: Any, seed: int) -> Instance:
        cubes = {castle.compiled_half(model, body) for body in _CUBE_BODIES}
        if len(cubes) != 1:
            raise ValueError(f"conditional cubes must share one compiled size, got {cubes}")
        geometry = {"cube_half": cubes.pop(), "beam_half": castle.compiled_half(model, _BEAM_BODY)}
        for key, actual in (("cube_size", 2 * geometry["cube_half"][0]), ("beam_length", 2 * geometry["beam_half"][0])):
            if key in self.configuration and not np.isclose(self.configuration[key], actual):
                raise ValueError(f"{key} selection does not match compiled geometry")
        return instance(seed, geometry, options=self.configuration.get("options"))

    def randomize(self, model, data, seed=None, request=None):
        """Apply a seed or exact request, rejecting invalid explicit states before mutation.

        The request mapping has the same schema as the constructor configuration.
        Geometry choices require compiling ``configured_scene_xml`` first. Omitted
        semantic fields and a wholly omitted loose pool retain seeded sampling;
        a supplied loose pool must specify all four [x, y, yaw] poses.
        """
        if request is not None:
            if self.configuration:
                raise ValueError("pass configuration either to the constructor or as request, not both")
            return type(self)(request).randomize(model, data, seed=seed)

        from abc_sim.randomization.core import RandomizationState

        from ora.sim.abc.tasks.reasoning_pnp.protocol import (
            _collision_geoms,
            _footprints_collide,
            _geom_footprint,
            _joint_root,
            object_footprints,
            polygons_overlap,
        )

        if "loose_poses" not in self.configuration:
            return super().randomize(model, data, seed=seed, request=request)
        inst = self.make_instance(model, int(seed or 0))
        choices = self.configuration["loose_poses"]
        if set(choices) != set(CUBE_JOINTS):
            raise ValueError("loose_poses must specify x, y and yaw for every cube joint")
        states = self.fixed_reset_poses(inst)
        for joint in CUBE_JOINTS:
            values = np.asarray(choices[joint], dtype=float)
            if values.shape != (3,) or not np.isfinite(values).all() or abs(values[2]) > np.pi:
                raise ValueError(f"{joint} requires finite [x, y, yaw], with yaw within [-pi, pi]")
            states[joint] = pose(*values[:2], z_on_table(inst.goal["cube_half"][2]), yaw=values[2])
        trial = mujoco.MjData(model)
        mujoco.mj_copyData(trial, model, data)
        self._apply_states(model, trial, states)
        mujoco.mj_forward(model, trial)
        footprints = object_footprints(model, trial, CUBE_JOINTS)
        roots = {_joint_root(model, joint)[0] for joint in CUBE_JOINTS}
        geom_roots = model.body_rootid[model.geom_bodyid]
        obstacles = [
            _geom_footprint(model, trial, int(g)) for g in _collision_geoms(model) if int(geom_roots[g]) not in roots
        ]
        regions = self.destination_regions(inst)
        xmin, xmax, ymin, ymax = self.SUPPLY_BOUNDS
        placed = []
        for joint, pieces in footprints.items():
            for fp in pieces:
                vertices = fp.vertices
                if not np.all(
                    (vertices[:, 0] >= xmin)
                    & (vertices[:, 0] <= xmax)
                    & (vertices[:, 1] >= ymin)
                    & (vertices[:, 1] <= ymax)
                ):
                    raise ValueError(f"{joint} footprint exceeds supply bounds")
                if any(polygons_overlap(vertices, r.vertices(), clearance_m=self.scatter_clearance_m) for r in regions):
                    raise ValueError(f"{joint} overlaps a reserved build or beam region")
                if any(_footprints_collide(fp, other, self.scatter_clearance_m) for other in (*obstacles, *placed)):
                    raise ValueError(f"{joint} overlaps a cube, fixture or robot")
            placed.extend(pieces)
        xy = np.asarray([states[j]["pos"][:2] for j in CUBE_JOINTS])
        if np.any(np.ptp(xy, axis=0) < self.scatter_min_span):
            raise ValueError("cube layout must span at least 0.10 m on both X and Y")
        self.finalize_instance(inst, states)
        self._ensure_certified(model, inst)
        self.apply_scene(model, data, inst)
        self._apply_states(model, data, states)
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        return self.finalize_state(
            model, RandomizationState(seed=int(seed or 0), object_states=states, metadata=inst.to_metadata())
        )

    def finalize_state(self, model, state):
        """Record the fully resolved request for exact reconstruction and scene replay."""
        state = super().finalize_state(model, state)
        goal = state.metadata["goal"]
        state.metadata["configuration"] = {
            "cube_size": 2 * goal["cube_half"][0],
            "beam_length": 2 * goal["beam_half"][0],
            "options": {
                "rule_side": goal["rule_side"],
                "beam_side": goal["beam_side"],
                "spacing": goal["spacing_m"],
                "center_x": goal["region_center"][0],
                "center_y": goal["region_center"][1],
                "row_delta": goal["row_delta"],
                "cube_color": goal["cube_color"],
                "beam_color": goal["beam_color"],
            },
            "loose_poses": {
                joint: [
                    *state.object_states[joint]["pos"][:2],
                    float(2 * np.arctan2(state.object_states[joint]["quat"][3], state.object_states[joint]["quat"][0])),
                ]
                for joint in CUBE_JOINTS
            },
        }
        if "loose_poses" in self.configuration:
            state.metadata["configuration"]["loose_poses"] = deepcopy(self.configuration["loose_poses"])
        state.metadata["requested_configuration"] = deepcopy(self.configuration)
        return state

    def destination_regions(self, inst: Instance) -> tuple[Region, ...]:
        goal = inst.goal
        marker_half = (goal["beam_half"][0] + 0.01, goal["beam_half"][1] + 0.01)
        return (
            Region(tuple(goal["region_center"]), tuple(goal["region_half"]), goal["row_yaw"]),
            *(Region(xy, marker_half) for xy in BEAM_MARKER_XY.values()),
        )

    def fixed_reset_poses(self, inst: Instance) -> dict:
        return {BEAM_JOINT: pose(*inst.goal["beam_reset_xy"], z_on_table(inst.goal["beam_half"][2]))}

    def apply_scene(self, model, data, inst: Instance) -> None:
        super().apply_scene(model, data, inst)
        yaw = inst.goal["row_yaw"]
        for name in _CELL_MARKERS:
            model.body_quat[model.body(name).id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        for material, color in inst.goal["material_colors"].items():
            model.mat_rgba[model.material(material).id] = COLORS[color]


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "100",
    "source_spec_name": "Follow a Conditional Instruction",
    "max_chunks": 20,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "The structure selected by the stated rule and the beam's reset marker is built and only that one: a "
        "doorway (two two-cube uprights on the cells with the beam bearing flat across both as a lintel) when the "
        "beam starts on the marker the rule names, otherwise two two-cube towers on the cells with the beam left "
        "within 50 mm of its reset marker. Cube centres within 30 mm of their cells. All pieces released. "
        "The original 12 mm success result is reported separately."
    ),
    "reward_definition": (
        "Placement v2: 0.3 times the sum of reset-normalized native progress at 30, 15 and 5 mm XY tolerances. "
        "The two-stack share is 3/4, split over released supported cube prefixes; the remaining 1/4 requires "
        "the beam in its instructed role and both released stacks. A held support removes dependent credit. "
        "Maximum reward is 0.9; practical completion alone does not award maximum credit. "
        "The separate beam parking tolerance remains unchanged."
    ),
    "simplifications": (
        "The beam starts on the right or left marker in the native top view, and the rule names one of the two "
        "markers, independently by seed. Both branches use one spacing list. Two visible cells follow the sampled "
        "build row. Cubes scatter outside construction and beam-marker regions."
    ),
    "seed_params": (
        "rule marker side; beam marker; cell spacing; build-row translation and yaw; colours; loose cube XY/yaw."
    ),
    "randomization_protocol": {
        "seeds": list(range(20)),
        "topology": "fixed",
        "object_count": "fixed",
        "supply_bounds": list(Randomizer.SUPPLY_BOUNDS),
        "clearance_m": Randomizer.scatter_clearance_m,
        "min_span_xy": list(Randomizer.scatter_min_span),
        "placement": "full-area footprint rejection, applied to data.qpos",
        "varying_axes": [
            "rule marker side",
            "beam marker",
            "cell spacing (1 mm steps, shared by both branches)",
            "build-row translation",
            "build-row yaw (up to 23 degrees)",
            "cube and beam colours",
            "loose cube XY/yaw",
            "scene variants: cube size, beam length",
        ],
        "fixed_axes": {
            "construction_depth": (
                "The build footprint stays within x 0.465-0.645 m, inside the measured table-height workspace."
            ),
            "count": "The reasoning puzzle uses a fixed physical inventory; optional roles never remove bodies.",
            "beam_markers": "The two beam markers stay at the right and left of the native top view.",
        },
    },
}
