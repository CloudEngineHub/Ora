"""Same Pieces, New Shape.

Four m x m squares first tile a 2m square, then a 4m x m strip (m = 50 mm in
the registry scene). Both outlines take an independent position and yaw, and
coverage is scored in each outline's own frame. The squares share one color
and each outline has its own color, none equal to the squares'; the prompt
names the outlines by color. A stage latch requires a completed, released
square before the final strip can succeed. Both witness configurations follow
the sampled outline poses. The fixed loose pool scatters throughout the
declared footprint envelope while avoiding both regions.
"""

from __future__ import annotations

from itertools import permutations
from typing import Any

import mujoco
import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_e.common import (
    COLORS,
    TABLE_TOP_Z,
    WORKSPACE_FOOTPRINT_BOUNDS,
    Box,
    Instance,
    ReasoningStateEvaluator,
    ScatterRandomizer,
    SceneDef,
    StageLatch,
    apply_colors,
    compiled_half,
    footprint_coverage,
    from_frame,
    on_table,
    rotated_extent,
    yaw_quat,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_e.scene_builder import build_scene_xml
from ora.sim.abc.tasks.reasoning_pnp.protocol import Region

STEM = "same_pieces"
NAME = f"reasoning_pnp_e_{STEM}"

_MODULE = 0.05  # registry square side m; outlines are 2m x 2m and 4m x m
_HALF_Z = 0.0125
_SQUARE_MASS = 0.04

_REGION_Y_LIMIT = 0.24
_EDGE_CLEARANCE = 0.002
_REGION_CLEARANCE = 0.03
_MAX_LAYOUT_TRIES = 512

# Separated pickup area below both outlines.
_SUPPLY_XY = ((0.50, -0.25), (0.61, -0.25), (0.50, 0.25), (0.64, 0.25))

SQUARE_JOINTS = tuple(f"s30e_{STEM}_q{k}_joint" for k in range(4))
_SQUARE_BODIES = tuple(f"s30e_{STEM}_q{k}" for k in range(4))
_MARKER_A_BODY = f"s30e_{STEM}_mk_sqA"
_MARKER_B_BODY = f"s30e_{STEM}_mk_stripB"
_MARKER_A_MAT = f"{_MARKER_A_BODY}_mat"
_MARKER_B_MAT = f"{_MARKER_B_BODY}_mat"

_HUES = ("red", "green", "blue", "amber", "purple", "cyan", "orange", "pink", "lime", "navy")
_MARKER_Z = TABLE_TOP_Z + 0.001

_UNCOVERED_MAX = 0.03
_EXCESS_MAX = 0.03
_OVERLAP_MAX = 0.01
_TILT_MAX_RAD = float(np.deg2rad(5.0))
_REFERENCE_SETTLE_SECONDS = 2.0
_MAX_DRIFT_M = 0.003


def _tilt_from_quats(quats: np.ndarray) -> np.ndarray:
    """Tilt of each body's +z axis from world +z (radians), wxyz quats ``(n, 4)``."""

    x, y = quats[:, 1], quats[:, 2]
    zz = 1.0 - 2.0 * (x * x + y * y)
    return np.arccos(np.clip(zz, -1.0, 1.0))


def _marker_body(name: str, half_xy: tuple[float, float], material: str) -> str:
    """A named static body carrying a thin opaque floor decal (reposed and recolored per seed)."""

    return (
        f'    <body name="{name}" pos="0.60 0.00 {_MARKER_Z:.4f}">\n'
        f'      <geom name="{name}_g" type="box" size="{half_xy[0]:.4f} {half_xy[1]:.4f} 0.001" '
        f'contype="0" conaffinity="0" material="{material}"/>\n'
        f"    </body>\n"
    )


def _square_half(module: float) -> tuple[float, float, float]:
    return (module / 2, module / 2, _HALF_Z)


def _square_poses(center, yaw: float, module: float) -> dict[str, dict[str, list[float]]]:
    """Stage-A config: 2 x 2 grid filling the square outline."""

    z = z_on_table(_HALF_Z)
    h = module / 2
    local = np.asarray([(-h, -h), (h, -h), (-h, h), (h, h)])
    world = from_frame(local, center, yaw)
    return {SQUARE_JOINTS[k]: {"pos": [*world[k].tolist(), z], "quat": yaw_quat(yaw)} for k in range(4)}


def _strip_poses(center, yaw: float, module: float) -> dict[str, dict[str, list[float]]]:
    """Stage-B config: four squares in a row filling the strip outline along its local x."""

    z = z_on_table(_HALF_Z)
    h = module / 2
    local = np.asarray([(-3 * h, 0.0), (-h, 0.0), (h, 0.0), (3 * h, 0.0)])
    world = from_frame(local, center, yaw)
    return {SQUARE_JOINTS[k]: {"pos": [*world[k].tolist(), z], "quat": yaw_quat(yaw)} for k in range(4)}


def _scene(module: float = _MODULE) -> SceneDef:
    # One material per square (color "") so each reset paints them.
    boxes = [
        Box(_SQUARE_BODIES[k], SQUARE_JOINTS[k], _square_half(module), "", _SQUARE_MASS, _SUPPLY_XY[k])
        for k in range(4)
    ]
    # Square 2m x 2m and strip 4m x m in their own frames; both turn via body_quat.
    markers = _marker_body(_MARKER_A_BODY, (module, module), _MARKER_A_MAT)
    markers += _marker_body(_MARKER_B_BODY, (2 * module, module / 2), _MARKER_B_MAT)
    return SceneDef(
        STEM, f"yam_reasoning_pnp_e_{STEM}", tuple(boxes), markers, materials=(_MARKER_A_MAT, _MARKER_B_MAT)
    )


SCENE: SceneDef = _scene()

# Whole-millimetre edges preserve half-millimetre extents in the compiled scene.
_MODULE_RANGE_MM = (40, 56)


def variant_module(seed: int | None = None) -> float:
    """Module m of the compiled scene; ``seed`` selects one scene variant (``None``: registry 50 mm)."""

    if seed is None:
        return _MODULE
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 16, 9]))
    return int(rng.integers(_MODULE_RANGE_MM[0], _MODULE_RANGE_MM[1] + 1)) / 1000


def same_pieces_scene(seed: int | None = None) -> SceneDef:
    """The task scene; ``seed`` selects the compiled module of the squares and both outlines."""

    return _scene(variant_module(seed))


def _colors(seed: int) -> tuple[str, str, str]:
    """Piece color and two distinct outline colors, neither equal to the piece color."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 16, 1]))
    piece, *rest = (str(h) for h in rng.permutation(_HUES))
    square_outline, strip_outline = (str(c) for c in rng.permutation([*rest, "slate"])[:2])
    return piece, square_outline, strip_outline


def _region_layout(seed: int, module: float) -> tuple[list[float], float, list[float], float]:
    """Centres and yaws of the square and strip outlines, separated and inside the workspace."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 16, 2]))
    halves = ((module, module), (2 * module, module / 2))
    radii = [float(np.hypot(*h)) for h in halves]
    x0, x1, _, _ = WORKSPACE_FOOTPRINT_BOUNDS
    for _ in range(_MAX_LAYOUT_TRIES):
        # The square repeats every quarter turn and the strip every half turn.
        yaws = (float(rng.uniform(-np.pi / 4, np.pi / 4)), float(rng.uniform(-np.pi / 2, np.pi / 2)))
        lows, highs = [], []
        for half, yaw in zip(halves, yaws, strict=True):
            ex, ey = rotated_extent(half, yaw)
            lows.append((x0 + ex + _EDGE_CLEARANCE, -_REGION_Y_LIMIT + ey))
            highs.append((x1 - ex - _EDGE_CLEARANCE, _REGION_Y_LIMIT - ey))
        if any(lo[0] > hi[0] for lo, hi in zip(lows, highs, strict=True)):
            continue  # this yaw makes the outline longer than the workspace is deep
        centers = [rng.uniform(lo, hi) for lo, hi in zip(lows, highs, strict=True)]
        if np.linalg.norm(centers[0] - centers[1]) >= sum(radii) + _REGION_CLEARANCE:
            return centers[0].tolist(), yaws[0], centers[1].tolist(), yaws[1]
    raise RuntimeError(f"seed {seed}: could not place two separated outlines for module {module}")


MODULE_OPTIONS_MM = tuple(range(_MODULE_RANGE_MM[0], _MODULE_RANGE_MM[1] + 1))
CONFIGURATION_KEYS = frozenset(
    (
        "module_mm",
        "piece_color",
        "square_color",
        "strip_color",
        "square_center",
        "square_yaw",
        "strip_center",
        "strip_yaw",
        "supply",
    )
)


def validate_configuration(configuration: dict, module: float) -> None:
    """Validate explicit reset choices without replacing or resampling selections."""
    if set(configuration) != CONFIGURATION_KEYS:
        raise ValueError(f"configuration requires exactly {sorted(CONFIGURATION_KEYS)}")
    if configuration["module_mm"] not in MODULE_OPTIONS_MM or not np.isclose(module * 1000, configuration["module_mm"]):
        raise ValueError("module_mm must match the compiled scene and be an integer from 40 through 56")
    piece = configuration["piece_color"]
    colors = (configuration["square_color"], configuration["strip_color"])
    if piece not in _HUES or any(c not in (*_HUES, "slate") for c in colors):
        raise ValueError("piece color must come from the native hue pool; outlines may also be slate")
    if len({piece, *colors}) != 3:
        raise ValueError("piece and both outline colors must all differ")
    halves = ((module, module), (2 * module, module / 2))
    centers = []
    for name, half, yaw_limit in zip(("square", "strip"), halves, (np.pi / 4, np.pi / 2), strict=True):
        center = np.asarray(configuration[f"{name}_center"], dtype=float)
        yaw = float(configuration[f"{name}_yaw"])
        if center.shape != (2,) or not np.isfinite(center).all() or not np.isfinite(yaw) or abs(yaw) > yaw_limit:
            raise ValueError(f"{name}: finite XY center and yaw within +/- {yaw_limit} radians required")
        ex, ey = rotated_extent(half, yaw)
        x0, x1, _, _ = WORKSPACE_FOOTPRINT_BOUNDS
        low = np.array((x0 + ex + _EDGE_CLEARANCE, -_REGION_Y_LIMIT + ey))
        high = np.array((x1 - ex - _EDGE_CLEARANCE, _REGION_Y_LIMIT - ey))
        if np.any(center < low - 1e-12) or np.any(center > high + 1e-12):
            raise ValueError(f"{name}: center must be in {low.tolist()} .. {high.tolist()} for selected size/yaw")
        centers.append(center)
    if np.linalg.norm(centers[0] - centers[1]) < sum(np.hypot(*half) for half in halves) + _REGION_CLEARANCE:
        raise ValueError("outline bounding circles require 30 mm separation")
    supply = np.asarray(configuration["supply"], dtype=float)
    if supply.shape != (4, 3) or not np.isfinite(supply).all() or np.any(np.abs(supply[:, 2]) > np.pi):
        raise ValueError("supply requires four [x metres, y metres, yaw radians] rows; yaw in [-pi, pi]")


def configuration_from_state(state) -> dict:
    """Export every resolved diversification choice from a native reset."""
    from ora.sim.abc.tasks.reasoning_pnp._predicates import yaw_from_quat

    goal = state.metadata["goal"]
    return {
        "module_mm": round(2000 * goal["halves"][0][0]),
        "piece_color": goal["piece_color"],
        "square_color": goal["outline_colors"]["square"],
        "strip_color": goal["outline_colors"]["strip"],
        "square_center": list(goal["square_center"]),
        "square_yaw": goal["square_yaw"],
        "strip_center": list(goal["strip_center"]),
        "strip_yaw": goal["strip_yaw"],
        "supply": [
            [*state.object_states[j]["pos"][:2], float(yaw_from_quat(np.asarray(state.object_states[j]["quat"])))]
            for j in SQUARE_JOINTS
        ],
    }


def configuration_scene_xml(configuration: dict) -> str:
    """Compile the explicitly selected module through the native scene builder."""
    module = float(configuration["module_mm"]) / 1000
    validate_configuration(configuration, module)
    return build_scene_xml(_scene(module))


def instance(seed: int, module: float = _MODULE, *, configuration: dict | None = None) -> Instance:
    """Sample one two-stage puzzle for squares of side ``module``."""

    if configuration is not None:
        validate_configuration(configuration, module)
        piece_color = configuration["piece_color"]
        square_outline = configuration["square_color"]
        strip_outline = configuration["strip_color"]
        sq_center = configuration["square_center"]
        strip_center = configuration["strip_center"]
        sq_yaw = configuration["square_yaw"]
        strip_yaw = configuration["strip_yaw"]
    else:
        piece_color, square_outline, strip_outline = _colors(seed)
        sq_center, sq_yaw, strip_center, strip_yaw = _region_layout(seed, module)
    square_wh = (2 * module, 2 * module)
    strip_wh = (4 * module, module)

    square_cfg = _square_poses(sq_center, sq_yaw, module)
    strip_cfg = _strip_poses(strip_center, strip_yaw, module)
    side_mm = round(1000 * module)
    prompt = (
        f"Use the four {piece_color} squares in two steps. First cover the {square_outline} "
        f"{2 * side_mm} x {2 * side_mm} mm square outline; once it is complete and released, rearrange the "
        f"same four squares to cover the {strip_outline} {4 * side_mm} x {side_mm} mm strip outline. Keep "
        "every piece flat, do not add or remove pieces, and let go so they rest on the table."
    )
    goal = {
        "kind": "same_pieces",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "stage_seconds": 0.0,
        "max_drift_m": _MAX_DRIFT_M,
        "square_center": list(sq_center),
        "square_yaw": sq_yaw,
        "square_wh": list(square_wh),
        "strip_center": list(strip_center),
        "strip_yaw": strip_yaw,
        "strip_wh": list(strip_wh),
        "piece_color": piece_color,
        "outline_colors": {"square": square_outline, "strip": strip_outline},
        "scene_colors": dict.fromkeys(_SQUARE_BODIES, piece_color),
        "marker_colors": {_MARKER_A_MAT: square_outline, _MARKER_B_MAT: strip_outline},
        "marker_bodies": {
            _MARKER_A_BODY: [*sq_center, _MARKER_Z],
            _MARKER_B_BODY: [*strip_center, _MARKER_Z],
        },
        "marker_quats": {_MARKER_A_BODY: yaw_quat(sq_yaw), _MARKER_B_BODY: yaw_quat(strip_yaw)},
        "halves": [list(_square_half(module)) for _ in range(4)],
        "piece_half_z": _HALF_Z,
        "placement_tolerance_m": 0.030,
        "uncovered_frac_max": _UNCOVERED_MAX,
        "excess_frac_max": _EXCESS_MAX,
        "overlap_frac_max": _OVERLAP_MAX,
        "tilt_max_rad": _TILT_MAX_RAD,
        "table_top_z": TABLE_TOP_Z,
        "prestage_reference_poses": [
            {j: {"pos": list(p["pos"]), "quat": list(p["quat"])} for j, p in square_cfg.items()}
        ],
    }
    return Instance(NAME, int(seed), prompt, goal, strip_cfg)


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("placement_tolerance_m",)
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return SQUARE_JOINTS

    def reset(self, *, nworld: int = 1) -> None:
        super().reset(nworld=nworld)
        self._stage = StageLatch(nworld)

    def _configure(self, goal: dict[str, Any]) -> None:
        self._placement_tolerance = float(goal["placement_tolerance_m"])
        self._sq_center = np.asarray(goal["square_center"], dtype=np.float64)
        self._sq_yaw = float(goal["square_yaw"])
        self._sq_wh = (float(goal["square_wh"][0]), float(goal["square_wh"][1]))
        self._strip_center = np.asarray(goal["strip_center"], dtype=np.float64)
        self._strip_yaw = float(goal["strip_yaw"])
        self._strip_wh = (float(goal["strip_wh"][0]), float(goal["strip_wh"][1]))
        self._halves = [np.asarray(h, dtype=np.float64) for h in goal["halves"]]
        self._half_z = float(goal["piece_half_z"])
        self._unc_max = float(goal["uncovered_frac_max"])
        self._exc_max = float(goal["excess_frac_max"])
        self._ovl_max = float(goal["overlap_frac_max"])
        self._tilt_max = float(goal["tilt_max_rad"])
        self._table_z = float(goal["table_top_z"])
        module = _compiled_module(self.model)
        if not np.allclose(goal["halves"][-1][:2], (module / 2, module / 2)):
            raise ValueError(f"goal pieces {goal['halves']} do not match the compiled module {module}")

    def _cover_ok(self, pos, quats, yaws, center, rect_wh, rect_yaw) -> bool:
        unc, exc, ovl = footprint_coverage(pos, yaws, self._halves, center, rect_wh, rect_yaw=rect_yaw)
        if not self._placement_nonpenetrating(pos, yaws, self._halves, quats=quats).all():
            return False
        if not self._placement_is_tier:
            return unc <= self._unc_max and exc <= self._exc_max and ovl <= self._ovl_max
        if ovl > self._ovl_max:
            return False
        module = 2 * self._halves[0][0]
        references = (
            _square_poses(center, rect_yaw, module)
            if np.isclose(rect_wh[0], rect_wh[1])
            else _strip_poses(center, rect_yaw, module)
        )
        sites = np.asarray([p["pos"][:2] for p in references.values()])
        for order in permutations(range(4)):
            assigned = sites[list(order)]
            if np.any(np.linalg.norm(pos[:, :2] - assigned, axis=1) > self._placement_tolerance + 1e-12):
                continue
            # Recenter each footprint to test the existing coverage/orientation
            # rules independently of the relaxed placement distance.
            centered = pos.copy()
            centered[:, :2] = assigned
            unc, exc, overlap = footprint_coverage(centered, yaws, self._halves, center, rect_wh, rect_yaw=rect_yaw)
            if unc <= self._unc_max and exc <= self._exc_max and overlap <= self._ovl_max:
                return True
        return False

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        stage_now = np.zeros(batch, bool)
        final_ok = np.zeros(batch, bool)
        for b in range(batch):
            flat = bool(np.all(_tilt_from_quats(quats[b]) <= self._tilt_max))
            table = bool(np.all(on_table(positions[b, :, 2], self._half_z, self._table_z)))
            square_ok = (
                flat
                and table
                and self._cover_ok(positions[b], quats[b], yaws[b], self._sq_center, self._sq_wh, self._sq_yaw)
            )
            strip_ok = (
                flat
                and table
                and released[b]
                and self._cover_ok(positions[b], quats[b], yaws[b], self._strip_center, self._strip_wh, self._strip_yaw)
            )
            stage_now[b] = bool(square_ok and released[b])
            final_ok[b] = bool(strip_ok)
        reached = self._stage.advance(stage_now)
        for b in range(batch):
            goal_now[b] = bool(final_ok[b] and reached[b] and released[b])
            shaping[b] = 0.5 * float(self._stage.reached[b]) + 0.5 * float(final_ok[b] and self._stage.reached[b])
            if final_ok[b] and self._stage.reached[b] and released[b]:
                shaping[b] = 1.0
        return (
            goal_now,
            shaping,
            {
                "stage_reached": reached.copy(),
                "stage_observed": self._stage.reached.copy(),
                "final_cover_ok": final_ok,
            },
        )


def _compiled_module(model: mujoco.MjModel) -> float:
    """Read the module back from the compiled squares and outlines, refusing an inconsistent scene."""

    module = 2 * compiled_half(model, f"{_SQUARE_BODIES[0]}_col")[0]
    expected = {
        **{f"{body}_col": _square_half(module) for body in _SQUARE_BODIES},
        f"{_MARKER_A_BODY}_g": (module, module, 0.001),
        f"{_MARKER_B_BODY}_g": (2 * module, module / 2, 0.001),
    }
    for geom, half in expected.items():
        if not np.allclose(compiled_half(model, geom), half):
            raise ValueError(f"{geom} is {compiled_half(model, geom)}, expected {half} for module {module}")
    return module


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    def __init__(self, configuration: dict | None = None) -> None:
        from copy import deepcopy

        super().__init__()
        self.configuration = deepcopy(configuration)

    def clone(self):
        return type(self)(configuration=self.configuration)

    def randomize(self, model, data, seed=None, request=None):
        if self.configuration is None:
            return super().randomize(model, data, seed=seed, request=request)
        from copy import copy

        # Check the complete layout on private model/data copies. Invalid choices
        # must leave the caller's model arrays and physics state untouched.
        candidate_model = copy(model)
        candidate_data = mujoco.MjData(candidate_model)
        candidate_data.qpos[:] = data.qpos
        candidate_data.qvel[:] = data.qvel
        state = self._randomize_explicit(candidate_model, candidate_data, seed)
        return self._restore_scene(model, data, state)

    def _randomize_explicit(self, model, data, seed):
        from abc_sim.randomization.core import RandomizationState

        from ora.sim.abc.tasks.reasoning_pnp.protocol import (
            _collision_geoms,
            _footprints_collide,
            _geom_footprint,
            object_footprints,
            polygons_overlap,
        )

        inst = self.make_instance(model, 0 if seed is None else int(seed))
        self.apply_scene(model, data, inst)
        states = {}
        for joint, (x, y, yaw) in zip(SQUARE_JOINTS, self.configuration["supply"], strict=True):
            adr = int(model.joint(joint).qposadr[0])
            state = {"pos": [x, y, z_on_table(_HALF_Z)], "quat": yaw_quat(yaw)}
            data.qpos[adr : adr + 7] = [*state["pos"], *state["quat"]]
            states[joint] = state
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        footprints = object_footprints(model, data, SQUARE_JOINTS)
        x0, x1, y0, y1 = self.supply_bounds(inst)
        regions = self.regions(inst)
        roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(j).id]]) for j in SQUARE_JOINTS}
        obstacles = [
            _geom_footprint(model, data, int(g))
            for g in _collision_geoms(model)
            if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
        ]
        placed = []
        for joint in SQUARE_JOINTS:
            for fp in footprints[joint]:
                v = fp.vertices
                if np.any(v < [x0, y0]) or np.any(v > [x1, y1]):
                    raise ValueError(f"{joint}: entire supply footprint must fit in {(x0, x1, y0, y1)}")
                if any(polygons_overlap(v, r.vertices(), clearance_m=self.scatter_clearance_m) for r in regions):
                    raise ValueError(f"{joint}: supply must clear both outlines by 5 mm")
                if any(_footprints_collide(fp, other, self.scatter_clearance_m) for other in (*obstacles, *placed)):
                    raise ValueError(f"{joint}: supply collides with another piece or fixture (5 mm clearance)")
            placed.extend(footprints[joint])
        if np.any(np.ptp(np.asarray(self.configuration["supply"])[:, :2], axis=0) < self.scatter_min_span):
            raise ValueError("supply centers must span at least 100 mm on both X and Y")
        self.finalize_instance(inst, states)
        self._ensure_certified(model, inst)
        state = self.finalize_state(
            model, RandomizationState(seed=inst.seed, object_states=states, metadata=inst.to_metadata())
        )
        state.metadata["explicit_configuration"] = configuration_from_state(state)
        return state

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's module."""

        return build_scene_xml(same_pieces_scene(seed))

    def make_instance(self, model: mujoco.MjModel, seed: int) -> Instance:
        """Sample the episode for the module read back from the compiled model."""

        return instance(seed, _compiled_module(model), configuration=self.configuration)

    SAMPLED_ATTRIBUTES = (
        "square_center",
        "square_yaw",
        "square_wh",
        "strip_center",
        "strip_yaw",
        "strip_wh",
        "piece_color",
        "outline_colors",
    )
    LOOSE_JOINTS = SQUARE_JOINTS

    def regions(self, inst):
        g = inst.goal
        return (
            Region(tuple(g["square_center"]), tuple(np.asarray(g["square_wh"]) / 2), g["square_yaw"]),
            Region(tuple(g["strip_center"]), tuple(np.asarray(g["strip_wh"]) / 2), g["strip_yaw"]),
        )

    def apply_scene(self, model, data, inst):
        goal = inst.goal
        for body, quat in goal["marker_quats"].items():
            model.body_quat[model.body(body).id] = quat
        for material, color in goal["marker_colors"].items():
            model.mat_rgba[model.material(material).id] = COLORS[color]
        apply_colors(model, goal["scene_colors"])
        super().apply_scene(model, data, inst)


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "016",
    "source_spec_name": "Same Pieces, New Shape",
    "max_chunks": 40,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "fixed_axes": (
        "Four identical pieces and the outline proportions define the two-stage reuse puzzle; color is not a "
        "selection target. Both outline poses, the piece color and the two outline colors vary."
    ),
    "success_definition": (
        "The four squares first cover the square outline (flat, released — recorded immediately), then are "
        "rearranged onto the strip's four sites within 30 mm, with flat table support, release, "
        "and at most 1% footprint overlap. Recentered footprints retain the 3% coverage/orientation guards. "
        "Each precision tier independently records the square prerequisite."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of independently reset-normalized "
        "30/15/5 mm native stage progress. Each tier awards half for the square and half for the strip. "
        "The completed released square stage remains credited while rearranging; the strip requires release. "
        "Practical success uses 30 mm; full precision scores 0.9. Explicit legacy retains area coverage."
    ),
    "simplifications": (
        "Four same-size squares fill two outlines in order, each with an independent position and yaw. A "
        "one-way stage latch requires the square before the strip. All loose pieces scatter outside both "
        "regions."
    ),
    "seed_params": (
        "Both outline centers and yaws, the piece color, two distinct outline colors no piece uses, and "
        "full-area square scatter."
    ),
}
