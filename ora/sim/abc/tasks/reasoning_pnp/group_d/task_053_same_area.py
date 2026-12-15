"""Fill a sampled six-cell source shape and then rearrange the same six blocks onto a different sampled
six-cell target shape. Shapes, their mirroring, order along table Y and translations vary per seed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_d.common import (
    SUPPLY_BOUNDS,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    ScatterRandomizer,
    SceneDef,
    StageLatch,
    finish_instance,
    marker_body,
    on_table,
    pose,
    sample_item_colors,
    z_on_table,
)

STEM = "same_area"
NAME = f"reasoning_pnp_d_{STEM}"

# --- geometry -------------------------------------------------------------
_BLOCK_HALF = (0.019, 0.019, 0.0125)  # 38 x 38 x 25 mm square blocks
_BLOCK_MASS = 0.05
_N_BLOCKS = 6

# Canonical scoring sites; visual markers follow the sampled array translations.
# 2x3 grid (upper workspace): 3 columns x 2 rows.
_GRID_SITES = tuple((x, y) for y in (0.20, 0.28) for x in (0.43, 0.51, 0.59))
# 1x6 row (lower workspace), centred on the table x, 80 mm spacing.
_ROW_SITES = tuple((0.53, y) for y in (-0.30, -0.22, -0.14, -0.06, 0.02, 0.10))


# Separated, reachable supply poses (middle band; two rows of three).
_SUPPLY_XY = tuple((x, y) for y in (-0.04, 0.04) for x in (0.43, 0.51, 0.59))

BLOCK_JOINTS = tuple(f"s30d_{STEM}_b{k}_joint" for k in range(_N_BLOCKS))
_BLOCK_BODIES = tuple(f"s30d_{STEM}_b{k}" for k in range(_N_BLOCKS))

_SITE_TOL_M = 0.008  # 8 mm centre tolerance for "occupied"
_REFERENCE_SETTLE_SECONDS = 0.5
_MAX_DRIFT_M = 0.003


# Six-cell shapes on the 80 mm site pitch as ``(i, j)`` cell indices: ``i`` steps
# along table X (at most three cells fit the reachable depth), ``j`` along table Y.
_PITCH = 0.08
_SHAPES: dict[str, tuple[tuple[int, int], ...]] = {
    "rectangle_3x2": tuple((i, j) for j in range(2) for i in range(3)),
    "rectangle_2x3": tuple((i, j) for j in range(3) for i in range(2)),
    "row": tuple((0, j) for j in range(6)),
    "l_shape": (*((0, j) for j in range(5)), (1, 0)),
    "zigzag": ((0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3)),
    "offset_rows": ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (1, 3)),
    "t_shape": ((0, 1), (1, 1), (2, 1), (1, 0), (1, 2), (1, 3)),
    "u_shape": ((0, 0), (2, 0), (0, 1), (1, 1), (2, 1), (1, 2)),
    "p_shape": ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (0, 3)),
    "branching_stair": ((0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (1, 3)),
}
# Both shapes and the gap between them fit this y window with room left for supply.
_Y_WINDOW = (-0.38, 0.38)
_MIN_SHAPE_GAP = 0.08  # Y edge gap for diversified layouts; the preserved baseline has 62 mm.
_BASELINE_SHAPE_PAIR = ("rectangle_3x2", "row")
_CELL = 2 * _BLOCK_HALF[0]


def _extent(cells: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    return 1 + max(i for i, _ in cells), 1 + max(j for _, j in cells)


def _span(n: int) -> float:
    """Edge-to-edge length of ``n`` cells on the site pitch."""
    return (n - 1) * _PITCH + _CELL


def _shape_pairs() -> list[tuple[str, str]]:
    """Ordered (source, target) pairs of different shapes that fit the y window together."""
    room = _Y_WINDOW[1] - _Y_WINDOW[0] - _MIN_SHAPE_GAP
    return [
        (source, target)
        for source in _SHAPES
        for target in _SHAPES
        if source != target and _span(_extent(_SHAPES[source])[1]) + _span(_extent(_SHAPES[target])[1]) <= room - 0.08
    ]


_SHAPE_PAIRS = tuple(_shape_pairs())
# Fixed shuffle so consecutive seeds walk every shape pair once per cycle.
_PAIR_SCHEDULE = tuple(int(k) for k in np.random.default_rng(530).permutation(len(_SHAPE_PAIRS)))


def _place(cells, rng, *, y_lo: float) -> list[tuple[float, float]]:
    """Mirror ``cells`` at random, then lay them out with their lowest-y edge at ``y_lo``."""
    nx, ny = _extent(cells)
    flip_i, flip_j = bool(rng.integers(2)), bool(rng.integers(2))
    cells = [(nx - 1 - i if flip_i else i, ny - 1 - j if flip_j else j) for i, j in cells]
    x_lo = SUPPLY_BOUNDS[0] + _BLOCK_HALF[0]
    x_hi = SUPPLY_BOUNDS[1] - _BLOCK_HALF[0] - (nx - 1) * _PITCH
    x0 = float(rng.uniform(x_lo, x_hi))
    y0 = y_lo + _BLOCK_HALF[1]
    return [(x0 + i * _PITCH, y0 + j * _PITCH) for i, j in sorted(cells, key=lambda c: (c[1], c[0]))]


def _layout(seed: int) -> tuple[str, str, list[tuple[float, float]], list[tuple[float, float]]]:
    """Return ``(source_shape, target_shape, source_sites, target_sites)`` for ``seed``.

    Seed 0 keeps the canonical 3x2 rectangle and six-cell row. Other seeds draw a
    scheduled pair of different shapes, mirror each, choose which one lies towards +y, and
    translate both inside the reachable footprint envelope.
    """
    if seed == 0:
        return *_BASELINE_SHAPE_PAIR, list(_GRID_SITES), list(_ROW_SITES)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 53]))
    source, target = _SHAPE_PAIRS[_PAIR_SCHEDULE[(int(seed) - 1) % len(_SHAPE_PAIRS)]]
    spans = {name: _span(_extent(_SHAPES[name])[1]) for name in (source, target)}
    slack = _Y_WINDOW[1] - _Y_WINDOW[0] - _MIN_SHAPE_GAP - spans[source] - spans[target]
    margin, gap = np.sort(rng.uniform(0.0, slack, size=2))
    first, second = (source, target) if rng.integers(2) else (target, source)
    first_lo = _Y_WINDOW[0] + float(margin)
    second_lo = first_lo + spans[first] + _MIN_SHAPE_GAP + float(gap - margin)
    sites = {first: _place(_SHAPES[first], rng, y_lo=first_lo), second: _place(_SHAPES[second], rng, y_lo=second_lo)}
    return source, target, sites[source], sites[target]


def _scene() -> SceneDef:
    boxes = [
        Box(_BLOCK_BODIES[k], BLOCK_JOINTS[k], _BLOCK_HALF, "blue", _BLOCK_MASS, _SUPPLY_XY[k])
        for k in range(_N_BLOCKS)
    ]
    markers = ""
    for i, (x, y) in enumerate(_GRID_SITES):
        markers += marker_body(f"{STEM}_g{i}", (x, y), (_BLOCK_HALF[0], _BLOCK_HALF[1]), "green")
    for i, (x, y) in enumerate(_ROW_SITES):
        markers += marker_body(f"{STEM}_r{i}", (x, y), (_BLOCK_HALF[0], _BLOCK_HALF[1]), "amber")
    return SceneDef(STEM, f"yam_reasoning_pnp_d_{STEM}", tuple(boxes), markers)


SCENE: SceneDef = _scene()


def instance(seed: int, *, options: dict[str, Any] | None = None) -> Instance:
    if options is None:
        source_shape, target_shape, grid_sites, row_sites = _layout(seed)
    else:
        from .same_area_controls import layout

        grid_sites, row_sites = layout(options)
        source_shape, target_shape = options["source_shape"], options["target_shape"]

    # All six blocks occupy the row in the final configuration.
    z = z_on_table(_BLOCK_HALF[2])
    ref: dict[str, dict[str, list[float]]] = {
        BLOCK_JOINTS[k]: pose(row_sites[k][0], row_sites[k][1], z) for k in range(_N_BLOCKS)
    }
    # First, all six blocks must be released on the 2x3 grid.
    grid_filled = {BLOCK_JOINTS[k]: pose(grid_sites[k][0], grid_sites[k][1], z) for k in range(_N_BLOCKS)}

    marker_layout = {f"s30d_mk_{STEM}_g{i}": [grid_sites[i][0], grid_sites[i][1]] for i in range(_N_BLOCKS)}
    marker_layout.update({f"s30d_mk_{STEM}_r{i}": [row_sites[i][0], row_sites[i][1]] for i in range(_N_BLOCKS)})

    prompt = (
        "First place all six blue square blocks on the six green cells, one block per cell. "
        "Once the green cells are full and settled, rearrange the same six blocks onto the six "
        "amber cells, a different shape with the same area, so every amber cell holds a block "
        "and the green cells are left empty. Let go and keep the blocks resting on the table."
    )
    goal = {
        "kind": "same_area",
        "source_shape": source_shape,
        "target_shape": target_shape,
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "stage_seconds": 0.0,
        "max_drift_m": _MAX_DRIFT_M,
        "grid_sites": [list(s) for s in grid_sites],
        "row_sites": [list(s) for s in row_sites],
        "prestage_reference_poses": [grid_filled],
        "block_half": list(_BLOCK_HALF),
        "site_tol_m": _SITE_TOL_M,
        "table_top_z": TABLE_TOP_Z,
        "marker_layout": marker_layout,
    }
    return finish_instance(
        Instance(NAME, int(seed), prompt, goal, ref),
        SCENE,
        regions=tuple((site, _BLOCK_HALF[:2]) for site in [*grid_sites, *row_sites]),
        marker_colors=("green", "amber"),
        color_assignment=(
            {"blue": options["color"]}
            if options is not None
            else sample_item_colors(seed, ("blue",), exclude=("green", "amber"), salt=553)
        ),
    )


def _site_occupancy(block_xy: np.ndarray, sites: np.ndarray, eligible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest distances ``(per_site_to_block, per_block_to_site)`` in XY."""

    d = np.linalg.norm(block_xy[:, None, :] - sites[None, :, :], axis=2)
    d = np.where(eligible[:, None], d, np.inf)
    return d.min(axis=0), d.min(axis=1)


class Evaluator(ReasoningStateEvaluator):
    max_drift_m = _MAX_DRIFT_M
    placement_tolerance_keys = ("site_tol_m",)

    def object_joints(self) -> tuple[str, ...]:
        return BLOCK_JOINTS

    def reset(self, *, nworld: int = 1) -> None:
        super().reset(nworld=nworld)
        self._stage = StageLatch(nworld)

    def _configure(self, goal: dict[str, Any]) -> None:
        self._grid = np.asarray(goal["grid_sites"], dtype=np.float64)
        self._row = np.asarray(goal["row_sites"], dtype=np.float64)
        self._block_half = np.asarray(goal["block_half"], dtype=np.float64)
        self._tol = float(goal["site_tol_m"])
        self._table_z = float(goal["table_top_z"])

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        stage1_now = np.zeros(batch, bool)
        final_geom = np.zeros(batch, bool)
        row_frac = np.zeros(batch)
        grid_frac = np.zeros(batch)
        for b in range(batch):
            xy = positions[b, :, :2]
            table_ok = on_table(positions[b, :, 2], float(self._block_half[2]), self._table_z)
            all_on_table = bool(table_ok.all())

            eligible = self._placement_nonpenetrating(positions[b], yaws[b], self._block_half, quats=quats[b])
            eligible &= table_ok & ~grasped[b]
            grid_site_nn, grid_block_nn = _site_occupancy(xy, self._grid, eligible)
            row_site_nn, row_block_nn = _site_occupancy(xy, self._row, eligible)

            grid_sites_full = bool(np.all(grid_site_nn <= self._tol))
            grid_blocks_on = bool(np.all(grid_block_nn <= self._tol))
            grid_empty = bool(np.all(grid_site_nn > self._tol))
            row_sites_full = bool(np.all(row_site_nn <= self._tol))
            row_blocks_on = bool(np.all(row_block_nn <= self._tol))

            grid_frac[b] = float(np.mean(grid_site_nn <= self._tol))
            row_frac[b] = float(np.mean(row_site_nn <= self._tol))

            stage1_now[b] = grid_sites_full and grid_blocks_on and all_on_table and released[b]
            final_geom[b] = row_sites_full and row_blocks_on and grid_empty and all_on_table

        reached = self._stage.advance(stage1_now)
        goal_now = final_geom & reached & released
        shaping = np.clip(
            np.where(reached, 0.5 + 0.5 * row_frac, 0.5 * grid_frac),
            0.0,
            1.0,
        )
        shaping = np.where(final_geom & self._stage.reached & released, 1.0, shaping)
        return (
            goal_now,
            shaping,
            {
                "row_filled": row_frac.astype(np.float32),
                "stage1_reached": reached.copy(),
                "stage1_observed": self._stage.reached.copy(),
            },
        )


class Randomizer(ScatterRandomizer):
    STEM = STEM
    GENERATOR = staticmethod(instance)

    def __init__(self, *, options: dict[str, Any] | None = None) -> None:
        from copy import deepcopy

        super().__init__()
        self.options = deepcopy(options)

    def clone(self):
        return type(self)(options=self.options)

    def randomize(self, model, data, seed=None, request=None):
        from .explicit_reset import configuration_request
        from .same_area_controls import randomize_exact

        if request is not None:
            if self.options is not None:
                raise ValueError("provide configuration either at construction or in the reset request, not both")
            options = configuration_request(request)
        else:
            options = self.options
        if options is None:
            return super().randomize(model, data, seed=seed)
        return randomize_exact(self, model, data, int(seed) if seed is not None else 0, options)


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "053",
    "source_spec_name": "Same Area, Different Shape",
    "max_chunks": 36,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "Two-stage practical success at 30 mm radial XY tolerance: first fill every cell of the green source shape, "
        "one table-supported block per cell, and release the blocks to record the prerequisite. Then "
        "place all six blocks on distinct amber target sites, leave the source shape empty, and release the "
        "table-supported blocks. A row reached without the recorded grid stage fails. "
        "The original 8 mm success rule is reported separately as legacy_success."
    ),
    "reward_definition": (
        "Placement profile reasoning_pnp_placement_v2: 0.3 * (p_30mm + p_15mm + p_5mm), maximum 0.9. "
        "Each precision tier independently records the required grid stage and normalizes remaining "
        "task progress from its own reset baseline. Occupancy counts released, supported, nonpenetrating blocks "
        "independently; recorded grid credit persists during row rearrangement. Stage-order conditions are "
        "preserved. A finer row earns finer completion credit only after its matching grid "
        "prerequisite was observed. Original 8 mm normalized reward is reported as legacy_reward."
    ),
    "legacy_success_definition": (
        "Two-stage: first every cell of the green source shape is occupied by a block (nearest-site within 8 mm, one "
        "block per cell, all table-supported) and released (recorded immediately). Final success "
        "requires all six blocks on the amber target sites (within 8 mm each), the source shape empty, released. "
        "A row reached without ever latching the grid stage fails."
    ),
    "legacy_reward_definition": (
        "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
        "Only released, supported, nonpenetrating objects contribute placement work; no additive reset bonuses. "
        "Full valid solution scores 1."
    ),
    "simplifications": (
        "Six equal block footprints define area conservation; source and target are two different six-cell "
        "shapes from seven families (rectangles, row, L, zigzag, offset rows, T) on an 80 mm pitch, each "
        "mirrored and translated per seed. Block count and size stay fixed; block color and supply "
        "placements vary."
    ),
    "seed_params": (
        "Independent per-seed semantic parameters, visible color roles, continuous welded-marker "
        "translations, and full-area footprint-aware supply scatter; fixed topology."
    ),
    "randomization_protocol": {
        "colors": "look-alike-free item colors drawn per seed (sample_item_colors)",
        "region_pose": (
            "two different six-cell shapes per seed from seven families, each mirrored, ordered along "
            "table Y and translated; table-axis orientation fixed"
        ),
    },
}
