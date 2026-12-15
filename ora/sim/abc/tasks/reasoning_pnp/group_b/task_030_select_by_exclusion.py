"""Task 030 — Select by Exclusion.

Eight blocks start fully inside the source region. The per-seed rule over a sampled key hue and the
triangle shape selects two to five blocks for a result region sized for the largest set. The key
hue, the two region hues and the decoy hues are disjoint draws from a palette without look-alike
pairs, and the prompt names both regions by hue. Source and result swap sides of the table on half
the seeds and translate together; source scatter uses the applied source bounds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C
from ora.sim.abc.tasks.reasoning_pnp.group_b.scene_build import MODELS_DIR, assemble_scene

SPEC_ID = "030"
SOURCE_NAME = "Select by Exclusion"
TASK_NAME = "reasoning_pnp_b_select_by_exclusion"
SCENE_NAME = "reasoning_pnp_b_select_by_exclusion"
SCENE_XML_NAME = "yam_reasoning_pnp_b_select_by_exclusion.xml"
EVALUATOR_NAME = "reasoning_pnp_b_select_by_exclusion"
REFERENCE_SETTLE_SECONDS = 2.0
MAX_CHUNKS = 24
HORIZON_SECONDS = 140.0
# A resting block sits within a millimetre of its table height; 4 mm rejects a
# block held or floating just above the table.
TABLE_Z_TOL_M = 0.004

LAYOUT_DX_RANGE = (0.0, 0.005)
LAYOUT_DY_RANGE = (-0.02, 0.02)

_HZ = 0.0125


def _blk(name, key, tri, shape, half, mat):
    return C.BlockSpec(name, f"{name}_joint", shape, half, 0.07, mat, {"is_key_color": key, "is_triangle": tri})


# 3 non-key boxes, 1 key box, 2 key triangles and 2 non-key triangles.
PIECES: tuple[C.BlockSpec, ...] = (
    _blk("s30_q0", False, False, "box", (0.024, 0.024, _HZ), "s30_q0m"),
    _blk("s30_q1", False, False, "box", (0.030, 0.018, _HZ), "s30_q1m"),
    _blk("s30_q2", False, False, "box", (0.024, 0.024, _HZ), "s30_q2m"),
    _blk("s30_d0", True, False, "box", (0.024, 0.024, _HZ), "s30_key"),
    _blk("s30_d1", True, True, "triangular_prism", (0.028, 0.028, _HZ), "s30_key"),
    _blk("s30_d2", True, True, "triangular_prism", (0.028, 0.028, _HZ), "s30_key"),
    _blk("s30_d3", False, True, "triangular_prism", (0.028, 0.028, _HZ), "s30_d3m"),
    _blk("s30_d4", False, True, "triangular_prism", (0.028, 0.028, _HZ), "s30_d4m"),
)
SOURCE_REGION = C.RegionSpec("s30_source", (0.53, -0.18), (0.09, 0.24), "s30_src", "source")
RESULT_REGION = C.RegionSpec("s30_result", (0.58, 0.24), (0.060, 0.18), "s30_res", "result")
REGIONS = (SOURCE_REGION, RESULT_REGION)
_DECOY_MATERIALS = ("s30_q0m", "s30_q1m", "s30_q2m", "s30_d3m", "s30_d4m")
_DEFAULT_KEY_COLOR = "blue"
_DEFAULT_REGION_COLORS = {"s30_source": "green", "s30_result": "pink"}
MATERIALS: dict[str, tuple[float, float, float, float]] = {
    "s30_q0m": C.COLOR_RGBA["yellow"],
    "s30_q1m": C.COLOR_RGBA["cyan"],
    "s30_q2m": C.COLOR_RGBA["red"],
    "s30_key": C.COLOR_RGBA[_DEFAULT_KEY_COLOR],
    "s30_d3m": C.COLOR_RGBA["black"],
    "s30_d4m": C.COLOR_RGBA["yellow"],
    "s30_src": C.COLOR_RGBA[_DEFAULT_REGION_COLORS["s30_source"]],
    "s30_res": C.COLOR_RGBA[_DEFAULT_REGION_COLORS["s30_result"]],
}
# Per-seed qualifying rule over (key hue?, triangle?) and its prompt text. Every
# rule selects two to five blocks; reference packing checks the sampled
# inventory against both regions.
_RULES: dict[str, tuple[Any, str]] = {
    "not_key_and_not_tri": (lambda k, t: (not k) and (not t), "neither {key} nor triangular"),
    "not_key": (lambda k, t: not k, "not {key}"),
    "not_tri": (lambda k, t: not t, "not triangular"),
    "key": (lambda k, t: k, "{key}"),
    "tri": (lambda k, t: t, "triangular"),
    "key_or_tri": (lambda k, t: k or t, "{key} or triangular"),
    "key_and_tri": (lambda k, t: k and t, "both {key} and triangular"),
    "not_key_and_tri": (lambda k, t: (not k) and t, "triangular but not {key}"),
}
_RULE_KEYS = tuple(_RULES)
_NOMINAL_REGION_CENTER = {
    "s30_source": SOURCE_REGION.center_xy,
    "s30_result": RESULT_REGION.center_xy,
}


def qualifying_indices(rule_key: str) -> tuple[int, ...]:
    """Block indices satisfying the named qualifying rule."""

    fn = _RULES[rule_key][0]
    return tuple(i for i, p in enumerate(PIECES) if fn(bool(p.attrs["is_key_color"]), bool(p.attrs["is_triangle"])))


# Two columns x four rows inside the source region (well-separated, in-bounds for
# the disqualified-stay-in-source containment check after a small perturbation).
_HOME_COLS = (0.50, 0.60)
_HOME_ROWS = (-0.21, -0.07, 0.07, 0.21)
_HOME_XY = {p.joint: (_HOME_COLS[k % 2], _HOME_ROWS[k // 2]) for k, p in enumerate(PIECES)}


def build_scene_xml() -> str:
    return assemble_scene(model_name=SCENE_NAME, pieces=PIECES, home_xy=_HOME_XY, materials=MATERIALS, regions=REGIONS)


def sample_rule_key(seed: int) -> str:
    return _RULE_KEYS[int(seed) % len(_RULE_KEYS)]


def sample_mirrored(seed: int) -> bool:
    """Whether source and result swap sides of the table (mirrored across its centreline)."""

    return bool(np.random.default_rng(np.random.SeedSequence([int(seed), 3013])).integers(2))


def sample_colors(seed: int) -> tuple[str, dict[str, str], dict[str, str]]:
    """Return ``(key hue, region -> hue, decoy material -> hue)`` from one palette draw."""

    hues = C.sample_hues(seed, 3011)
    decoys = hues[3:]
    order = np.random.default_rng(np.random.SeedSequence([int(seed), 3017])).permutation(len(_DECOY_MATERIALS))
    return (
        hues[0],
        {"s30_source": hues[1], "s30_result": hues[2]},
        {m: decoys[int(k) % len(decoys)] for m, k in zip(_DECOY_MATERIALS, order, strict=True)},
    )


def region_centers(seed: int) -> dict[str, list[float]]:
    centers = C.translated_centers(
        _NOMINAL_REGION_CENTER, C.layout_offset(seed, dx=LAYOUT_DX_RANGE, dy=LAYOUT_DY_RANGE)
    )
    if sample_mirrored(seed):
        centers = {name: [x, -y] for name, (x, y) in centers.items()}
    return centers


def build_goal(
    rule_key: str = "not_key_and_not_tri",
    centers: dict[str, list[float]] | None = None,
    key_color: str = _DEFAULT_KEY_COLOR,
    region_colors: dict[str, str] | None = None,
) -> dict[str, Any]:
    goal: dict[str, Any] = {
        "kind": "select_by_exclusion",
        "rule_key": rule_key,
        "key_color": key_color,
        "region_colors": dict(region_colors if region_colors is not None else _DEFAULT_REGION_COLORS),
        "placement_tolerance_m": 0.030,
        "stability_seconds": 0.0,
        "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
    }
    if centers is not None:
        goal["region_centers"] = {k: list(v) for k, v in centers.items()}
        goal["marker_bodies"] = C.marker_bodies_from_centers(centers)
    return goal


def build_prompt(
    rule_key: str, key_color: str = _DEFAULT_KEY_COLOR, region_colors: dict[str, str] | None = None
) -> str:
    colors = region_colors if region_colors is not None else _DEFAULT_REGION_COLORS
    rule = _RULES[rule_key][1].format(key=key_color)
    return (
        f"Move every block that is {rule} into the {colors['s30_result']} region. "
        f"Leave all other blocks inside the {colors['s30_source']} region."
    )


PROMPT = build_prompt(sample_rule_key(0))  # representative prompt for the static spec


def build_instance(seed: int, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    rule_key = sample_rule_key(seed)
    key_color, region_colors, decoys = sample_colors(seed)
    config = dict(overrides or {})
    allowed = {"rule_key", "key_color", "region_colors", "decoy_colors", "mirrored", "dx", "dy", "poses"}
    if set(config) - allowed:
        raise ValueError(f"Unknown options: {sorted(set(config) - allowed)}")
    rule_key = config.get("rule_key", rule_key)
    if rule_key not in _RULES:
        raise ValueError("Unknown exclusion rule")
    key_color = config.get("key_color", key_color)
    region_colors = dict(config.get("region_colors", region_colors))
    decoys = dict(config.get("decoy_colors", decoys))
    if set(region_colors) != {r.name for r in REGIONS} or set(decoys) != set(_DECOY_MATERIALS):
        raise ValueError("Supply every region and decoy material color")
    main_colors = [key_color, *region_colors.values()]
    if any(c not in C.DISTINCT_HUES for c in [*main_colors, *decoys.values()]):
        raise ValueError("Colors must belong to DISTINCT_HUES")
    C.require_compatible_hues([*main_colors, *decoys.values()])
    if len(set(main_colors)) != 3 or set(main_colors) & set(decoys.values()):
        raise ValueError("Key, source and result colors must differ; decoys cannot use them")
    # Five decoys draw all four remaining hues, with exactly one repeated hue.
    if sorted(list(decoys.values()).count(c) for c in set(decoys.values())) != [1, 1, 1, 2]:
        raise ValueError("Decoys must use the four remaining hues, with one hue repeated twice")
    offset = C.layout_offset(seed, dx=LAYOUT_DX_RANGE, dy=LAYOUT_DY_RANGE)
    dx, dy = float(config.get("dx", offset[0])), float(config.get("dy", offset[1]))
    if not (
        np.isfinite([dx, dy]).all()
        and LAYOUT_DX_RANGE[0] <= dx <= LAYOUT_DX_RANGE[1]
        and LAYOUT_DY_RANGE[0] <= dy <= LAYOUT_DY_RANGE[1]
    ):
        raise ValueError("dx must be 0..0.005 m and dy -0.02..0.02 m")
    mirrored = config.get("mirrored", sample_mirrored(seed))
    if not isinstance(mirrored, bool):
        raise ValueError("mirrored must be a boolean")
    centers = C.translated_centers(_NOMINAL_REGION_CENTER, (dx, dy))
    if mirrored:
        centers = {name: [x, -y] for name, (x, y) in centers.items()}
    resolved = dict(
        rule_key=rule_key,
        key_color=key_color,
        region_colors=region_colors,
        decoy_colors=decoys,
        mirrored=mirrored,
        dx=dx,
        dy=dy,
    )
    if "poses" in config:
        resolved["poses"] = config["poses"]
    recolor = {
        **decoys,
        "s30_key": key_color,
        SOURCE_REGION.material: region_colors["s30_source"],
        RESULT_REGION.material: region_colors["s30_result"],
    }
    return {
        "_recolor": recolor,
        "prompt": build_prompt(rule_key, key_color, region_colors),
        "task_name": TASK_NAME,
        "seed": int(seed),
        "goal": build_goal(rule_key, centers, key_color, region_colors),
        "resolved_options": resolved,
    }


class SelectByExclusionEvaluator(C.GroupBEvaluator):
    placement_tolerance_keys = ("placement_tolerance_m",)

    def in_region(self, pos_xy, quat, block_idx, region_name):
        if not self._placement_is_tier or region_name != RESULT_REGION.name:
            return super().in_region(pos_xy, quat, block_idx, region_name)
        vertices = self._project_polygon(self._pieces[block_idx], pos_xy, quat)
        half = self._region_half[region_name] - self.region_margin_m
        overflow = np.maximum(np.abs(vertices - self._region_center[region_name]) - half, 0.0)
        # Euclidean distance preserves the radial tier at region corners.
        distance = float(np.linalg.norm(overflow, axis=1).max())
        return distance <= float(self._active_goal()["placement_tolerance_m"]) + 1e-9

    def __init__(self, *, table_z_tol_m: float = TABLE_Z_TOL_M, **kwargs: Any) -> None:
        super().__init__(table_z_tol_m=table_z_tol_m, **kwargs)

    def pieces(self) -> tuple[C.BlockSpec, ...]:
        return C.compiled_solids(self.model, PIECES)

    def region_specs(self) -> tuple[C.RegionSpec, ...]:
        return REGIONS

    def default_goal(self) -> dict[str, Any]:
        return build_goal()

    def score_world(self, positions, yaws, released, on_table, world, *, quats):
        qualifying = set(qualifying_indices(self._active_goal()["rule_key"]))
        clear = self.nonoverlapping_pieces(positions, quats)
        qual_in_result = 0
        disq_in_source = 0
        disq_in_result = False
        n = len(self._pieces)
        n_disq = n - len(qualifying)
        for i, piece in enumerate(self._pieces):
            in_result = self.in_region(positions[i, :2], quats[i], i, "s30_result")
            in_source = self.in_region(positions[i, :2], quats[i], i, "s30_source")
            if i in qualifying:
                if in_result and on_table[i] and clear[i]:
                    qual_in_result += 1
            else:
                if in_source and on_table[i] and clear[i]:
                    disq_in_source += 1
                if super().in_region(positions[i, :2], quats[i], i, "s30_result"):
                    disq_in_result = True
        nonoverlap = bool(clear.all())
        goal_ok = (
            qual_in_result == len(qualifying)
            and disq_in_source == n_disq
            and not disq_in_result
            and released
            and nonoverlap
            and bool(np.all(on_table))
        )
        # Untouched blocks earn nothing: progress counts selected blocks moved into
        # the result region, scaled by the share of other blocks still in the source.
        progress = (qual_in_result / len(qualifying)) * (disq_in_source / n_disq)
        return (
            goal_ok,
            progress,
            {
                "qualifying_in_result": int(qual_in_result),
                "disqualified_in_source": int(disq_in_source),
                "disqualified_in_result": bool(disq_in_result),
            },
        )


def build_reference(seed: int, goal: dict[str, Any]) -> dict:
    qualifying = set(qualifying_indices(goal["rule_key"]))
    assignment = {p.joint: RESULT_REGION.name if i in qualifying else SOURCE_REGION.name for i, p in enumerate(PIECES)}
    return C.region_reference(PIECES, assignment, REGIONS, goal["region_centers"])


class SelectByExclusionRandomizer(C.ScatterRandomizer):
    def __init__(self, overrides: dict[str, Any] | None = None):
        from copy import deepcopy

        self.overrides = deepcopy(overrides)

    def clone(self):
        from copy import deepcopy

        return type(self)(deepcopy(self.overrides))

    def make_instance(self, model, seed):
        instance = build_instance(seed, self.overrides)
        instance["goal"]["piece_half_extents"] = {
            p.joint: list(p.half_extents) for p in C.compiled_solids(model, PIECES)
        }
        return instance

    def make_reference(self, model, seed, goal):
        qualifying = set(qualifying_indices(goal["rule_key"]))
        pieces = C.compiled_solids(model, PIECES)
        assignment = {
            p.joint: RESULT_REGION.name if i in qualifying else SOURCE_REGION.name for i, p in enumerate(pieces)
        }
        return C.region_reference(pieces, assignment, REGIONS, goal["region_centers"])

    def randomize(self, model, data, seed=None, request=None):
        import copy

        import mujoco

        if request is not None:
            raise ValueError("Pass exact options through SelectByExclusionRandomizer(overrides=...)")
        # Stage model and physics changes so invalid explicit choices cannot mutate a live scene.
        candidate = copy.copy(model)
        staged = mujoco.MjData(candidate)
        staged.qpos[:] = data.qpos
        staged.qvel[:] = data.qvel
        staged.ctrl[:] = data.ctrl
        state = self._randomize_staged(candidate, staged, seed=seed)
        for field in ("body_pos", "body_quat", "mat_rgba"):
            getattr(model, field)[:] = getattr(candidate, field)
        data.qpos[:] = staged.qpos
        data.qvel[:] = staged.qvel
        mujoco.mj_forward(model, data)
        return state

    def _randomize_staged(self, model, data, seed=None, request=None):
        import mujoco

        from ora.sim.abc.tasks.reasoning_pnp.protocol import (
            Region,
            _footprints_collide,
            _geom_footprint,
            polygons_overlap,
        )

        if self.overrides is None or "poses" not in self.overrides:
            state = super().randomize(model, data, seed=seed, request=request)
        else:
            meta = self.make_instance(model, int(seed or 0))
            C.recolor_blocks(model, meta.pop("_recolor"))
            C.apply_marker_bodies(model, meta["goal"]["marker_bodies"])
            state = C.RandomizationState(seed=int(seed or 0), object_states={}, metadata=meta)
        options = state.metadata["resolved_options"]
        if "poses" in options:
            poses = options["poses"]
            if set(poses) != {p.joint for p in PIECES}:
                raise ValueError("Explicit poses must include all eight block joints")
            for piece in C.compiled_solids(model, PIECES):
                xyz = np.asarray(poses[piece.joint], dtype=float)
                if xyz.shape != (3,) or not np.isfinite(xyz).all() or not -np.pi <= xyz[2] <= np.pi:
                    raise ValueError("Each pose must be finite [x_m, y_m, yaw_rad], yaw in [-pi, pi]")
                adr = C.free_joint_adr(model, piece.joint)
                data.qpos[adr : adr + 3] = [xyz[0], xyz[1], C.TABLE_TOP_Z + piece.half_extents[2]]
                data.qpos[adr + 3 : adr + 7] = C.yaw_quat(xyz[2])
            mujoco.mj_forward(model, data)
            collision_geoms = np.flatnonzero((model.geom_contype != 0) | (model.geom_conaffinity != 0))
            roots = {int(model.body_rootid[model.joint(p.joint).bodyid[0]]) for p in PIECES}
            obstacle = [
                _geom_footprint(model, data, int(g))
                for g in collision_geoms
                if int(model.body_rootid[model.geom_bodyid[g]]) not in roots
            ]
            center = np.array(state.metadata["goal"]["region_centers"][SOURCE_REGION.name])
            low, high = center - SOURCE_REGION.half_xy + 0.003, center + SOURCE_REGION.half_xy - 0.003
            result = Region(
                tuple(state.metadata["goal"]["region_centers"][RESULT_REGION.name]), RESULT_REGION.half_xy
            ).vertices()
            placed = []
            for piece in PIECES:
                root = int(model.body_rootid[model.joint(piece.joint).bodyid[0]])
                fps = [
                    _geom_footprint(model, data, int(g))
                    for g in collision_geoms
                    if int(model.body_rootid[model.geom_bodyid[g]]) == root
                ]
                if any(not np.all((fp.vertices >= low) & (fp.vertices <= high)) for fp in fps):
                    raise ValueError(f"{piece.joint}: footprint must fit in source with 3 mm margin")
                if any(polygons_overlap(fp.vertices, result, clearance_m=0.01) for fp in fps):
                    raise ValueError(f"{piece.joint}: requires 10 mm destination clearance")
                if any(_footprints_collide(fp, other, 0.01) for fp in fps for other in obstacle + placed):
                    raise ValueError(f"{piece.joint}: requires 10 mm object/robot clearance")
                placed.extend(fps)
                adr = C.free_joint_adr(model, piece.joint)
                state.object_states[piece.joint] = dict(
                    pos=data.qpos[adr : adr + 3].tolist(), quat=data.qpos[adr + 3 : adr + 7].tolist()
                )
        state.metadata["reference_poses"] = self.make_reference(model, int(seed or 0), state.metadata["goal"])
        C.record_sampled_attributes(
            state.metadata["goal"],
            model=model,
            pieces=C.compiled_solids(model, PIECES),
            seed=int(seed or 0),
            prompt=state.metadata["prompt"],
        )
        if "poses" not in options:
            options["poses"] = {
                p.joint: [
                    *state.object_states[p.joint]["pos"][:2],
                    float(C.yaw_from_quat(np.array(state.object_states[p.joint]["quat"]))),
                ]
                for p in PIECES
            }
        return self.finalize_state(model, state)

    pieces_spec = PIECES
    destination_regions = (RESULT_REGION,)
    destination_slots = ()
    source_region = SOURCE_REGION
    instance_builder = staticmethod(build_instance)
    reference_builder = staticmethod(build_reference)


def group_task() -> C.GroupTask:
    sim_spec = SimTaskSpec(
        name=TASK_NAME,
        env_task=SCENE_NAME,
        prompt=PROMPT,
        max_chunks=MAX_CHUNKS,
        description="Select blocks satisfying a key-hue/triangle exclusion predicate into a hue-named result region.",
        evaluator_name=EVALUATOR_NAME,
        aliases=("sim_reasoning_pnp_b_select_by_exclusion", "select by exclusion"),
    )
    scene_spec = SceneTaskSpec(name=SCENE_NAME, scene_xml=MODELS_DIR / SCENE_XML_NAME)
    return C.GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=SelectByExclusionEvaluator,
        randomizer=SelectByExclusionRandomizer(),
        asset_packages=("i2rt_yam",),
        manifest=MANIFEST,
    )


_FIXED_AXES = (
    "Key-hue/other and triangular/non-triangular are the predicate identities; which blocks carry the "
    "key hue is fixed, the key hue itself, both region hues and the decoy hues are sampled per seed "
    "without overlap from a palette without look-alike pairs.",
    "Starting inside the source region is required by the selection task; destination overlap is forbidden.",
    "Non-disturbance means disqualified objects remain inside source at success.",
)

MANIFEST: dict[str, Any] = {
    "task_id": TASK_NAME,
    "source_spec_id": SPEC_ID,
    "source_spec_name": SOURCE_NAME,
    "prompt": "per-seed qualifying rule and key hue, regions named by hue (see build_prompt); representative: "
    + PROMPT,
    "prompt_generator": "build_instance(seed) -> metadata['prompt'] via sample_rule_key and sample_colors",
    "entrypoint": TASK_NAME,
    "scene_xml": SCENE_XML_NAME,
    "evaluator_name": EVALUATOR_NAME,
    "min_distinct_instances": 20,
    "randomization_protocol": {
        "topology": "fixed",
        "seeds": list(range(20)),
        "marker_translation": "continuous XY plus a source/result side swap, independently seeded",
        "size": "fixed",
        "reference": "per-instance, table-supported",
        "clearance_m": 0.01,
        "fixed_axes": list(_FIXED_AXES),
    },
    "seed_params": {
        "layout": "full source-region scatter; the occupied start is required by the task",
        "scene_vars": (
            "Eight blocks start fully inside the source region. The per-seed rule over the sampled key "
            "hue selects two to five blocks for a result region sized for the largest set. Source and "
            "result swap sides on half the seeds and translate together."
        ),
        "eval_seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    },
    "assets": ["i2rt_yam", "inline box/triangular_prism primitives"],
    "success_definition": (
        "Every qualifying footprint within 30 mm radial distance of the strict result boundary, "
        "no disqualified block in result, all disqualified blocks still inside source, released, "
        "resting within 4 mm of table height, non-overlapping. Success is immediate when these "
        "conditions hold."
    ),
    "reward_definition": (
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of native 30/15/5 mm tier progress. "
        "Tiers measure radial distance from the strict result-footprint boundary; source remains strict. "
        "Progress counts qualifying placements multiplied by retained disqualified blocks. "
        "Physical and release conditions gate task work; untouched reset earns zero; full precision earns 0.9."
    ),
    "units": {"length": "m", "reward": "unitless [0,1]"},
    "horizon": {"max_chunks": MAX_CHUNKS, "seconds": HORIZON_SECONDS},
    "simplifications": list(_FIXED_AXES),
    "integration_notes": "GROUP_TASKS entry 'reasoning_pnp_b_select_by_exclusion'.",
}
