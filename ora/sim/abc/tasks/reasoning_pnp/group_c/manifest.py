"""Per-task metadata for the counting and arithmetic reasoning tasks."""

from __future__ import annotations

from typing import Any

from ora.sim.abc.tasks.reasoning_pnp.group_c.common import (
    COUNTING_COLORS,
    CUBE_HALF_M,
    MAX_DRIFT_M,
    REFERENCE_SETTLE_SECONDS,
)
from ora.sim.abc.tasks.reasoning_pnp.group_c.layouts import (
    MARK_TOL_M,
    REGION_CLEARANCE_M,
    BalanceLayout,
    BarLengthLayout,
    OrderLayout,
    QuantityLayout,
    TenFrameLayout,
)
from ora.sim.abc.tasks.reasoning_pnp.placement_reward import FOOTPRINT_PROFILE_VERSION, PROFILE_VERSION

# Horizon in seconds per source spec (transfer budget captured in notes).
_HORIZON = {
    "042": {"seconds": 120, "transfers": 20},
    "043": {"seconds": 180, "transfers": None},
    "044": {"seconds": 180, "transfers": 24},
    "045": {"seconds": 180, "transfers": 30},
    "046": {"seconds": 180, "transfers": 24},
    "047": {"seconds": 180, "transfers": 30},
    "048": {"seconds": 180, "transfers": 30},
    "049": {"seconds": 240, "transfers": 36},
    "050": {"seconds": 240, "transfers": 36},
    "055": {"seconds": 180, "transfers": 24},
}

# Semantic operands and nuisance poses use independently seeded axes.
_SEED_PARAMS = {
    "042": (
        "quantity = 2 + seed % 5; requested color cycles through the counting palette; independent second color, requested-color "
        "count (quantity + 1 to 7), result side, continuous result pose and full supply scatter"
    ),
    "043": (
        "prefill count = 3 + seed % 5; color cycles through the counting palette; independent cell permutation, frame translation "
        "(+/-12 cm) and loose supply scatter"
    ),
    "044": (
        "count = 4 + seed % 6; color cycles through the counting palette; independent remainder slot (one of six), pair-cluster "
        "translation and full fixed-pool scatter"
    ),
    "045": (
        "red count = 1 + seed % 5; independent blue-count draw with surplus <= 3; independent row swap, "
        "left/right mirror and continuous marker translation"
    ),
    "046": (
        f"three of {len(OrderLayout.ORDER_PALETTE)} colors and their order; per-color order 1-3, proper prefill subset and 1-3 loose spares "
        "per color; independent delivery translation and full loose-pool scatter"
    ),
    "047": (
        f"count = (2, 4, 6, 8, 10, 3, 5, 7, 9)[seed % 9]; color = seed % {len(COUNTING_COLORS)}; independent area translation and "
        "full fixed-pool scatter"
    ),
    "048": (
        "value set = seed % 4 of (1,2,3), (1,2,4), (1,3,5), (2,3,4); independent color legend, splittable "
        "inventory, continuous area translation and full supply scatter"
    ),
    "049": (
        "rows = 2 + seed % 2; columns = 2 + seed % 3; color cycles through the counting palette; independent origin corner, continuous board "
        "translation and scatter"
    ),
    "050": (
        "group size = 2 + seed % 2; count = 7 + seed % 5; color cycles through the counting palette; independent remainder slot "
        "(one of six), continuous region translation and scatter"
    ),
    "055": (
        "target cycles through achievable two-or-three-bar subset sums for the compiled bar set; "
        f"independent per-bar colors ({len(BarLengthLayout.BAR_LENGTHS_MM)} of {len(BarLengthLayout.BAR_PALETTE)}), "
        "continuous lane translation and oriented scatter"
    ),
}

_SUCCESS = {
    "042": (
        "exactly q cubes of the requested color within 30 mm radial XY of the full-footprint "
        "5 mm-clearance feasible region; remaining cubes of that color outside that tolerance, "
        "none overlapping the region without an accepted placement, no cube "
        "of the other color touching the region, no stacks."
    ),
    "043": (
        "every one of the ten marked cells holds exactly one cube (centre within 15 mm), two"
        " spare cubes outside the frame, prefilled cubes undisturbed (<=8 mm), no stacks."
    ),
    "044": (
        "exactly floor(n/2) green pair regions each hold two cubes on their two marks (centre within "
        "15 mm), no partial pair, the orange remainder region holds n mod 2, all active cubes accounted, "
        "distractor undisturbed."
    ),
    "045": (
        "exactly min(r,b) columns each hold one red + one blue on their marks, surplus "
        "|r-b| majority cubes in the result region (empty if r==b), all active cubes "
        "accounted, distractor undisturbed."
    ),
    "046": (
        "delivery area holds exactly the ordered count of each colour under the default 30/15/5 mm "
        "footprint-containment relaxation tiers (coarse success), no intersecting cubes, prefilled delivered "
        "cubes undisturbed (<=8 mm), unused supply cubes outside delivery, no stacks."
    ),
    "047": (
        "both group areas hold floor(n/2) cubes each; the default placement_v2 profile accepts centres within 30 mm of the full-footprint 5 mm-clearance feasible region; for odd n the "
        "one left-over colored cube touches neither area; distractor undisturbed."
    ),
    "048": (
        "every cube assigned once to its nearest area within 30 mm radial XY of full-footprint "
        "5 mm-clearance containment; the two areas' colour-value totals are equal; no stacks."
    ),
    "049": (
        "the rows x cols rectangle anchored at the origin corner, rows along the board's long side, "
        "has one cube per cell (centre within 15 mm), all other board cells empty, unused cubes off the board."
    ),
    "050": (
        "exactly floor(n/g) green group regions hold exactly g cubes, other group regions empty, "
        "the orange remainder region holds n mod g (< g), all active accounted, distractor undisturbed. "
        "Each cube is assigned once to the nearest full-footprint 5 mm-clearance feasible region "
        "within 30 mm radial XY."
    ),
    "055": (
        "selected bars (any valid subset) laid end to end on either long face: first and last end-face "
        "centres within 30 mm radial XY of start and start+target, adjacent end-face centres within "
        "30 mm, yaw within 5 deg, selected bars fully contained in the lane; "
        "selected lengths sum to the target; >=1 unused bar off the lane."
    ),
}

_LEGACY_REWARD = (
    "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
    "Only released, supported, nonpenetrating pieces contribute placement credit. "
    "Holding another active piece preserves existing valid contributions; full success retains release, physical "
    "and task constraints. No additive reset bonuses. "
    "Full valid solution scores 1."
)

_SIMPLIFICATIONS = {
    "042": (
        "An unmarked open result region preserves quantity reasoning without revealing placement slots. "
        "Cubes of a second, unnamed color are also in the supply."
    ),
    "043": "A fixed ten-frame grid is essential to the counting representation; its whole pose varies. All loose cubes are interchangeable.",
    "044": "All nine cubes remain visible. Dark gray distractors remain untouched in the scattered supply; the colored subset defines the count. The orange remainder region takes one of the six slots.",
    "045": "Fixed red/blue identities define the two counts and matching marks; the rows swap and the layout mirrors. Dark gray distractors remain untouched in the full scattered supply.",
    "046": f"Each order names three of {len(OrderLayout.ORDER_PALETTE)} colors. Prefilled cubes stay in place; loose cubes, their spares and dark gray distractors are scattered together.",
    "047": "All ten cubes remain visible. The colored subset varies from two to ten; with an odd count one cube belongs in neither area. Dark gray distractors remain untouched in the scattered supply.",
    "048": "A per-seed value set and color legend encode the values; only splittable inventories are admitted. Region translation and supply scatter vary independently.",
    "049": "A fixed 3x4 grid with a highlighted origin in any corner defines rows and columns; rows run along the board's long side, the whole board translates and every target footprint fits its outline.",
    "050": "All twelve cubes remain visible; colored cubes define the dividend, dark gray distractors remain untouched, and six region capacities stay fixed. The orange remainder region takes one of the six slots.",
    "055": "Five lengths from the compiled bar-set variant define the subset-sum problem; each bar has its own color named with its length. The lane translates without marking the requested endpoint; bars scatter with footprint clearance.",
}

# Columns' two colors are semantic operands tied to their placement marks.
_PALETTES = {
    "quantity": COUNTING_COLORS,
    "ten_frame": TenFrameLayout.COLOR_PALETTE,
    "pairs": COUNTING_COLORS,
    "columns": ("red", "blue"),
    "order": OrderLayout.ORDER_PALETTE,
    "split": COUNTING_COLORS,
    "balance": BalanceLayout.VALUE_PALETTE,
    "array": COUNTING_COLORS,
    "divide": COUNTING_COLORS,
    "bar_length": BarLengthLayout.BAR_PALETTE,
}

_COLOR_EXCEPTIONS = {
    "045": "Two fixed named operand colors match the red and blue placement marks; changing the palette changes this task's visual arithmetic notation.",
    "046": f"three of {len(OrderLayout.ORDER_PALETTE)} colors per seed, named in the prompt",
    "048": f"three of {len(BalanceLayout.VALUE_PALETTE)} colors assigned to the sampled values per seed, named in the prompt legend",
    "055": f"five of {len(BarLengthLayout.BAR_PALETTE)} colors, one per bar, named with each bar's length in the prompt",
}


def _scene_variants(layout: Any) -> tuple[str, dict[str, Any]]:
    if layout.kind == "quantity":
        xs = list(QuantityLayout.VARIANT_HALF_X_MM)
        ys = list(QuantityLayout.VARIANT_HALF_Y_MM)
        return (
            f"result-region half-extents: {len(xs)} x sizes by {len(ys)} y sizes in mm "
            f"({len(xs) * len(ys)} Cartesian variants)",
            {"half_x_mm": xs, "half_y_mm": ys},
        )
    if layout.kind == "bar_length":
        sets = [list(lengths) for lengths in BarLengthLayout.VARIANT_BAR_SETS]
        return (
            f"bar set: {len(sets)} sets of {len(sets[0])} whole-millimetre lengths",
            {"bar_lengths_mm": sets},
        )
    return "none", {}


def build_manifest(layout: Any, scene_name: str, *, randomizer: Any) -> dict[str, Any]:
    sid = layout.source_spec_id
    palette = _PALETTES[layout.kind]
    variants, variant_parameters = _scene_variants(layout)
    mark_task = layout.kind in ("ten_frame", "array", "columns", "pairs")
    if mark_task:
        placement_metric = "distance to the assigned mark"
    elif layout.kind == "bar_length":
        placement_metric = "end-face distance to the start/target and adjacent end-face distance"
    else:
        placement_metric = "distance to the full-footprint feasible region with 5 mm inset clearance"
    manifest = {
        "task_id": layout.task_name,
        "source_spec_id": sid,
        "source_spec_name": layout.source_spec_name,
        "kind": layout.kind,
        "prompt": f"Generated per episode by {type(layout).__name__}.generate(seed); see generate() / _STATIC_PROMPT. States the goal + visible clues only, never the solution order.",
        "entrypoint": layout.task_name,
        "env_task": scene_name,
        "scene_xml": f"ora/sim/abc/tasks/reasoning_pnp/models/yam_reasoning_pnp_c_{layout.stem}_scene.xml",
        "evaluator_name": layout.evaluator_name,
        "evaluator_cls": "CubeRegionEvaluator" if layout.kind != "bar_length" else "BarLengthEvaluator",
        "randomizer": type(randomizer).__name__,
        "scene_variants": variants,
        "scene_variant_parameters": variant_parameters,
        "seed_params": _SEED_PARAMS[sid],
        "min_distinct_instances": 20,
        "randomization_protocol": {
            "topology": "fixed bodies, geometry sizes, and joint layout within each compiled scene variant",
            "visible_count": "fixed; role-marked distractors remain in the fully scattered supply",
            "placement": "full-area rejection with whole-layout retries, footprint clearance, and 2D spread",
            "region_pose": "independently seeded continuous translation through welded body_pos",
            "region_yaw": (
                "no free rotation: every region spans most of the 0.19 m reachable x band, so layouts vary by "
                "translation, left/right mirroring, slot permutation and origin corner instead"
            ),
            "color_axis": _COLOR_EXCEPTIONS.get(sid, f"{len(palette)} colors, indexed independently of the operands")
            + f"; palette: {', '.join(palette)}",
            "palette": list(palette),
            "reference": "sampled-instance reference_poses physically certified on every randomization",
            "seeds": list(range(20)),
        },
        "seeds": "protocol gate uses seeds 0..19; identical seed reproduces the full instance",
        "assets": ["i2rt_yam (base arm package); primitives only, no extra mesh assets"],
        "success_definition": _SUCCESS[sid],
        "reward_definition": (
            f"{PROFILE_VERSION}: 0.3 times the sum of native reset-normalized progress at "
            f"30/15/5 mm radial XY tolerances for {placement_metric}. "
            "Native counts, missing/extra penalties and preservation rules apply at each tier. "
            "Physical validity and release gate each piece's placement contribution; manipulating another piece "
            "does not erase completed work. Reset earns zero; exact solution earns 0.9. "
            "Full placement credit may remain while release or unused-piece conditions block success. "
            "Coarse completion determines success and does not force full reward. Legacy is explicit."
        ),
        "units": "reward: dimensionless in [0,0.9]; counts: integers; lengths: metres (mm in prompts).",
        "placement_reward_profile": PROFILE_VERSION,
        "placement_tolerances_m": [0.030, 0.015, 0.005],
        "physical_gates": {
            "cube_half_m": CUBE_HALF_M,
            "stability_seconds": 0.0,
            "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
            "max_drift_m": MAX_DRIFT_M,
            "mark_tol_m": MARK_TOL_M,
            "region_clearance_m": REGION_CLEARANCE_M,
            "requires_release": True,
            "requires_flat_on_any_face_and_table_support": True,
            "no_stacks": True,
        },
        "horizon": _HORIZON[sid],
        "simplifications": _SIMPLIFICATIONS[sid],
        "integration_notes": (
            "Exposed via GROUP_TASKS in ora.sim.abc.tasks.reasoning_pnp.group_c. Coordinator registers through "
            "ora.sim.abc.tasks.reasoning_pnp.registry.register_reasoning_pnp(). "
            "evaluator_name is shared across the nine cube tasks "
            "(reasoning_pnp_c_cube_region -> CubeRegionEvaluator) and one bar task (reasoning_pnp_c_bar_length -> "
            "BarLengthEvaluator); both read all per-episode config from RandomizationState.metadata['goal']. "
            "asset_packages = () (base i2rt_yam assumed)."
        ),
    }

    if mark_task:
        manifest["legacy_success_definition"] = manifest["success_definition"]
        manifest["legacy_reward_definition"] = _LEGACY_REWARD
        manifest["success_definition"] = (
            "The specified counts, pairing and mark assignments hold within 30 mm radial XY. "
            "Each cube claims its nearest mark once; duplicate occupants invalidate a mark. "
            "Original prefilled/distractor preservation, region containment, support and release rules remain. "
            "The original mark tolerance is separately reported as legacy_success."
        )
        manifest["physical_gates"]["legacy_mark_tol_m"] = manifest["physical_gates"]["mark_tol_m"]
        manifest["physical_gates"]["mark_tol_m"] = 0.030
    if layout.kind in {"quantity", "order", "split", "balance", "divide", "ten_frame", "array", "pairs"}:
        manifest["placement_reward_profile"] = FOOTPRINT_PROFILE_VERSION
        manifest["placement_tolerances_m"] = []
        manifest["footprint_zero_credit_overhang_m"] = 0.030
        manifest["reward_definition"] = (
            "Per-object quality q=max(0,1-e/0.030), where e is maximum perpendicular footprint overhang "
            "beyond the actual visible rectangle. Full containment earns full placement credit without a "
            "clearance inset. Native count, color, matching, occupancy and spare penalties compose these "
            "qualities; remaining-work normalization preserves zero reward at reset and maximum reward 0.9. "
            "Only released, supported, nonpenetrating pieces contribute; other valid placements retain credit."
        )
        manifest["success_definition"] = (
            "All required objects have fully contained footprints in their assigned cells or answer regions. "
            "Original exact counts, color/value/grouping conditions, empty-cell/spare restrictions, prefilled "
            "and distractor preservation, physical support, nonpenetration and release rules also hold."
        )
        manifest["physical_gates"]["region_clearance_m"] = 0.0
        if layout.kind == "pairs":
            manifest["physical_gates"].pop("mark_tol_m")
            manifest["pad_assignment"] = "greatest projected footprint intersection area; ties use declared pad order"
            manifest["reward_definition"] = (
                "Each released, supported, nonpenetrating active cube contributes q=max(0,1-e/0.030), "
                "where e is maximum perpendicular footprint overhang beyond its assigned pair pad. "
                "A single cube contributes half a pair weighted by q. Assign each table-resting, unheld cube "
                "to the pad with greatest positive footprint intersection area; equal areas use declared "
                "pad order. Within a pair pad, nearest-mark assignment preserves two distinct slots without "
                "a center-distance acceptance radius. Extra active cubes, duplicate slots or a gray distractor "
                "zero only the affected pad. Apply the same local wrong-color/occupancy rule to the remainder. "
                "Sum all valid partial contributions, divide by the active cube count, apply remaining-work "
                "reset normalization and scale by 0.9. Distractor displacement does not erase unrelated credit."
            )
            manifest["success_definition"] = (
                "Exactly floor(n/2) uncontaminated pair pads each contain two active cube footprints, "
                "one assigned to each nearest mark, without a center-distance radius. The remainder pad "
                "contains n mod 2 active cubes and no distractors. Every active cube is fully contained, "
                "flat, table-supported, nonpenetrating and released. No partial, overfilled or duplicate-slot "
                "pairs remain. All distractors retain their required original positions."
            )
        if layout.kind in {"ten_frame", "array"}:
            manifest["cell_shape"] = "square"
            manifest["cell_side_m"] = 0.058
            manifest["simplifications"] += (
                " Placement cells are visible 58 mm squares on the existing 90 mm pitch for the 38 mm cubes. "
                "The multiplication-array origin retains its green color."
            )
    return manifest
