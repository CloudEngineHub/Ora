"""Assemble the ten ``reasoning_pnp_a`` group tasks (GROUP_TASKS) + their manifests.

Each entry pairs a ``SimTaskSpec`` (canonical name == ``env_task`` == scene name,
so the coordinator's registry wires the randomizer by scene name) with its scene,
evaluator, randomizer, asset packages, and a task manifest. Importing
this module is side-effect free (no model loads).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp._common import GroupTask
from ora.sim.abc.tasks.reasoning_pnp.group_a import evaluators as ev
from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
from ora.sim.abc.tasks.reasoning_pnp.group_a import randomizers as rz
from ora.sim.abc.tasks.reasoning_pnp.group_a.common import scene_path

_ASSETS = ("i2rt_yam",)


@dataclass(frozen=True)
class _Entry:
    name: str
    stem: str
    evaluator_cls: type
    randomizer_cls: type
    generator: Callable[[int], layout.Instance]
    source_spec_id: str
    source_spec_name: str
    max_chunks: int
    reference_settle_seconds: float
    success_definition: str
    reward_definition: str
    simplifications: str
    seed_params: str
    # Per-seed diversity floor (distinct instances across seeds 0-19); default 20.
    # A task documents a lower achievable number here only with a justification.
    min_distinct_instances: int = 20


_ENTRIES: tuple[_Entry, ...] = (
    _Entry(
        "reasoning_pnp_a_equal_towers",
        "equal_towers",
        ev.EqualTowersEvaluator,
        rz.EqualTowersRandomizer,
        layout.equal_towers_instance,
        "003",
        "Build Towers of Equal Height",
        24,
        5.0,
        "Both inventories fully stacked with every block footprint within 30 mm of fitting inside its own "
        "independently sized, rotated patch "
        "(single table-rooted supported chain), "
        "measured top elevations within 3 mm, all released. Empty patches never pass.",
        "reasoning_pnp_placement_v2: 0.3 times the sum of native placement progress at 30/15/5 mm. "
        "Each tier counts verified placements / 5, measured by radial distance to the rotated pad region "
        "that contains the full block footprint. Legacy uses exact footprint containment. "
        "Count the longest upright, released, nonpenetrating, table-rooted support chain of matching blocks. "
        "The final placement requires equal tower heights; scattered pieces earn 0. Dismantling lowers progress.",
        "Fixed block dims (3x 40x40x20 set A, 2x 40x40x30 set B -> two 60 mm towers) pinned for batchability; "
        "common tower height fixed by the block set. Pad dimensions are compiled: the registry scene has two "
        "110 mm square pads and compiled scene variants give each pad its own width and length in [70,150] mm. "
        "Paired inventory/patch colors and both marked build sites vary per episode.",
        "scene seed -> independent pad widths/lengths; episode seed -> independent palette cycling + "
        "pad XY positions and yaw in [-45,45] degrees, "
        "with 30 mm pad clearance + full-area pickup scatter excluding the rotated patches.",
    ),
    _Entry(
        "reasoning_pnp_a_clear_passage",
        "clear_passage",
        ev.ClearPassageEvaluator,
        rz.ClearPassageRandomizer,
        layout.clear_passage_instance,
        "004",
        "Build a Clear Passage",
        36,
        5.0,
        "All required blocks form two table-rooted, contiguous pillars with the requested height inventory; "
        "the selected beam bears on both tops. The narrowest pad-local opening width and beam clearance "
        "use 30/15/5 mm opening-width tiers; vertical clearance and contact remain within 3 mm. "
        "All required footprints fit the rotated pad; unused pieces "
        "rest on the table outside the pad. Every piece is released.",
        "reasoning_pnp_placement_v2: 0.3 times the sum of independently reset-normalized native tier progress. "
        "Released, upright, table-rooted pillar chains count toward the required inventory; held blocks and "
        "their dependents earn no credit. Holding the beam preserves pillar credit; completion counts the beam. "
        "Coarse success uses 30 mm width error; full precision scores 0.9. Physical support rules remain fixed.",
        "Nine visible fixed-geometry candidates: three pairs of 30/40/50 mm support blocks and "
        "120/160/200 mm beams of different widths and thicknesses. The required subset contains 3, 5, or 7 "
        "pieces; remaining pieces are distractors. Both blocks of one height share a color and each beam has "
        "its own; the prompt names every required piece by that color and its size. "
        "Collision geometry and topology stay fixed across seeds. "
        "Pad dimensions are compiled: the 110 x 240 mm registry pad holds every passage, and compiled scene "
        "variants size the pad around one passage.",
        "scene seed -> pad width and length; episode seed -> pillar depth and block selection, beam selection "
        "and opening width (11 widths per beam: 40-60 mm in 2 mm steps or 60-100/80-120 mm in 4 mm steps; "
        "the largest passage that fits when the compiled pad is "
        "shorter than the preferred one), opening height (30-120 mm), pad color/XY/yaw, six role colors and "
        "full-area pickup scatter.",
    ),
    _Entry(
        "reasoning_pnp_a_three_steps",
        "three_steps",
        ev.ThreeStepsEvaluator,
        rz.ThreeStepsRandomizer,
        layout.three_steps_instance,
        "005",
        "Build Three Steps",
        30,
        5.0,
        "Every cube within 10 mm of the centre of one of the three column markers, the columns holding 1, 2 and "
        "3 cubes with the tallest at the prompted end of the rotated row; each column a table-rooted stack of "
        "flat cubes (tilt under 5 deg) at consecutive levels within 3 mm, each cube centred over the one below; "
        "with per-step colours, each column holds exactly its step's cubes; all released.",
        "Remaining task progress counts released, nonpenetrating cubes in supported column prefixes. "
        "Holding one cube removes its own and dependent credit; other columns retain progress. "
        "The complete staircase must stand released.",
        "Six cubes and three square column markers in a straight row, each marker its own welded body. Column "
        "gaps of 16-40 mm in 1 mm steps between cubes, limited to those that fit the row's orientation. The registry "
        "scene has 35 mm cubes on 42 mm markers; compiled scene variants use 30-40 mm cubes in 1 mm steps with markers "
        "7 mm wider. Cubes are coloured all alike or one colour per step; the markers stay gray.",
        "scene seed -> cube side and marker size; episode seed -> row family (across or along the top view, "
        "turned up to 30 deg) and tall end, colour mode, cube colours, column gap, row centre, "
        "full-area pickup scatter outside the row.",
    ),
    _Entry(
        "reasoning_pnp_a_cantilever",
        "cantilever",
        ev.CantileverEvaluator,
        rz.CantileverRandomizer,
        layout.cantilever_instance,
        "006",
        "Build a Cantilever",
        16,
        5.0,
        "The support rests on the table and the beam rests flat on the support. The beam's centre and the "
        "two-piece structure's centre of mass both lie over the support's actual footprint with 4 mm balance "
        "margin. Overhang past the named left/right edge of the support matches the sampled target within "
        "3 mm; the support and structure centres of mass lie over the tabletop, and both pieces are released.",
        "Remaining task progress: contact, balance, overhang accuracy and released completion each earn 0.25. "
        "Contact requires flat, nonpenetrating pieces and a table-supported base. "
        "Balance and overhang credit require contact; grasping preserves geometric partial credit. "
        "Progress is normalized against reset, with no additive reset bonuses.",
        "Every scene contains exactly two pieces. Compiled scene variants pair one square, rectangular or "
        "cylindrical support with one beam; the default registry scene contains two cuboids. Prompts and "
        "scoring use each compiled model's geometry.",
        "scene seed -> support shape and dimensions, beam dimensions; "
        "episode seed -> feasible overhang from 20-100 mm in 2 mm increments, left/right direction, "
        "unique piece colors, reference placement and full-area pickup scatter.",
    ),
    _Entry(
        "reasoning_pnp_a_height_map",
        "height_map",
        ev.HeightMapEvaluator,
        rz.HeightMapRandomizer,
        layout.height_map_instance,
        "009",
        "Build from a Height Map",
        30,
        3.0,
        "Each of the four coloured cells holds a table-rooted stack of exactly its named count (incl. empty cells); "
        "all six cubes accounted for, released, with level spacing within 3 mm.",
        "Remaining task progress counts released, physically valid required cubes in table-rooted stacks; "
        "held cubes and their dependents earn no credit. Other stacks retain progress.",
        "Total cube count fixed at 6 (cell heights in {0..3} summing to 6 -> 44 maps) for fixed "
        "topology/batchability. The registry scene has a 2x2 square of cells at 90 mm pitch; compiled scene "
        "variants lay the four cells out as a square or a straight row at 80, 90 or 100 mm pitch.",
        "scene seed -> cell layout and pitch; episode seed -> height map, cube colour, four cell colours distinct "
        "from the cubes, board XY and yaw in [-45,45] degrees, full-area pickup scatter.",
    ),
    _Entry(
        "reasoning_pnp_a_rectangle",
        "rectangle",
        ev.RectangleEvaluator,
        rz.RectangleRandomizer,
        layout.rectangle_instance,
        "013",
        "Build a Rectangle from Bars",
        24,
        2.0,
        "The four footprints form a valid tiling after a radial translation of at most 30 mm, measured by "
        "their area-weighted centroid. Uncovered/excess area stay below 3%, overlap below 1%; all pieces are "
        "flat, table-supported, nonpenetrating, and released. Any valid tiling is accepted.",
        "reasoning_pnp_placement_v2: 0.3 times the sum of independently reset-normalized native progress at "
        "30/15/5 mm radial translation tolerances. Full precision scores 0.9; each tier retains tiling, "
        "orientation, support, nonpenetration and release requirements. Partial coverage counts only "
        "released, flat, table-supported pieces; holding another piece preserves valid coverage.",
        "Two equal long bars and two equal squares, a bar as wide as a square. The registry scene has 80 x 40 mm "
        "bars and 40 mm squares tiling a 120 x 80 mm outline; compiled scene variants use 30-45 mm squares and "
        "bars 2-3 squares long in 0.1-square steps, with the outline they tile. "
        "The prompt names pieces by colour and shape.",
        "scene seed -> square side and bar length; episode seed -> outline XY and yaw in [-90,90] degrees, "
        "independent bar and square colours, full-area pickup scatter.",
    ),
    _Entry(
        "reasoning_pnp_a_mirror_image",
        "mirror",
        ev.GridTransformEvaluator,
        rz.MirrorRandomizer,
        lambda s: layout.grid_instance("mirror", s),
        "017",
        "Complete the Mirror Image",
        18,
        2.0,
        "Each of the three answer cubes (coloured to match a clue) within the configured radial placement tier "
        "of its clue's reflection across the marked line, resting on the table (no stacking/floating), released. "
        "Clues are welded references (cannot be disturbed).",
        (
            "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
            "Physical and release conditions gate task work; no additive reset bonuses. "
            "Full valid solution scores 1."
        ),
        "Four rules: the mirror line runs up the top view between two 3x2 grids or across it between two rows "
        "of six cells (80 mm pitch along a row), with the clues on either side. Every cell decal is a welded "
        "body placed per episode. Compiled scene variants change the cube side (ten sizes from 30 to 40 mm).",
        "scene seed -> cube side; episode seed -> mirror axis and clue side, clue cells (3 of 6), three colours "
        "drawn from ten, board shift in 5 mm steps, full-area answer supply scatter.",
    ),
    _Entry(
        "reasoning_pnp_a_rotate_90",
        "rotate",
        ev.GridTransformEvaluator,
        rz.RotateRandomizer,
        lambda s: layout.grid_instance("rotate", s),
        "018",
        "Rotate the Pattern",
        18,
        2.0,
        "Each answer cube within a 12 mm radius of its clue's offset from the clue grid's centre dot, turned "
        "the prompted angle counter-clockwise and re-centred on the answer grid's dot; colour-matched, "
        "table-resting, released. Clues welded.",
        "Legacy: remaining fraction of correctly placed, released cubes; exact solution scores 1.",
        "A 3x2 clue lattice and its rotated empty answer lattice, each with a centre dot. Angles are "
        "0, 45, 90, 135, 180, 225, 270 or 315 degrees; clues appear on either side. "
        "The legacy rotate_90 task identifier is retained for compatibility. Compiled scenes vary cube size; "
        "ten seeded surface textures, including flat, retain colour as the matching cue.",
        "scene seed -> cube side; episode seed -> rotation angle and clue side, clue cells (3 of 6), three colours "
        "drawn from ten, board shift in 5 mm steps, full-area answer supply scatter, and shared surface texture.",
    ),
    _Entry(
        "reasoning_pnp_a_copy_offset",
        "offset",
        ev.GridTransformEvaluator,
        rz.OffsetRandomizer,
        lambda s: layout.grid_instance("offset", s),
        "019",
        "Copy with an Offset",
        18,
        2.0,
        "Each answer cube within a 30 mm radius of its clue translated by the prompted displacement on the "
        "shared 3x5 board, colour-matched, table-resting, released, and nonpenetrating. Clues welded.",
        "Default reasoning_pnp_placement_v2: 0.3 times the sum of native remaining progress at 30/15/5 mm; "
        "coarse completion defines success and full precision scores 0.9.",
        "Twelve displacements: zero or one row up or down combined with two or three columns left or right in "
        "the top view (up=+x, right=-y). Only clue subsets whose answers stay on the board and avoid every clue "
        "are eligible. Compiled scene variants change the cube side.",
        "scene seed -> cube side; episode seed -> displacement, feasible clue subset, three colours drawn from "
        "ten, board shift in 5 mm steps, full-area answer supply scatter.",
    ),
    _Entry(
        "reasoning_pnp_a_half_turn",
        "halfturn",
        ev.GridTransformEvaluator,
        rz.HalfTurnRandomizer,
        lambda s: layout.grid_instance("halfturn", s),
        "020",
        "Complete the Half-Turn Pairs",
        18,
        2.0,
        "Each answer cube within a 12 mm radius of the point reflection of its clue through the marked centre "
        "(paired centres sum to 2*centre), same colour, table-resting, released. Clues welded.",
        (
            "Remaining task progress: clip((p - p_reset) / (1 - p_reset), 0, 1). "
            "Physical and release conditions gate task work; no additive reset bonuses. "
            "Full valid solution scores 1."
        ),
        "Four rules: the clues sit on one of two 3x2 grids side by side or one of two rows of six cells, "
        "either half. Compiled scene variants change the cube side.",
        "scene seed -> cube side; episode seed -> pair layout and clue side, clue cells (3 of 6), three colours "
        "drawn from ten, board shift in 5 mm steps, full-area answer supply scatter.",
    ),
)


def _build(entry: _Entry) -> GroupTask:
    xml = scene_path(entry.stem)
    instance = entry.generator(0)
    prompt = instance.prompt
    randomizer = entry.randomizer_cls()
    palette = layout.OBJECT_COLORS
    if entry.stem in layout.GRID_TASKS:
        palette = layout.ROTATE_OBJECT_COLORS if entry.stem == "rotate" else layout.GRID_OBJECT_COLORS
    sim_spec = SimTaskSpec(
        name=entry.name,
        env_task=entry.name,
        prompt=prompt,
        max_chunks=entry.max_chunks,
        description=entry.source_spec_name,
        evaluator_name=entry.name,
        aliases=(f"sim_{entry.name}",),
    )
    scene_spec = SceneTaskSpec(name=entry.name, scene_xml=xml)
    manifest = {
        "task_id": entry.name,
        "source_spec_id": entry.source_spec_id,
        "source_spec_name": entry.source_spec_name,
        "prompt": prompt,
        "prompt_generator": f"layout.{entry.stem} instance generator (randomizer metadata['prompt'] is authoritative)",
        "entrypoint": entry.name,
        "scene_xml": xml.name,
        "evaluator_name": entry.name,
        "evaluator_cls": f"{entry.evaluator_cls.__module__}.{entry.evaluator_cls.__name__}",
        "randomizer_cls": f"{entry.randomizer_cls.__module__}.{entry.randomizer_cls.__name__}",
        "seed_params": entry.seed_params,
        "assets": list(_ASSETS),
        "success_definition": entry.success_definition,
        "reward_definition": entry.reward_definition,
        "units": "reward in [0,1] (task-specific, not pooled); lengths in metres.",
        # Minimum distinct instances expected across seeds 0–19.
        "min_distinct_instances": entry.min_distinct_instances,
        "randomization_protocol": {
            "seeds": list(range(20)),
            "topology": "fixed",
            "count": {"mode": "fixed", "n": len(randomizer.loose_joints(instance))},
            "palette": list(palette),
            "supply_footprint_bounds": list(randomizer.supply_bounds(instance)),
            "bounds_source": "Conservative footprint box keeping pickup centers at x <= 0.65 m.",
            "clearance_m": randomizer.scatter_clearance_m,
            "min_span_xy": list(randomizer.scatter_min_span),
            "region_source": "randomizer.destination_regions(instance)",
            "metrics_expose": list(instance.goal["sampled_attributes"]),
            "axis_coverage": {"colors": 4, "distinct_goal_instances": 20},
            "direction_frame": "Native top camera: world +x is up/back; world +y is left.",
            "fixed_axes": {
                "dimensions": "Block dimensions and grid pitch define the physical reasoning problem and stay fixed.",
                "region_yaw": (
                    "Grid transforms, left/right directions and dimension targets use the marked table axes; "
                    "goal regions translate while retaining those axes."
                ),
                **(
                    {
                        "region_color_matching": (
                            "Patch color identifies its matching block inventory; both are recolored together "
                            "so the same-color instruction remains meaningful."
                        )
                    }
                    if entry.stem == "equal_towers"
                    else {}
                ),
            },
        },
        "horizon": {
            "max_chunks": entry.max_chunks,
            "stability_seconds": 0.0,
            "reference_settle_seconds": entry.reference_settle_seconds,
            "dwell_steps_at_eval_cadence": 0,
        },
        "simplifications": entry.simplifications,
        "integration_notes": (
            "GroupTask in ora.sim.abc.tasks.reasoning_pnp.group_a.GROUP_TASKS; coordinator "
            "registers via ora.sim.abc.tasks.reasoning_pnp.registry.register_reasoning_pnp(). "
            "env_task == scene == task name; randomizer keyed by scene name."
        ),
    }
    if entry.evaluator_cls.placement_tolerance_keys:
        manifest["legacy_success_definition"] = manifest["success_definition"]
        manifest["legacy_reward_definition"] = manifest["reward_definition"]
        manifest["success_definition"] = (
            "Correct task arrangement within 30 mm radial XY placement tolerance; "
            "all original identity, height, support, release and stage conditions remain required. "
            "The original strict completion result is reported as legacy_success."
        )
        manifest["reward_definition"] = (
            "reasoning_pnp_placement_v2: 0.3 times the sum of remaining-work progress at "
            "30/15/5 mm radial tolerances. Each cube is assigned once to an eligible site; "
            "each tier preserves native task weights and penalties. "
            "Reset earns zero; exact solution earns 0.9. Coarse completion does not force full reward."
        )
        manifest["placement_reward_profile"] = "reasoning_pnp_placement_v2"
        manifest["placement_tolerances_m"] = [0.030, 0.015, 0.005]
        manifest["units"] = "reward in [0,0.9]; radial XY lengths in metres."
        if entry.stem == "rotate":
            manifest["success_definition"] = (
                "All three colour-matched answer cubes within 30 mm radial XY distance of the prompted "
                "rotation targets, table-resting, nonpenetrating and released. "
                "The strict 12 mm radial result is reported as legacy_success."
            )
            manifest["reward_definition"] = (
                "reasoning_pnp_placement_v2: 0.3 times the sum of remaining-work progress at "
                "30/15/5 mm radial tolerances. Cubes keep their colour-matched target identity. "
                "Each tier excludes held, intersecting or unsupported cubes individually. "
                "Holding another cube preserves credit for valid released placements. "
                "Reset earns zero; exact solution earns 0.9. Coarse success does not force full reward."
            )
            manifest["units"] = "reward in [0,0.9]; radial XY lengths in metres."

        if entry.stem == "halfturn":
            manifest["success_definition"] = (
                "Each color-matched answer within 30 mm radial XY distance of its half-turn target, "
                "table-resting, nonpenetrating and released. No dwell timer; strict 12 mm completion "
                "is reported as legacy_success."
            )
            manifest["reward_definition"] = (
                "reasoning_pnp_placement_v2: 0.3 times the sum of reset-normalized eligible fractions "
                "at 30/15/5 mm radial tolerances. Color identity determines each target. "
                "Each detected grasp excludes only that cube from progress. "
                "Reset earns zero; exact solution earns 0.9."
            )
            manifest["units"] = "reward in [0,0.9]; radial XY lengths in metres."
            manifest["explicit_configuration_api"] = {
                "module": "ora.sim.abc.tasks.reasoning_pnp.group_a.half_turn",
                "configuration": "HalfTurnConfiguration",
                "options": "half_turn_options",
                "scene": "explicit_half_turn_scene",
                "reset": "reset_explicit_half_turn",
                "semantics": "Exact validated selections; no seed search, resampling or substitution.",
            }
    if entry.evaluator_cls in (ev.ClearPassageEvaluator, ev.RectangleEvaluator):
        manifest["success_definition"] = entry.success_definition
        manifest["reward_definition"] = entry.reward_definition
    elif entry.evaluator_cls in (ev.ThreeStepsEvaluator, ev.HeightMapEvaluator):
        manifest["reward_definition"] = (
            "reasoning_pnp_placement_v2: 0.3 times the sum of independently reset-normalized progress at "
            "30/15/5 mm radial placement tolerances. "
            + entry.reward_definition
            + " Reset earns zero; exact solution earns 0.9."
        )
    if entry.evaluator_cls is ev.CantileverEvaluator:
        manifest["success_definition"] = (
            "Valid released cantilever with overhang error at most 30 mm; original 3 mm vertical contact, "
            "5 degree flatness and 4 mm balance margin remain required. The support and structure centres "
            "of mass must lie over the actual tabletop; reset sampling bounds do not constrain assembly."
        )
        manifest["reward_definition"] = (
            "reasoning_pnp_placement_v2: 0.3 times the sum of native remaining-work progress at "
            "30/15/5 mm absolute overhang-error tolerances. Each tier awards 0.25 for flat, nonpenetrating "
            "beam contact with the table-supported base, 0.25 for balance, 0.25 for matching overhang, "
            "and 0.25 for complete released assembly. Balance and overhang credit require contact. "
            "Grasping preserves geometric partial credit; success and full reward require release. "
            "Reset earns zero; exact released reward is 0.9."
        )
        manifest["units"] = "reward in [0,0.9]; absolute overhang error in metres."
    if entry.evaluator_cls.footprint_placement_reward:
        manifest["placement_reward_profile"] = "reasoning_pnp_footprint_v1"
        manifest.pop("placement_tolerances_m", None)
        manifest["placement_zero_credit_overhang_m"] = 0.030
        manifest["success_definition"] = (
            "Required base or answer footprints fit their actual visible rotated pad/cell boundaries. "
            "Original identity, occupancy, height, support, release and task constraints remain required. "
            "Supported upper cubes inherit their base placement credit; "
            "invalid intermediate support breaks dependent credit."
        )
        manifest["reward_definition"] = (
            "reasoning_pnp_footprint_v1: maximum perpendicular edge overhang e is measured in the pad frame "
            "using the full projected object footprint and compiled marker dimensions. Placement quality is "
            "max(0, 1-e/0.030), with full quality for containment. Reward is 0.9 times reset-normalized "
            "eligible task progress. Held or unsupported objects lose their own and dependent credit; "
            "independent valid placements retain credit."
        )
        manifest["units"] = "reward in [0,0.9]; maximum perpendicular footprint overhang in metres."
        if entry.stem == "clear_passage":
            manifest["success_definition"] += (
                " Opening width retains the 30 mm completion tolerance; "
                "beam contact, height and alignment remain required."
            )
            manifest["reward_definition"] += (
                " Opening-width quality retains the independent 30/15/5 mm tiers in the beam completion component."
            )
        if entry.stem == "equal_towers":
            manifest["success_definition"] += " Both inventory chains must reach equal height within 3 mm."
    return GroupTask(
        sim_task_spec=sim_spec,
        scene_task_spec=scene_spec,
        evaluator_cls=entry.evaluator_cls,
        randomizer=randomizer,
        asset_packages=_ASSETS,
        manifest=manifest,
    )


GROUP_TASKS: list[GroupTask] = [_build(e) for e in _ENTRIES]

MANIFESTS: list[dict[str, Any]] = [gt.manifest for gt in GROUP_TASKS]

__all__ = ["GROUP_TASKS", "MANIFESTS"]
