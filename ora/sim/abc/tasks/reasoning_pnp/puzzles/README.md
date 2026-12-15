# Native tabletop reasoning puzzles

Nine tasks extend tic-tac-toe in the separate `puzzles_v1` task suite, with
the `reasoning_pnp_puzzles_v3` event reward contract and
`reasoning_pnp_equation_number_v2` equation/number contract. They use
original procedural MJCF assets and the existing dual-arm YAM robot. They are
adaptations of the [RoboDojo task concepts](https://robodojo-benchmark.com/doc/sim-tasks/),
not reproductions of its assets, robot, or benchmark scores. No external object
asset downloads are required. The generated geometry is first-party repository
content; category-sort image textures are bundled Twemoji artwork under CC BY 4.0
(see [texture attribution](../models/textures/category_sort/README.md)).
Robot assets retain their existing package licenses.

## Task specifications

All IDs below have the prefix `reasoning_pnp_`. Pad numbers are shown by pips
beside each pad, and the episode instruction defines their meaning.

| Task ID suffix | Reasoning and allowed actions | Completion and adaptation |
| --- | --- | --- |
| `equation_completion` | Read the equation on five round pads; place a valid missing digit or operator on the empty pad. | Single-digit operands and results. Eight candidates: four operators and four distinct digits. The prompt never states the equation. |
| `maximize_number` | Put four digits in numbered slots, in any action order. | The final number is maximal; equal digits are interchangeable. |
| `count_and_place` | Put the requested blue count in A, black confirmation on pad 7, the remaining blue count in B, then black confirmation on pad 8. | Exactly two confirmations, in the requested sequence. Visible blocks replace repeated button presses. |
| `occluded_color_recall` | Memorize three colored blocks; cover pads 1, 2, 3 with hollow opaque lids. Uncover red, green, blue, parking lids on pads 4–6. | Enforce cover and reveal order. Underlying blocks are fixed, protected scene geometry. Only the next correct lid may leave its covered pad. |
| `observe_then_place` | Watch five color cues, then place blocks in that temporal order onto any collection pads. | Score release-event order, independently of final pad order. Cues disappear; the prompt and highlights never reveal the answer. Requires observation history. |
| `match_discarded_set` | Select three tiles matching the query symbol, leaving distractors. | Three matching releases; conditional set matching, without Mahjong strategy. |
| `language_ordered_placement` | Arrange three colors in the instructed numbered slots, in any action order. | Planar ordering replaces vertical stacking. |
| `language_category_sort` | Sort blocks showing apple/pear, cup/bowl, and hammer/wrench images into the instructed category zones. | All six objects are classified; either pad in the category zone is accepted. Each cube has a flat image texture on its top face and plain sides. |
| `language_pair_transfer` | Move each named color to its named pad in the instructed order. | Preserve source/destination binding and event order. Discrete token transfer replaces pouring and fluid dynamics. |

### Equation appearance

Equation completion uses a dark wood tabletop and a five-pad row. Seeds vary
block colors, eleven numeral/surface styles, symbol-to-block size
assignment, and the row's shift, yaw, and spacing. Blocks are 30–42 mm wide and
36 mm tall. Operators form a shuffled supply row; four digit blocks scatter
between it and the equation. Even seeds hide the first operand; odd seeds hide
the operator. The prompt is identical across seeds and requires reading the
camera images.

The inventory contains eight objects: four operators and four distinct digits.
Shared snapshot schema 3 provides eight-token pose and handling buffers.
Puzzle scene metadata uses the shared state layout. Earlier snapshots require their original source revision,
and equation seed layouts change.

### Number-block appearance

Maximize Number, Equation Completion and Match the Query Set share eleven
seeded visual styles: seven-segment, bold, regular, compact, rounded, stencil,
outline, dot-matrix, slab, handwritten and spelling-cube. The original segment proportions
and three equation glyph proportions remain candidates. Styles combine
different numeral contours with flat, paper or wood surfaces and fixed
high-contrast face palettes. Cube side colors vary independently of their values;
the seven-segment candidate retains the original slate color in number and query tasks.
The spelling-cube candidate has natural wood sides, a light inset panel, a red
painted frame and bold serif numerals, matching the style of the letter-spelling cubes.
One style is selected per episode, including the query tile and fixed equation.
Symbols, solutions, prompts and reward criteria retain their original semantics.

The original collision boxes, mass, friction and grasp heights remain intact.
Printed top faces are massless, noncolliding textured meshes, including on the
different-sized equation blocks. Their UVs preserve the aligned numeral
orientation in native cameras and the browser. Textures are bundled original
procedural artwork and numerals rendered with DejaVu Serif Bold.
The simulator loads the bundled PNG files.
See [number-block textures](../models/textures/number_blocks/README.md).
Saved randomizations include material texture IDs as well as colors and poses.
Snapshots from earlier scene topology require their original source revision.

![Eleven number-block styles rendered in MuJoCo](figures/number_block_styles.png)

## Common physical and reward contract

- **Robot/gripper:** existing YAM arms.
  Standard tokens have 36 mm cubic grasp bases and mass 50 g. Category-sort images
  are massless, non-colliding top-face meshes. Lids are 66 mm wide, with hollow
  interiors and total mass 50 g.
- **Valid placement:** upright (local vertical dot world vertical > 0.97),
  at most 30 mm radial center error, height within 5 mm of its target, actual
  upward board support, linear speed below 25 mm/s, angular speed below
  0.2 rad/s, no robot contact, stacking, or penetration beyond 1 mm, and
  0.35 s stable dwell. A nearby contact-free gripper and harmless lateral cube
  contact are allowed. Drift above 3 mm, motion, or regrasp restarts the dwell.
  A cover must enclose its hidden block inside the actual lid cavity; radial
  proximity alone does not establish occlusion. Parking uses the cube-style
  radial placement rule.
- **Events and recovery:** correct supported releases commit semantic events.
  Spatial sorting tasks accept independent simultaneous placements. Sequence
  tasks reject events with identical dwell start times because their order is
  ambiguous; overlapping dwells with distinct start times retain their order.
  Count tasks permit simultaneous blue placements within a zone, but reject a
  confirmation tied with its prerequisite releases.
  Wrong events remain recoverable and do not erase accepted history. Disturbing
  a committed object suspends only its credit and dependent confirmations.
  Restore it to its recorded pad and complete a fresh dwell to recover credit.
  A committed object may be regrasped to improve centering. The next permitted
  lid retains its cover credit during the intended reveal movement.
- **Ordinary cube reward:** count-and-place, sequence, query-set, ordered-color,
  category-sort and pair-transfer tasks use
  `R = 0.75 P + 0.15 C + 0.05 M + 0.05 F`.
  `P` is the fraction of required events currently verified; `C` is full valid
  completion; `M` and `F` are fractions also centered within 15 mm and 5 mm.
  A coarse complete solution earns 0.90; full precision earns 1.00. Historical
  mistakes have no permanent deduction. Unrelated valid events retain credit
  when another object is disturbed.
- **Recall reward:** `R = 0.9 P + 0.1 C` over three cover and three reveal
  events. No cube centering bonus is applied to lids. If a parked lid becomes
  invalid, its cover and reveal contributions are suspended together. Recovery
  can earn the full 1.00. `first_attempt_success` and `recovered_success` expose
  whether semantic mistakes preceded completion; completion alone is not a
  measurement of unaided memory accuracy.
- **Equation reward:** a verified correct answer earns 0.80, plus 0.20 if
  **all manipulated cubes** stayed within the 15 N contact-load threshold.
  Each new wrong answer submission costs 0.10. A new attempt requires the cube
  center to move more than 3 mm from its saved rejection position and settle
  again, including a lift and return to the same pad. Contact alone restarts
  dwell without another submission charge. Actively moving each distinct
  irrelevant candidate by at least 3 mm or 3 degrees costs 0.02 once, including
  after it is returned; a wrong submitted candidate can incur both costs.
  Passive settling is exempt. Any mathematically valid alternative is relevant.
  The total floors at zero. Manipulation and submission penalties have separate
  diagnostics, and `reward_components` includes any floor adjustment.
- **Largest-number reward:** each current verified digit placement earns 0.06,
  plus 0.04 for gentle handling of that digit. Four verified digits unlock up
  to 0.40 for normalized numerical value and 0.20 for the maximum arrangement.
  Rearrangement can restore current placement credit; equal digits are interchangeable.
- **Completion and consumption:** `reward` equals `training_reward`;
  `benchmark_reward` is binary valid task completion. The displayed `phase`
  reflects current completion; `runtime_phase` records the last physics update
  and can differ after a direct scene edit. Preview and invalid phases stay
  explicit. Reading metrics does not advance runtime state. Completion checks all
  current task obligations: exact physical inventory at count confirmation and
  distractors supported, upright and released in supply for query-set matching.
  A supply violation withholds the completion bonus while preserving independent
  valid matches. Read the final state score once per rollout; do not sum repeated
  evaluator calls. Empty arm pose adds no reward. An interactive scene can be
  refined or repaired after success; collectors stop at their terminal outcome.
- **Randomization and replay:** seeded board translation, supply scatter, symbols,
  category mappings, counts and order retain their existing distributions. Save
  matching `RandomizationState` model changes plus `mjSTATE_INTEGRATION` for
  an ongoing episode. The compiled scene stores its complete `PuzzleCfg` in
  `puzzle_configuration`; userdata schema 3 records task/configuration identity,
  history, dwell and verification state, manipulation/submission diagnostics,
  preview progress and original poses. Wrong-task, wrong-configuration and old
  snapshots fail explicitly and require reset. Qpos-only and multi-world batch
  scoring remain unsupported; each world needs its own runtime and `MjData`.
- **Observations:** hidden cue sequences and occluded mappings remain visual.
  Policy-driven sequence previews hold each cue until a selected inference frame
  is acknowledged, with at least 0.8 s visibility and a 0.3 s inter-cue gap.
  Merely capturing or queueing a frame does not acknowledge it. Moving a task
  object during preview hides the cues; restoration restarts the full sequence.
  Memory tasks require observation history across multiple frames.

## Run the puzzles

From the repository root, run `scripts/playground.sh --setup --gpus 0 --stations 1 --task reasoning_pnp_equation_completion` for the interactive playground.
Select `--suite puzzles_v1` in `ora.playground.suite` for a headless evaluation.

## Assets and scoring

`scene.py` generates the committed XML files. `rules.py` generates seeded logical instances.
`runtime.py` derives placements from physical state. `task.py` samples, registers, and scores the tasks.
