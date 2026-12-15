# ABC Simulation

The simulator is the `abc_sim` package of the
[abc-rigor](https://github.com/Tonghe-Zhang/abc-rigor) submodule at
`ora/external/abc-rigor`. The playground station and headless evaluation client run in
the isolated `envs/abc-sim` environment, which installs that package editable. The
policy runs in its own process behind a WebSocket server. Set it up once from the repository root:

```bash
git submodule update --init ora/external/abc-rigor
uv sync --project envs/abc-sim --locked
export PYTHONPATH="$PWD"
PY=envs/abc-sim/.venv/bin/python
```

## Tasks, Assets, and Scoring

Scene XMLs are tracked in the submodule; meshes and textures are separate packages
listed in `abc_sim/models/assets_manifest.json` and stay out of git. `ora.sim.abc.assets` prints the submodule's
`prepare.py` command that installs them (from the public asset mirror, or from a
directory of already downloaded tarballs with `--sim-source DIR`); it never downloads
anything itself:

```bash
$PY -m ora.sim.abc.assets --all          # every scene
$PY -m ora.sim.abc.assets --scene blocks # one scene family
$PY -m ora.sim.abc.assets --task spell_cat --check
$PY ora/external/abc-rigor/prepare.py --sim-package i2rt_yam task_bins
```

Installs are idempotent: `prepare.py` writes a marker per package under
`abc_sim/models/assets/.abc_sim_asset_packages/` and skips packages whose marker
matches the manifest. The UI skips scenes whose packages are not installed and
prints the install command.

`ora.sim.abc.tasks.registry.resolve_task_spec(name)` resolves native ABC and reasoning tasks by name, upstream alias, or single-task scene name. The two upstream
collection-only scenes (`drawer`, `building_blocks`) have no evaluator.
The four fixed-count tasks (`count_one_into_opaque_box` through
`count_four_into_opaque_box`) share the counting scene and evaluator; ABC pins
their exact-count directive at every reset, while `count_into_opaque_box`
samples one.

The ABC playground suite scores tasks with the simulator's own evaluator. When a task changes its prompt
mid-episode, the suite sends the updated instruction to the model and records it in `prompt_updates`.
The `abc_crank` suite uses the native gripper. The playground's Robot panel selects other hardware variants.
See [YAM gripper components](models/grippers/README.md) for the assets and coordinate conventions.

| Scene family | Task | Prompt |
| --- | --- | --- |
| shape_matching | `shape_matching` | Place the eight colored blocks shown in the picture into the matching board slots. Leave the gray slots empty. |
| bottles | `throw_plastic_bottles_in_bin` | throw plastic bottles in bin |
| put_bottles | `put_plastic_bottles_in_bin` | put the plastic bottles in the bin |
| lift_bottles_upright | `lift_bottles_upright` | lift the bottles upright |
| pack_suitcase | `pack_suitcase` | put all objects on the table into the suitcase and close it |
| pack_and_pour_fruit | `pack_and_pour_fruit` | Place all the fruits into the blue bowl, then pour the fruits from the blue bowl into the large white bowl. Finally, put the empty blue bowl back on the table. |
| conveyor_pick | `conveyor_pick` | pick objects from the conveyor belt and put them in the bin |
| count_into_opaque_box | `count_into_opaque_box` | put the prompted number of objects in the opaque box |
| put_relative | `put_relative` | put one object in a relative position to another object |
| grab_clutter | `grab_specific_object_from_clutter` | grab the target object from the cluttered table and place it in the box |
| ball_tray_balancing | `ball_tray_balancing` | grab the tray handles and keep the ball balanced on the tray |
| inhand_transfer | `inhand_transfer_item_to_other_side` | inhand transfer the item to other side |
| multi_drawer_search | `multi_drawer_search` | find the target object hidden in one of the drawers and place it in the bin |
| pour | `pouring` | pour from one container into another |
| mug_tree | `hang_mug_on_mug_rack` | hang mug on mug rack |
| mug_flip | `turn_mug_right_side_up` | turn mug right side up |
| sweep | `sweep_away_paper_scraps_from_table` | sweep away paper scraps from the table |
| nuts_bolts_sorting | `sort_nuts_and_bolts` | sort the nuts and bolts into their matching bins |
| lego_blocks_sorting | `sort_lego_blocks` | sort the red, yellow, and blue lego blocks into their matching bins |
| dishrack | `load_plates_into_dish_rack` | load plates into tabletop dish rack |
| chess | `set_up_chess_pieces_on_board` | set up chess pieces on the board |
| blocks | `spell_cat` | spell cat |
|  | `spell_dog` | spell dog |
|  | `spell_fish` | spell fish |
|  | `spell_bair` | spell bair |
|  | `spell_xdof` | spell xdof |
|  | `spell_abc` | spell abc |
|  | `spell_yam` | spell yam |
|  | `spell_agi` | spell agi |

Language-conditioned scenes (`count_*`, `grab_specific_object_from_clutter`,
`put_relative`, `multi_drawer_search`) sample a fresh instruction per seed; the
prompt column lists the registry default. Caller-owned sampled-spelling recipes
select native reset knobs and record the realized sequence and seed.

`shape_matching`, `lift_bottles_upright`, `pack_suitcase`, and `pack_and_pour_fruit` require
randomized resets or saved-scene replay. Reusing a seed reproduces the same
initial scene. They reject `randomize=False` and invalid task options before
changing physics or reward history; compiled asset placeholder poses are not
valid episode starts.

`shape_matching` has a 28 cm wooden board with sixteen physical through-holes.
Sixteen 4–5.6 cm wooden pieces start scattered around it: four shapes in four
distinct colors. Holes provide 2.5 mm clearance per edge, with slot centers
67 mm apart; a 42 mm square piece fits a 47 mm square hole.
The board starts centered at x=0.56 m (±1 cm); the reference sheet is 17 cm square.
Each seed chooses eight requested pieces, the four-color palette,
reference layout, wood finish, board pose, piece positions and instruction.
The reference card shows requested positions in color and the other eight in
gray, with a shared orientation mark. Replay preserves the selected set.
Each correctly seated, released requested piece earns **1/8** after 0.3 seconds
of settling with direct table support through its slot.
Released pieces resting over their correct slots can earn **up to 1/16** without
full insertion: full partial credit within 5 mm of the target center, tapering
linearly to zero at 20 mm. They must settle for 0.3 seconds, keep their bottom
between the board base and rim, and receive direct board/table support carrying at least half their
weight. Color swaps, hovering and stacking do not count. Moving a piece away
clears only its credit. Full success requires all eight requested insertions.
Unrequested placements earn no credit and do not reduce reward or
prevent success. Placement checks follow the board's current position and orientation.
Each piece reserves 20% of its share for gentle handling and 10% for gentle board
handling; deductions scale with its full or partial placement progress.
Contact-load magnitudes from all external bodies are summed at every
physics tick. The irreversible dose integrates force above 15 N, with full
deduction at 5 N·s. The board's allowance also includes its own weight; seated
pieces load the table directly. Native contact history is required; qpos-only
and MuJoCo-Warp scoring are unsupported.

`pack_and_pour_fruit` scatters three 6–7.5 cm textured fruits beside a graspable
16 cm bowl and a shallow 34 cm receiving bowl. Both use polypropylene density
(900 kg/m³), 2.5 mm walls and a 3 mm base. The source is 6 cm tall and weighs
about 79.7 g; the receiver weighs 330.9 g. MuJoCo infers mass and inertia from
the shell geometry. Fruit density is 800 kg/m³, giving 90–177 g per fruit with
mass and inertia inferred from the sampled collision sphere. Seeds select fruit identities,
sizes, separated poses, two distinct colors from eight choices, and one of six
matching instructions. Its ordered reward is **0.2 packing, 0.2 transport,
0.25 emptying, 0.25 catching, and 0.1 return**. Packing and catching are divided
among all three fruits. A qualified partial load can earn full transport,
emptying and return: completing two fruits earns 0.85 before force deductions,
and one earns 0.7. Packing requires
the fruits to be contained, supported, released and settled for 0.5 seconds;
each fruit then retains its partial credit while its center remains inside,
including during bowl movement and contact-solver penetration. Leaving clears
partial credit until the fruit qualifies again, unless a qualified lift has
recorded it in the carried load. Carried fruit retains its packing credit
through pouring. The fruits can qualify at different times and on separate trips.
Piles may extend above either bowl's rim. The finite walls and floor constrain
each sphere below the rim; above-rim centers stay over the opening, with
contact support through the bowl or other contained fruits.
A bowl grasp and lifting the filled bowl are required. Opposing fingers must
contact the bowl for 50 ms, allowing 20 ms contact gaps; rim contact is measured
independently. Transport allows a horizontal bowl-center distance of up to
the receiver's rim radius (17 cm), with the source mouth's center at least
1 cm above the upright receiver's rim. The bowl must be grasped or supported
by the receiver, with at least one pending carried fruit center inside for 0.1 s. Each
fruit earns its own transport proof; a spill does not block the remaining fruit. Supported, settled
nesting also qualifies. The source base can overhang the receiver.
Adding a fruit that has not qualified for packing does not block the already
qualified fruit from earning carriage and transport credit.
Packing and transport milestones persist: a packed bowl nested inside the
receiver earns 0.4 before force deductions, while fruit placed directly in the
receiver earns zero.
The observer remembers the carried fruit set: spilling fruit cannot shrink
the emptying denominator, and later loads require their own transport proof.

Pouring requires a fruit's center leaving the opening's upper column with at least
30° bowl tilt after that fruit's transport. The bowl must be grasped and lifted,
or supported by the receiver within the transport zone. This allows fruit to
finish rolling out after the bowl is released onto the receiver.
Receiver-support gaps up to 20 ms are tolerated within the transport zone.
A fruit brushed by a finger can re-arm after 50 ms released onto the supported
pile, allowing 20 ms support gaps while contained; hand transfers do not count.
The catching stage requires poured fruit to settle, released and supported, in
the receiving bowl; each fruit can earn 0.25/3. Returning fruit to the small
bowl clears its pouring credit; removing fruit from the receiver clears its
catching credit. Emptying after transport earns credit even when poured away from
the receiver; catching separately rewards landing in it. After a valid transport, returning the empty small
bowl to any table location earns 0.1: upright, settled, no robot contact, and
its floor directly supported by the table for 0.5 s. Picking it up again
removes only return credit. Spills, hand removal and missed catches do not prevent return credit;
full success requires all three catches and a returned bowl.
Native physics observers preserve this chronological proof.
Gentle handling accounts for 0.3 of the maximum reward: 0.045 per fruit,
0.1275 for the small bowl, and 0.0375 for the receiver. For partial loads,
fruit force-credit shares follow their share of the emptying reward. Contact magnitudes from
all bodies, including friction, accumulate above a 15 N allowance over a
5 N·s budget; bowls add their own weight and twice the total fruit weight to
the allowance. Force damage persists until reset. These calibration defaults
are configurable through native evaluator options.

`pack_suitcase` starts with a roughly 20 × 30 cm suitcase opened 105–110 degrees
and three scattered objects that fit together inside. The seed controls 32 shell
appearances, 36 handle/strap/shell-detail combinations, varying dimensions
and wall/floor/lid thicknesses, eight household-object categories and their
variants, layout, opening angle, and 12 equivalent prompts. Its passive lid has a 110-degree
upper joint stop. Each fully contained, supported, released and settled object
earns 0.1 (0.3 total), then retains that packing credit while fully inside even
when the case moves. Exiting the cavity clears qualification. Containment
uses the actual generated cavity, allowing side-wall contact and up to 1 mm of
contact-solver penetration. Closing earns 0.4 independently of packing, with
the case closed, supported, settled and released.
Physics-time dwell prevents transient contacts from completing the
task. It uses the native catalogue and appears in the playground task browser.
The remaining 0.3 rewards the lower shell staying near its reset pose: full
credit within 5 cm and 5°, falling linearly to zero at 20 cm or 45°. The worse
translation/rotation fraction determines that credit; returning the case
restores it once the case qualifies as closed, released and settled.
Closing an empty case in place earns 0.7 before force deductions; two packed
objects plus proper closure in place earn 0.9. A held case or an open lid earns no pose credit. Binary success
requires packing, settled closure, and both pose tolerances.
Of the maximum 1.0 reward, 0.03 per object and 0.12 for the suitcase reflect
gentle handling. Cumulative contact load above each entity's allowance spends
this credit over a 5 N·s budget. Objects have a 15 N allowance; the case adds
its own weight and twice all contents' weight to that allowance, accounting
for both downward contents loads and the table reaction. Opposing contact
forces add, and spent credit only resets with the episode. These provisional
defaults are configurable through the native evaluator options.

`lift_bottles_upright` contains exactly three water bottles plus 1–3 distractors.
Each bottle is sampled from 14 water-bottle variants. The distractor library has
20 categories / 75 variants, including mugs, bowls, cans, cartons, fruit, sponges,
and two trash-bin styles. All three bottles spawn lying on their sides; every
object has a separated, seed-controlled pose. Bins remain distractors.
Resets and serialized replay preserve the sampled assets as well as their poses.
Seed 0 uses “lift the bottles upright”; consecutive seeds cycle through sixteen
equivalent prompts. Each bottle can earn 1/3 reward after 0.5 continuous seconds
cap-up within 14° of vertical, base within 8 mm of the tabletop, inside its edge
margins, and moving slower than 3 cm/s and 0.25 rad/s. The tabletop must support
at least 80% of its weight, with no robot or other-object contact. Any interruption
clears its current credit; success requires all three simultaneously. Standing
inside a bin does not count.

Of each bottle's 1/3, **0.1** reflects gentle handling. Each native tick sums
contact-force magnitudes against all bodies, including friction; opposing
finger loads add. The bottle accumulates `max(force - 15 N, 0) * dt` over the
episode. Each N·s of excess dose deducts 0.04 reward, capped at 0.1:
20 N for 100 ms deducts 0.02; 20 N for 500 ms deducts the full 0.1.
A 2 ms spike at 80 N deducts 0.0052. Resting and holding at ≤15 N add no dose.
Release and re-standing never restore this credit; episode reset does.
Qualified bottles earn between 0.23333 and 0.33333. Unqualified bottles earn zero.
Success still reports all three
standing, even when force penalties reduce total reward below 1.
Native metrics expose each bottle's current/peak Newton load, cumulative excess
dose, penalty and reward. `force_penalty_start_n` and `force_dose_budget_ns`
configure the threshold and dose budget through native evaluator options.

Native physics observers check every solved tick;
score reads do not advance dwell. Use independent native environments for rollout
workers: ABC's current batched MJWarp backend does not support this contact
history and explicitly rejects the task.

## Run the playground or a headless suite

From the repository root on a GPU host, run `scripts/playground.sh --setup --gpus 0 --stations 1`. Select a scene in the UI, or add `--task reasoning_pnp_tic_tac_toe_amazon` to open a particular task. The same station accepts headless ABC and reasoning trials. [Playground quickstart](../../../docs/playground-quickstart.md) · [Headless ABC instructions](../../../docs/workflows/evaluations.md#headless-abc-simulation)
