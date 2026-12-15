# Wooden four in a row

```yaml
task_id: reasoning_pnp_four_in_row
suite: games_v4
instruction: >
  Play dark sage against the light sage software opponent. Move first.
  Pinch an upright dark disc, carry it over an open column, and release it
  through the top slot. Connect four horizontally, vertically, or diagonally.
reasoning_skill: Alternating-turn strategy, threat blocking, and gravity-constrained placement.
objects: >
  Original upright wooden 7-column, 6-row rack in a natural-wood tray;
  21 free-jointed dark sage discs and 21 software-controlled light sage discs.
robot_and_gripper: Existing dual-arm YAM with linear_4310 grippers.
actions: >
  One dark disc per turn, entering an unfilled column from above.
  Previously played discs stay in place. Column 1 is on the observer's left.
success: Legal player win or draw, with all played pieces settled and released.
failure: Opponent win; moving a committed disc; multiple discs entering the rack;
  playing during the opponent turn; a settled disc bypassing the top slot.
invalid_action: >
  Misalignment, a held disc, or a disc outside the rack can be corrected before
  a move commits. A disc in a full column does not commit. History violations
  are terminal invalid.
termination: Win, draw, loss, invalid game, or the evaluation harness step limit.
reward: >
  Win 1, draw 0.5, loss/invalid/unfinished 0. Read the terminal score once per
  episode; repeated evaluator reads do not accumulate reward.
randomization: >
  Seeds 0–19 vary rack translation and assignment of player identities to the
  supply slots. Opponent tie-breaking is seeded. Board dimensions, palette,
  upright supply poses, and rack topology stay fixed for physical compatibility.
state_and_replay: >
  Restore RandomizationState plus mjSTATE_INTEGRATION. Userdata stores the
  logical board, move history, entry detection, dwell timers, pending reply,
  opponent hold, and opponent mode; mocap state stores software pieces.
  Qpos-only and multi-world scoring are unsupported.
asset_provenance: >
  Original parametric MJCF and generated perforated mesh, version 1, covered
  by the repository license. Visual reference only: Amazon ASIN B0C8KP653G.
  No product photos, logos, or downloaded object meshes are redistributed.
```

## Physical move contract

Smooth visual cylinders use separate 64-sided convex collision meshes and
explicit 18 g cylinder mass and inertia. Native cylinder contacts produced
spurious deep penetrations and delayed kicks in a settled player-disc stack.
The convex contacts remove that failure without relaxing game tolerances.

The runtime observes a disc crossing the top of the rack into the selected
column before accepting its resting pose. It must settle in the lowest empty
cell, with its cylinder axis aligned to the rack normal (absolute dot product
above 0.985), each position component within 4 mm of the cell center, linear
speed below 20 mm/s, angular speed below 0.3 rad/s, no robot contact, and both
grasp sites at least 55 mm away. It must remain there for 0.35 seconds; more
than 2 mm drift restarts that timer. A committed disc displaced more than
5 mm or tilted out of alignment invalidates the game.

The software opponent chooses a legal column using depth-limited tactical
search; it is not an optimal Connect Four solver. A seeded uniform random mode
is also available through `FourInRowCfg(opponent="random")` or the bound
runtime's `set_opponent("random")` between turns.
The opponent materializes one light disc in the lowest empty cell after a
0.5-second delay and only when both grippers and loose discs clear that cell.
This is the explicit software-opponent abstraction; player discs always move
under contact physics.

## Launch

```bash
scripts/playground.sh --setup --gpus 0 --stations 1 --task reasoning_pnp_four_in_row
```

Use the `games_v4` suite for headless evaluation.
