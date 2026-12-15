# Wooden Connect Three

```yaml
task_id: reasoning_pnp_connect_three
suite: games_v4
instruction: >
  Play dark sage against the light sage software opponent. Move first.
  Pinch an upright dark disc, carry it over an open column, and release it
  through the top slot. Connect three horizontally, vertically, or diagonally.
reasoning_skill: Alternating-turn strategy, threat blocking, and gravity-constrained placement.
objects: >
  Original wooden 4-column, 4-row rack in a natural-wood tray;
  eight free-jointed dark sage discs and eight software-controlled light sage discs.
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
  eight supply slots. Opponent tie-breaking is seeded. Board dimensions,
  palette, upright supply poses, and rack topology stay fixed for physical compatibility.
state_and_replay: >
  Restore RandomizationState plus mjSTATE_INTEGRATION. Userdata stores the
  16-cell board, move history, entry detection, dwell timers, pending reply,
  opponent hold, and opponent mode; mocap state stores software pieces.
  Qpos-only and multi-world scoring are unsupported.
asset_provenance: >
  Original parametric MJCF and generated perforated mesh, version 1, covered
  by the repository license. Visual reference only: Amazon ASIN B0C8KP653G.
  No product photos, logos, or downloaded object meshes are redistributed.
```

## Rules and physical contract

The first player with three connected discs wins. Connections may be
horizontal, vertical, or diagonal. Gravity fills each column from the bottom;
a full board without a winner is a draw. A game takes at most 16 placements,
eight by each player, and a player can first win on the fifth total placement.

The four-column rack, two rows of upright player supplies, and two flat
opponent stacks use the shared wooden-game generator. Each 34 mm by 10 mm
disc has an explicit 18 g cylinder mass and inertia, a smooth visual cylinder,
and a separate 64-sided convex contact mesh.

A player disc must cross the top slot and settle in the lowest empty cell.
Its center must be within 4 mm on each axis, its cylinder axis aligned with
the rack normal (absolute dot product above 0.985), linear speed below
20 mm/s, angular speed below 0.3 rad/s, no robot contact, and both grasp sites
at least 55 mm away. These conditions must hold for 0.35 seconds; more than
2 mm drift restarts the dwell. Moving a committed disc more than 5 mm or
tilting it out of alignment invalidates the game.

The default opponent uses seeded four-ply tactical search. It is not a
proven optimal solver. A uniform random policy is available through
`ConnectThreeCfg(opponent="random")`. After a legal player move, the software waits at least
0.5 seconds and for the destination to clear, then materializes a light disc
in that cell. Player discs always move through contact physics.

## Launch

```bash
scripts/playground.sh --setup --gpus 0 --stations 1 --task reasoning_pnp_connect_three
```

Use the `games_v4` suite for headless evaluation.
