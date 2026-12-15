# Tic-tac-toe on a wooden tray

`reasoning_pnp_tic_tac_toe_amazon` is the native tic-tac-toe game played with a
replica of a retail wooden set: a square tray with nine recessed cells and nine
marked cubes. The rules, opponent, rewards and state layout are those of
[`reasoning_pnp_tic_tac_toe`](../tic_tac_toe/README.md); the board, the blocks
and the manipulation geometry are specific to this set.

```yaml
task_id: reasoning_pnp_tic_tac_toe_amazon
suite: games_v4
instruction: >
  Tic-tac-toe on the wooden tray: you are X and move first. Pick a wooden X
  block and seat it upright in an empty tray cell. Release it and keep it still
  for 0.35 seconds. A wooden O block appears automatically and plays optimally.
  Leave committed pieces in place. A draw or player win is success.
  Rewards: win 1, draw 0.5, loss or invalid game 0.
reasoning_skill: Adversarial planning; choose moves that do not lose to an optimal opponent.
objects: >
  One fixed tray with nine cells; five movable X blocks (free joints); four O
  blocks (mocap bodies) kept outside the workcell until the oracle plays them.
robot_and_gripper: Bimanual YAM.
actions: Pick one unused X block and seat it in one empty cell per turn.
success: A legal game that ends in a draw or a player win.
failure: An oracle win or an invalid game.
invalid_action: >
  Seating a block on an occupied cell, or two blocks at once, is counted and
  must be corrected. Moving a committed block, or seating a block during the
  oracle's turn, ends the game as invalid.
termination: Draw, win, loss, invalid game, or the configured suite chunk limit.
reward: 1 for a win, 0.5 for a draw, 0 otherwise; read once at the end of the episode.
randomization: >
  Seeds 0-19. Tray translation up to 8 mm and yaw up to 0.2 rad; the five X
  blocks scattered around the tray at any yaw; seeded tie-breaking among
  optimal replies. Appearance and dimensions are fixed: they reproduce one
  physical set.
state_and_replay: >
  Randomization state restores the layout. An ongoing game additionally needs
  MjData.userdata and the mocap arrays (mjSTATE_INTEGRATION).
asset_provenance: >
  Procedural MJCF sized from the physical set; textures cut from two
  photographs of it (see "Assets").
```

## The physical set

The set is the HB3F "Wooden Blocks Tic Tac Toe" (model WP419, Bsiri Company
Limited). Its box states 5.51 x 5.51 x 1.57 in (140 x 140 x 40 mm) and nine
blocks. Five blocks carry a white X and four a white O, painted on one face.

All other dimensions were measured from photographs, by warping each photo to a
metric top view through the tray's known 140 mm outline. Lateral sizes are good
to about 0.5 mm and heights to about 2 mm. Every value is a constant at the top
of `scene.py`; replace one and regenerate to apply a caliper measurement.

| Part | Value | Source |
| --- | --- | --- |
| Tray outline | 140 x 140 mm | Box label |
| Rim width | 10 mm | Empty-tray photo |
| Cell opening | 35 x 35 mm | Empty-tray photo |
| Divider width | 7.5 mm | Empty-tray photo |
| Cell pitch | 42.5 mm | Cell plus divider |
| Block | 33.5 mm cube, edges eased 1.5 mm | Seated-blocks photo; 0.75 mm play per side |
| Tray height | 24 mm | Side views; the set stands 39.5 mm with blocks seated |
| Floor thickness / cell depth | 6 mm / 18 mm | From the heights above, taking the block as a cube |
| Seated block above the rim | 15.5 mm | Side views: tray wall to exposed block is 1.46 : 1 |
| Block mass | 23 g | Estimated: 37.6 cm3 of wood at about 0.6 g/cm3 |
| Friction | 0.5 | Estimated: wood on wood |

Unknown from the photographs: whether the face opposite each mark is blank
(modelled blank), the exact block mass, and the tray's mass (the tray is fixed
to the table).

## Assets

`scene.py` generates the scene: the tray as nine collision boxes plus one
textured mesh, and each block as a 24-vertex convex hull plus a textured mesh
of the same chamfered cube. The scene loads `tray.png` and `blocks.png` from
`models/textures/tic_tac_toe_amazon/`. The first image supplies the wood texture for the tray and its
nine cells. The second supplies the block faces with their X and O marks. Both use the task author's
photographs of the wooden set.

## Playing

From the repository root, launch the task with `scripts/playground.sh --setup --gpus 0 --stations 1 --task reasoning_pnp_tic_tac_toe_amazon`.
For headless evaluation select `games_v4` in `ora.playground.suite`.

## Limitations

- The tray is welded to the table; a real tray slides when pushed.
- The opponent's O blocks are placed by the runtime, not by a second robot.
- Photographs fix the wood's appearance under one office light. Shading in the
  cell floors near the far walls is part of the texture.
