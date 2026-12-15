# Native tic-tac-toe

`reasoning_pnp_tic_tac_toe` belongs to `games_v4`. The original 62-task `v1`
suite is unchanged. The board and pieces are original procedural MJCF geometry;
only the existing YAM robot assets are required.

```bash
scripts/playground.sh --setup --gpus 0 --stations 1 --task reasoning_pnp_tic_tac_toe
```

Move a blue X block into an empty cell. Release the block and let it settle upright for 0.35 seconds.
The software opponent places an orange O after a 0.5-second delay when its destination is clear.

The board has 75 mm cell spacing; X blocks are 36 mm cubes of mass 50 g. Orange
O pieces are 46 mm diameter cylinders. Their four preallocated mocap bodies stay
outside the workcell until used, with no free-joint dynamics or extra robot.
The default opponent uses exact minimax. `TicTacToeCfg(opponent="random")` selects a random opponent
whose choices depend on the episode seed and board state.

A seeded reset translates the board and scatters all five X blocks around it.
The number of bodies/joints never changes. Fixed colors and upright supply
orientations preserve mark identity and graspability.

In optimal mode, the oracle computes exact minimax and selects only equally optimal moves using
a seed and board-state-derived tie breaker. X moves first. A completed draw or
player win is success; oracle wins and invalid games fail. The reward is **1 for a
player win**, **0.5 for a draw**, and **0 for a loss, invalid game, or unfinished
game**, in both opponent modes. Read draw/loss/illegal-move metrics separately.

A move requires a single upright, quiet, released X inside a free cell for the
full dwell window. Occupied-cell and simultaneous placements must be corrected.
There is no home-pose or minimum gripper-distance reward requirement. Correct
terminal boards receive their outcome reward with empty arms anywhere.
Moving a committed X or playing during the oracle turn invalidates the game.
The task prompt reports whose turn it is and the final result.

The engine's native `TaskRuntime` owns transitions at physics cadence. Evaluating
metrics never advances the game. All turn, board, token-allocation, pending-move,
and dwell state resides in `MjData.userdata`; opponent locations use mocap arrays.
Save/restore with `mjSTATE_INTEGRATION` to preserve the full episode. Randomization
metadata alone represents the initial layout, not an in-progress game. Each world
needs its own `MjData` and runtime. Qpos-only/batched-Warp evaluation explicitly
raises because it cannot reproduce this interaction history.

Regenerate committed geometry with:

```bash
PYTHONPATH="$PWD" MUJOCO_GL=disable uv run --project envs/abc-sim \
  python -m ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe.scene
```
