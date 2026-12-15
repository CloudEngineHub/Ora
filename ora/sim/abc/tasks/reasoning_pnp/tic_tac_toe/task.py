"""Task configuration, reproducible scene sampling, and history-aware scoring."""

from typing import Any, ClassVar

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState
from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp._common import GroupTask
from ora.sim.abc.tasks.reasoning_pnp.progress import score_progress
from ora.sim.abc.tasks.reasoning_pnp.protocol import ReasoningSceneRandomizer, Region, scatter_objects
from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe.oracle import outcome, reachable_boards
from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe.runtime import (
    BOARD,
    DRAW,
    ILLEGAL,
    INITIALIZED,
    INSTRUCTION,
    INVALID,
    LAST_BAD,
    LAST_PLAYER_VALUE,
    LOSS,
    O_MOVES,
    OPPONENT,
    OPPONENT_NAMES,
    PHASE,
    PHASE_NAMES,
    PROGRESS_STATE_VERSION,
    TOKEN_CELLS,
    WIN,
    X_MOVES,
    Runtime,
)
from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe.scene import BOARD_CENTER, NAME, PLAYER_JOINTS, XML_PATH


class Randomizer(ReasoningSceneRandomizer):
    """Scatter all five playable pieces around a seeded board position."""

    def randomize(
        self, model: mujoco.MjModel, data: mujoco.MjData, *, seed: int | None = None, request: Any = None
    ) -> RandomizationState:
        seed = 0 if seed is None else seed
        rng = np.random.default_rng(seed)
        center = np.array(BOARD_CENTER) + rng.uniform(-0.008, 0.008, 2)
        model.body("ttt_board").pos[:2] = center
        mujoco.mj_forward(model, data)
        states = scatter_objects(
            model,
            data,
            seed=seed,
            joints=PLAYER_JOINTS,
            bounds=(0.41, 0.65, -0.32, 0.32),
            regions=(Region(tuple(center), (0.13, 0.13)),),
            clearance_m=0.012,
            min_span_xy=(0.10, 0.28),
            yaw_range=(0, 0),
        )
        state = self.finalize_state(model, RandomizationState(seed, states, metadata={"prompt": INSTRUCTION}))
        self._apply_states(model, data, states)
        mujoco.mj_forward(model, data)
        return state


class Evaluator:
    """Score actual runtime outcomes; qpos alone cannot establish a legal game."""

    runtime_cls: ClassVar[type[Runtime]] = Runtime

    def __init__(self, *, model: mujoco.MjModel, spec: SimTaskSpec):
        self.model, self.spec = model, spec
        self.runtime = self.runtime_cls()

    def reset(self, *, nworld: int = 1) -> None:
        if nworld != 1:
            raise NotImplementedError("tic-tac-toe requires one TaskRuntime and MjData per world")

    def evaluate_qpos_batch(self, qpos_batch: np.ndarray) -> TaskEvalResult:
        raise NotImplementedError("tic-tac-toe requires physics runtime history; use evaluate_model_data")

    def evaluate_model_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskEvalResult:
        if data.userdata[INITIALIZED] != 1:
            raise RuntimeError("tic-tac-toe must be reset with its registered TaskRuntime")
        if data.userdata[PROGRESS_STATE_VERSION] != 1:
            raise RuntimeError("Reset tic-tac-toe: this snapshot predates progress reward state")
        phase = int(data.userdata[PHASE])
        self.runtime.bind(model, data)
        u = data.userdata
        board = tuple(int(mark) for mark in u[BOARD])
        terminal = {DRAW: 0.5, WIN: 1.0, LOSS: 0.0, INVALID: 0.0}.get(phase)
        expected_outcome = {DRAW: 0, WIN: 1, LOSS: -1}.get(phase)
        logical = (
            board in reachable_boards()
            and board.count(1) == int(u[X_MOVES])
            and board.count(-1) == int(u[O_MOVES])
            and outcome(board) == expected_outcome
            and {int(cell) for cell in u[TOKEN_CELLS] if cell >= 0} == {i for i, mark in enumerate(board) if mark == 1}
        )
        eligible = bool(
            phase not in (INVALID, LOSS) and logical and u[LAST_BAD] < 0 and self.runtime.progress_physical_valid(data)
        )
        success = phase in (DRAW, WIN) and eligible
        progress = score_progress(
            completed=int(u[X_MOVES]),
            total=5,
            quality=(float(u[LAST_PLAYER_VALUE]) + 1) / 2,
            eligible=eligible,
            terminal_reward=terminal,
        )
        replies = self.runtime.opponent_history()
        opponent = "mixed" if len(set(replies)) > 1 else replies[0] if replies else self.runtime.opponent
        return TaskEvalResult(
            reward=np.array([float(terminal) if success else 0.0]),
            success=np.array([success]),
            metrics={
                **progress.metrics(),
                "opponent": opponent,
                "selected_opponent": OPPONENT_NAMES[int(data.userdata[OPPONENT])],
                "reply_policies": replies,
                "draw": phase == DRAW,
                "loss": phase == LOSS,
                "win": phase == WIN,
                "invalid_game": phase == INVALID,
                "game_over": phase >= DRAW,
                "phase": PHASE_NAMES[phase],
                "player_moves": int(data.userdata[X_MOVES]),
                "oracle_moves": int(data.userdata[O_MOVES]),
                "illegal_moves": int(data.userdata[ILLEGAL]),
            },
        )


GROUP_TASKS = [
    GroupTask(
        sim_task_spec=SimTaskSpec(
            name=NAME,
            env_task=NAME,
            prompt=INSTRUCTION,
            max_chunks=768,
            description="Native tabletop tic-tac-toe against an optimal software oracle.",
            evaluator_name=NAME,
        ),
        scene_task_spec=SceneTaskSpec(name=NAME, scene_xml=XML_PATH),
        evaluator_cls=Evaluator,
        randomizer=Randomizer(),
        asset_packages=("i2rt_yam",),
        runtime_cls=Runtime,
        manifest={
            "task_id": NAME,
            "suite": "games_v4",
            "assets": ["i2rt_yam"],
            "success_definition": "Complete a legal game with a draw or player win.",
            "seed_params": "Board translation, full supply scatter, and optimal-move tie breaking.",
            "randomization_protocol": {
                "seeds": list(range(20)),
                "fixed_axes": {
                    "marks": "Blue X and orange O preserve game identity.",
                    "board": "Nine cells, fixed spacing, and a fixed token pool.",
                },
            },
            "execution": "Native CPU TaskRuntime; qpos-only batched evaluation is unsupported.",
            "asset_provenance": "Board and all tokens are original procedural MJCF geometry.",
        },
    )
]
