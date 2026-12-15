"""Seeded wooden game layouts and read-only physical outcome scoring."""

from functools import partial
from typing import Any, ClassVar

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState
from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp._common import GroupTask
from ora.sim.abc.tasks.reasoning_pnp.four_in_row.runtime import (
    DRAW,
    INITIALIZED,
    INVALID,
    LOSS,
    O_MOVES,
    PHASE,
    WIN,
    FourInRowCfg,
    instruction,
)
from ora.sim.abc.tasks.reasoning_pnp.four_in_row.scene import (
    BOARD_CENTER,
    DISC_QUAT,
    XML_PATH,
    supply_positions,
)
from ora.sim.abc.tasks.reasoning_pnp.protocol import ReasoningSceneRandomizer


class Randomizer(ReasoningSceneRandomizer):
    """Shift the rack and permute the complete disc pool among upright supply slots."""

    def __init__(self, cfg: FourInRowCfg = FourInRowCfg()):
        super().__init__()
        self.cfg = cfg
        self.game = cfg.game

    def clone(self):
        return type(self)(self.cfg)

    def randomize(
        self, model: mujoco.MjModel, data: mujoco.MjData, *, seed: int | None = None, request: Any = None
    ) -> RandomizationState:
        seed = 0 if seed is None else seed
        rng = np.random.default_rng(seed)
        model.body(self.game.board_name).pos[:2] = np.asarray(BOARD_CENTER) + rng.uniform(-0.008, 0.008, 2)
        positions = supply_positions(self.game)
        states = {
            name: {"pos": positions[slot].tolist(), "quat": list(DISC_QUAT)}
            for name, slot in zip(self.game.player_joints, rng.permutation(self.game.pieces), strict=True)
        }
        state = self.finalize_state(
            model,
            RandomizationState(seed, states, metadata={"prompt": instruction(self.cfg.opponent, self.game)}),
        )
        # Native reset owns physics-profile metadata and episode finalization after sampling.
        self._apply_states(model, data, states)
        mujoco.mj_forward(model, data)
        return state


class Evaluator:
    """Award terminal game outcomes only for matching logical and physical history."""

    runtime_cfg: ClassVar[FourInRowCfg] = FourInRowCfg()

    def __init__(self, *, model: mujoco.MjModel, spec: SimTaskSpec, runtime_cfg: FourInRowCfg | None = None):
        self.model, self.spec = model, spec
        cfg = self.runtime_cfg if runtime_cfg is None else runtime_cfg
        self.runtime = cfg.module_cls(cfg)

    def reset(self, *, nworld: int = 1) -> None:
        if nworld != 1:
            raise NotImplementedError(f"{self.runtime.spec.key} requires one runtime and MjData per world")

    def evaluate_qpos_batch(self, qpos_batch: np.ndarray) -> TaskEvalResult:
        raise NotImplementedError(f"{self.runtime.spec.key} requires entry and turn history; use evaluate_model_data")

    def evaluate_model_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskEvalResult:
        if data.userdata[INITIALIZED] != 1:
            raise RuntimeError(f"{self.runtime.spec.key} must be reset with its registered TaskRuntime")
        self.runtime.bind(model, data)
        phase = int(data.userdata[PHASE])
        logical = self.runtime.history_valid()
        expected = {WIN: 1, DRAW: 0, LOSS: -1}.get(phase)
        logical = logical and self.runtime.rules.outcome(self.runtime._board()) == expected
        physical = logical and self.runtime.committed_valid(settled=True)
        success = bool(phase in (WIN, DRAW) and physical)
        reward = {WIN: 1.0, DRAW: 0.5}.get(phase, 0.0) if success else 0.0
        return TaskEvalResult(
            reward=np.array([reward]),
            success=np.array([success]),
            metrics={
                **self.runtime.debug_state(),
                "win": phase == WIN,
                "draw": phase == DRAW,
                "loss": phase == LOSS,
                "invalid_game": phase == INVALID,
                "game_over": phase >= DRAW,
                "ever_failed": phase in (LOSS, INVALID),
                "history_valid": logical,
                "physical_valid": physical,
                "training_reward": reward,
                "reply_policies": data.userdata[self.runtime.spec.reply_policies][: int(data.userdata[O_MOVES])]
                .astype(int)
                .tolist(),
                "reward_version": f"{self.runtime.spec.task_name}_v1",
            },
        )


def make_game_task(
    runtime_cfg: FourInRowCfg,
    evaluator_cls: type[Evaluator],
    *,
    suite: str,
    max_chunks: int,
) -> GroupTask:
    """Bind a wooden game variant through its runtime and evaluator."""
    game = runtime_cfg.game
    name = game.task_name
    return GroupTask(
        sim_task_spec=SimTaskSpec(
            name=name,
            env_task=name,
            prompt=instruction(runtime_cfg.opponent, game),
            max_chunks=max_chunks,
            description=f"Drop upright sage discs into a wooden rack and play {game.title} against software.",
            evaluator_name=name,
            evaluator_options=(("runtime_cfg", runtime_cfg),),
        ),
        scene_task_spec=SceneTaskSpec(name=name, scene_xml=XML_PATH.with_name(f"yam_{name}_scene.xml")),
        evaluator_cls=evaluator_cls,
        randomizer=Randomizer(runtime_cfg),
        asset_packages=("i2rt_yam",),
        runtime_cls=partial(runtime_cfg.module_cls, runtime_cfg),
        manifest={
            "task_id": name,
            "suite": suite,
            "assets": ["i2rt_yam"],
            "success_definition": "Legal player win or draw with committed discs settled and released.",
            "reward_definition": "Reward and training_reward: win 1, draw 0.5, unfinished/loss/invalid 0.",
            "seed_params": "Rack translation, complete supply-slot permutation, opponent tie breaking.",
            "randomization_protocol": {
                "seeds": list(range(20)),
                "fixed_axes": {
                    "palette": "Dark and light sage identify the two players.",
                    "rack": (
                        f"{game.columns} columns, {game.rows} rows, connect {game.connect}; "
                        "fixed channel clearances and disc dimensions."
                    ),
                    "supply": "Upright cradles preserve the disc grasp orientation.",
                },
            },
            "execution": (
                "Native CPU runtime; qpos-only and batched scoring unsupported."
            ),
            "asset_provenance": (
                "Original generated MJCF/mesh v1; visual reference Amazon B0C8KP653G; repository license."
            ),
        },
    )


GROUP_TASKS = [make_game_task(FourInRowCfg(), Evaluator, suite="games_v4", max_chunks=2048)]
