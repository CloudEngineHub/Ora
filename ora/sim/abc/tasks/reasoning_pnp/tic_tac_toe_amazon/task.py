"""Task configuration and seeded layouts for tic-tac-toe on the wooden tray."""

from typing import Any, ClassVar

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp._common import GroupTask
from ora.sim.abc.tasks.reasoning_pnp.protocol import ReasoningSceneRandomizer, Region, scatter_objects
from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe.scene import PLAYER_JOINTS
from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe.task import Evaluator as BoardEvaluator
from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe_amazon.runtime import INSTRUCTION, Runtime
from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe_amazon.scene import (
    BOARD_CENTER,
    NAME,
    TABLE_Z,
    TRAY_SIDE,
    XML_PATH,
)

TRAY_SHIFT = 0.008
TRAY_YAW = 0.2
# Loose blocks keep this far from the tray so a gripper can close on them without touching it.
SUPPLY_MARGIN = 0.03


class Randomizer(ReasoningSceneRandomizer):
    """Shift and turn the tray, then scatter the five X blocks around it at random yaws."""

    def randomize(
        self, model: mujoco.MjModel, data: mujoco.MjData, *, seed: int | None = None, request: Any = None
    ) -> RandomizationState:
        seed = 0 if seed is None else seed
        rng = np.random.default_rng(seed)
        center = np.array(BOARD_CENTER) + rng.uniform(-TRAY_SHIFT, TRAY_SHIFT, 2)
        yaw = float(rng.uniform(-TRAY_YAW, TRAY_YAW))
        tray = model.body("ttt_board")
        tray.pos[:] = [*center, TABLE_Z]
        tray.quat[:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(model, data)
        half = TRAY_SIDE / 2 + SUPPLY_MARGIN
        states = scatter_objects(
            model,
            data,
            seed=seed,
            joints=PLAYER_JOINTS,
            bounds=(0.40, 0.66, -0.32, 0.32),
            regions=(Region(tuple(center), (half, half), yaw),),
            clearance_m=0.012,
            min_span_xy=(0.10, 0.28),
        )
        state = self.finalize_state(model, RandomizationState(seed, states, metadata={"prompt": INSTRUCTION}))
        self._apply_states(model, data, states)
        mujoco.mj_forward(model, data)
        return state


class Evaluator(BoardEvaluator):
    """Score runtime outcomes of games played on the wooden tray."""

    runtime_cls: ClassVar[type[Runtime]] = Runtime


GROUP_TASKS = [
    GroupTask(
        sim_task_spec=SimTaskSpec(
            name=NAME,
            env_task=NAME,
            prompt=INSTRUCTION,
            max_chunks=768,
            description="Tabletop tic-tac-toe on a replica of a retail wooden tray-and-blocks set.",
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
            "seed_params": "Tray translation and yaw, supply scatter with block yaw, and optimal-move tie breaking.",
            "randomization_protocol": {
                "seeds": list(range(20)),
                "fixed_axes": {
                    "appearance": "The tray and blocks reproduce one physical set; their wood and marks never change.",
                    "dimensions": "Tray, cell and block sizes are the measured set's.",
                    "marks": "Five X blocks belong to the player and four O blocks to the oracle.",
                },
            },
            "execution": "Native CPU TaskRuntime; qpos-only batched evaluation is unsupported.",
            "asset_provenance": (
                "Tray and block geometry is procedural MJCF sized from the physical set; "
                "textures are cut from two photographs of that set."
            ),
        },
    )
]
