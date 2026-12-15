"""Register a short-horizon wooden Connect Three game."""

from typing import ClassVar

from ora.sim.abc.tasks.reasoning_pnp.connect_three.runtime import ConnectThreeCfg
from ora.sim.abc.tasks.reasoning_pnp.four_in_row.task import Evaluator as ConnectionEvaluator
from ora.sim.abc.tasks.reasoning_pnp.four_in_row.task import make_game_task


class Evaluator(ConnectionEvaluator):
    """Score the smaller board against its physical state and complete move history."""

    runtime_cfg: ClassVar[ConnectThreeCfg] = ConnectThreeCfg()


GROUP_TASKS = [make_game_task(ConnectThreeCfg(), Evaluator, suite="games_v4", max_chunks=768)]
