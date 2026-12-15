"""Tic-tac-toe rules bound to the wooden tray: a move is an X block seated in a cell."""

from __future__ import annotations

from typing import ClassVar

from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe.runtime import Runtime as BoardRuntime
from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe.runtime import TicTacToeCfg
from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe.scene import BoardSpec
from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe_amazon.scene import BOARD


def instruction(opponent: str) -> str:
    strategy = {"optimal": "plays optimally", "random": "chooses uniformly among empty cells"}[opponent]
    return (
        "Tic-tac-toe on the wooden tray: you are X and move first. "
        "Pick a wooden X block and seat it upright in an empty tray cell. "
        "Release it and keep it still for 0.35 seconds. "
        f"A wooden O block appears automatically and {strategy}. "
        "Leave committed pieces in place. A draw or player win is success. "
        "Rewards: win 1, draw 0.5, loss or invalid game 0."
    )


INSTRUCTION = instruction("optimal")


class TicTacToeAmazonCfg(TicTacToeCfg):
    """Timing and tolerances for the game played on the wooden tray."""

    module_cls: ClassVar[type[Runtime]]


class Runtime(BoardRuntime):
    """Commit X blocks seated in tray cells and seat one O block for each reply."""

    board: ClassVar[BoardSpec] = BOARD

    def __init__(self, cfg: TicTacToeAmazonCfg | None = None):
        super().__init__(TicTacToeAmazonCfg() if cfg is None else cfg)

    def instruction(self) -> str:
        return instruction(self.opponent)


TicTacToeAmazonCfg.module_cls = Runtime
