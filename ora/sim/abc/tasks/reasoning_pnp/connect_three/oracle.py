"""Four-by-four connect-three rules and a bounded software opponent."""

from typing import Literal

from ora.sim.abc.tasks.reasoning_pnp.four_in_row.oracle import Board, Rules
from ora.sim.abc.tasks.reasoning_pnp.four_in_row.spec import CONNECT_THREE

ROWS = CONNECT_THREE.rows
COLUMNS = CONNECT_THREE.columns
EMPTY_BOARD: Board = (0,) * CONNECT_THREE.cells
_RULES = Rules(CONNECT_THREE)


def outcome(board: Board) -> int | None:
    """Return the winner, zero for a draw, or ``None`` for an ongoing game."""
    return _RULES.outcome(board)


def legal_columns(board: Board) -> tuple[int, ...]:
    """Return non-full columns in ascending order, or no moves after termination."""
    return _RULES.legal_columns(board)


def drop(board: Board, column: int, player: int) -> Board:
    """Drop a disc into the lowest empty cell and return a new immutable board."""
    return _RULES.drop(board, column, player)


def choose_move(board: Board, player: int = -1, seed: int = 0, mode: Literal["tactical", "random"] = "tactical") -> int:
    """Choose a seeded legal move with four-ply tactics or uniform random play."""
    return _RULES.choose_move(board, player, seed, mode)
